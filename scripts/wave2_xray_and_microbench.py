#!/usr/bin/env python3
"""Wave 2A: Exact CUDA-Event Per-Op X-Ray of w1_s2/w1_s3 + Blackwell sm_100 Micro-Benchmarks.

Diagnoses:
  1. Per-op ms breakdown of `w1_s2` (765ms) and `w1_s3` (721ms) across all 24 layers.
  2. Why FP8 FA4 saved only 17ms vs BF16 FA4 (varlen vs batched 4D vs tile_mn / mma_pv_is_rs / scheduler_metadata).
  3. `_vae_resid_norm_nvfp4_reg1pass_kernel` (1 row/CTA, 0 Pass-2 reload) vs Wave-1 2-pass 32-row kernel (+ exact bit check!).
  4. `quack.gemm` / `quack.gemm_act` / `quack.gemm_add_inplace` (scale2 folded) with `tuned=False` vs `tuned=True`!
  5. `_vae_quant_nvfp4_1pass_into_kernel` UNROLL_K / num_warps sweep on `(532840, 8192)` and `(532840, 2048)`.
  6. Exact `scale1` / `scale2` dynamic range across all 24 layers (losslessness check for algebraic folding!).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import triton

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import load_clip_latent  # noqa: E402
from fast_h3_vae_ar.paths import (  # noqa: E402
    BASE_MODEL_DIR,
    FAST_VAE_WEIGHTS,
    TARGET_LATENT_SHAPE,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
)
from fast_h3_vae_ar.methods._vae_neon_kernels import (  # noqa: E402
    _vae_qkv_post_fast_kernel,
    _vae_quant_nvfp4_1pass_into_kernel,
    _vae_resid_norm_nvfp4_1pass_kernel,
    _vae_resid_norm_nvfp4_reg1pass_kernel,
)
from fast_h3_vae_ar.methods.wave1_neon_spikes import (  # noqa: E402
    FastH3VAENeonEngine,
    NeonVAEConfig,
)


def _time_fn(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return float(times[len(times) // 2])


def xray_w1_engine(eng: FastH3VAENeonEngine, z_gpu: torch.Tensor, label: str) -> dict[str, float]:
    """Per-op CUDA event breakdown across all 24 layers of FastH3VAENeonEngine (eager)."""
    from flash_attn.cute.interface import _flash_attn_fwd
    from h3_3step.methods._blackwell_2c_kernels import quantize_fp8_tensorwise_into
    from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act
    from fast_h3_vae_ar.methods._vae_neon_kernels import (
        _vae_resid_ln_bf16_kernel,
        _vae_unpatch_rgb_u8_fused_kernel,
    )

    eng.z_in.copy_(z_gpu.transpose(0, 1)[None].float().contiguous())
    # Warmup once
    eng._step()
    torch.cuda.synchronize()

    cfg = eng.cfg
    N, M, D = eng.N, eng.M, eng.D
    tuned = bool(cfg.quack_tuned)
    totals: dict[str, float] = defaultdict(float)

    def rec_op(name: str, fn):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        totals[name] += s.elapsed_time(e)

    def _embed():
        eng._zt.copy_(eng.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
        torch.addmm(eng._c, eng._zt, eng._A.t(), out=eng._x_f32_tmp)
        eng.x[:N].copy_(eng._x_f32_tmp.to(torch.bfloat16))
        eng.x[N:].copy_(eng.g0)

    rec_op("embed", _embed)
    pending_add = False
    pending_src = eng.ident
    pending_use_src = False
    pending_scale = eng.layers[0]["s1"]

    for li in range(eng.L):
        rec = eng.layers[li]
        mode = rec["mode"]
        gname = eng.layer_geo_key[li]
        g = eng.geos[gname]

        rec_op(
            f"resid_norm1_{mode}",
            lambda: eng._run_resid_norm(
                want_nvfp4=(mode == "nvfp4"),
                src_ptr=pending_src, scale_ptr=pending_scale,
                norm_w=rec["n1"], eps=rec["eps1"],
                add=pending_add, use_src=pending_use_src,
            ),
        )
        pending_add = False

        if mode == "nvfp4":
            rec_op("qkv_nvfp4", lambda: qgemm(eng._op_h, rec["wqkv_nv4"], bias=rec["bqkv"], out=eng.qkv, tuned=tuned))
        else:
            def _qkv_fp8():
                quantize_fp8_tensorwise_into(eng.h, eng._h_fp8, eng._h_sc, eng._slots)
                torch._scaled_mm(
                    eng._h_fp8, rec["wqkv_t"], scale_a=eng._h_sc, scale_b=rec["sqkv"],
                    bias=rec["bqkv"], out_dtype=torch.bfloat16, use_fast_accum=True, out=eng.qkv,
                )
            rec_op("qkv_fp8", _qkv_fp8)

        use_fp8_a = rec["fp8_attn"]
        do_glob = rec["do_glob"]
        if use_fp8_a:
            qo, kp, vp, kgp, vgp = eng.qo_fp8, eng.kp_fp8, eng.vp_fp8, eng.kgp_fp8, eng.vgp_fp8
            inv_q, inv_k, inv_v = 1.0 / cfg.fp8_q_descale, 1.0 / cfg.fp8_k_descale, 1.0 / cfg.fp8_v_descale
        else:
            qo, kp, vp, kgp, vgp = eng.qo_bf, eng.kp_bf, eng.vp_bf, eng.kgp_bf, eng.vgp_bf
            inv_q = inv_k = inv_v = 1.0

        rec_op(
            f"qkv_post_{'fp8' if use_fp8_a else 'bf16'}_{'glob' if do_glob else 'noglob'}",
            lambda: _vae_qkv_post_fast_kernel[(M,)](
                eng.qkv, qo, kp, vp, kgp, vgp,
                g["cos"], g["sin"], g["qpos"], g["kpos"], eng.kgpos_map, g["gwin"],
                inv_q, inv_k, inv_v,
                N, eng.S, MAXW=g["maxw"], HEADS=eng.heads, DH=eng.dh, RD=g["rd"],
                EPS=rec["epsq"], OUT_FP8=use_fp8_a, WRITE_GLOB=do_glob, num_warps=4,
            ),
        )

        if use_fp8_a:
            qd, kd, vd = eng.geo_fp8_descales[gname]
            rec_op(
                "win_attn_fp8",
                lambda: _flash_attn_fwd(
                    qo[:N], kp[: g["total_k"]], vp[: g["total_k"]],
                    cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                    max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                    q_descale=qd, k_descale=kd, v_descale=vd,
                    out=eng.obuf[:N].view(N, eng.heads, eng.dh),
                ),
            )
            if do_glob:
                gqd, gkd, gvd = eng.glob_fp8_descales
                rec_op(
                    "glob_attn_fp8",
                    lambda: _flash_attn_fwd(
                        qo[N:], kgp, vgp,
                        cu_seqlens_q=eng.g_cuq, cu_seqlens_k=eng.g_cuk,
                        max_seqlen_q=eng.S, max_seqlen_k=eng.g_maxk,
                        q_descale=gqd, k_descale=gkd, v_descale=gvd,
                        out=eng.obuf[N:].view(M - N, eng.heads, eng.dh),
                    ),
                )
        else:
            rec_op(
                "win_attn_bf16",
                lambda: _flash_attn_fwd(
                    qo[:N], kp[: g["total_k"]], vp[: g["total_k"]],
                    cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                    max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                    out=eng.obuf[:N].view(N, eng.heads, eng.dh),
                ),
            )
            if do_glob:
                rec_op(
                    "glob_attn_bf16",
                    lambda: _flash_attn_fwd(
                        qo[N:], kgp, vgp,
                        cu_seqlens_q=eng.g_cuq, cu_seqlens_k=eng.g_cuk,
                        max_seqlen_q=eng.S, max_seqlen_k=eng.g_maxk,
                        out=eng.obuf[N:].view(M - N, eng.heads, eng.dh),
                    ),
                )

        if mode == "nvfp4":
            rk_d = D // 64
            rec_op(
                "quant_o_nvfp4",
                lambda: _vae_quant_nvfp4_1pass_into_kernel[(eng.rm * 4, triton.cdiv(rk_d, 4))](
                    eng.obuf, eng._q_d_u8, eng._sf_d.reshape(-1), eng._pts_o,
                    M, K=D, stride_xm=D, rk=rk_d, UNROLL_K=4, num_warps=4,
                ),
            )
            rec_op("wo_nvfp4", lambda: qgemm(eng._op_o, rec["wo_nv4"], bias=rec["bo"], out=eng.ybuf, tuned=tuned))
        else:
            def _wo_fp8():
                quantize_fp8_tensorwise_into(eng.obuf, eng._h_fp8, eng._h_sc, eng._slots)
                torch._scaled_mm(
                    eng._h_fp8, rec["wo_t"], scale_a=eng._h_sc, scale_b=rec["so"],
                    bias=rec["bo"], out_dtype=torch.bfloat16, use_fast_accum=True, out=eng.ybuf,
                )
            rec_op("wo_fp8", _wo_fp8)

        pending_add = True
        pending_src = g["src"]
        pending_use_src = True
        pending_scale = rec["s1"]

        rec_op(
            f"resid_norm2_{mode}",
            lambda: eng._run_resid_norm(
                want_nvfp4=(mode == "nvfp4"),
                src_ptr=pending_src, scale_ptr=pending_scale,
                norm_w=rec["n2"], eps=rec["eps2"],
                add=pending_add, use_src=pending_use_src,
            ),
        )
        pending_add = False

        w_i = rec["inter"]
        abuf = eng.abuf_pool[:, :w_i]
        if mode == "nvfp4":
            rec_op(
                "w1_swiglu_nvfp4",
                lambda: qgemm_act(
                    eng._op_h, rec["w1_nv4"], bias=rec["b1"], activation="swiglu",
                    store_preact=False, postact_out=abuf, tuned=tuned,
                ),
            )
            qi, sfi, op_a = eng._op_a_by_w[w_i]
            rk_i = w_i // 64
            rec_op(
                "quant_a_nvfp4",
                lambda: _vae_quant_nvfp4_1pass_into_kernel[(eng.rm * 4, triton.cdiv(rk_i, 4))](
                    abuf, qi, sfi.reshape(-1), eng._pts_a,
                    M, K=w_i, stride_xm=w_i, rk=rk_i, UNROLL_K=4, num_warps=4,
                ),
            )
            rec_op("w2_nvfp4", lambda: qgemm(op_a, rec["w2_nv4"], bias=rec["b2"], out=eng.ybuf, tuned=tuned))
        else:
            def _ffn_fp8():
                quantize_fp8_tensorwise_into(eng.h, eng._h_fp8, eng._h_sc, eng._slots)
                qgemm_act(
                    eng._h_fp8, rec["w1_t"], bias=rec["b1"], alpha=(eng._h_sc * rec["s1w"]),
                    activation="swiglu", store_preact=False, postact_out=abuf, tuned=tuned,
                )
                a_fp8 = eng._a_fp8_pool.reshape(-1)[: M * w_i].view(M, w_i)
                quantize_fp8_tensorwise_into(abuf, a_fp8, eng._a_sc, eng._slots)
                torch._scaled_mm(
                    a_fp8, rec["w2_t"], scale_a=eng._a_sc, scale_b=rec["s2w"],
                    bias=rec["b2"], out_dtype=torch.bfloat16, use_fast_accum=True, out=eng.ybuf,
                )
            rec_op("ffn_fp8", _ffn_fp8)

        pending_add = True
        pending_src = eng.ident
        pending_use_src = False
        pending_scale = rec["s2"]

    rec_op(
        "final_ln",
        lambda: _vae_resid_ln_bf16_kernel[(N,)](
            eng.x, eng.ybuf, pending_scale, eng.ln_w, eng.ln_b, eng._hln,
            D=D, EPS=eng.ln_eps, ADD=pending_add, num_warps=8,
        ),
    )
    rec_op("proj_out_bf16", lambda: torch.mm(eng._hln, eng._whead_rgb.t(), out_dtype=torch.bfloat16, out=eng._G_bf16))
    rec_op(
        "unpatch_rgb_u8",
        lambda: _vae_unpatch_rgb_u8_fused_kernel[(eng.T * eng.H * 4 * 16,)](
            eng._G_bf16, eng._bhead_rgb, eng._out_u8,
            eng.H, eng.W, eng.NF, TB=eng.tb, NTRIM=eng.ntrim,
            BLOCK=triton.next_power_of_2(eng.W * 16), num_warps=4,
        ),
    )

    tot = sum(totals.values())
    print(f"\n=== X-Ray: {label} (Total eager ops = {tot:.1f} ms) ===")
    for k, v in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s}: {v:7.2f} ms ({100.0 * v / tot:5.1f}%)")
    return dict(totals)


def main() -> None:
    ensure_upstream_imports()
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act, gemm_add_inplace
    from ref2va_ic.fast_vae import FastVAE

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    z_cpu, _ = load_clip_latent("dev4", "real_dev01")
    z_gpu = z_cpu.to(device=dev, dtype=torch.bfloat16)
    _, T, H, W = TARGET_LATENT_SHAPE

    vae = FastVAE(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, engine="ref", device=dev)
    ref = vae.model

    # 0. Inspect scale1 / scale2 dynamic ranges across all 24 layers
    print("\n=== Layer scale1 / scale2 dynamic ranges ===")
    s_stats = []
    for li, blk in enumerate(ref.blocks):
        s1 = blk.scale1.detach().float().abs()
        s2 = blk.scale2.detach().float().abs()
        s_stats.append({
            "layer": li,
            "s1_min": float(s1.min()), "s1_med": float(s1.median()), "s1_max": float(s1.max()),
            "s2_min": float(s2.min()), "s2_med": float(s2.median()), "s2_max": float(s2.max()),
        })
        if li in (0, 1, 5, 11, 17, 21, 22, 23):
            print(f"  B{li:02d}: s1=[{s1.min():.4f}, med={s1.median():.4f}, max={s1.max():.4f}] | s2=[{s2.min():.4f}, med={s2.median():.4f}, max={s2.max():.4f}]")

    # 1. X-Ray w1_s3 (All-24 NVFP4 + All-24 FP8 FA4)
    cfg_s3 = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=tuple(range(24)), fp8_layers=(), fp8_attn_layers=tuple(range(24)),
        glob_attn_layers=(0, 1, 2, 3, 21, 22), glob_stride=8, cuda_graph=False,
    )
    eng = FastH3VAENeonEngine(ref, cfg_s3, T, H, W)
    out_report: dict[str, object] = {"scale_stats": s_stats}
    out_report["xray_w1_s3"] = xray_w1_engine(eng, z_gpu, "w1_s3_all24_nvfp4_fp8attn")

    # 2. Micro-benchmark reg1pass vs wave1 2-pass (+ bit exactness!)
    print("\n=== Micro-bench 1: resid_norm_nvfp4 reg1pass vs Wave-1 2-pass ===")
    M, D, rm = eng.M, eng.D, eng.rm
    x_ref = eng.x.clone()
    x_test = eng.x.clone()
    q_ref = torch.empty_like(eng._q_d_u8)
    sf_ref = torch.empty_like(eng._sf_d)
    q_reg = torch.empty_like(eng._q_d_u8)
    sf_reg = torch.empty_like(eng._sf_d)
    rec0 = eng.layers[5]
    g0 = eng.geos["odd"]
    dummy_a = torch.ones(D, dtype=torch.float32, device=dev)
    dummy_b = torch.zeros(D, dtype=torch.float32, device=dev)

    _vae_resid_norm_nvfp4_1pass_kernel[(rm * 4,)](
        x_ref, eng.ybuf, g0["src"], rec0["s1"], rec0["n2"], q_ref, sf_ref.reshape(-1), eng._pts_h,
        M, D=D, EPS=rec0["eps2"], ADD=True, USE_SRC=True, num_warps=4,
    )
    _vae_resid_norm_nvfp4_reg1pass_kernel[(rm * 128,)](
        x_test, eng.ybuf, g0["src"], rec0["s1"], dummy_a, dummy_b, rec0["n2"], q_reg, sf_reg.reshape(-1), eng._pts_h,
        M, D=D, EPS=rec0["eps2"], ADD=True, USE_SRC=True, USE_COMP=False, num_warps=8,
    )
    torch.cuda.synchronize()
    q_match = float((q_ref == q_reg).float().mean().item())
    sf_match = float((sf_ref.view(torch.uint8) == sf_reg.view(torch.uint8)).float().mean().item())
    x_diff = float((x_ref.float() - x_test.float()).abs().max().item())
    print(f"  Exact check: x_max_diff={x_diff:.6f}, q_exact={100*q_match:.4f}%, sf_exact={100*sf_match:.4f}%")

    mb = {}
    mb["resid_norm_2pass_nw4"] = _time_fn(lambda: _vae_resid_norm_nvfp4_1pass_kernel[(rm * 4,)](
        eng.x, eng.ybuf, g0["src"], rec0["s1"], rec0["n2"], q_ref, sf_ref.reshape(-1), eng._pts_h,
        M, D=D, EPS=rec0["eps2"], ADD=True, USE_SRC=True, num_warps=4,
    ))
    for nw in (4, 8):
        mb[f"resid_norm_reg1pass_nw{nw}"] = _time_fn(lambda nw=nw: _vae_resid_norm_nvfp4_reg1pass_kernel[(rm * 128,)](
            eng.x, eng.ybuf, g0["src"], rec0["s1"], dummy_a, dummy_b, rec0["n2"], q_reg, sf_reg.reshape(-1), eng._pts_h,
            M, D=D, EPS=rec0["eps2"], ADD=True, USE_SRC=True, USE_COMP=False, num_warps=nw,
        ))
        mb[f"resid_norm_reg1pass_noadd_nw{nw}"] = _time_fn(lambda nw=nw: _vae_resid_norm_nvfp4_reg1pass_kernel[(rm * 128,)](
            eng.x, eng.ybuf, g0["src"], rec0["s1"], dummy_a, dummy_b, rec0["n2"], q_reg, sf_reg.reshape(-1), eng._pts_h,
            M, D=D, EPS=rec0["eps2"], ADD=False, USE_SRC=False, USE_COMP=False, num_warps=nw,
        ))
    for k, v in mb.items():
        print(f"  {k:36s}: {v:.3f} ms  (x48 = {v*48:.1f} ms)")

    # 3. Micro-benchmark quant_nvfp4_1pass_into_kernel UNROLL_K / num_warps on abuf (8192) and obuf (2048)
    print("\n=== Micro-bench 2: quant_nvfp4_1pass_into (abuf 8192 & obuf 2048) ===")
    qi, sfi, op_a = eng._op_a_by_w[8192]
    abuf = eng.abuf_pool[:, :8192]
    qmb = {}
    for uk in (2, 4, 8, 16):
        for nw in (4, 8):
            rk_i = 8192 // 64
            t_ms = _time_fn(lambda uk=uk, nw=nw: _vae_quant_nvfp4_1pass_into_kernel[(rm * 4, triton.cdiv(rk_i, uk))](
                abuf, qi, sfi.reshape(-1), eng._pts_a, M, K=8192, stride_xm=8192, rk=rk_i, UNROLL_K=uk, num_warps=nw,
            ))
            qmb[f"quant_a8192_uk{uk}_nw{nw}"] = t_ms
            print(f"  quant_a8192 uk={uk:2d} nw={nw}: {t_ms:.3f} ms (x24 = {t_ms*24:.1f} ms)")
    for uk in (2, 4, 8):
        for nw in (4, 8):
            rk_d = 2048 // 64
            t_ms = _time_fn(lambda uk=uk, nw=nw: _vae_quant_nvfp4_1pass_into_kernel[(rm * 4, triton.cdiv(rk_d, uk))](
                eng.obuf, eng._q_d_u8, eng._sf_d.reshape(-1), eng._pts_o, M, K=2048, stride_xm=2048, rk=rk_d, UNROLL_K=uk, num_warps=nw,
            ))
            qmb[f"quant_o2048_uk{uk}_nw{nw}"] = t_ms
            print(f"  quant_o2048 uk={uk:2d} nw={nw}: {t_ms:.3f} ms (x24 = {t_ms*24:.1f} ms)")
    out_report["microbench_resid_norm"] = mb
    out_report["microbench_quant"] = qmb

    # 4. Micro-benchmark QuACK GEMM tuned=False vs tuned=True + gemm_add_inplace!
    print("\n=== Micro-bench 3: QuACK NVFP4 GEMM tuned=False vs tuned=True + gemm_add_inplace ===")
    gmb = {}
    for tuned in (False, True):
        tag = "tuned" if tuned else "untuned"
        gmb[f"qkv_{tag}"] = _time_fn(lambda t=tuned: qgemm(eng._op_h, rec0["wqkv_nv4"], bias=rec0["bqkv"], out=eng.qkv, tuned=t), warmup=2, iters=8)
        gmb[f"wo_{tag}"] = _time_fn(lambda t=tuned: qgemm(eng._op_o, rec0["wo_nv4"], bias=rec0["bo"], out=eng.ybuf, tuned=t), warmup=2, iters=8)
        gmb[f"w1_swiglu_{tag}"] = _time_fn(lambda t=tuned: qgemm_act(eng._op_h, rec0["w1_nv4"], bias=rec0["b1"], activation="swiglu", store_preact=False, postact_out=abuf, tuned=t), warmup=2, iters=8)
        gmb[f"w2_{tag}"] = _time_fn(lambda t=tuned: qgemm(op_a, rec0["w2_nv4"], bias=rec0["b2"], out=eng.ybuf, tuned=t), warmup=2, iters=8)
        gmb[f"w2_add_inplace_{tag}"] = _time_fn(lambda t=tuned: gemm_add_inplace(op_a, rec0["w2_nv4"], out=eng.x, bias=rec0["b2"], tuned=t), warmup=2, iters=8)
        tot_g = gmb[f"qkv_{tag}"] + gmb[f"wo_{tag}"] + gmb[f"w1_swiglu_{tag}"] + gmb[f"w2_{tag}"]
        print(f"  [{tag:7s}] qkv={gmb[f'qkv_{tag}']:.2f} wo={gmb[f'wo_{tag}']:.2f} w1={gmb[f'w1_swiglu_{tag}']:.2f} w2={gmb[f'w2_{tag}']:.2f} | sum={tot_g:.2f}ms (x24={tot_g*24:.1f}ms) | w2_inplace={gmb[f'w2_add_inplace_{tag}']:.2f}ms")
    out_report["microbench_gemm"] = gmb

    # 5. Deep FA4 BF16 vs FP8 diagnosis on exact VAE window geometry!
    print("\n=== Micro-bench 4: FA4 BF16 vs FP8 deep diagnosis (varlen + flags + batched 4D) ===")
    N = eng.N
    g_e = eng.geos["even"]
    q_bf = torch.randn((N, 16, 128), dtype=torch.bfloat16, device=dev)
    k_bf = torch.randn((g_e["total_k"], 16, 128), dtype=torch.bfloat16, device=dev)
    v_bf = torch.randn((g_e["total_k"], 16, 128), dtype=torch.bfloat16, device=dev)
    q_f8 = q_bf.to(torch.float8_e4m3fn)
    k_f8 = k_bf.to(torch.float8_e4m3fn)
    v_f8 = v_bf.to(torch.float8_e4m3fn)
    out_a = torch.empty((N, 16, 128), dtype=torch.bfloat16, device=dev)
    qd, kd, vd = eng.geo_fp8_descales["even"]

    famb = {}
    famb["fa4_varlen_bf16_default"] = _time_fn(lambda: _flash_attn_fwd(
        q_bf, k_bf, v_bf, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
        max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"], out=out_a,
    ))
    famb["fa4_varlen_fp8_default"] = _time_fn(lambda: _flash_attn_fwd(
        q_f8, k_f8, v_f8, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
        max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"],
        q_descale=qd, k_descale=kd, v_descale=vd, out=out_a,
    ))
    for flag_name, kw in [
        ("fp8_no_sched", {"disable_scheduler_metadata": True}),
        ("bf16_no_sched", {"disable_scheduler_metadata": True}),
        ("fp8_tile128x128", {"tile_mn": (128, 128)}),
        ("fp8_tile256x128", {"tile_mn": (256, 128)}),
        ("fp8_pv_rs_true", {"mma_pv_is_rs": True}),
        ("fp8_pv_rs_false", {"mma_pv_is_rs": False}),
    ]:
        try:
            if flag_name.startswith("bf16"):
                t_ms = _time_fn(lambda kw=kw: _flash_attn_fwd(
                    q_bf, k_bf, v_bf, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
                    max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"], out=out_a, **kw,
                ))
            else:
                t_ms = _time_fn(lambda kw=kw: _flash_attn_fwd(
                    q_f8, k_f8, v_f8, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
                    max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"],
                    q_descale=qd, k_descale=kd, v_descale=vd, out=out_a, **kw,
                ))
            famb[flag_name] = t_ms
        except Exception as exc:
            famb[flag_name] = f"ERR: {str(exc)[:80]}"

    # Compare vs batched 4D fixed-size FA4 (416 x 1280 = 532,480 tokens!)
    B4, S4 = 416, 1280
    q4_bf = torch.randn((B4, S4, 16, 128), dtype=torch.bfloat16, device=dev)
    k4_bf = torch.randn((B4, S4, 16, 128), dtype=torch.bfloat16, device=dev)
    v4_bf = torch.randn((B4, S4, 16, 128), dtype=torch.bfloat16, device=dev)
    o4 = torch.empty_like(q4_bf)
    famb["fa4_batched4d_bf16"] = _time_fn(lambda: _flash_attn_fwd(q4_bf, k4_bf, v4_bf, out=o4))
    q4_f8, k4_f8, v4_f8 = q4_bf.to(torch.float8_e4m3fn), k4_bf.to(torch.float8_e4m3fn), v4_bf.to(torch.float8_e4m3fn)
    d4 = torch.full((B4, 16), 1.0 / 32.0, dtype=torch.float32, device=dev)
    famb["fa4_batched4d_fp8"] = _time_fn(lambda: _flash_attn_fwd(q4_f8, k4_f8, v4_f8, q_descale=d4, k_descale=d4, v_descale=d4, out=o4))

    # Also test qkv_post num_warps=4 vs 8
    famb["qkv_post_fp8_noglob_nw4"] = _time_fn(lambda: _vae_qkv_post_fast_kernel[(M,)](
        eng.qkv, eng.qo_fp8, eng.kp_fp8, eng.vp_fp8, eng.kgp_fp8, eng.vgp_fp8,
        g_e["cos"], g_e["sin"], g_e["qpos"], g_e["kpos"], eng.kgpos_map, g_e["gwin"],
        32.0, 32.0, 16.0, N, eng.S, MAXW=g_e["maxw"], HEADS=16, DH=128, RD=g_e["rd"],
        EPS=rec0["epsq"], OUT_FP8=True, WRITE_GLOB=False, num_warps=4,
    ))
    famb["qkv_post_fp8_noglob_nw8"] = _time_fn(lambda: _vae_qkv_post_fast_kernel[(M,)](
        eng.qkv, eng.qo_fp8, eng.kp_fp8, eng.vp_fp8, eng.kgp_fp8, eng.vgp_fp8,
        g_e["cos"], g_e["sin"], g_e["qpos"], g_e["kpos"], eng.kgpos_map, g_e["gwin"],
        32.0, 32.0, 16.0, N, eng.S, MAXW=g_e["maxw"], HEADS=16, DH=128, RD=g_e["rd"],
        EPS=rec0["epsq"], OUT_FP8=True, WRITE_GLOB=False, num_warps=8,
    ))
    for k, v in famb.items():
        if isinstance(v, float):
            print(f"  {k:32s}: {v:.3f} ms (x24 = {v*24:.1f} ms)")
        else:
            print(f"  {k:32s}: {v}")
    out_report["microbench_fa4"] = famb

    out_p = VAE_EXP_ROOT / "profiles" / "wave2_xray_microbench.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_report, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()

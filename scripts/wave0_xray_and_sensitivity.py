"""Wave 0: Official Fast-H3 VAE v2 Baseline, CUDA-Event Per-Op X-Ray, Activation Amax Profile,
and Exhaustive 24-Layer Architectural Sensitivity Scan (`dev4` calibration / `dev12` baseline).

Strictly 1x NVIDIA GB200, ZERO sealed holdout access!
"""
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton

from fast_h3_vae_ar.harness import evaluate_method_full, load_clip_latent
from fast_h3_vae_ar.paths import (
    BASE_MODEL_DIR,
    DEV4_IDS,
    FAST_VAE_WEIGHTS,
    TARGET_LATENT_SHAPE,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
)
from fast_h3_vae_ar.visual_eval import evaluate_decoded_frames


@torch.no_grad()
def _decode_from_G_gpu(e: Any, mean: torch.Tensor, std: torch.Tensor, real_frames: int) -> torch.Tensor:
    from ref2va_ic.fast_vae.noncausal_fast import _nc_unpatch_kernel

    out = torch.empty((1, 3, e.NF, e.H * 16, e.W * 16), device=e.dev, dtype=torch.float32)
    _nc_unpatch_kernel[(e.T * e.H * 3 * 4 * 16,)](
        e.G, e.bhead, out, e.H, e.W, e.NF, e.r.block, e.r.frames_to_trim,
        BLOCK=triton.next_power_of_2(e.W * 16), num_warps=4,
    )
    return (out * std + mean).clamp_(0, 1).mul_(255).round_().to(torch.uint8)[0].permute(1, 2, 3, 0)[:real_frames]


@torch.no_grad()
def _gpu_fast_metrics(ref_u8_g: torch.Tensor, cand_u8_g: torch.Tensor) -> dict[str, float]:
    """Exact GPU Y-PSNR, full Laplacian ratio, and 128px seam ratio across 12 evenly spaced frames (~3ms)."""
    F = ref_u8_g.shape[0]
    idx = torch.linspace(0, F - 1, 12, device=ref_u8_g.device).round().long()
    rf = ref_u8_g.index_select(0, idx).float()
    cf = cand_u8_g.index_select(0, idx).float()
    yr = 0.2126 * rf[..., 0] + 0.7152 * rf[..., 1] + 0.0722 * rf[..., 2]
    yc = 0.2126 * cf[..., 0] + 0.7152 * cf[..., 1] + 0.0722 * cf[..., 2]
    mse = (yr - yc).pow(2).mean().item()
    psnr_y = 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / mse))

    def _lap_var(y: torch.Tensor) -> float:
        lap = -4.0 * y[:, 1:-1, 1:-1] + y[:, :-2, 1:-1] + y[:, 2:, 1:-1] + y[:, 1:-1, :-2] + y[:, 1:-1, 2:]
        return float(lap.var().item())

    lap_r = _lap_var(yr)
    lap_c = _lap_var(yc)

    def _seam128(y: torch.Tensor) -> float:
        xs = torch.arange(128, y.shape[2] - 2, 128, device=y.device)
        vb = (y[:, :, xs] - y[:, :, xs - 1]).abs().mean()
        vi = 0.5 * ((y[:, :, xs - 1] - y[:, :, xs - 2]).abs().mean() + (y[:, :, xs + 1] - y[:, :, xs]).abs().mean())
        ys = torch.arange(128, y.shape[1] - 2, 128, device=y.device)
        hb = (y[:, ys, :] - y[:, ys - 1, :]).abs().mean()
        hi = 0.5 * ((y[:, ys - 1, :] - y[:, ys - 2, :]).abs().mean() + (y[:, ys + 1, :] - y[:, ys, :]).abs().mean())
        return float((0.5 * (vb + hb) / torch.clamp(0.5 * (vi + hi), min=1e-6)).item())

    seam_rat = _seam128(yc) / max(_seam128(yr), 1e-6)
    return {"psnr_y": psnr_y, "lap_ratio": lap_c / max(lap_r, 1e-6), "seam128": seam_rat}


@torch.no_grad()
def run_cuda_xray_and_amax(vae: Any, z_gpu: torch.Tensor, real_frames: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fine-grained per-op CUDA-event X-Ray + exact per-layer activation amax profile of NonCausalFast3."""
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act
    from ref2va_ic.fast_vae.fused_kernels import _resid_norm_kernel
    from ref2va_ic.fast_vae.noncausal_fast import BF16, _nc_qkv_post_kernel, _nc_unpatch_kernel
    from ref2va_ic.fast_vae.noncausal_fast3 import _resid_ln_bf16_kernel

    _, T, H, W = TARGET_LATENT_SHAPE
    e = vae._get(T, H, W)
    z5 = z_gpu.transpose(0, 1)[None].float().contiguous()
    e.z_in.copy_(z5)

    # Warmup eager once
    e._step()
    torch.cuda.synchronize()

    # Pass 1: Per-op CUDA events (average of 3 runs)
    op_names = [
        "embed_and_init", "qkv_gemm", "qkv_post", "win_attn", "glob_attn",
        "wo_gemm", "resid_norm_mid", "w1_swiglu", "w2_gemm", "resid_norm_end",
        "final_ln", "proj_out_gemm", "unpatch_fp32", "revert_to_rgb_u8",
    ]
    accum = {k: [] for k in op_names}
    per_layer_attn_ms = [0.0] * e.L
    per_layer_ffn_ms = [0.0] * e.L

    def _ev():
        return torch.cuda.Event(enable_timing=True)

    N, M = e.N, e.M
    for it in range(3):
        totals = {k: 0.0 for k in op_names}
        e.z_in.copy_(z5)
        torch.cuda.synchronize()
        a, b = _ev(), _ev()

        a.record()
        e._zt.copy_(e.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
        torch.addmm(e._c, e._zt, e._A.t(), out=e.x[:N])
        e.x[:N].copy_(e.x[:N].to(BF16))
        e.x[N:].copy_(e.g0)
        lw0 = e.lw[0]
        _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, lw0["s1"], lw0["n1"], e.h, D=e.D, EPS=lw0["eps1"], ADD=False, num_warps=8)
        b.record(); torch.cuda.synchronize()
        totals["embed_and_init"] += a.elapsed_time(b)

        for li in range(e.L):
            lw, g = e.lw[li], e.geo[e.shift[li]]
            a.record(); torch.addmm(lw["bqkv"], e.h, lw["wqkv"].t(), out=e.qkv); b.record(); torch.cuda.synchronize()
            dt_qkv = a.elapsed_time(b); totals["qkv_gemm"] += dt_qkv

            a.record()
            _nc_qkv_post_kernel[(M,)](e.qkv, e.qo, e.kp, e.vp, e.kgp, e.vgp, g["cos"], g["sin"], g["qpos"],
                                      g["kpos"], e.kgpos, g["gwin"], N, e.S, g["maxw"],
                                      HEADS=e.heads, DH=e.dh, RD=g["rd"], EPS=lw["epsq"], num_warps=4)
            b.record(); torch.cuda.synchronize()
            dt_post = a.elapsed_time(b); totals["qkv_post"] += dt_post

            a.record()
            _flash_attn_fwd(e.qo[:N], e.kp[:g["total_k"]], e.vp[:g["total_k"]], cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                            max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"], out=e.obuf[:N].view(N, e.heads, e.dh))
            b.record(); torch.cuda.synchronize()
            dt_win = a.elapsed_time(b); totals["win_attn"] += dt_win

            dt_glob = 0.0
            if li < e.L - 1:
                a.record()
                _flash_attn_fwd(e.qo[N:], e.kgp, e.vgp, cu_seqlens_q=e.g_cuq, cu_seqlens_k=e.g_cuk,
                                max_seqlen_q=e.S, max_seqlen_k=e.g_maxk, out=e.obuf[N:].view(M - N, e.heads, e.dh))
                b.record(); torch.cuda.synchronize()
                dt_glob = a.elapsed_time(b); totals["glob_attn"] += dt_glob

            a.record(); qgemm(e.obuf, lw["wo"].t(), bias=lw["bo"], out=e.ybuf, tuned=False); b.record(); torch.cuda.synchronize()
            dt_wo = a.elapsed_time(b); totals["wo_gemm"] += dt_wo

            a.record(); _resid_norm_kernel[(M,)](e.x, e.ybuf, g["src"], lw["s1"], lw["n2"], e.h, D=e.D, EPS=lw["eps2"], ADD=True, num_warps=8); b.record(); torch.cuda.synchronize()
            totals["resid_norm_mid"] += a.elapsed_time(b)

            a.record(); qgemm_act(e.h, lw["w1"].t(), bias=lw["b1"], activation="swiglu", store_preact=False, postact_out=e.abuf, tuned=False); b.record(); torch.cuda.synchronize()
            dt_w1 = a.elapsed_time(b); totals["w1_swiglu"] += dt_w1

            a.record(); torch.addmm(lw["b2"], e.abuf, lw["w2"].t(), out=e.ybuf); b.record(); torch.cuda.synchronize()
            dt_w2 = a.elapsed_time(b); totals["w2_gemm"] += dt_w2

            if li < e.L - 1:
                nxt = e.lw[li + 1]
                a.record(); _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, lw["s2"], nxt["n1"], e.h, D=e.D, EPS=nxt["eps1"], ADD=True, num_warps=8); b.record(); torch.cuda.synchronize()
                totals["resid_norm_end"] += a.elapsed_time(b)
            else:
                a.record(); _resid_ln_bf16_kernel[(N,)](e.x, e.ybuf, lw["s2"], e.ln_w, e.ln_b, e._hln, D=e.D, EPS=e.ln_eps, num_warps=8); b.record(); torch.cuda.synchronize()
                totals["final_ln"] += a.elapsed_time(b)

            if it == 2:
                per_layer_attn_ms[li] = round(dt_qkv + dt_post + dt_win + dt_glob + dt_wo, 3)
                per_layer_ffn_ms[li] = round(dt_w1 + dt_w2, 3)

        a.record(); torch.mm(e._hln, e._whead_bf.t(), out_dtype=torch.float32, out=e.G); b.record(); torch.cuda.synchronize()
        totals["proj_out_gemm"] += a.elapsed_time(b)

        out = torch.empty((1, 3, e.NF, e.H * 16, e.W * 16), device=e.dev, dtype=torch.float32)
        a.record()
        _nc_unpatch_kernel[(e.T * e.H * 3 * 4 * 16,)](
            e.G, e.bhead, out, e.H, e.W, e.NF, e.r.block, e.r.frames_to_trim,
            BLOCK=triton.next_power_of_2(e.W * 16), num_warps=4,
        )
        b.record(); torch.cuda.synchronize()
        totals["unpatch_fp32"] += a.elapsed_time(b)

        a.record()
        _ = (out * vae.std + vae.mean).clamp_(0, 1).mul_(255).round_().to(torch.uint8)[0].permute(1, 2, 3, 0)[:real_frames]
        b.record(); torch.cuda.synchronize()
        totals["revert_to_rgb_u8"] += a.elapsed_time(b)
        del out

        for k in op_names:
            accum[k].append(totals[k])

    op_ms = {k: round(statistics.median(v), 3) for k, v in accum.items()}
    tot_ms = sum(op_ms.values())
    xray = {
        "total_eager_ops_ms": round(tot_ms, 3),
        "op_ms": op_ms,
        "op_pct": {k: round(v / tot_ms * 100.0, 2) for k, v in op_ms.items()},
        "per_layer_attn_ms": per_layer_attn_ms,
        "per_layer_ffn_ms": per_layer_ffn_ms,
    }

    # Pass 2: Activation amax & p99.9 profile across all 24 layers (1 clean pass)
    e.z_in.copy_(z5)
    e._zt.copy_(e.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
    torch.addmm(e._c, e._zt, e._A.t(), out=e.x[:N])
    e.x[:N].copy_(e.x[:N].to(BF16))
    e.x[N:].copy_(e.g0)
    lw0 = e.lw[0]
    _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, lw0["s1"], lw0["n1"], e.h, D=e.D, EPS=lw0["eps1"], ADD=False, num_warps=8)

    def _stat(t: torch.Tensor) -> dict[str, float]:
        flat = t.detach().abs().float().reshape(-1)
        # Subsample 256k elements evenly for fast exact p99.9
        step = max(1, flat.numel() // 262144)
        sub = flat[::step]
        return {
            "max": round(float(flat.max().item()), 4),
            "p999": round(float(torch.quantile(sub, 0.999).item()), 4),
        }

    layer_amax = []
    swiglu_ch_energy = []
    for li in range(e.L):
        lw, g = e.lw[li], e.geo[e.shift[li]]
        st_h1 = _stat(e.h)
        st_x = _stat(e.x)
        torch.addmm(lw["bqkv"], e.h, lw["wqkv"].t(), out=e.qkv)
        _nc_qkv_post_kernel[(M,)](e.qkv, e.qo, e.kp, e.vp, e.kgp, e.vgp, g["cos"], g["sin"], g["qpos"],
                                  g["kpos"], e.kgpos, g["gwin"], N, e.S, g["maxw"],
                                  HEADS=e.heads, DH=e.dh, RD=g["rd"], EPS=lw["epsq"], num_warps=4)
        st_q = _stat(e.qo[:N])
        st_k = _stat(e.kp[:g["total_k"]])
        st_v = _stat(e.vp[:g["total_k"]])
        _flash_attn_fwd(e.qo[:N], e.kp[:g["total_k"]], e.vp[:g["total_k"]], cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                        max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"], out=e.obuf[:N].view(N, e.heads, e.dh))
        if li < e.L - 1:
            _flash_attn_fwd(e.qo[N:], e.kgp, e.vgp, cu_seqlens_q=e.g_cuq, cu_seqlens_k=e.g_cuk,
                            max_seqlen_q=e.S, max_seqlen_k=e.g_maxk, out=e.obuf[N:].view(M - N, e.heads, e.dh))
        st_o = _stat(e.obuf)
        qgemm(e.obuf, lw["wo"].t(), bias=lw["bo"], out=e.ybuf, tuned=False)
        _resid_norm_kernel[(M,)](e.x, e.ybuf, g["src"], lw["s1"], lw["n2"], e.h, D=e.D, EPS=lw["eps2"], ADD=True, num_warps=8)
        st_h2 = _stat(e.h)
        qgemm_act(e.h, lw["w1"].t(), bias=lw["b1"], activation="swiglu", store_preact=False, postact_out=e.abuf, tuned=False)
        st_a = _stat(e.abuf)
        # Channel importance: RMS(abuf[:, c]) * ||w2[:, c]||_2 (for training-free shrink_ffn!)
        a_rms = e.abuf[::16].float().pow(2).mean(dim=0).sqrt()
        w2_norm = lw["w2"].float().pow(2).sum(dim=0).sqrt()
        ch_imp = (a_rms * w2_norm).cpu()
        swiglu_ch_energy.append(ch_imp)

        torch.addmm(lw["b2"], e.abuf, lw["w2"].t(), out=e.ybuf)
        if li < e.L - 1:
            nxt = e.lw[li + 1]
            _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, lw["s2"], nxt["n1"], e.h, D=e.D, EPS=nxt["eps1"], ADD=True, num_warps=8)
        else:
            _resid_ln_bf16_kernel[(N,)](e.x, e.ybuf, lw["s2"], e.ln_w, e.ln_b, e._hln, D=e.D, EPS=e.ln_eps, num_warps=8)
        layer_amax.append({
            "layer": li,
            "x_resid": st_x,
            "h1_qkv_in": st_h1,
            "q": st_q, "k": st_k, "v": st_v,
            "obuf_wo_in": st_o,
            "h2_w1_in": st_h2,
            "abuf_w2_in": st_a,
        })
    st_hln = _stat(e._hln)
    torch.save(torch.stack(swiglu_ch_energy, dim=0), VAE_EXP_ROOT / "profiles" / "wave0_swiglu_ch_imp_dev01.pt")
    return xray, {"layers": layer_amax, "hln_proj_out_in": st_hln}


@torch.no_grad()
def _run_perturbed_step(
    e: Any,
    z5: torch.Tensor,
    *,
    skip_whole: set[int] = frozenset(),
    skip_attn: set[int] = frozenset(),
    skip_ffn: set[int] = frozenset(),
    skip_glob_attn: set[int] = frozenset(),
    bf16_residual: bool = False,
    glob_stride: int = 1,
    ffn_keep_layer: dict[int, torch.Tensor] | None = None,
) -> None:
    """Eager forward of NonCausalFast3 with controlled single-axis perturbations for Wave-0 LOO sensitivity."""
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act
    from ref2va_ic.fast_vae.fused_kernels import _resid_norm_kernel
    from ref2va_ic.fast_vae.noncausal_fast import BF16, _nc_qkv_post_kernel
    from ref2va_ic.fast_vae.noncausal_fast3 import _resid_ln_bf16_kernel

    N, M = e.N, e.M
    e.z_in.copy_(z5)
    e._zt.copy_(e.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
    torch.addmm(e._c, e._zt, e._A.t(), out=e.x[:N])
    e.x[:N].copy_(e.x[:N].to(BF16))
    e.x[N:].copy_(e.g0)

    def _norm_from_x(norm_w: torch.Tensor, eps: float) -> None:
        if bf16_residual:
            e.x.copy_(e.x.to(BF16).float())
        _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, e.lw[0]["s1"], norm_w, e.h, D=e.D, EPS=eps, ADD=False, num_warps=8)

    for li in range(e.L):
        if li in skip_whole:
            continue
        lw, g = e.lw[li], e.geo[e.shift[li]]
        # Attention sub-layer
        if li not in skip_attn:
            _norm_from_x(lw["n1"], lw["eps1"])
            torch.addmm(lw["bqkv"], e.h, lw["wqkv"].t(), out=e.qkv)
            _nc_qkv_post_kernel[(M,)](e.qkv, e.qo, e.kp, e.vp, e.kgp, e.vgp, g["cos"], g["sin"], g["qpos"],
                                      g["kpos"], e.kgpos, g["gwin"], N, e.S, g["maxw"],
                                      HEADS=e.heads, DH=e.dh, RD=g["rd"], EPS=lw["epsq"], num_warps=4)
            _flash_attn_fwd(e.qo[:N], e.kp[:g["total_k"]], e.vp[:g["total_k"]], cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                            max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"], out=e.obuf[:N].view(N, e.heads, e.dh))
            if (li < e.L - 1) and (li not in skip_glob_attn):
                if glob_stride == 1:
                    _flash_attn_fwd(e.qo[N:], e.kgp, e.vgp, cu_seqlens_q=e.g_cuq, cu_seqlens_k=e.g_cuk,
                                    max_seqlen_q=e.S, max_seqlen_k=e.g_maxk, out=e.obuf[N:].view(M - N, e.heads, e.dh))
                else:
                    # Subsample video keys per native block by glob_stride, always keeping the S=5 global keys!
                    ks_list, vs_list, cu_k_sub = [], [], [0]
                    for b in range(e.nb):
                        s0, s1 = int(e.g_cuk[b].item()), int(e.g_cuk[b + 1].item())
                        nv = s1 - s0 - e.S
                        idx_v = torch.arange(s0, s0 + nv, glob_stride, device=e.dev)
                        idx_g = torch.arange(s0 + nv, s1, device=e.dev)
                        idx = torch.cat([idx_v, idx_g])
                        ks_list.append(e.kgp.index_select(0, idx))
                        vs_list.append(e.vgp.index_select(0, idx))
                        cu_k_sub.append(cu_k_sub[-1] + int(idx.numel()))
                    k_sub = torch.cat(ks_list, dim=0)
                    v_sub = torch.cat(vs_list, dim=0)
                    cu_k_t = torch.tensor(cu_k_sub, dtype=torch.int32, device=e.dev)
                    max_k_s = max(cu_k_sub[i + 1] - cu_k_sub[i] for i in range(e.nb))
                    _flash_attn_fwd(e.qo[N:], k_sub, v_sub, cu_seqlens_q=e.g_cuq, cu_seqlens_k=cu_k_t,
                                    max_seqlen_q=e.S, max_seqlen_k=max_k_s, out=e.obuf[N:].view(M - N, e.heads, e.dh))
            elif li < e.L - 1:
                e.obuf[N:].zero_()

            qgemm(e.obuf, lw["wo"].t(), bias=lw["bo"], out=e.ybuf, tuned=False)
            # Residual add of attention output
            _resid_norm_kernel[(M,)](e.x, e.ybuf, g["src"], lw["s1"], lw["n2"], e.h, D=e.D, EPS=lw["eps2"], ADD=True, num_warps=8)
            if bf16_residual:
                e.x.copy_(e.x.to(BF16).float())
                _resid_norm_kernel[(M,)](e.x, e.ybuf, e.ident, lw["s1"], lw["n2"], e.h, D=e.D, EPS=lw["eps2"], ADD=False, num_warps=8)
        else:
            _norm_from_x(lw["n2"], lw["eps2"])

        # FFN sub-layer
        if li not in skip_ffn:
            qgemm_act(e.h, lw["w1"].t(), bias=lw["b1"], activation="swiglu", store_preact=False, postact_out=e.abuf, tuned=False)
            if ffn_keep_layer and li in ffn_keep_layer:
                e.abuf.mul_(ffn_keep_layer[li])
            torch.addmm(lw["b2"], e.abuf, lw["w2"].t(), out=e.ybuf)
            # Residual add of FFN output
            e.x.add_(e.ybuf.float() * lw["s2"].float())
            if bf16_residual:
                e.x.copy_(e.x.to(BF16).float())

    # Final LN + proj_out
    e.ybuf.zero_()
    _resid_ln_bf16_kernel[(N,)](e.x, e.ybuf, e.lw[-1]["s2"], e.ln_w, e.ln_b, e._hln, D=e.D, EPS=e.ln_eps, num_warps=8)
    torch.mm(e._hln, e._whead_bf.t(), out_dtype=torch.float32, out=e.G)


def run_24layer_sensitivity(vae: Any, dev4_latents: list[tuple[str, torch.Tensor, int, torch.Tensor]]) -> dict[str, Any]:
    """Run exhaustive 24-layer LOO sensitivity scan on 2 representative dev4 clips (real_dev01 + h3_dev01) on GPU."""
    _, T, H, W = TARGET_LATENT_SHAPE
    e = vae._get(T, H, W)
    probe_clips = [dev4_latents[0], dev4_latents[1]]  # real_dev01 + h3_dev01
    ch_imp = torch.load(VAE_EXP_ROOT / "profiles" / "wave0_swiglu_ch_imp_dev01.pt", map_location="cpu")

    def _eval_cfg(**kw) -> dict[str, float]:
        psnrs, laps, seams = [], [], []
        for cid, z_g, rf, ref_u8_g in probe_clips:
            z5 = z_g.transpose(0, 1)[None].float().contiguous()
            _run_perturbed_step(e, z5, **kw)
            cand_u8_g = _decode_from_G_gpu(e, vae.mean, vae.std, rf)
            m = _gpu_fast_metrics(ref_u8_g, cand_u8_g)
            psnrs.append(m["psnr_y"])
            laps.append(m["lap_ratio"])
            seams.append(m["seam128"])
        return {
            "psnr_y": round(statistics.mean(psnrs), 3),
            "lap_ratio": round(statistics.mean(laps), 4),
            "seam128": round(max(seams), 4),
        }

    # 1. Global architectural tests
    global_tests = {
        "bf16_residual_all24": _eval_cfg(bf16_residual=True),
        "skip_all_glob_attn": _eval_cfg(skip_glob_attn=set(range(23))),
        "skip_mid_glob_attn_b4_20": _eval_cfg(skip_glob_attn=set(range(4, 21))),
        "glob_stride_4_all23": _eval_cfg(glob_stride=4),
        "glob_stride_8_all23": _eval_cfg(glob_stride=8),
        "glob_stride_16_all23": _eval_cfg(glob_stride=16),
        "glob_stride_32_all23": _eval_cfg(glob_stride=32),
    }
    print("=== WAVE-0 GLOBAL TESTS ===", flush=True)
    for k, v in global_tests.items():
        print(f"  {k:28s}: PSNR={v['psnr_y']:.2f}dB lap={v['lap_ratio']:.4f} seam128={v['seam128']:.4f}", flush=True)

    # 2. Per-layer 24-block LOO scan (whole / attn / ffn / glob_attn / shrink_ffn 6144 & 4096)
    per_layer = []
    print("=== WAVE-0 24-LAYER LOO SCAN (B0..B23) ===", flush=True)
    for li in range(e.L):
        r_whole = _eval_cfg(skip_whole={li})
        r_attn = _eval_cfg(skip_attn={li})
        r_ffn = _eval_cfg(skip_ffn={li})
        # SwiGLU top-6144 (75%) and top-4096 (50%) mask on layer li
        imp = ch_imp[li]
        mask6144 = torch.zeros(8192, dtype=torch.bfloat16, device=e.dev)
        mask6144[torch.topk(imp, 6144).indices] = 1.0
        mask4096 = torch.zeros(8192, dtype=torch.bfloat16, device=e.dev)
        mask4096[torch.topk(imp, 4096).indices] = 1.0
        r_f6k = _eval_cfg(ffn_keep_layer={li: mask6144})
        r_f4k = _eval_cfg(ffn_keep_layer={li: mask4096})
        row = {
            "layer": li,
            "skip_whole": r_whole,
            "skip_attn": r_attn,
            "skip_ffn": r_ffn,
            "ffn_keep_6144": r_f6k,
            "ffn_keep_4096": r_f4k,
        }
        per_layer.append(row)
        print(
            f"  B{li:02d}: whole={r_whole['psnr_y']:5.2f}dB | attn={r_attn['psnr_y']:5.2f}dB | "
            f"ffn={r_ffn['psnr_y']:5.2f}dB | ffn75%={r_f6k['psnr_y']:5.2f}dB | ffn50%={r_f4k['psnr_y']:5.2f}dB",
            flush=True,
        )

    return {"global_tests": global_tests, "per_layer": per_layer}


def main() -> None:
    ensure_upstream_imports()
    prof_dir = VAE_EXP_ROOT / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Official Fast-H3 VAE v2 (NonCausalFast3 BF16) Full dev12 Baseline ===", flush=True)
    base_res = evaluate_method_full(
        "official_fast_h3_vae_v2",
        split="dev12",
        save_sheets_for={"real_dev01", "h3_dev01"},
        timed_iters=3,
    )
    print(
        f"  [BASE] official_fast_h3_vae_v2: med={base_res['decode_med_s']:.4f}s mean={base_res['decode_mean_s']:.4f}s "
        f"peak={base_res['max_peak_gib']:.1f}G",
        flush=True,
    )

    print("=== [2/4] Prior Phase-3 Ref: ref_fastvae7c_nvfp4 Full dev12 ===", flush=True)
    ref7c_res = evaluate_method_full(
        "ref_fastvae7c_nvfp4",
        split="dev12",
        save_sheets_for={"real_dev01", "real_dev05", "h3_dev01", "h3_dev06"},
        timed_iters=3,
    )
    spd7c = base_res["decode_med_s"] / ref7c_res["decode_med_s"]
    print(
        f"  [REF7C] ref_fastvae7c_nvfp4: med={ref7c_res['decode_med_s']:.4f}s ({spd7c:.2f}x) "
        f"PSNR={ref7c_res['psnr_y_med']:.2f}dB SSIM={ref7c_res['ssim_y_med']:.4f} "
        f"cLap={ref7c_res['crop_lapvar_min']:.3f} seam128={ref7c_res['seam128_max']:.3f} peak={ref7c_res['max_peak_gib']:.1f}G",
        flush=True,
    )

    print("=== [3/4] CUDA-Event Per-Op X-Ray & 24-Layer Activation Amax Profile ===", flush=True)
    from ref2va_ic.fast_vae import FastVAE
    vae = FastVAE(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, engine="fast", device="cuda")
    z0, rf0 = load_clip_latent("dev4", DEV4_IDS[0])
    z0_g = z0.cuda()
    xray, amax = run_cuda_xray_and_amax(vae, z0_g, rf0)
    print("  X-RAY OP BREAKDOWN (ms):", json.dumps(xray["op_ms"], indent=2), flush=True)
    print("  X-RAY OP PCT (%):", json.dumps(xray["op_pct"], indent=2), flush=True)
    for row in amax["layers"]:
        print(
            f"  AMAX B{row['layer']:02d}: x={row['x_resid']['max']:6.1f} h1={row['h1_qkv_in']['max']:5.1f} "
            f"q={row['q']['max']:5.1f} k={row['k']['max']:5.1f} v={row['v']['max']:5.1f} "
            f"o={row['obuf_wo_in']['max']:5.1f} h2={row['h2_w1_in']['max']:5.1f} a(swiglu)={row['abuf_w2_in']['max']:7.1f}",
            flush=True,
        )
    print(f"  AMAX hln(proj_out): {amax['hln_proj_out_in']}", flush=True)

    print("=== [4/4] Exhaustive 24-Layer Architectural Sensitivity Scan (dev4) ===", flush=True)
    ref_dir = VAE_EXP_ROOT / "ref_frames" / "dev12"
    dev4_latents = []
    for cid in DEV4_IDS[:2]:
        z, rf = load_clip_latent("dev4", cid)
        ref_u8_g = torch.from_numpy(np.load(ref_dir / f"{cid}.npy")).cuda()
        dev4_latents.append((cid, z.cuda(), rf, ref_u8_g))
    sens = run_24layer_sensitivity(vae, dev4_latents)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "single_gpu_only": True,
        "official_baseline_dev12": {k: v for k, v in base_res.items() if k != "clips"},
        "ref_fastvae7c_dev12": {k: v for k, v in ref7c_res.items() if k != "clips"},
        "xray": xray,
        "amax_profile": amax,
        "sensitivity": sens,
    }
    out_p = prof_dir / "wave0_xray_sensitivity.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

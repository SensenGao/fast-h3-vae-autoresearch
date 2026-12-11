"""Strictly Training-Free Cascade-Ridge (Sequential Closed-Form wo + w2 Residual Re-Alignment).

Calibrates strictly on `dev4` (4 clips, 65,536 uniformly strided tokens/layer).
Zero gradient descent, zero backprop, zero sealed/dev12-unseen data.

For each active layer `l = 0..23`:
  1. Advances the student through layer `l`'s Attention (or skips if in `skip_attn`) and optionally
     solves the minimum-norm damped-scale closed-form Ridge delta `(dW_o, db_o)` so `x_student`
     re-aligns to `x_teacher_mid[l]`.
  2. Advances the student through layer `l`'s pruned SwiGLU FFN (`K_l` kept channels) and solves
     the minimum-norm damped-scale closed-form Ridge delta `(dW_2, db_2)` so `x_student`
     re-aligns to `x_teacher_end[l]`, simultaneously reconstructing dropped SwiGLU channels AND
     canceling accumulated upstream pruning/skipping drift at 0.00 ms extra inference cost!
"""
from __future__ import annotations

import time
from typing import Any, Optional

import torch

from ..harness import load_clip_latent
from ..paths import DEV4_IDS, TARGET_LATENT_SHAPE
from ._vae_neon_kernels import build_custom_window_geo, build_kv_strided_window_geo
from .wave1_neon_spikes import slice_swiglu_weights


def solve_min_norm_ridge_delta(
    A: torch.Tensor,
    W_orig: torch.Tensor,
    b_orig: torch.Tensor,
    scale_vec: torch.Tensor,
    x_cur: torch.Tensor,
    x_target: torch.Tensor,
    *,
    ridge_rel: float = 5e-3,
    scale_eps: float = 1e-3,
    max_rel_delta: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Closed-form minimum-norm Ridge update `(W_opt, b_opt)` with safe damped inverse scale.

    Minimizes `|| s * (A (W_orig + dW)^T + (b_orig + db)) - (x_target - x_cur) ||_2^2 + lam ||dW||_F^2`
    using centered covariance so bias compensation is unpenalized and `s_d ~= 0` channels never blow up!

    Args:
      A: `(N_s, K)` student input activations (float32).
      W_orig: `(D, K)` initial weight matrix (float32).
      b_orig: `(D,)` initial bias (float32).
      scale_vec: `(D,)` residual scale vector `s1` or `s2` (float32).
      x_cur: `(N_s, D)` student residual before adding `s * (A W^T + b)`.
      x_target: `(N_s, D)` teacher target residual after this sub-layer.
    Returns:
      `(W_opt, b_opt, rmse_before, rmse_after)`.
    """
    dev = A.device
    Af = A.float()
    Wf = W_orig.detach().to(device=dev, dtype=torch.float32)
    bf = b_orig.detach().to(device=dev, dtype=torch.float32)
    sf = scale_vec.detach().to(device=dev, dtype=torch.float32)
    xc = x_cur.to(device=dev, dtype=torch.float32)
    xt = x_target.to(device=dev, dtype=torch.float32)

    y_orig = Af @ Wf.t() + bf[None, :]
    err_x = xt - (xc + y_orig * sf[None, :])
    rmse_before = float(err_x.pow(2).mean().sqrt().item())

    # Safe damped inverse scale: exact 1/s for |s| >> scale_eps, smoothly 0 as |s| -> 0!
    inv_s = sf / (sf * sf + scale_eps * scale_eps)
    inv_s = torch.where(sf.abs() < 1e-4, torch.zeros_like(inv_s), inv_s)
    E = err_x * inv_s[None, :]  # (N_s, D) desired delta in pre-scale y space

    N_s = Af.shape[0]
    mu_a = Af.mean(dim=0)
    mu_e = E.mean(dim=0)
    Ac = Af - mu_a[None, :]
    Ec = E - mu_e[None, :]

    cov_aa = (Ac.t() @ Ac) / float(N_s)
    cov_ae = (Ac.t() @ Ec) / float(N_s)

    tr_mean = float(torch.diagonal(cov_aa).mean().clamp(min=1e-8).item())
    lam = float(ridge_rel) * tr_mean
    cov_aa.diagonal().add_(lam)

    # Solve (Cov_AA + lam I) @ dW^T = Cov_AE  -> dW is (D, K)
    dW = torch.linalg.solve(cov_aa, cov_ae).t()
    db = mu_e - (dW @ mu_a)

    # Safety norm cap on dW relative to W_orig (prevents ill-conditioned blowup on unseen clips!)
    w_norm = float(Wf.norm().clamp(min=1e-6).item())
    dw_norm = float(dW.norm().item())
    if max_rel_delta > 0.0 and dw_norm > max_rel_delta * w_norm:
        shrink = (max_rel_delta * w_norm) / dw_norm
        dW = dW * shrink
        db = mu_e - (dW @ mu_a)

    W_opt = Wf + dW
    b_opt = bf + db

    y_opt = Af @ W_opt.t() + b_opt[None, :]
    rmse_after = float((xt - (xc + y_opt * sf[None, :])).pow(2).mean().sqrt().item())
    return W_opt.to(dtype=W_orig.dtype, device=W_orig.device).contiguous(), b_opt.to(dtype=b_orig.dtype, device=b_orig.device).contiguous(), rmse_before, rmse_after


@torch.no_grad()
def capture_dev4_teacher_trajectories(
    ref_model: Any,
    device: str = "cuda",
    tokens_per_clip: int = 16384,
) -> dict[str, Any]:
    """Run official BF16 NonCausalFast ONCE on `dev4` to capture teacher trajectories & embed inputs."""
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm_act as qgemm_act
    from ref2va_ic.fast_vae.noncausal_fast import NonCausalFast, _nc_qkv_post_kernel, _resid_norm_kernel

    _, T, H, W = TARGET_LATENT_SHAPE
    N = T * H * W
    eng = NonCausalFast(ref_model, T, H, W, cuda_graph=False)
    L, D = eng.L, eng.D

    stride = N // tokens_per_clip
    samp_idx = torch.arange(0, N, stride, device=device)[:tokens_per_clip]
    S_CLIP = int(samp_idx.numel())
    n_clips = len(DEV4_IDS)
    S_TOT = S_CLIP * n_clips

    # Keep teacher trajectories in CPU FP16 (~12 GB host RAM) and initial x0 per clip in GPU BF16 (~8.7 GiB!)
    x_init_clips: list[torch.Tensor] = []
    x_teach_mid = [torch.empty((S_TOT, D), dtype=torch.float16) for _ in range(L)]
    x_teach_end = [torch.empty((S_TOT, D), dtype=torch.float16) for _ in range(L)]

    for ci, cid in enumerate(DEV4_IDS):
        z_cpu, _ = load_clip_latent("dev4", cid)
        z_gpu = z_cpu.to(device=device, dtype=torch.bfloat16)
        eng.z_in.copy_(z_gpu.transpose(0, 1)[None].float().contiguous())

        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = eng.z_in * ref_model.latents_std.view(1, 1, -1, 1, 1) + ref_model.latents_mean.view(1, 1, -1, 1, 1)
            raw = ref_model.post_quant_conv(raw.transpose(1, 2))
        e = ref_model.x_embedder(raw.permute(0, 2, 3, 4, 1).float()).reshape(N, -1)
        eng.x[:N].copy_(e.to(torch.bfloat16))
        eng.x[N:].copy_(eng.g0)
        x_init_clips.append(eng.x.to(torch.bfloat16).clone())

        sl0, sl1 = ci * S_CLIP, (ci + 1) * S_CLIP
        for li in range(L):
            p = eng.lw[li]
            g = eng.geo[eng.shift[li]]
            if li > 0:
                _resid_norm_kernel[(eng.M,)](
                    eng.x, eng.ybuf, eng.ident, eng.lw[li - 1]["s2"], p["n1"], eng.h,
                    D=D, EPS=p["eps1"], ADD=True, num_warps=8,
                )
            else:
                _resid_norm_kernel[(eng.M,)](
                    eng.x, eng.ybuf, eng.ident, p["s1"], p["n1"], eng.h,
                    D=D, EPS=p["eps1"], ADD=False, num_warps=8,
                )
            torch.addmm(p["bqkv"], eng.h, p["wqkv"].t(), out=eng.qkv)
            _nc_qkv_post_kernel[(eng.M,)](
                eng.qkv, eng.qo, eng.kp, eng.vp, eng.kgp, eng.vgp,
                g["cos"], g["sin"], g["qpos"], g["kpos"], eng.kgpos, g["gwin"],
                N, eng.S, g["maxw"], HEADS=eng.heads, DH=eng.dh, RD=g["rd"], EPS=p["epsq"], num_warps=4,
            )
            _flash_attn_fwd(
                eng.qo[:N], eng.kp[: g["total_k"]], eng.vp[: g["total_k"]],
                cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                out=eng.obuf[:N].view(N, eng.heads, eng.dh),
            )
            if li < L - 1:
                _flash_attn_fwd(
                    eng.qo[N:], eng.kgp, eng.vgp,
                    cu_seqlens_q=eng.g_cuq, cu_seqlens_k=eng.g_cuk,
                    max_seqlen_q=eng.S, max_seqlen_k=eng.g_maxk,
                    out=eng.obuf[N:].view(eng.M - N, eng.heads, eng.dh),
                )
            torch.addmm(p["bo"], eng.obuf, p["wo"].t(), out=eng.ybuf)
            _resid_norm_kernel[(eng.M,)](
                eng.x, eng.ybuf, g["src"], p["s1"], p["n2"], eng.h,
                D=D, EPS=p["eps2"], ADD=True, num_warps=8,
            )
            x_teach_mid[li][sl0:sl1].copy_(eng.x.index_select(0, samp_idx).to(torch.float16), non_blocking=True)

            qgemm_act(eng.h, p["w1"].t(), bias=p["b1"], activation="swiglu", store_preact=False, postact_out=eng.abuf, tuned=False)
            torch.addmm(p["b2"], eng.abuf, p["w2"].t(), out=eng.ybuf)
            if li == L - 1:
                eng.x.add_(eng.ybuf.float() * p["s2"][None, :])
                x_teach_end[li][sl0:sl1].copy_(eng.x.index_select(0, samp_idx).to(torch.float16), non_blocking=True)
            else:
                # Capture exact post-FFN x = x + ybuf * s2
                x_post = eng.x.index_select(0, samp_idx) + eng.ybuf.index_select(0, samp_idx).float() * p["s2"][None, :]
                x_teach_end[li][sl0:sl1].copy_(x_post.to(torch.float16), non_blocking=True)
        torch.cuda.synchronize()

    return {
        "eng": eng,
        "samp_idx": samp_idx,
        "x_init_clips": x_init_clips,
        "x_teach_mid": x_teach_mid,
        "x_teach_end": x_teach_end,
    }


@torch.no_grad()
def solve_cascade_ridge_profile(
    ref_model: Any,
    teacher: dict[str, Any],
    swiglu_imp: torch.Tensor,
    *,
    ffn_widths: dict[int, int],
    skip_whole: tuple[int, ...] = (),
    skip_attn: tuple[int, ...] = (),
    kv_stride_layers: tuple[int, ...] = (),
    kv_stride_mode: str = "checker2",
    refit_wo: bool = True,
    refit_only_pruned: bool = False,
    ridge_wo: float = 1e-2,
    ridge_w2: float = 2e-3,
    label: str = "cascade",
) -> dict[str, Any]:
    """Solve an entire 24-layer sequential Cascade-Ridge profile on `dev4` in ~15 seconds!"""
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm_act as qgemm_act
    from ref2va_ic.fast_vae.noncausal_fast import _nc_qkv_post_kernel, _resid_norm_kernel
    from ._vae_neon_kernels import _vae_qkv_post_fast_kernel

    t0 = time.perf_counter()
    eng = teacher["eng"]
    dev = eng.x.device
    samp_idx = teacher["samp_idx"]
    S_CLIP = int(samp_idx.numel())
    n_clips = len(teacher["x_init_clips"])
    S_TOT = S_CLIP * n_clips
    L, M, N, D = eng.L, eng.M, eng.N, eng.D

    # Clone student residual streams for all 4 dev4 clips in GPU FP32/BF16 (8.7 GiB total!)
    x_stud = [xc.clone() for xc in teacher["x_init_clips"]]
    skip_w_set = set(skip_whole)
    skip_a_set = set(skip_attn)
    kvs_set = set(kv_stride_layers)

    # Optional checker2/4 geometries for student forward
    kvs_geos = {}
    if kvs_set:
        _, T, H, W = TARGET_LATENT_SHAPE
        kvs_geos["even"] = build_kv_strided_window_geo(
            ref_model, T, H, W, win_t=eng.r.block, win_hw=eng.r.window, shift_t=0, shift_hw=0,
            nb=eng.nb, tb=eng.r.block, S=eng.S, kv_mode=kv_stride_mode, device=dev,
        )
        kvs_geos["odd"] = build_kv_strided_window_geo(
            ref_model, T, H, W, win_t=eng.r.block, win_hw=eng.r.window,
            shift_t=eng.r.t_shift, shift_hw=eng.r.window // 2,
            nb=eng.nb, tb=eng.r.block, S=eng.S, kv_mode=kv_stride_mode, device=dev,
        )

    solved_layers: dict[int, dict[str, torch.Tensor]] = {}
    layer_logs: list[dict[str, Any]] = []
    # Temporary CPU/GPU sample accumulators
    obuf_samps = torch.empty((S_TOT, D), dtype=torch.float32, device=dev)
    xcur_samps = torch.empty((S_TOT, D), dtype=torch.float32, device=dev)

    for li in range(L):
        if li in skip_w_set:
            continue
        p = eng.lw[li]
        blk = ref_model.blocks[li]
        rec_out: dict[str, torch.Tensor] = {}
        log_row: dict[str, Any] = {"layer": li}

        # --- 1. Attention sub-layer ---
        if li not in skip_a_set:
            use_kvs = li in kvs_set
            g = kvs_geos["odd" if (li % 2 == 1) else "even"] if use_kvs else eng.geo[eng.shift[li]]
            # Gather src indices for sampled video tokens so obuf_samps aligns 1:1 with x_stud[samp_idx]!
            src_samp = g["src"].index_select(0, samp_idx).long()

            # Forward all 4 clips through Attention to collect obuf samples (keep obuf in CPU BF16? 4*2.18G = 8.7G fits GPU!)
            obuf_clips: list[torch.Tensor] = []
            for ci in range(n_clips):
                sl0, sl1 = ci * S_CLIP, (ci + 1) * S_CLIP
                eng.x.copy_(x_stud[ci])
                xcur_samps[sl0:sl1].copy_(eng.x.index_select(0, samp_idx))
                _resid_norm_kernel[(M,)](
                    eng.x, eng.ybuf, eng.ident, p["s1"], p["n1"], eng.h,
                    D=D, EPS=p["eps1"], ADD=False, num_warps=8,
                )
                torch.addmm(p["bqkv"], eng.h, p["wqkv"].t(), out=eng.qkv)
                if use_kvs:
                    _vae_qkv_post_fast_kernel[(M,)](
                        eng.qkv, eng.qo, eng.kp, eng.vp, eng.kgp, eng.vgp,
                        g["cos"], g["sin"], g["qpos"], g["kpos"], eng.kgpos, g["gwin"],
                        1.0, 1.0, 1.0, N, eng.S, MAXW=g["maxw"], HEADS=eng.heads, DH=eng.dh, RD=g["rd"],
                        EPS=p["epsq"], OUT_FP8=False, WRITE_GLOB=(li < L - 1), num_warps=4,
                    )
                else:
                    _nc_qkv_post_kernel[(M,)](
                        eng.qkv, eng.qo, eng.kp, eng.vp, eng.kgp, eng.vgp,
                        g["cos"], g["sin"], g["qpos"], g["kpos"], eng.kgpos, g["gwin"],
                        N, eng.S, g["maxw"], HEADS=eng.heads, DH=eng.dh, RD=g["rd"], EPS=p["epsq"], num_warps=4,
                    )
                _flash_attn_fwd(
                    eng.qo[:N], eng.kp[: g["total_k"]], eng.vp[: g["total_k"]],
                    cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                    max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                    out=eng.obuf[:N].view(N, eng.heads, eng.dh),
                )
                if li < L - 1:
                    _flash_attn_fwd(
                        eng.qo[N:], eng.kgp, eng.vgp,
                        cu_seqlens_q=eng.g_cuq, cu_seqlens_k=eng.g_cuk,
                        max_seqlen_q=eng.S, max_seqlen_k=eng.g_maxk,
                        out=eng.obuf[N:].view(M - N, eng.heads, eng.dh),
                    )
                obuf_samps[sl0:sl1].copy_(eng.obuf.index_select(0, src_samp).float())
                obuf_clips.append(eng.obuf.clone())

            wo_use = p["wo"]
            bo_use = p["bo"]
            if refit_wo:
                wo_opt, bo_opt, rb, ra = solve_min_norm_ridge_delta(
                    obuf_samps, p["wo"].float(), p["bo"].float(), p["s1"],
                    xcur_samps, teacher["x_teach_mid"][li].to(dev),
                    ridge_rel=ridge_wo, scale_eps=1e-3, max_rel_delta=0.60,
                )
                wo_use = wo_opt.to(torch.bfloat16).contiguous()
                bo_use = bo_opt.to(torch.bfloat16).contiguous()
                rec_out["wo_opt"] = wo_use.cpu()
                rec_out["bo_opt"] = bo_use.cpu()
                log_row["wo_rmse_before"] = round(rb, 5)
                log_row["wo_rmse_after"] = round(ra, 5)

            # Advance all 4 student streams using wo_use!
            src_all = g["src"].long()
            for ci in range(n_clips):
                torch.addmm(bo_use, obuf_clips[ci], wo_use.t(), out=eng.ybuf)
                x_stud[ci] = (x_stud[ci].float() + eng.ybuf.index_select(0, src_all).float() * p["s1"][None, :]).to(torch.bfloat16)
            del obuf_clips

        # --- 2. FFN sub-layer (with pruned width K + Cascade-Ridge W2 refit!) ---
        w1_raw = blk.ff.w1.weight.detach().to(torch.bfloat16)
        b1_raw = blk.ff.w1.bias.detach().to(torch.bfloat16)
        w2_raw = blk.ff.w2.weight.detach().to(torch.bfloat16)
        b2_raw = blk.ff.w2.bias.detach().to(torch.bfloat16)
        orig_I = int(w2_raw.shape[1])
        keep_I = int(ffn_widths.get(li, orig_I))

        if keep_I < orig_I:
            imp = swiglu_imp[li].to(dev)
            keep_idx = torch.topk(imp, keep_I).indices.sort().values
            w1_int, b1_int, w2_sub = slice_swiglu_weights(w1_raw, b1_raw, w2_raw, keep_idx)
            rec_out["keep_idx"] = keep_idx.cpu().to(torch.int32)
        else:
            w1_int, b1_int, w2_sub = p["w1"], p["b1"], w2_raw

        abuf_samps = torch.empty((S_TOT, keep_I), dtype=torch.float32, device=dev)
        abuf_clips: list[torch.Tensor] = []
        abuf_tmp = eng.abuf.reshape(-1)[: M * keep_I].view(M, keep_I)

        for ci in range(n_clips):
            sl0, sl1 = ci * S_CLIP, (ci + 1) * S_CLIP
            eng.x.copy_(x_stud[ci])
            xcur_samps[sl0:sl1].copy_(eng.x.index_select(0, samp_idx))
            _resid_norm_kernel[(M,)](
                eng.x, eng.ybuf, eng.ident, p["s2"], p["n2"], eng.h,
                D=D, EPS=p["eps2"], ADD=False, num_warps=8,
            )
            qgemm_act(eng.h, w1_int.t(), bias=b1_int, activation="swiglu", store_preact=False, postact_out=abuf_tmp, tuned=False)
            abuf_samps[sl0:sl1].copy_(abuf_tmp.index_select(0, samp_idx).float())
            abuf_clips.append(abuf_tmp.clone())

        if (not refit_only_pruned) or (keep_I < orig_I):
            w2_opt, b2_opt, rb2, ra2 = solve_min_norm_ridge_delta(
                abuf_samps, w2_sub.float(), b2_raw.float(), p["s2"],
                xcur_samps, teacher["x_teach_end"][li].to(dev),
                ridge_rel=ridge_w2, scale_eps=1e-3, max_rel_delta=0.75,
            )
            w2_use = w2_opt.to(torch.bfloat16).contiguous()
            b2_use = b2_opt.to(torch.bfloat16).contiguous()
            rec_out["w2_opt"] = w2_use.cpu()
            rec_out["b2_opt"] = b2_use.cpu()
            log_row["keep_I"] = keep_I
            log_row["w2_rmse_before"] = round(rb2, 5)
            log_row["w2_rmse_after"] = round(ra2, 5)
        else:
            w2_use = w2_sub.to(torch.bfloat16).contiguous()
            b2_use = b2_raw.to(torch.bfloat16).contiguous()
            log_row["keep_I"] = keep_I
            log_row["w2_untouched"] = True

        for ci in range(n_clips):
            torch.addmm(b2_use, abuf_clips[ci], w2_use.t(), out=eng.ybuf)
            x_stud[ci] = (x_stud[ci].float() + eng.ybuf.float() * p["s2"][None, :]).to(torch.bfloat16)
        del abuf_clips, abuf_samps

        solved_layers[li] = rec_out
        layer_logs.append(log_row)

    # Measure final residual RMSE on dev4 after B23!
    final_stud = torch.cat([xc.index_select(0, samp_idx).float() for xc in x_stud], dim=0)
    final_teach = teacher["x_teach_end"][L - 1].to(dev).float()
    final_rmse = float((final_stud - final_teach).pow(2).mean().sqrt().item())
    final_rel = final_rmse / float(final_teach.pow(2).mean().sqrt().clamp(min=1e-6).item())
    elapsed = time.perf_counter() - t0
    print(f"  [Cascade-Ridge] {label:32s}: solved in {elapsed:5.1f}s | final_x relRMSE = {final_rel:.4f} (abs={final_rmse:.5f})", flush=True)
    return {
        "label": label,
        "dev4_ids": list(DEV4_IDS),
        "elapsed_s": round(elapsed, 2),
        "final_x_rel_rmse": round(final_rel, 5),
        "layers": solved_layers,
        "layer_logs": layer_logs,
    }

#!/usr/bin/env python3
"""Wave 2B Prep: Strictly `dev4`-Only Closed-Form Calibration (Zero Training, Zero `dev12`/`sealed`!).

Runs official BF16 Fast-H3 VAE v2 step-by-step on ONLY the 4 `dev4` clips
(`real_dev01, h3_dev01, h3_dev02, real_dev02`) and computes strictly closed-form statistics:
  1. Exact per-layer channel-wise `amax`: `h1_ch_amax[24, 2048]`, `h2_ch_amax[24, 2048]`,
     scalar `o_amax[24]`, `a_amax[24]`, `q_amax[24]`, `k_amax[24]`, `v_amax[24]`
     -> Exact tight per-layer `pts` & algebraic `0.00ms` SmoothQuant scales!
  2. 4-clip `dev4` SwiGLU channel importance (`sqrt(E[a_j^2]) * ||W2[:, j]||_2`)
     AND exact closed-form Ridge projection `(W2_opt, b2_opt)` for `keep=6144` and `keep=4096`
     across all 24 layers (`65,536` uniformly sampled `dev4` tokens per layer -> exact L2-optimal!).
  3. Exact closed-form channel-affine residual compensation `(alpha, beta)` (`0.00ms` fused!)
     for clean skip groups (`skip4: 10..13`, `skip6: 9..14`, `skip8: 7,9..15`, `skip2: 11..12`,
     and individual layers!).

Outputs:
  - `$VAE_EXP/profiles/wave2_dev4_calib.pt` (lightweight stats + skip comps + importance, ~15 MB)
  - `$VAE_EXP/profiles/wave2_dev4_ridge_w2.pt` (closed-form Ridge `W2_opt, b2_opt, keep_idx` for 6144 & 4096)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import load_clip_latent  # noqa: E402
from fast_h3_vae_ar.paths import (  # noqa: E402
    BASE_MODEL_DIR,
    DEV4_IDS,
    FAST_VAE_WEIGHTS,
    TARGET_LATENT_SHAPE,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
)
from fast_h3_vae_ar.methods._vae_neon_kernels import solve_ridge_w2_refit  # noqa: E402


def _fit_channel_affine(x_in: torch.Tensor, x_out: torch.Tensor, ridge: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Closed-form per-channel `x_out ~= alpha * x_in + beta` on sampled `(N, D)` tokens."""
    xi = x_in.float()
    xo = x_out.float()
    mu_i = xi.mean(dim=0)
    mu_o = xo.mean(dim=0)
    di = xi - mu_i
    do = xo - mu_o
    var_i = (di * di).mean(dim=0)
    cov_io = (di * do).mean(dim=0)
    alpha = (cov_io / (var_i + ridge)).clamp(0.25, 4.0)
    beta = mu_o - alpha * mu_i
    rmse_id = float((xo - xi).pow(2).mean().sqrt().item())
    rmse_aff = float((xo - (xi * alpha + beta)).pow(2).mean().sqrt().item())
    return alpha.cpu(), beta.cpu(), rmse_id, rmse_aff


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    ensure_upstream_imports()
    from flash_attn.cute.interface import _flash_attn_fwd
    from quack.gemm_interface import gemm_act as qgemm_act
    from ref2va_ic.fast_vae import FastVAE
    from ref2va_ic.fast_vae.noncausal_fast import NonCausalFast, _nc_qkv_post_kernel, _resid_norm_kernel

    dev = "cuda"
    _, T, H, W = TARGET_LATENT_SHAPE
    N = T * H * W
    vae = FastVAE(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, engine="ref", device=dev)
    ref = vae.model
    eng = NonCausalFast(ref, T, H, W, cuda_graph=False)
    L = eng.L
    D = eng.D
    I = 8192

    # Uniform deterministic token stride: 16,384 tokens per clip x 4 dev4 clips = 65,536 tokens!
    stride = N // 16384
    samp_idx = torch.arange(0, N, stride, device=dev)[:16384]
    S_CLIP = int(samp_idx.numel())
    n_clips = len(DEV4_IDS)
    S_TOT = S_CLIP * n_clips
    print(f"[Wave2-Calib] Running strictly dev4-only ({DEV4_IDS}), {S_CLIP} tokens/clip -> {S_TOT} total tokens/layer")

    # Running statistics across dev4
    h1_ch_amax = torch.zeros((L, D), dtype=torch.float32, device=dev)
    h2_ch_amax = torch.zeros((L, D), dtype=torch.float32, device=dev)
    o_amax = torch.zeros((L,), dtype=torch.float32, device=dev)
    a_amax = torch.zeros((L,), dtype=torch.float32, device=dev)
    q_amax = torch.zeros((L,), dtype=torch.float32, device=dev)
    k_amax = torch.zeros((L,), dtype=torch.float32, device=dev)
    v_amax = torch.zeros((L,), dtype=torch.float32, device=dev)

    # Exact SwiGLU sufficient statistics: sum_a (L, I) and sum_aa (L, I, I) accumulated on CPU float32
    sum_a = torch.zeros((L, I), dtype=torch.float64)
    sum_aa = [torch.zeros((I, I), dtype=torch.float32) for _ in range(L)]
    a_sq_sum = torch.zeros((L, I), dtype=torch.float64, device=dev)

    # Residual trajectory samples (on CPU float16) for skip-group affine compensation!
    x_traj = [torch.empty((S_TOT, D), dtype=torch.float16) for _ in range(L + 1)]

    for ci, cid in enumerate(DEV4_IDS):
        z_cpu, _ = load_clip_latent("dev4", cid)
        z_gpu = z_cpu.to(device=dev, dtype=torch.bfloat16)
        z5 = z_gpu.transpose(0, 1)[None].float().contiguous()
        eng.z_in.copy_(z5)

        # Official NonCausalFast3._step embed path
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = eng.z_in * ref.latents_std.view(1, 1, -1, 1, 1) + ref.latents_mean.view(1, 1, -1, 1, 1)
            raw = ref.post_quant_conv(raw.transpose(1, 2))
        e = ref.x_embedder(raw.permute(0, 2, 3, 4, 1).float()).reshape(N, -1)
        eng.x[:N].copy_(e.to(torch.bfloat16))
        eng.x[N:].copy_(eng.g0)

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
            x_traj[li][sl0:sl1].copy_(eng.x.index_select(0, samp_idx).to(torch.float16), non_blocking=True)
            h1_ch_amax[li] = torch.maximum(h1_ch_amax[li], eng.h.abs().amax(dim=0).float())

            # Attention
            torch.addmm(p["bqkv"], eng.h, p["wqkv"].t(), out=eng.qkv)
            _nc_qkv_post_kernel[(eng.M,)](
                eng.qkv, eng.qo, eng.kp, eng.vp, eng.kgp, eng.vgp,
                g["cos"], g["sin"], g["qpos"], g["kpos"], eng.kgpos, g["gwin"],
                N, eng.S, g["maxw"], HEADS=eng.heads, DH=eng.dh, RD=g["rd"], EPS=p["epsq"], num_warps=4,
            )
            q_amax[li] = torch.maximum(q_amax[li], eng.qo[:N].abs().amax().float())
            k_amax[li] = torch.maximum(k_amax[li], eng.kp[: g["total_k"]].abs().amax().float())
            v_amax[li] = torch.maximum(v_amax[li], eng.vp[: g["total_k"]].abs().amax().float())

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
            o_amax[li] = torch.maximum(o_amax[li], eng.obuf.abs().amax().float())
            torch.addmm(p["bo"], eng.obuf, p["wo"].t(), out=eng.ybuf)

            # Mid resid + norm2
            _resid_norm_kernel[(eng.M,)](
                eng.x, eng.ybuf, g["src"], p["s1"], p["n2"], eng.h,
                D=D, EPS=p["eps2"], ADD=True, num_warps=8,
            )
            h2_ch_amax[li] = torch.maximum(h2_ch_amax[li], eng.h.abs().amax(dim=0).float())

            # FFN
            qgemm_act(eng.h, p["w1"].t(), bias=p["b1"], activation="swiglu", store_preact=False, postact_out=eng.abuf, tuned=False)
            a_amax[li] = torch.maximum(a_amax[li], eng.abuf.abs().amax().float())

            a_samp = eng.abuf.index_select(0, samp_idx).float()
            a_sq_sum[li] += (a_samp * a_samp).sum(dim=0).double()
            sum_a[li] += a_samp.sum(dim=0).double().cpu()
            gram = (a_samp.t() @ a_samp).cpu()
            sum_aa[li].add_(gram)

            torch.addmm(p["b2"], eng.abuf, p["w2"].t(), out=eng.ybuf)

        eng.x.add_(eng.ybuf.float() * eng.lw[L - 1]["s2"][None, :])
        x_traj[L][sl0:sl1].copy_(eng.x.index_select(0, samp_idx).to(torch.float16), non_blocking=True)
        torch.cuda.synchronize()
        print(f"  Clip {ci + 1}/{n_clips} ({cid}) done in {time.perf_counter() - t0:.1f}s")

    # Compute 4-clip SwiGLU channel importance & exact closed-form Ridge W2 refits!
    swiglu_imp = torch.zeros((L, I), dtype=torch.float32)
    ridge_data: dict[int, dict[str, dict[str, torch.Tensor]]] = {6144: {}, 4096: {}}
    ridge_report = []

    print("\n=== Solving Exact Closed-Form dev4 Ridge W2 Refits (6144 & 4096) ===")
    for li in range(L):
        w2_orig = ref.blocks[li].ff.w2.weight.detach().float().to(dev)  # (2048, 8192)
        b2_orig = ref.blocks[li].ff.w2.bias.detach().float().to(dev)    # (2048,)
        rms_a = (a_sq_sum[li] / S_TOT).sqrt().float()
        w2_col_norm = w2_orig.norm(dim=0)
        imp = (rms_a * w2_col_norm).cpu()
        swiglu_imp[li] = imp

        mu = (sum_a[li] / S_TOT).float().to(dev)
        cov = (sum_aa[li].to(dev) / S_TOT) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.t())

        # Reference output variance tr(W2 Cov W2^T) for exact analytical R^2 comparison!
        ref_var = float((w2_orig @ cov @ w2_orig.t()).diagonal().sum().clamp(min=1e-8).item())
        row_rep = {"layer": li}

        for keep_k in (6144, 4096):
            keep_idx = torch.topk(imp.to(dev), keep_k).indices.sort().values
            # Naive slice error variance: E[||W2_D (a_D - mu_D)||^2] + ||W2_D mu_D||^2
            mask = torch.zeros(I, dtype=torch.bool, device=dev)
            mask[keep_idx] = True
            drop_idx = torch.nonzero(~mask, as_tuple=False).flatten()
            w2_d = w2_orig.index_select(1, drop_idx)
            cov_dd = cov.index_select(0, drop_idx).index_select(1, drop_idx)
            mu_d = mu.index_select(0, drop_idx)
            naive_err = float((w2_d @ cov_dd @ w2_d.t()).diagonal().sum().item() + (w2_d @ mu_d).pow(2).sum().item())

            w2_opt, b2_opt = solve_ridge_w2_refit(w2_orig, b2_orig, cov, mu, keep_idx, ridge_rel=1e-3)
            # Analytical Ridge residual variance: tr((W2_S - W2_opt, W2_D) Cov (... )^T)
            delta_w = torch.zeros_like(w2_orig)
            delta_w.index_copy_(1, keep_idx, w2_orig.index_select(1, keep_idx) - w2_opt)
            delta_w.index_copy_(1, drop_idx, w2_d)
            ridge_err = float((delta_w @ cov @ delta_w.t()).diagonal().sum().item())

            ridge_data[keep_k][li] = {
                "keep_idx": keep_idx.cpu().to(torch.int32),
                "w2_opt": w2_opt.to(torch.bfloat16).cpu(),
                "b2_opt": b2_opt.to(torch.bfloat16).cpu(),
            }
            row_rep[f"k{keep_k}_naive_rel_rmse"] = float((naive_err / ref_var) ** 0.5)
            row_rep[f"k{keep_k}_ridge_rel_rmse"] = float((max(ridge_err, 0.0) / ref_var) ** 0.5)

        ridge_report.append(row_rep)
        if li in (0, 1, 5, 10, 12, 15, 21, 22, 23):
            print(
                f"  B{li:02d}: k6144 relRMSE {row_rep['k6144_naive_rel_rmse']:.4f} -> {row_rep['k6144_ridge_rel_rmse']:.4f} | "
                f"k4096 relRMSE {row_rep['k4096_naive_rel_rmse']:.4f} -> {row_rep['k4096_ridge_rel_rmse']:.4f}"
            )
        del cov, mu
        torch.cuda.empty_cache()

    # Compute closed-form channel-affine skip compensations for candidate valley skip ranges!
    print("\n=== Closed-Form dev4 Skip-Group Channel-Affine Compensations ===")
    skip_groups = {
        "skip2_11_12": (11, 13),
        "skip4_10_13": (10, 14),
        "skip6_9_14": (9, 15),
        "skip7_9_15": (9, 16),
        "skip8_8_15": (8, 16),
        "skip1_b7": (7, 8),
        "skip1_b15": (15, 16),
    }
    skip_comps: dict[str, dict[str, object]] = {}
    for gname, (l_start, l_end) in skip_groups.items():
        a_c, b_c, r_id, r_aff = _fit_channel_affine(x_traj[l_start].to(dev), x_traj[l_end].to(dev))
        skip_comps[gname] = {
            "l_start": l_start, "l_end": l_end,
            "alpha": a_c, "beta": b_c,
            "rmse_identity": r_id, "rmse_affine": r_aff,
        }
        print(f"  {gname:16s} (B{l_start:02d}..B{l_end-1:02d}): RMSE {r_id:.4f} -> {r_aff:.4f} ({100*(1 - r_aff/r_id):+.1f}% reduction)")

    # Print per-layer tight pts summary
    print("\n=== Per-Layer Tight Activation amax Summary (dev4) ===")
    for li in (0, 1, 5, 11, 18, 21, 22, 23):
        print(
            f"  B{li:02d}: h1={h1_ch_amax[li].max():.2f} h2={h2_ch_amax[li].max():.2f} "
            f"o={o_amax[li]:.2f} a={a_amax[li]:.2f} | q={q_amax[li]:.2f} k={k_amax[li]:.2f} v={v_amax[li]:.2f}"
        )

    out_dir = VAE_EXP_ROOT / "profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_p = out_dir / "wave2_dev4_calib.pt"
    ridge_p = out_dir / "wave2_dev4_ridge_w2.pt"
    torch.save({
        "dev4_ids": list(DEV4_IDS),
        "h1_ch_amax": h1_ch_amax.cpu(),
        "h2_ch_amax": h2_ch_amax.cpu(),
        "o_amax": o_amax.cpu(),
        "a_amax": a_amax.cpu(),
        "q_amax": q_amax.cpu(),
        "k_amax": k_amax.cpu(),
        "v_amax": v_amax.cpu(),
        "swiglu_imp": swiglu_imp,
        "skip_comps": skip_comps,
        "ridge_report": ridge_report,
    }, calib_p)
    torch.save(ridge_data, ridge_p)
    (out_dir / "wave2_dev4_calib_summary.json").write_text(json.dumps({
        "dev4_ids": list(DEV4_IDS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ridge_report": ridge_report,
        "skip_comps": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, torch.Tensor)} for k, v in skip_comps.items()},
    }, indent=2))
    print(f"\nSaved {calib_p} & {ridge_p} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

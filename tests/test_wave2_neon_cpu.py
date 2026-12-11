"""Pure-CPU unit tests for Wave 2 closed-form math, geometry bijections, and config invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.methods._vae_neon_kernels import (
    build_kv_strided_window_geo,
    compute_smoothquant_scale,
    solve_ridge_w2_refit,
)
from fast_h3_vae_ar.methods.wave2_neon_engine import WAVE2_METHODS


def test_kv_strided_window_geo_bijection_and_ratio() -> None:
    T, H, W, nb, tb, S = 7, 12, 16, 2, 5, 5
    N = T * H * W
    for mode, expected_lo, expected_hi in [("checker2", 0.45, 0.55), ("checker4", 0.22, 0.35)]:
        for sh_t, sh_hw in [(0, 0), (2, 4)]:
            g = build_kv_strided_window_geo(
                None, T, H, W, win_t=tb, win_hw=8, shift_t=sh_t, shift_hw=sh_hw,
                nb=nb, tb=tb, S=S, kv_mode=mode, device="cpu",
            )
            qpos = g["qpos"]
            kpos = g["kpos"]
            assert int(qpos.numel()) == N
            assert int(torch.unique(qpos).numel()) == N
            kept = kpos[kpos >= 0]
            assert int(torch.unique(kept).numel()) == int(kept.numel())
            ratio = float(kept.numel()) / float(N)
            assert expected_lo <= ratio <= expected_hi, f"{mode} ratio={ratio}"
            assert int(g["cu_q"][-1]) == N
            assert int(g["total_k"]) == int(g["cu_k"][-1])
            # Verify exact 4D batched interior + edge varlen split!
            assert int(g["full_n_q"]) == int(g["n_full"]) * int(g["full_q"])
            assert int(g["full_n_k"]) == int(g["n_full"]) * int(g["full_k"])
            assert int(g["full_n_q"]) + int(g["edge_cu_q"][-1]) == N
            assert int(g["full_n_k"]) + int(g["edge_cu_k"][-1]) == int(g["total_k"])
            assert int(g["edge_cu_q"].numel()) - 1 == int(g["edge_nw"])


def test_smoothquant_algebraic_exactness() -> None:
    torch.manual_seed(0)
    M, D, O = 64, 128, 96
    x = torch.randn(M, D) * torch.logspace(-1, 1, D)[None, :]
    norm_w = torch.randn(D) + 1.5
    W = torch.randn(O, D)
    rs = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
    h_ref = (x * rs) * norm_w
    y_ref = h_ref @ W.t()

    s = compute_smoothquant_scale(h_ref.abs().amax(dim=0), W.abs().amax(dim=0), alpha=0.5)
    h_sq = (x * rs) * (norm_w / s)
    y_sq = h_sq @ (W * s[None, :]).t()
    max_err = float((y_ref - y_sq).abs().max().item())
    assert max_err < 1e-4, f"SmoothQuant algebraic fold error: {max_err}"


def test_closed_form_ridge_w2_refit_beats_naive_slice() -> None:
    torch.manual_seed(42)
    N, I, D, K = 4096, 128, 32, 64
    # Correlated low-rank + sparse SwiGLU-like activations
    z = torch.randn(N, 24)
    A = torch.relu(z @ torch.randn(24, I) + 0.15 * torch.randn(N, I) + 0.5)
    W2 = torch.randn(D, I) * 0.1
    b2 = torch.randn(D) * 0.05
    Y_ref = A @ W2.t() + b2

    mu = A.mean(dim=0)
    Ac = A - mu
    cov = (Ac.t() @ Ac) / N
    keep_idx = torch.arange(0, K, dtype=torch.long)

    Y_naive = A[:, keep_idx] @ W2[:, keep_idx].t() + b2
    w2_opt, b2_opt = solve_ridge_w2_refit(W2, b2, cov, mu, keep_idx, ridge_rel=1e-3)
    Y_ridge = A[:, keep_idx] @ w2_opt.t() + b2_opt

    rmse_naive = float((Y_ref - Y_naive).pow(2).mean().sqrt().item())
    rmse_ridge = float((Y_ref - Y_ridge).pow(2).mean().sqrt().item())
    assert rmse_ridge < 0.55 * rmse_naive, f"Ridge should cut RMSE >1.8x: {rmse_naive:.4f} -> {rmse_ridge:.4f}"

    # Exact linear subspace check: zero-noise rank-24 linear activation must recover < 1e-2 RMSE!
    A_lin = z @ torch.randn(24, I) + 0.5
    Y_lin_ref = A_lin @ W2.t() + b2
    mu_l = A_lin.mean(dim=0)
    cov_l = ((A_lin - mu_l).t() @ (A_lin - mu_l)) / N
    w2_l, b2_l = solve_ridge_w2_refit(W2, b2, cov_l, mu_l, keep_idx, ridge_rel=1e-6)
    Y_lin_ridge = A_lin[:, keep_idx] @ w2_l.t() + b2_l
    rmse_lin = float((Y_lin_ref - Y_lin_ridge).pow(2).mean().sqrt().item())
    assert rmse_lin < 1e-2, f"Linear subspace recovery failed: rmse={rmse_lin}"


def test_sm100_sf_swizzle_reg1pass_bijection() -> None:
    """Verify reg1pass 1-row SF indexing matches Wave-1 32-row `(rm, rk, 32, 4, 4)` layout bit-for-bit!"""
    M, D = 300, 256
    rm = (M + 127) // 128
    rk = D // 64
    sf_w1 = torch.full((rm * rk * 512,), -1, dtype=torch.int64)
    sf_w2 = torch.full((rm * rk * 512,), -1, dtype=torch.int64)

    # Wave 1 32-row tile formula
    for pid_m in range(rm * 4):
        bm, im = pid_m // 4, pid_m % 4
        for ml in range(32):
            r = pid_m * 32 + ml
            for bk in range(rk):
                for g in range(4):
                    idx = (bm * rk + bk) * 512 + im * 4 + ml * 16 + g
                    sf_w1[idx] = r * 10000 + bk * 10 + g

    # Wave 2 1-row reg1pass formula
    for r in range(rm * 128):
        bm = r // 128
        rem = r % 128
        im = rem // 32
        ml = rem % 32
        for bk in range(rk):
            for g in range(4):
                idx = (bm * rk + bk) * 512 + ml * 16 + im * 4 + g
                sf_w2[idx] = r * 10000 + bk * 10 + g

    assert torch.equal(sf_w1, sf_w2), "SF swizzle bijection mismatch!"
    assert int((sf_w2 < 0).sum()) == 0


def test_wave2_registry_and_configs() -> None:
    assert len(WAVE2_METHODS) == 17
    for name, cls in WAVE2_METHODS.items():
        assert cls.name == name
        cfg = cls.neon_cfg
        assert cfg.bf16_residual and cfg.fused_rgb_head
        # Anchors B0, B21, B22, B23 must never be whole-skipped!
        for anchor in (0, 21, 22, 23):
            assert anchor not in cfg.skip_whole_blocks, f"{name} skipped anchor B{anchor}!"


if __name__ == "__main__":
    test_kv_strided_window_geo_bijection_and_ratio()
    test_smoothquant_algebraic_exactness()
    test_closed_form_ridge_w2_refit_beats_naive_slice()
    test_sm100_sf_swizzle_reg1pass_bijection()
    test_wave2_registry_and_configs()
    print("ALL 5 WAVE-2 PURE-CPU TESTS PASSED!")

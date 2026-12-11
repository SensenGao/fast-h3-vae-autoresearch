"""Pure-CPU unit tests for Wave 3 Cascade-Ridge math, zero-scale safety, and harness discovery."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import discover_methods
from fast_h3_vae_ar.methods._cascade_ridge import solve_min_norm_ridge_delta
from fast_h3_vae_ar.methods.wave3_cascade_champions import CASCADE_PROFILE_SPECS, WAVE3_METHODS


def test_cascade_ridge_zero_error_identity() -> None:
    torch.manual_seed(0)
    N, K, D = 512, 32, 24
    A = torch.randn(N, K)
    W = torch.randn(D, K) * 0.1
    b = torch.randn(D) * 0.05
    s = torch.full((D,), 0.02)
    x_cur = torch.randn(N, D)
    x_target = x_cur + (A @ W.t() + b) * s
    W_opt, b_opt, rb, ra = solve_min_norm_ridge_delta(A, W, b, s, x_cur, x_target)
    assert rb < 1e-6 and ra < 1e-6
    assert float((W_opt - W).abs().max().item()) < 1e-5
    assert float((b_opt - b).abs().max().item()) < 1e-5


def test_cascade_ridge_zero_scale_channels_never_blow_up() -> None:
    torch.manual_seed(1)
    N, K, D = 1024, 64, 32
    A = torch.randn(N, K) + 0.3
    W = torch.randn(D, K) * 0.1
    b = torch.randn(D) * 0.02
    s = torch.full((D,), 0.02)
    # Simulate B0/B22/B23 near-zero scale channels!
    s[0] = 0.0
    s[1] = 1e-6
    s[2] = -5e-5
    x_cur = torch.randn(N, D)
    # Perturb x_target by realistic upstream skip error
    x_target = x_cur + (A @ (W + 0.05 * torch.randn_like(W)).t() + b + 0.1) * s
    W_opt, b_opt, rb, ra = solve_min_norm_ridge_delta(A, W, b, s, x_cur, x_target, ridge_rel=1e-3)
    assert torch.isfinite(W_opt).all() and torch.isfinite(b_opt).all()
    # Zero/tiny scale channels must stay unchanged (zero blowup!)
    assert float((W_opt[:3] - W[:3]).abs().max().item()) == 0.0
    assert float((b_opt[:3] - b[:3]).abs().max().item()) == 0.0
    assert ra < 0.25 * rb, f"Cascade-Ridge should slash residual error: {rb:.5f} -> {ra:.5f}"


def test_wave3_discovery_and_profile_consistency() -> None:
    disc = discover_methods()
    assert len(WAVE3_METHODS) == 17
    for name, cls in WAVE3_METHODS.items():
        assert name in disc, f"Wave-3 method not discovered: {name}"
        cp = cls.cascade_cfg.cascade_profile
        if cp:
            assert cp in CASCADE_PROFILE_SPECS, f"{name}: missing spec {cp}"
            spec = CASCADE_PROFILE_SPECS[cp]
            assert tuple(sorted(cls.cascade_cfg.skip_whole_blocks)) == tuple(sorted(spec.get("skip_whole", ())))
            assert tuple(sorted(cls.cascade_cfg.skip_attn_blocks)) == tuple(sorted(spec.get("skip_attn", ())))
            assert dict(cls.cascade_cfg.ridge_ffn_widths) == dict(spec["ffn_widths"])


if __name__ == "__main__":
    test_cascade_ridge_zero_error_identity()
    test_cascade_ridge_zero_scale_channels_never_blow_up()
    test_wave3_discovery_and_profile_consistency()
    print("ALL 3 WAVE-3 PURE-CPU TESTS PASSED!")

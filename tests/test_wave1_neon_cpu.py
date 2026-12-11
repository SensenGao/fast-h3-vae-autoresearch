"""Pure-CPU invariant & geometry tests for Wave-1 Neon 100x Fast-H3 VAE v2 spikes."""
from __future__ import annotations

import torch

from fast_h3_vae_ar.harness import discover_methods
from fast_h3_vae_ar.methods._vae_neon_kernels import (
    build_custom_window_geo,
    build_strided_global_map,
    fold_affine_rgb_head,
)
from fast_h3_vae_ar.methods.wave1_neon_spikes import METHODS as W1_METHODS, slice_swiglu_weights


def test_w1_discovery_and_config_invariants():
    ms = discover_methods()
    for name, cls in W1_METHODS.items():
        assert name in ms
        cfg = cls.neon_cfg
        sw = set(cfg.skip_whole_blocks)
        sa = set(cfg.skip_attn_blocks)
        sf = set(cfg.skip_ffn_blocks)
        assert sw.isdisjoint(sa) and sw.isdisjoint(sf), f"{name}: skip overlap"
        # Anchors B0, B21, B22, B23 must NEVER be whole-skipped!
        for anchor in (0, 21, 22, 23):
            assert anchor not in sw, f"{name}: skipped anchor {anchor}"
        for li, w in cfg.ffn_keep_widths:
            assert w % 64 == 0 and 1024 <= w <= 8192, f"{name}: bad ffn width {w}"


def test_strided_global_map_bijection():
    T, H, W, nb, tb, S, stride = 37, 90, 160, 8, 5, 5, 8
    kgpos, g_cuq, g_cuk, total_k, max_k = build_strided_global_map(T, H, W, nb, tb, S, stride)
    N = T * H * W
    assert kgpos.shape == (N + nb * S,)
    # All global tokens (N..N+nb*S-1) MUST be mapped (>= 0)
    assert (kgpos[N:] >= 0).all()
    kept = kgpos[kgpos >= 0]
    assert int(kept.numel()) == total_k
    assert int(torch.unique(kept).numel()) == total_k
    assert total_k < N // 7 + nb * S + 16  # ~8x reduction!


def test_custom_window_geo_frame_and_sp8_exact_bijection():
    T, H, W, nb, tb, S = 10, 32, 32, 2, 5, 5
    for win_t, win_hw, st, shw in [(5, 16, 0, 0), (5, 16, 2, 8), (1, 16, 0, 0), (1, 16, 0, 8), (5, 8, 2, 4)]:
        g = build_custom_window_geo(None, T, H, W, win_t=win_t, win_hw=win_hw, shift_t=st, shift_hw=shw, nb=nb, tb=tb, S=S)
        N = T * H * W
        assert int(g["qpos"].numel()) == N
        assert int(torch.unique(g["qpos"]).numel()) == N
        assert int(g["cu_q"][-1].item()) == N
        if win_t == 1 and win_hw == 16:
            assert int(g["max_q"]) == 256
        if win_t == 5 and win_hw == 8:
            assert int(g["max_q"]) == 320


def test_slice_swiglu_weights_parity():
    torch.manual_seed(7)
    D, I, K = 64, 128, 64
    x = torch.randn(4, D)
    w1 = torch.randn(2 * I, D)
    b1 = torch.randn(2 * I)
    w2 = torch.randn(D, I)
    idx = torch.arange(0, I, 2)
    w1_int, b1_int, w2_sub = slice_swiglu_weights(w1, b1, w2, idx)
    assert w1_int.shape == (2 * K, D) and b1_int.shape == (2 * K,) and w2_sub.shape == (D, K)
    # Reference SwiGLU with channels outside idx masked to 0
    g_ref = (x @ w1[:I].T + b1[:I])[:, idx]
    u_ref = (x @ w1[I:].T + b1[I:])[:, idx]
    y_ref = (torch.nn.functional.silu(g_ref) * u_ref) @ w2[:, idx].T
    # Interleaved [gate0, up0, ...]
    gu = x @ w1_int.T + b1_int
    y_cand = (torch.nn.functional.silu(gu[:, 0::2]) * gu[:, 1::2]) @ w2_sub.T
    assert (y_ref - y_cand).abs().max().item() < 1e-4


def test_fold_affine_rgb_head_bf16_accuracy():
    torch.manual_seed(3)
    h = torch.randn(16, 128).to(torch.bfloat16)
    W = torch.randn(3072, 128) * 0.05
    b = torch.randn(3072) * 0.1
    w_rgb, b_rgb = fold_affine_rgb_head(W, b)
    cand = (h.float() @ w_rgb.float().T + b_rgb).clamp(0, 255).round()
    oc = torch.arange(3072) // 1024
    mean = torch.tensor([0.485, 0.456, 0.406])[oc]
    std = torch.tensor([0.229, 0.224, 0.225])[oc]
    ref = (((h.float() @ W.T + b) * std + mean) * 255.0).clamp(0, 255).round()
    assert (cand - ref).abs().max().item() <= 1.0  # within 1 uint8 LSB from BF16 weight rounding


if __name__ == "__main__":
    for fn in (
        test_w1_discovery_and_config_invariants,
        test_strided_global_map_bijection,
        test_custom_window_geo_frame_and_sp8_exact_bijection,
        test_slice_swiglu_weights_parity,
        test_fold_affine_rgb_head_bf16_accuracy,
    ):
        fn()
        print(f"  PASS {fn.__name__}")
    print("ALL 5/5 WAVE-1 NEON VAE CPU TESTS PASSED!")

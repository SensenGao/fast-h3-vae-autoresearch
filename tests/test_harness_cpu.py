"""Pure-CPU invariant & math tests for Fast-H3 VAE v2 AutoResearch harness."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from fast_h3_vae_ar.harness import discover_methods
from fast_h3_vae_ar.visual_eval import evaluate_decoded_frames, window_seam_score

REPO = Path(__file__).resolve().parents[1]


def test_discovery_and_baselines():
    ms = discover_methods()
    assert "official_fast_h3_vae_v2" in ms
    assert "ref_fastvae7c_nvfp4" in ms


def test_visual_eval_exact_identity_and_seam_detector():
    rng = np.random.default_rng(42)
    # Synthetic smooth gradient + sharp text-like bar, shape (6, 512, 512, 3)
    yy, xx = np.mgrid[0:512, 0:512]
    base = np.stack([
        ((xx * 0.4 + yy * 0.2) % 255).astype(np.uint8),
        ((xx * 0.2 + yy * 0.5) % 255).astype(np.uint8),
        ((xx * 0.3 + yy * 0.3) % 255).astype(np.uint8),
    ], axis=-1)
    vid = np.stack([np.roll(base, k * 2, axis=1) for k in range(6)], axis=0)
    m_id = evaluate_decoded_frames(vid, vid)
    assert m_id["psnr_y_mean"] == 99.0
    assert m_id["ssim_y_mean"] > 0.9999
    assert abs(m_id["crop_lapvar_ratio"] - 1.0) < 1e-4
    assert abs(m_id["window_seam128_ratio"] - 1.0) < 1e-4
    assert m_id["max_abs_err"] == 0

    # Inject a visible artificial 128px seam step and verify window_seam_score catches it!
    seamed = vid.copy()
    seamed[:, :, 128:256, :] = np.clip(seamed[:, :, 128:256, :].astype(np.int16) + 24, 0, 255).astype(np.uint8)
    s_clean = window_seam_score(vid[0, :, :, 0].astype(np.float32), stride=128)
    s_bad = window_seam_score(seamed[0, :, :, 0].astype(np.float32), stride=128)
    assert s_bad > s_clean * 1.4, f"seam detector failed: clean={s_clean} bad={s_bad}"


def test_affine_rgb_head_fold_exact():
    """Verify folding ImageNet std/mean + 255 scaling directly into proj_out W/b is algebraically exact."""
    torch.manual_seed(0)
    h = torch.randn(32, 64)
    W = torch.randn(3072, 64)
    b = torch.randn(3072)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    # Reference path: G = h @ W.T + b -> (G * std + mean) * 255
    G = h @ W.T + b
    oc = torch.arange(3072) // 1024
    ref = ((G * std[oc] + mean[oc]) * 255.0).clamp(0.0, 255.0).round()

    # Folded affine path: W_rgb, b_rgb
    scale_vec = std[oc] * 255.0
    W_rgb = W * scale_vec[:, None]
    b_rgb = (b * std[oc] + mean[oc]) * 255.0
    cand = (h @ W_rgb.T + b_rgb).clamp(0.0, 255.0).round()

    max_diff = (ref - cand).abs().max().item()
    assert max_diff == 0.0, f"Affine RGB fold mismatch: {max_diff}"


def test_keep4_keep1_frame_trim_algebra():
    """Verify 8/37 native block-start latent frames drop 3/4 output frames (75% of proj_out channels!)."""
    T, TB, NTRIM = 37, 5, 3
    kept_frames = []
    dropped_tokens = 0
    kept_tokens = 0
    for t in range(T):
        for pt in range(4):
            if (t % TB == 0) and (pt < NTRIM):
                dropped_tokens += 1
            else:
                fo = t * 4 + pt - NTRIM * (t // TB + 1)
                kept_frames.append(fo)
                kept_tokens += 1
    assert kept_frames == list(range(124))
    assert dropped_tokens == 24  # 8 block starts * 3 trimmed frames = 24 / 148 = 16.2% wasted proj_out FLOPs!
    assert kept_tokens == 124


def test_zero_sealed_refs_in_methods():
    mdir = REPO / "src" / "fast_h3_vae_ar" / "methods"
    for p in mdir.glob("*.py"):
        txt = p.read_text()
        for pat in (r"sealed_v1", r"sealed_v2", r"real_ho", r"h3_ho"):
            assert re.search(pat, txt) is None, f"Forbidden sealed reference {pat} in {p}"


if __name__ == "__main__":
    for fn in (
        test_discovery_and_baselines,
        test_visual_eval_exact_identity_and_seam_detector,
        test_affine_rgb_head_fold_exact,
        test_keep4_keep1_frame_trim_algebra,
        test_zero_sealed_refs_in_methods,
    ):
        fn()
        print(f"  PASS {fn.__name__}")
    print("ALL 5/5 FAST-H3 VAE CPU HARNESS TESTS PASSED!")

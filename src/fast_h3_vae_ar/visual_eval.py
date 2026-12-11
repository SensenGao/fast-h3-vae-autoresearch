"""FROZEN visual quality evaluator for Fast-H3 VAE v2 AutoResearch (native 2560x1440 @ 24fps).

Directly compares candidate decoded uint8 RGB frames (F, 1440, 2560, 3) against official BF16
Fast-H3 VAE v2 (`NonCausalFast3`) reference frames on the exact same (24, 37, 90, 160) latents.
Prioritizes visible sharpness, fine edge clarity, Video-Swin 128px/256px window seam detection,
color fidelity, temporal stability, and 1:1 native 2K side-by-side contact sheets (`sheet.png`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def rgb_to_ycbcr(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BT.709 float32 Y, Cb, Cr from uint8 (..., 3)."""
    r = rgb_u8[..., 0].astype(np.float32)
    g = rgb_u8[..., 1].astype(np.float32)
    b = rgb_u8[..., 2].astype(np.float32)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.1146 * r - 0.3854 * g + 0.5000 * b + 128.0
    cr = 0.5000 * r - 0.4542 * g - 0.0458 * b + 128.0
    return y, cb, cr


def _laplacian_var(y2d: np.ndarray) -> float:
    lap = (
        -4.0 * y2d[1:-1, 1:-1]
        + y2d[:-2, 1:-1]
        + y2d[2:, 1:-1]
        + y2d[1:-1, :-2]
        + y2d[1:-1, 2:]
    )
    return float(np.var(lap))


def _sobel_energy(y2d: np.ndarray) -> float:
    gx = y2d[1:-1, 2:] - y2d[1:-1, :-2]
    gy = y2d[2:, 1:-1] - y2d[:-2, 1:-1]
    return float(np.mean(np.sqrt(gx * gx + gy * gy + 1e-8)))


def _ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    """Fast block-wise SSIM (8x8 non-overlapping) on [0, 255] luma."""
    H, W = a.shape
    h8, w8 = (H // 8) * 8, (W // 8) * 8
    aa = a[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    bb = b[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    ma, mb = aa.mean(axis=1), bb.mean(axis=1)
    va, vb = aa.var(axis=1), bb.var(axis=1)
    cov = ((aa - ma[:, None]) * (bb - mb[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2.0 * ma * mb + c1) * (2.0 * cov + c2)
    den = (ma * ma + mb * mb + c1) * (va + vb + c2)
    return float(np.mean(num / (den + 1e-12)))


def window_seam_score(y2d: np.ndarray, stride: int = 128) -> float:
    """Ratio of cross-boundary |ΔY| at Video-Swin 128px/256px seams vs immediate interior neighbors.

    Value ≈ 1.00 means zero visible window seam; > 1.05 indicates emerging tile/window artifacts.
    """
    H, W = y2d.shape
    v_b, v_in = [], []
    for x in range(stride, W - 2, stride):
        v_b.append(np.abs(y2d[:, x] - y2d[:, x - 1]).mean())
        v_in.append(0.5 * (np.abs(y2d[:, x - 1] - y2d[:, x - 2]).mean() + np.abs(y2d[:, x + 1] - y2d[:, x]).mean()))
    h_b, h_in = [], []
    for y in range(stride, H - 2, stride):
        h_b.append(np.abs(y2d[y, :] - y2d[y - 1, :]).mean())
        h_in.append(0.5 * (np.abs(y2d[y - 1, :] - y2d[y - 2, :]).mean() + np.abs(y2d[y + 1, :] - y2d[y, :]).mean()))
    b_mean = 0.5 * (float(np.mean(v_b)) + float(np.mean(h_b)))
    in_mean = 0.5 * (float(np.mean(v_in)) + float(np.mean(h_in)))
    return float(b_mean / max(in_mean, 1e-6))


def _find_detail_crop(y_ref: np.ndarray, crop: int = 384, step: int = 96) -> tuple[int, int]:
    """Locate highest-detail crop in reference frame (text, edges, faces, textures)."""
    H, W = y_ref.shape
    best_v, best_yx = -1.0, (H // 2 - crop // 2, W // 2 - crop // 2)
    for yy in range(0, H - crop + 1, step):
        for xx in range(0, W - crop + 1, step):
            v = _laplacian_var(y_ref[yy : yy + crop, xx : xx + crop])
            if v > best_v:
                best_v, best_yx = v, (yy, xx)
    return best_yx


def _find_worst_diff_crop(ref_f: np.ndarray, cand_f: np.ndarray, crop: int = 384, step: int = 96) -> tuple[int, int, float]:
    diff2 = np.mean((ref_f.astype(np.float32) - cand_f.astype(np.float32)) ** 2, axis=-1)
    H, W = diff2.shape
    best_e, best_yx = -1.0, (0, 0)
    for yy in range(0, H - crop + 1, step):
        for xx in range(0, W - crop + 1, step):
            e = float(np.mean(diff2[yy : yy + crop, xx : xx + crop]))
            if e > best_e:
                best_e, best_yx = e, (yy, xx)
    return best_yx[0], best_yx[1], float(np.sqrt(max(best_e, 0.0)))


def evaluate_decoded_frames(
    ref_u8: np.ndarray,
    cand_u8: np.ndarray,
    *,
    sheet_path: Path | None = None,
    title: str = "",
) -> dict[str, Any]:
    """Compute exact visual metrics & optional 1:1 native 2K contact sheet against BF16 Fast-H3 VAE v2."""
    assert ref_u8.shape == cand_u8.shape and ref_u8.dtype == np.uint8 and cand_u8.dtype == np.uint8, (
        f"shape/dtype mismatch: ref={ref_u8.shape}/{ref_u8.dtype} cand={cand_u8.shape}/{cand_u8.dtype}"
    )
    F, H, W, _ = ref_u8.shape
    sample_idx = sorted(set(np.linspace(0, F - 1, min(16, F)).round().astype(int).tolist()))

    psnr_ys, psnr_rgbs, ssims = [], [], []
    full_laps, grad_rats, seam128_rats, seam256_rats = [], [], [], []
    chroma_deltas = []
    worst_frame, worst_frame_psnr = sample_idx[0], 999.0
    max_abs_err = 0

    for fi in sample_idx:
        rf, cf = ref_u8[fi], cand_u8[fi]
        diff_rgb = rf.astype(np.float32) - cf.astype(np.float32)
        mse_rgb = float(np.mean(diff_rgb * diff_rgb))
        max_abs_err = max(max_abs_err, int(np.max(np.abs(diff_rgb))))
        psnr_rgbs.append(99.0 if mse_rgb < 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / mse_rgb)))

        yr, cbr, crr = rgb_to_ycbcr(rf)
        yc, cbc, crc = rgb_to_ycbcr(cf)
        mse_y = float(np.mean((yr - yc) ** 2))
        py = 99.0 if mse_y < 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / mse_y))
        psnr_ys.append(py)
        if py < worst_frame_psnr:
            worst_frame_psnr, worst_frame = py, fi
        ssims.append(_ssim_y(yr, yc))

        lr, lc = _laplacian_var(yr), _laplacian_var(yc)
        full_laps.append(lc / max(lr, 1e-6))
        gr, gc = _sobel_energy(yr), _sobel_energy(yc)
        grad_rats.append(gc / max(gr, 1e-6))

        sr128, sc128 = window_seam_score(yr, 128), window_seam_score(yc, 128)
        sr256, sc256 = window_seam_score(yr, 256), window_seam_score(yc, 256)
        seam128_rats.append(sc128 / max(sr128, 1e-6))
        seam256_rats.append(sc256 / max(sr256, 1e-6))

        cd = np.sqrt((cbr - cbc) ** 2 + (crr - crc) ** 2)
        chroma_deltas.append(float(np.percentile(cd, 99)))

    # Detail crop & worst-diff crop on worst frame (native 1:1 384x384)
    yr_w, _, _ = rgb_to_ycbcr(ref_u8[worst_frame])
    yc_w, _, _ = rgb_to_ycbcr(cand_u8[worst_frame])
    dy, dx = _find_detail_crop(yr_w, crop=384, step=96)
    crop = 384
    crop_lap_r = _laplacian_var(yr_w[dy : dy + crop, dx : dx + crop])
    crop_lap_c = _laplacian_var(yc_w[dy : dy + crop, dx : dx + crop])
    crop_lapvar_ratio = float(crop_lap_c / max(crop_lap_r, 1e-6))
    wy, wx, worst_patch_rmse = _find_worst_diff_crop(ref_u8[worst_frame], cand_u8[worst_frame], crop=384, step=96)

    # Temporal flicker & motion RMSE across 32 consecutive frame pairs (including native 17-frame block boundaries!)
    t_pairs = sorted(set(
        [15, 16, 17, 32, 33, 34, 49, 50, 51, 66, 67, 68, 83, 84, 85, 100, 101, 102]
        + list(range(0, F - 1, max(1, (F - 1) // 24)))
    ))
    t_pairs = [i for i in t_pairs if 0 <= i < F - 1]
    ref_tdiffs, cand_tdiffs, err_tdiffs = [], [], []
    peak_motion_f, peak_motion_val = 0, -1.0
    for fi in t_pairs:
        dr = ref_u8[fi + 1].astype(np.float32) - ref_u8[fi].astype(np.float32)
        dc = cand_u8[fi + 1].astype(np.float32) - cand_u8[fi].astype(np.float32)
        rm = float(np.sqrt(np.mean(dr * dr)))
        cm = float(np.sqrt(np.mean(dc * dc)))
        em = float(np.sqrt(np.mean((dr - dc) ** 2)))
        ref_tdiffs.append(rm)
        cand_tdiffs.append(cm)
        err_tdiffs.append(em)
        if rm > peak_motion_val:
            peak_motion_val, peak_motion_f = rm, fi

    flicker_ratio = float(np.mean(cand_tdiffs) / max(float(np.mean(ref_tdiffs)), 1e-6))
    temporal_diff_rmse = float(np.mean(err_tdiffs))

    metrics: dict[str, Any] = {
        "frames": int(F),
        "resolution": f"{W}x{H}",
        "psnr_y_mean": round(float(np.mean(psnr_ys)), 3),
        "psnr_y_min": round(float(np.min(psnr_ys)), 3),
        "psnr_rgb_mean": round(float(np.mean(psnr_rgbs)), 3),
        "ssim_y_mean": round(float(np.mean(ssims)), 5),
        "crop_lapvar_ratio": round(crop_lapvar_ratio, 4),
        "full_lapvar_ratio": round(float(np.mean(full_laps)), 4),
        "min_full_lapvar_ratio": round(float(np.min(full_laps)), 4),
        "grad_energy_ratio": round(float(np.mean(grad_rats)), 4),
        "window_seam128_ratio": round(float(np.max(seam128_rats)), 4),
        "window_seam256_ratio": round(float(np.max(seam256_rats)), 4),
        "flicker_ratio": round(flicker_ratio, 4),
        "temporal_diff_rmse": round(temporal_diff_rmse, 4),
        "chroma_p99_delta": round(float(np.max(chroma_deltas)), 3),
        "max_abs_err": int(max_abs_err),
        "worst_patch_rmse": round(worst_patch_rmse, 3),
        "worst_frame": int(worst_frame),
        "peak_motion_frame": int(peak_motion_f),
        "detail_crop_yx": [int(dy), int(dx)],
        "worst_crop_yx": [int(wy), int(wx)],
    }

    if sheet_path is not None:
        _save_contact_sheet(
            ref_u8, cand_u8, sheet_path,
            worst_frame=worst_frame,
            peak_motion_f=peak_motion_f,
            detail_yx=(dy, dx),
            worst_yx=(wy, wx),
            header=(
                f"{title} | f={worst_frame} | Y-PSNR={metrics['psnr_y_mean']:.2f}dB (min {metrics['psnr_y_min']:.2f}) "
                f"SSIM={metrics['ssim_y_mean']:.4f} | cropLap={metrics['crop_lapvar_ratio']:.3f} "
                f"grad={metrics['grad_energy_ratio']:.3f} seam128={metrics['window_seam128_ratio']:.3f} "
                f"flk={metrics['flicker_ratio']:.3f} chroma99={metrics['chroma_p99_delta']:.2f}"
            ),
        )
    return metrics


def _save_contact_sheet(
    ref_u8: np.ndarray,
    cand_u8: np.ndarray,
    out_path: Path,
    *,
    worst_frame: int,
    peak_motion_f: int,
    detail_yx: tuple[int, int],
    worst_yx: tuple[int, int],
    header: str,
) -> None:
    from PIL import Image, ImageDraw

    F, H, W, _ = ref_u8.shape
    pad, hdr_h = 12, 34
    # Row 1: 3 full-frame previews (640x360): Ref, Cand, 8x AbsDiff
    fw, fh = 640, 360
    # Row 2: 4 native 1:1 384x384 crops: Detail Ref/Cand + WorstDiff Ref/Cand
    cw = 384
    # Row 3 & 4: 5 consecutive frames at peak motion (320x320 native 1:1 around worst_yx)
    tw = 320
    canvas_w = max(3 * fw + 4 * pad, 4 * cw + 5 * pad, 5 * tw + 6 * pad)
    canvas_h = hdr_h + (fh + 26) + (cw + 26) + 2 * (tw + 26) + 4 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), header, fill=(235, 240, 248))

    rf = ref_u8[worst_frame]
    cf = cand_u8[worst_frame]
    diff8 = np.clip(np.abs(rf.astype(np.int16) - cf.astype(np.int16)) * 8, 0, 255).astype(np.uint8)

    y0 = hdr_h + pad
    for i, (arr, lbl) in enumerate([(rf, f"Ref Fast-H3 VAE v2 (f={worst_frame})"), (cf, f"Candidate (f={worst_frame})"), (diff8, "8x AbsDiff (Full)")]):
        im = Image.fromarray(arr).resize((fw, fh), Image.BILINEAR)
        x = pad + i * (fw + pad)
        draw.text((x, y0), lbl, fill=(195, 205, 220))
        canvas.paste(im, (x, y0 + 18))

    y1 = y0 + fh + 26 + pad
    dy, dx = detail_yx
    wy, wx = worst_yx
    crops = [
        (rf[dy : dy + cw, dx : dx + cw], f"1:1 Detail REF ({dy},{dx})"),
        (cf[dy : dy + cw, dx : dx + cw], f"1:1 Detail CAND ({dy},{dx})"),
        (rf[wy : wy + cw, wx : wx + cw], f"1:1 WorstDiff REF ({wy},{wx})"),
        (cf[wy : wy + cw, wx : wx + cw], f"1:1 WorstDiff CAND ({wy},{wx})"),
    ]
    for i, (arr, lbl) in enumerate(crops):
        x = pad + i * (cw + pad)
        draw.text((x, y1), lbl, fill=(195, 205, 220))
        canvas.paste(Image.fromarray(arr), (x, y1 + 18))

    # 5-frame consecutive native 1:1 temporal strip centered on worst_yx (clamped)
    t0 = max(0, min(peak_motion_f, F - 5))
    ty = max(0, min(wy + (cw - tw) // 2, H - tw))
    tx = max(0, min(wx + (cw - tw) // 2, W - tw))
    y2 = y1 + cw + 26 + pad
    y3 = y2 + tw + 26 + pad
    for k in range(5):
        fi = t0 + k
        x = pad + k * (tw + pad)
        draw.text((x, y2), f"REF f={fi} (1:1)", fill=(160, 220, 180))
        canvas.paste(Image.fromarray(ref_u8[fi, ty : ty + tw, tx : tx + tw]), (x, y2 + 18))
        draw.text((x, y3), f"CAND f={fi} (1:1)", fill=(250, 200, 140))
        canvas.paste(Image.fromarray(cand_u8[fi, ty : ty + tw, tx : tx + tw]), (x, y3 + 18))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

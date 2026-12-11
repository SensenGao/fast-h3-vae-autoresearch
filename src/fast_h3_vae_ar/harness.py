"""FROZEN benchmark harness for Fast-H3 VAE v2 AutoResearch (Strictly 1x NVIDIA GB200).

Enforces exact drop-in contract:
  input  : normalized latent z (24, 37, 90, 160) on GPU (exact post-DiT Open-H3-IC 2K latent)
  output : decoded RGB uint8 frames (real_frames, 1440, 2560, 3) on GPU
Primary baseline (1.00x): official Fast-H3 VAE v2 (`fast_h3_vae_v2_24l.safetensors`) via
`ref2va_ic.fast_vae.FastVAE(engine="fast")` (`NonCausalFast3`, CUDA-graphed BF16).
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import json
import pkgutil
import statistics
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .paths import (
    BASE_MODEL_DIR,
    FAST_VAE_WEIGHTS,
    OFFICIAL_FASTVAE_SHA256,
    TARGET_LATENT_SHAPE,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
    split_clip_ids,
    split_latent_root,
)
from .visual_eval import evaluate_decoded_frames


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_clip_latent(split: str, cid: str) -> tuple[torch.Tensor, int]:
    """Load exact frozen post-DiT 2K latent (24, 37, 90, 160) and clip frame count (123 real / 121 h3)."""
    root = split_latent_root(split)
    p = root / cid / "output.pt"
    z = torch.load(p, map_location="cpu", weights_only=False)
    assert tuple(z.shape) == TARGET_LATENT_SHAPE, f"{cid}: unexpected shape {tuple(z.shape)}"
    mpath = root / cid / "measurement.json"
    real_frames = 123 if cid.startswith("real_") else 121
    if mpath.exists():
        try:
            meta = json.loads(mpath.read_text())
            real_frames = int(meta.get("frames", real_frames))
        except Exception:
            pass
    return z, real_frames


class VAEDecoderMethod(ABC):
    """Base contract for every Fast-H3 VAE v2 acceleration method."""

    name: str = ""
    description: str = ""
    tier: str = "explore"  # baseline | ref | tier_s | tier_a | tier_b | explore

    @abstractmethod
    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        """Load weights & build GPU engine (warmed outside clip decode timing)."""

    @abstractmethod
    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        """Decode (24, 37, 90, 160) GPU latent -> (real_frames, 1440, 2560, 3) uint8 GPU tensor."""

    def teardown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def discover_methods() -> dict[str, type[VAEDecoderMethod]]:
    import fast_h3_vae_ar.methods as pkg

    found: dict[str, type[VAEDecoderMethod]] = {}
    for modinfo in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda x: x.name):
        if modinfo.name.startswith("_"):
            continue
        mod = importlib.import_module(f"fast_h3_vae_ar.methods.{modinfo.name}")
        for name, cls in getattr(mod, "METHODS", {}).items():
            assert name not in found, f"Duplicate VAE method name: {name}"
            found[name] = cls
    return found


def benchmark_method_uncontended(
    method_name: str,
    split: str = "dev4",
    *,
    warmup_iters: int = 2,
    timed_iters: int = 3,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure pure uncontended 1x-GPU decode_frames latency across a split."""
    ms = discover_methods()
    inst = ms[method_name]()
    t_setup0 = time.perf_counter()
    setup_meta = inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device=device)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_setup0

    cids = split_clip_ids(split)
    z0, rf0 = load_clip_latent(split, cids[0])
    z0_g = z0.to(device, non_blocking=False)
    for _ in range(warmup_iters):
        out0 = inst.decode_frames(z0_g, rf0)
        assert tuple(out0.shape) == (rf0, 1440, 2560, 3) and out0.dtype == torch.uint8
    torch.cuda.synchronize()
    del z0_g, out0

    clip_stats: dict[str, Any] = {}
    all_meds: list[float] = []
    peak_gibs: list[float] = []
    for cid in cids:
        z, rf = load_clip_latent(split, cid)
        z_g = z.to(device, non_blocking=False)
        torch.cuda.reset_peak_memory_stats()
        times_s = []
        for _ in range(timed_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = inst.decode_frames(z_g, rf)
            torch.cuda.synchronize()
            times_s.append(time.perf_counter() - t0)
            assert tuple(out.shape) == (rf, 1440, 2560, 3) and out.dtype == torch.uint8
        pk = torch.cuda.max_memory_allocated() / (1 << 30)
        med = statistics.median(times_s)
        clip_stats[cid] = {
            "med_s": round(med, 5),
            "min_s": round(min(times_s), 5),
            "times_s": [round(x, 5) for x in times_s],
            "peak_gib": round(pk, 2),
        }
        all_meds.append(med)
        peak_gibs.append(pk)
        del z_g, out

    inst.teardown()
    del inst
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "method": method_name,
        "split": split,
        "gpu": torch.cuda.get_device_name(0),
        "setup_s": round(setup_s, 3),
        "setup_meta": setup_meta,
        "mean_s": round(statistics.mean(all_meds), 5),
        "med_s": round(statistics.median(all_meds), 5),
        "min_s": round(min(all_meds), 5),
        "max_peak_gib": round(max(peak_gibs), 2),
        "clips": clip_stats,
    }


def evaluate_method_full(
    method_name: str,
    split: str = "dev12",
    *,
    out_root: Path | None = None,
    ref_cache_root: Path | None = None,
    save_sheets_for: set[str] | None = None,
    timed_iters: int = 3,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run full latency + pixel/visual evaluation against official BF16 Fast-H3 VAE v2."""
    out_dir = (out_root or (VAE_EXP_ROOT / "results" / split)) / method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = (ref_cache_root or (VAE_EXP_ROOT / "ref_frames" / split))
    ref_dir.mkdir(parents=True, exist_ok=True)

    ms = discover_methods()
    cids = split_clip_ids(split)

    # Ensure official BF16 Fast-H3 VAE v2 reference frames exist (computed once per split)
    missing_refs = [cid for cid in cids if not (ref_dir / f"{cid}.npy").exists()]
    if missing_refs:
        ref_inst = ms["official_fast_h3_vae_v2"]()
        ref_inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device=device)
        z0, rf0 = load_clip_latent(split, missing_refs[0])
        _ = ref_inst.decode_frames(z0.to(device), rf0)
        torch.cuda.synchronize()
        for cid in missing_refs:
            z, rf = load_clip_latent(split, cid)
            out_r = ref_inst.decode_frames(z.to(device), rf).cpu().numpy()
            np.save(ref_dir / f"{cid}.npy", out_r)
            del out_r
        ref_inst.teardown()
        del ref_inst
        gc.collect()
        torch.cuda.empty_cache()

    inst = ms[method_name]()
    t_s0 = time.perf_counter()
    setup_meta = inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device=device)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_s0

    # Warmup on first clip
    z0, rf0 = load_clip_latent(split, cids[0])
    z0_g = z0.to(device)
    for _ in range(2):
        _ = inst.decode_frames(z0_g, rf0)
    torch.cuda.synchronize()
    del z0_g

    per_clip: dict[str, Any] = {}
    for cid in cids:
        z, rf = load_clip_latent(split, cid)
        z_g = z.to(device)
        torch.cuda.reset_peak_memory_stats()
        times_s = []
        cand_gpu = None
        for _ in range(timed_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cand_gpu = inst.decode_frames(z_g, rf)
            torch.cuda.synchronize()
            times_s.append(time.perf_counter() - t0)
        pk = torch.cuda.max_memory_allocated() / (1 << 30)
        cand_u8 = cand_gpu.cpu().numpy()
        del z_g, cand_gpu

        ref_u8 = np.load(ref_dir / f"{cid}.npy")
        do_sheet = (save_sheets_for is None) or (cid in save_sheets_for)
        sp = (out_dir / f"{cid}_sheet.png") if do_sheet else None
        vis = evaluate_decoded_frames(ref_u8, cand_u8, sheet_path=sp, title=f"{method_name} vs official_v2 | {cid}")
        per_clip[cid] = {
            "domain": "real" if cid.startswith("real_") else "h3_generated",
            "decode_med_s": round(statistics.median(times_s), 5),
            "decode_min_s": round(min(times_s), 5),
            "peak_gib": round(pk, 2),
            "sha256": sha256_array(cand_u8),
            "visual": vis,
        }
        del ref_u8, cand_u8

    inst.teardown()
    del inst
    gc.collect()
    torch.cuda.empty_cache()

    meds = [v["decode_med_s"] for v in per_clip.values()]
    vis_list = [v["visual"] for v in per_clip.values()]
    summary = {
        "method": method_name,
        "split": split,
        "gpu": torch.cuda.get_device_name(0),
        "single_gpu_only": True,
        "weights_sha256_expected": OFFICIAL_FASTVAE_SHA256,
        "setup_s": round(setup_s, 3),
        "setup_meta": setup_meta,
        "n_clips": len(cids),
        "decode_mean_s": round(statistics.mean(meds), 5),
        "decode_med_s": round(statistics.median(meds), 5),
        "max_peak_gib": round(max(v["peak_gib"] for v in per_clip.values()), 2),
        "psnr_y_med": round(statistics.median(v["psnr_y_mean"] for v in vis_list), 3),
        "psnr_y_min": round(min(v["psnr_y_min"] for v in vis_list), 3),
        "psnr_rgb_med": round(statistics.median(v["psnr_rgb_mean"] for v in vis_list), 3),
        "ssim_y_med": round(statistics.median(v["ssim_y_mean"] for v in vis_list), 5),
        "crop_lapvar_min": round(min(v["crop_lapvar_ratio"] for v in vis_list), 4),
        "crop_lapvar_med": round(statistics.median(v["crop_lapvar_ratio"] for v in vis_list), 4),
        "grad_ratio_min": round(min(v["grad_energy_ratio"] for v in vis_list), 4),
        "seam128_max": round(max(v["window_seam128_ratio"] for v in vis_list), 4),
        "seam256_max": round(max(v["window_seam256_ratio"] for v in vis_list), 4),
        "flicker_max": round(max(v["flicker_ratio"] for v in vis_list), 4),
        "chroma_p99_max": round(max(v["chroma_p99_delta"] for v in vis_list), 3),
        "worst_patch_rmse_max": round(max(v["worst_patch_rmse"] for v in vis_list), 3),
        "clips": per_clip,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary

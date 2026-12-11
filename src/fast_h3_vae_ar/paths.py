"""Canonical paths for Fast-H3 VAE v2 AutoResearch (HSG 1x NVIDIA GB200)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

HSG_TASKS = Path(os.environ.get(
    "H3_KEF_TASKS",
    "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/haozhel/senseng/H3-Refiner/tasks/h3-ic-3step-phase3-hsg",
))
H3_EXP_ROOT = Path(os.environ.get("H3_EXP_ROOT", str(HSG_TASKS / "h3-ic-3step-neon-20261209")))
VAE_EXP_ROOT = Path(os.environ.get("VAE_EXP_ROOT", str(HSG_TASKS / "fast-h3-vae-neon-20261211")))

STEP8000_ROOT = HSG_TASKS / "ic-frontier-step8000-20261203"
STEP6000_ROOT = HSG_TASKS / "ic-attention-kef-20261130"
LEGACY_BASE_ROOT = HSG_TASKS / "ic-attention-kef-20261129"

WEIGHTS_DIR = STEP8000_ROOT / "weights"
FAST_VAE_WEIGHTS = WEIGHTS_DIR / "vae_fast" / "fast_h3_vae_v2_24l.safetensors"
BASE_MODEL_DIR = WEIGHTS_DIR / "base_model"
SOL2_ROOT = Path(os.environ.get("H3_SOL2_ROOT", str(H3_EXP_ROOT / "third_party" / "sol_attn2_v2")))

TARGET_LATENT_SHAPE = (24, 37, 90, 160)
TARGET_VIDEO_HW = (1440, 2560)
OFFICIAL_FASTVAE_SHA256 = "b7527bf0dbac4b4ffc37e106478e5caabc96894f29cd1ebfe38cea0b44982eb0"

DEV4_IDS = ["real_dev01", "h3_dev01", "h3_dev02", "real_dev02"]
DEV12_IDS = [f"real_dev0{i}" for i in range(1, 7)] + [f"h3_dev0{i}" for i in range(1, 7)]


def split_latent_root(split: str) -> Path:
    if split in ("dev4", "dev12"):
        return H3_EXP_ROOT / "results" / "gb200_dev12" / "baseline_p2"
    if split == "sealed_v1":
        return H3_EXP_ROOT / "results" / "gb200_sealed_v1" / "baseline_p2"
    if split == "sealed_v2":
        return H3_EXP_ROOT / "results" / "gb200_sealed_v2" / "baseline_p2"
    raise ValueError(f"Unknown split: {split}")


def split_clip_ids(split: str) -> list[str]:
    if split == "dev4":
        return list(DEV4_IDS)
    if split == "dev12":
        return list(DEV12_IDS)
    if split == "sealed_v1":
        return [f"real_ho0{i}" for i in range(1, 7)] + [f"h3_ho0{i}" for i in range(1, 7)]
    if split == "sealed_v2":
        return [f"real_ho2_0{i}" for i in range(1, 7)] + [f"h3_ho2_0{i}" for i in range(1, 7)]
    raise ValueError(f"Unknown split: {split}")


def ensure_upstream_imports() -> None:
    """Add read-only upstream directories for ref2va_ic, h3_3step, and Sol-Attention-V2."""
    candidates = [
        STEP6000_ROOT / "code",
        LEGACY_BASE_ROOT / "code",
        H3_EXP_ROOT / "repo" / "src",
        SOL2_ROOT,
    ]
    for p in candidates:
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)

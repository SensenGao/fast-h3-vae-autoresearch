"""Wave 1 Parallel Neon 100x Fast-H3 VAE v2 Sweep (1x NVIDIA GB200, uncontended dev4 + full dev12).

Evaluates all 10 Wave-1 Neon spikes cleanly against official Fast-H3 VAE v2 (`1.5769 s`, 1.00x),
saving 1:1 native 2K contact sheets on representative hard clips (`real_dev01`, `real_dev05`,
`h3_dev01`, `h3_dev06`) for direct visual inspection!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from fast_h3_vae_ar.harness import evaluate_method_full
from fast_h3_vae_ar.paths import VAE_EXP_ROOT

ALL_W1_ARMS = [
    "w1_s0_fused_head_bf16res_glob8",
    "w1_s1_fused_nvfp4_b1_21_bf16attn",
    "w1_s2_fused_nvfp4_b1_21_fp8attn",
    "w1_s3_fused_nvfp4_all24_fp8attn24",
    "w1_ffn_shrink_6144_fp8attn",
    "w1_ffn_shrink_4096_fp8attn",
    "w1_ffn_shrink_adapt3k_fp8attn",
    "w1_tierA_skip4_b17a_ffn4096",
    "w1_tierB_skip8_b17a_ffn4096",
    "w1_tierB_extreme_a14_f16_frame",
]

HARD4_SHEETS = {"real_dev01", "real_dev05", "h3_dev01", "h3_dev06"}
BASE_MED_S = 1.5769


def main() -> None:
    arms = sys.argv[1:] if len(sys.argv) > 1 else ALL_W1_ARMS
    split = "dev12"
    rows = {}
    for name in arms:
        print(f"\n>>> Evaluating {name} on {split} (1x GB200)...", flush=True)
        res = evaluate_method_full(
            name, split=split, save_sheets_for=HARD4_SHEETS, timed_iters=3,
        )
        spd = BASE_MED_S / res["decode_med_s"]
        row = {k: v for k, v in res.items() if k != "clips"}
        row["speedup_vs_official_v2"] = round(spd, 3)
        rows[name] = row
        print(
            f"  [W1] {name:36s}: med={res['decode_med_s']:.4f}s ({spd:5.2f}x) | "
            f"PSNR={res['psnr_y_med']:5.2f}dB (min {res['psnr_y_min']:5.2f}) SSIM={res['ssim_y_med']:.4f} "
            f"cLap={res['crop_lapvar_min']:.3f} grad={res['grad_ratio_min']:.3f} "
            f"seam128={res['seam128_max']:.3f} flk={res['flicker_max']:.3f} "
            f"chroma99={res['chroma_p99_max']:.2f} peak={res['max_peak_gib']:.1f}G",
            flush=True,
        )

    out_p = VAE_EXP_ROOT / "profiles" / f"wave1_sweep_{'_'.join(arms[:1])}_{len(arms)}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "base_med_s": BASE_MED_S, "arms": rows}, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

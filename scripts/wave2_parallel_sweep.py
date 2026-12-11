#!/usr/bin/env python3
"""Wave 2 parallel single-GPU sweep runner (1x GB200 per independent method)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import evaluate_method_full  # noqa: E402
from fast_h3_vae_ar.paths import VAE_EXP_ROOT  # noqa: E402

HARD4_SHEETS = {"real_dev01", "real_dev05", "h3_dev01", "h3_dev06"}
BASE_MED_S = 1.5769


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--split", default="dev12", choices=["dev4", "dev12"])
    ap.add_argument("--timed-iters", type=int, default=3)
    args = ap.parse_args()

    rows = {}
    for mname in args.methods:
        print(f"\n>>> [W2] Evaluating {mname} on {args.split} (1x GB200)...", flush=True)
        res = evaluate_method_full(
            mname, split=args.split, save_sheets_for=HARD4_SHEETS, timed_iters=args.timed_iters,
        )
        spd = BASE_MED_S / res["decode_med_s"]
        row = {k: v for k, v in res.items() if k != "clips"}
        row["speedup_vs_official_v2"] = round(spd, 3)
        rows[mname] = row
        print(
            "  [W2] %-32s: med=%.4fs (%5.2fx) | PSNR=%5.2fdB (min %5.2f) SSIM=%.4f cLapMn=%.3f s128Mx=%.3f flkMx=%.3f c99Mx=%5.2f peak=%4.1fG"
            % (
                mname, res["decode_med_s"], spd, res["psnr_y_med"], res["psnr_y_min"],
                res["ssim_y_med"], res["crop_lapvar_min"], res["seam128_max"],
                res["flicker_max"], res["chroma_p99_max"], res["max_peak_gib"],
            ),
            flush=True,
        )

    out_p = VAE_EXP_ROOT / "profiles" / f"wave2_sweep_{args.methods[0]}_{len(args.methods)}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "base_med_s": BASE_MED_S, "arms": rows}, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

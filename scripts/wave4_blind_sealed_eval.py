#!/usr/bin/env python3
"""Wave 4: Strictly-Once Dual Blind Sealed Evaluation (12 sealed_v1 + 12 sealed_v2 = 24 Unseen 2K Clips).

Evaluates our frozen commit (`tag: vae-champions-frozen`) strictly ONCE with ZERO post-sealed tuning:
  - Baseline: `official_fast_h3_vae_v2` (1.00x, saves official RGB reference volumes on Lustre!)
  - Prior Ref: `ref_fastvae7c_nvfp4` (Phase-3 FastVAE7C reference)
  - Frozen Champions:
      1. `w3_s1_pure_zeroskip_b23fp8`      (Tier-S0 Pure Zero-Pruning Systems Anchor)
      2. `w3c_s_outer5_2k_clean`           (Tier-S Lossless Champion)
      3. `w3c_a_all6k_o5_2k_wo`            (Tier-A Crisp Precision Champion)
      4. `w3_a2_cascade_all4k_o5_2k`       (Tier-B NEON 3x Champion)
      5. `w3c_b_all4k_o5_2k_skip4a`        (Tier-B+ Sub-0.5s Hyper-Speed Frontier)

Saves ALL 12/12 1:1 native 2K contact sheets on `sealed_v2` (and 4 representative hard sheets on `sealed_v1`)
for direct visual inspection via `read_file`!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import evaluate_method_full  # noqa: E402
from fast_h3_vae_ar.paths import VAE_EXP_ROOT, split_clip_ids  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["sealed_v1", "sealed_v2"])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--save-all-sheets", action="store_true")
    ap.add_argument("--timed-iters", type=int, default=3)
    args = ap.parse_args()

    all_cids = split_clip_ids(args.split)
    if args.save_all_sheets:
        sheet_set = set(all_cids)
    else:
        sheet_set = {all_cids[0], all_cids[4], all_cids[6], all_cids[11]}

    rows = {}
    for mname in args.methods:
        print(f"\n>>> [SEALED:{args.split}] Evaluating {mname} (1x GB200, strictly once)...", flush=True)
        save_for = set() if mname == "official_fast_h3_vae_v2" else sheet_set
        res = evaluate_method_full(
            mname, split=args.split, save_sheets_for=save_for, timed_iters=args.timed_iters,
        )
        rows[mname] = {k: v for k, v in res.items() if k != "clips"}
        print(
            "  [SEALED:%s] %-32s: med=%.4fs | PSNR=%5.2fdB (min=%5.2f) SSIM=%.4f cLapMn=%.3f cLapMd=%.3f s128Mx=%.3f flkMx=%.3f c99Mx=%5.2f peak=%4.1fG"
            % (
                args.split, mname, res["decode_med_s"], res["psnr_y_med"], res["psnr_y_min"],
                res["ssim_y_med"], res["crop_lapvar_min"], res["crop_lapvar_med"],
                res["seam128_max"], res["flicker_max"], res["chroma_p99_max"], res["max_peak_gib"],
            ),
            flush=True,
        )

    out_p = VAE_EXP_ROOT / "profiles" / f"sealed_{args.split}_{args.methods[0]}_{len(args.methods)}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"split": args.split, "gpu": torch.cuda.get_device_name(0), "arms": rows}, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

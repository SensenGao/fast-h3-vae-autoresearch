#!/usr/bin/env python3
"""Wave 3: Strictly dev4-only Cascade-Ridge solver + Parallel dev12 Champion Sweep (1x GB200).

Also explicitly reports `unseen8` (`dev12 \\ dev4`) PSNR & cLap alongside full `dev12` to verify
ZERO overfitting to the 4 calibration clips!
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import evaluate_method_full  # noqa: E402
from fast_h3_vae_ar.methods._cascade_ridge import (  # noqa: E402
    capture_dev4_teacher_trajectories,
    solve_cascade_ridge_profile,
)
from fast_h3_vae_ar.methods.wave3_cascade_champions import CASCADE_PROFILE_SPECS  # noqa: E402
from fast_h3_vae_ar.paths import (  # noqa: E402
    BASE_MODEL_DIR,
    DEV4_IDS,
    FAST_VAE_WEIGHTS,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
)

HARD4_SHEETS = {"real_dev01", "real_dev05", "h3_dev01", "h3_dev06"}
BASE_MED_S = 1.5769


def solve_profiles(names: list[str]) -> None:
    ensure_upstream_imports()
    from ref2va_ic.fast_vae import FastVAE

    out_dir = VAE_EXP_ROOT / "profiles" / "cascade_ridge"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out_dir / f"{n}.pt").exists()]
    if not todo:
        print(f"All requested Cascade-Ridge profiles already cached: {names}", flush=True)
        return

    calib = torch.load(VAE_EXP_ROOT / "profiles" / "wave2_dev4_calib.pt", map_location="cpu")
    swiglu_imp = calib["swiglu_imp"]
    vae = FastVAE(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, engine="ref", device="cuda")
    print(f"[Wave3-Solve] Capturing dev4 teacher trajectories once for {len(todo)} profiles...", flush=True)
    teacher = capture_dev4_teacher_trajectories(vae.model, device="cuda")

    summary = {}
    for pname in todo:
        spec = CASCADE_PROFILE_SPECS[pname]
        data = solve_cascade_ridge_profile(
            vae.model,
            teacher,
            swiglu_imp,
            ffn_widths=spec["ffn_widths"],
            skip_whole=spec.get("skip_whole", ()),
            skip_attn=spec.get("skip_attn", ()),
            kv_stride_layers=spec.get("kv_stride_layers", ()),
            refit_wo=spec.get("refit_wo", True),
            refit_only_pruned=spec.get("refit_only_pruned", False),
            label=pname,
        )
        torch.save(data, out_dir / f"{pname}.pt")
        summary[pname] = {
            "elapsed_s": data["elapsed_s"],
            "final_x_rel_rmse": data["final_x_rel_rmse"],
        }
    (out_dir / f"solve_summary_{todo[0]}_{len(todo)}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {len(todo)} Cascade-Ridge profiles to {out_dir}", flush=True)


def eval_methods(names: list[str], split: str = "dev12", timed_iters: int = 3) -> None:
    dev4_set = set(DEV4_IDS)
    rows = {}
    for mname in names:
        print(f"\n>>> [W3] Evaluating {mname} on {split} (1x GB200)...", flush=True)
        res = evaluate_method_full(
            mname, split=split, save_sheets_for=HARD4_SHEETS, timed_iters=timed_iters,
        )
        spd = BASE_MED_S / res["decode_med_s"]
        # Explicitly compute unseen-8 (dev12 \ dev4) vs dev4 generalization check!
        unseen_psnr = [v["visual"]["psnr_y_mean"] for k, v in res["clips"].items() if k not in dev4_set]
        seen_psnr = [v["visual"]["psnr_y_mean"] for k, v in res["clips"].items() if k in dev4_set]
        u_med = statistics.median(unseen_psnr) if unseen_psnr else 0.0
        s_med = statistics.median(seen_psnr) if seen_psnr else 0.0
        row = {k: v for k, v in res.items() if k != "clips"}
        row["speedup_vs_official_v2"] = round(spd, 3)
        row["dev4_psnr_med"] = round(s_med, 3)
        row["unseen8_psnr_med"] = round(u_med, 3)
        rows[mname] = row
        print(
            "  [W3] %-32s: med=%.4fs (%5.2fx) | PSNR=%5.2fdB (dev4=%5.2f unseen8=%5.2f min=%5.2f) SSIM=%.4f cLapMn=%.3f s128Mx=%.3f flkMx=%.3f peak=%4.1fG"
            % (
                mname, res["decode_med_s"], spd, res["psnr_y_med"], s_med, u_med, res["psnr_y_min"],
                res["ssim_y_med"], res["crop_lapvar_min"], res["seam128_max"],
                res["flicker_max"], res["max_peak_gib"],
            ),
            flush=True,
        )

    out_p = VAE_EXP_ROOT / "profiles" / f"wave3_sweep_{names[0]}_{len(names)}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "base_med_s": BASE_MED_S, "arms": rows}, indent=2))
    print(f"Saved {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["solve", "eval"], required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--split", default="dev12")
    ap.add_argument("--timed-iters", type=int, default=3)
    args = ap.parse_args()
    if args.mode == "solve":
        solve_profiles(args.names)
    else:
        eval_methods(args.names, split=args.split, timed_iters=args.timed_iters)


if __name__ == "__main__":
    main()

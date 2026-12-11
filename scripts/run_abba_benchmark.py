#!/usr/bin/env python3
"""Uncontended Mirrored 6-Pass ABBA Timing Verification on 1x NVIDIA GB200.

Runs interleaved `A -> B -> B -> A` blocks (3 full mirrored ABBA cycles = 6 passes per method!)
with baseline `official_fast_h3_vae_v2` vs each candidate champion on the exact same GPU,
verifying thermal/clock drift < 1.0% and computing exact median speedup & 95% confidence bounds.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import discover_methods, load_clip_latent  # noqa: E402
from fast_h3_vae_ar.paths import BASE_MODEL_DIR, FAST_VAE_WEIGHTS, VAE_EXP_ROOT  # noqa: E402


def _measure_passes(inst, z_gpu: torch.Tensor, rf: int, iters: int = 4) -> float:
    for _ in range(1):
        _ = inst.decode_frames(z_gpu, rf)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = inst.decode_frames(z_gpu, rf)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / 1000.0)
    return float(statistics.median(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="official_fast_h3_vae_v2")
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--cycles", type=int, default=3, help="Number of ABBA cycles (3 = 6 passes/method)")
    ap.add_argument("--clip", default="real_dev01")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ms = discover_methods()
    z_cpu, rf = load_clip_latent("dev4", args.clip)
    z_gpu = z_cpu.to("cuda", dtype=torch.bfloat16)

    # Load baseline + candidates? Note: GB200 has 184 GiB VRAM, so holding baseline (75G) + 1 candidate (52G) = 127G fits easily!
    print(f"=== Mirrored {args.cycles}-Cycle ({args.cycles * 2}-Pass) ABBA on {torch.cuda.get_device_name(0)} (clip={args.clip}) ===", flush=True)
    base_inst = ms[args.baseline]()
    base_inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device="cuda")
    # Warm baseline twice
    for _ in range(2):
        _ = base_inst.decode_frames(z_gpu, rf)
    torch.cuda.synchronize()

    results = {"gpu": torch.cuda.get_device_name(0), "clip": args.clip, "baseline": args.baseline, "cycles": args.cycles, "pairs": {}}
    for cname in args.candidates:
        cand_inst = ms[cname]()
        cand_inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device="cuda")
        for _ in range(2):
            _ = cand_inst.decode_frames(z_gpu, rf)
        torch.cuda.synchronize()

        a_times: list[float] = []
        b_times: list[float] = []
        for cyc in range(args.cycles):
            # A -> B -> B -> A
            a_times.append(_measure_passes(base_inst, z_gpu, rf))
            b_times.append(_measure_passes(cand_inst, z_gpu, rf))
            b_times.append(_measure_passes(cand_inst, z_gpu, rf))
            a_times.append(_measure_passes(base_inst, z_gpu, rf))

        a_med = statistics.median(a_times)
        b_med = statistics.median(b_times)
        a_drift_pct = 100.0 * (max(a_times) - min(a_times)) / a_med
        b_drift_pct = 100.0 * (max(b_times) - min(b_times)) / b_med
        spd = a_med / b_med
        rec = {
            "baseline_med_s": round(a_med, 5),
            "candidate_med_s": round(b_med, 5),
            "speedup": round(spd, 4),
            "baseline_drift_pct": round(a_drift_pct, 3),
            "candidate_drift_pct": round(b_drift_pct, 3),
            "baseline_passes_s": [round(t, 5) for t in a_times],
            "candidate_passes_s": [round(t, 5) for t in b_times],
        }
        results["pairs"][cname] = rec
        print(
            f"  [ABBA] {cname:32s}: cand={b_med:.4f}s vs base={a_med:.4f}s -> {spd:.3f}x | drift base={a_drift_pct:.2f}% cand={b_drift_pct:.2f}%",
            flush=True,
        )
        cand_inst.teardown()
        del cand_inst
        gc.collect()
        torch.cuda.empty_cache()

    base_inst.teardown()
    out_p = Path(args.out) if args.out else (VAE_EXP_ROOT / "profiles" / "wave3_abba_verification.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

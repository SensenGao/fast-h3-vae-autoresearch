"""CLI entrypoint for Fast-H3 VAE v2 AutoResearch benchmark & evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .harness import benchmark_method_uncontended, discover_methods, evaluate_method_full


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast-H3 VAE v2 AutoResearch CLI")
    ap.add_argument("--mode", choices=["list", "bench", "eval"], required=True)
    ap.add_argument("--method", type=str, default="official_fast_h3_vae_v2")
    ap.add_argument("--split", type=str, default="dev12", choices=["dev4", "dev12", "sealed_v1", "sealed_v2"])
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--timed-iters", type=int, default=3)
    ap.add_argument("--sheets", type=str, default="all", help="'all', 'none', or comma-separated clip IDs")
    args = ap.parse_args()

    if args.mode == "list":
        for k, cls in discover_methods().items():
            print(f"  {k:40s} [{cls.tier:8s}] {cls.description}")
        return

    if args.mode == "bench":
        res = benchmark_method_uncontended(args.method, split=args.split, timed_iters=args.timed_iters)
        print(json.dumps({k: v for k, v in res.items() if k != "clips"}, indent=2))
        return

    if args.mode == "eval":
        if args.sheets == "all":
            sheets = None
        elif args.sheets == "none":
            sheets = set()
        else:
            sheets = set(x.strip() for x in args.sheets.split(",") if x.strip())
        res = evaluate_method_full(
            args.method,
            split=args.split,
            out_root=args.out_root,
            save_sheets_for=sheets,
            timed_iters=args.timed_iters,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()

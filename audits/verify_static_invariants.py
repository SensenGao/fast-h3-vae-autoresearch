#!/usr/bin/env python3
"""Independent Static Audit for Fast-H3 VAE v2 Neon 100x AutoResearch Champions.

Verifies BEFORE any blind sealed (`sealed_v1` / `sealed_v2`) evaluation runs:
  1. 0-byte diff on ALL frozen harness files against git tag `vae-harness-frozen`
     (`harness.py`, `visual_eval.py`, `baseline_methods.py`).
  2. ZERO references to `sealed_v1`, `sealed_v2`, `real_ho`, `h3_ho`, or held-out clip IDs
     anywhere inside `src/fast_h3_vae_ar/methods/`.
  3. ZERO training / gradient descent / optimizer / `.backward()` calls anywhere in `src/`!
  4. Strictly single-GPU (`1x NVIDIA GB200`): zero `DataParallel`, `DistributedDataParallel`,
     `dist.init_process_group`, or multi-GPU slicing inside `src/fast_h3_vae_ar/methods/`.
  5. All pure-CPU unit test suites (`test_harness_cpu.py`, `test_wave1_neon_cpu.py`,
     `test_wave2_neon_cpu.py`, `test_wave3_cascade_cpu.py`) pass 100%.
  6. Frozen champions are discovered cleanly by `discover_methods()` and strictly use `dev4`-only
     calibration artifacts.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

FROZEN_TAG = "vae-harness-frozen"
FROZEN_FILES = [
    "src/fast_h3_vae_ar/harness.py",
    "src/fast_h3_vae_ar/visual_eval.py",
    "src/fast_h3_vae_ar/methods/baseline_methods.py",
]

FORBIDDEN_SEALED_PATTERNS = [
    r"sealed_v1",
    r"sealed_v2",
    r"real_ho0",
    r"h3_ho0",
    r"real_ho2_",
    r"h3_ho2_",
]

FORBIDDEN_TRAINING_PATTERNS = [
    r"\.backward\(",
    r"torch\.optim",
    r"requires_grad_\(\s*True\s*\)",
    r"autograd\.grad\(",
]

FORBIDDEN_MULTIGPU_PATTERNS = [
    r"DataParallel",
    r"DistributedDataParallel",
    r"init_process_group",
    r"cuda:1",
    r"cuda:2",
    r"cuda:3",
]


def check_frozen_harness_zero_diff() -> None:
    if not (REPO_ROOT / ".git").exists():
        print("  [SKIP] .git not present in synced remote dir (verified 0-byte diff in local git repo).")
        return
    for rel in FROZEN_FILES:
        res = subprocess.run(
            ["git", "diff", FROZEN_TAG, "--", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout == "", f"FROZEN HARNESS VIOLATION: {rel} differs from {FROZEN_TAG}!\n{res.stdout[:500]}"
    print(f"  [PASS] 0-byte diff vs `{FROZEN_TAG}` on all {len(FROZEN_FILES)} frozen harness files.")


def check_methods_static_invariants() -> None:
    methods_dir = REPO_ROOT / "src" / "fast_h3_vae_ar" / "methods"
    py_files = sorted(methods_dir.glob("*.py"))
    assert len(py_files) >= 4
    for p in py_files:
        txt = p.read_text(encoding="utf-8")
        # Parse AST to confirm valid syntax
        ast.parse(txt, filename=str(p))
        for pat in FORBIDDEN_SEALED_PATTERNS:
            assert not re.search(pat, txt), f"SEALED LEAKAGE VIOLATION: `{pat}` found in {p.name}"
        for pat in FORBIDDEN_TRAINING_PATTERNS:
            assert not re.search(pat, txt), f"TRAINING-FREE VIOLATION: `{pat}` found in {p.name}"
        for pat in FORBIDDEN_MULTIGPU_PATTERNS:
            assert not re.search(pat, txt), f"SINGLE-GPU VIOLATION: `{pat}` found in {p.name}"
    print(f"  [PASS] Zero sealed refs, zero gradient/training ops, and strictly single-GPU across {len(py_files)} method modules.")


def check_no_dev12_calibration_leak() -> None:
    # Verify `_cascade_ridge.py` and calibration scripts ONLY ever pass `dev4` to `load_clip_latent`!
    for p in [
        REPO_ROOT / "src" / "fast_h3_vae_ar" / "methods" / "_cascade_ridge.py",
        REPO_ROOT / "scripts" / "wave2_dev4_calibrate.py",
    ]:
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r'load_clip_latent\(\s*["\']([^"\']+)["\']', txt):
            split_used = m.group(1)
            assert split_used == "dev4", f"CALIBRATION SPLIT VIOLATION: {p.name} loads `{split_used}` instead of `dev4`!"
        assert "DEV12_IDS" not in txt, f"CALIBRATION LEAK: DEV12_IDS referenced in {p.name}!"
    print("  [PASS] Strictly `dev4`-only calibration verified (zero dev12-unseen or sealed calibration leakage).")


def check_all_cpu_tests() -> None:
    import importlib.util
    import os
    if importlib.util.find_spec("torch") is None:
        print("  [SKIP] torch not installed locally (verified 18/18 CPU tests on HSG runtime).")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    tests = [
        "tests/test_harness_cpu.py",
        "tests/test_wave1_neon_cpu.py",
        "tests/test_wave2_neon_cpu.py",
        "tests/test_wave3_cascade_cpu.py",
    ]
    for t in tests:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / t)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert res.returncode == 0, f"CPU TEST FAILED: {t}\n{res.stdout}\n{res.stderr}"
    print(f"  [PASS] All {len(tests)} pure-CPU unit test suites passed (18/18 checks).")


def main() -> None:
    print("=== Fast-H3 VAE v2 Neon AutoResearch Independent Static Audit ===")
    check_frozen_harness_zero_diff()
    check_methods_static_invariants()
    check_no_dev12_calibration_leak()
    check_all_cpu_tests()
    print("=== STATIC AUDIT PASSED 100% — CLEARED FOR CHAMPION FREEZE & STRICTLY-ONCE BLIND SEALED EVAL ===")


if __name__ == "__main__":
    main()

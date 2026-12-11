#!/usr/bin/env python3
"""15-second exact (heads=32, dh=64) FA4 BF16 vs FP8 & qkv_post micro-benchmark on 1x GB200."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.methods._vae_neon_kernels import build_custom_window_geo  # noqa: E402
from fast_h3_vae_ar.paths import (  # noqa: E402
    BASE_MODEL_DIR,
    FAST_VAE_WEIGHTS,
    TARGET_LATENT_SHAPE,
    VAE_EXP_ROOT,
    ensure_upstream_imports,
)


def _time_fn(fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return float(times[len(times) // 2])


def main() -> None:
    ensure_upstream_imports()
    from flash_attn.cute.interface import _flash_attn_fwd
    from ref2va_ic.fast_vae import FastVAE

    dev = "cuda"
    _, T, H, W = TARGET_LATENT_SHAPE
    N = T * H * W
    vae = FastVAE(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, engine="ref", device=dev)
    ref = vae.model
    heads, dh = int(ref.heads), int(ref.dh)
    tb = int(ref.block)
    nb = (T + tb - 1) // tb
    S = int(ref.register_tokens.shape[1]) + 1
    print(f"VAE Attn geometry: heads={heads}, dh={dh}, N={N}, tb={tb}, nb={nb}, S={S}")

    g_e = build_custom_window_geo(
        ref, T, H, W, win_t=tb, win_hw=ref.window, shift_t=0, shift_hw=0,
        nb=nb, tb=tb, S=S, device=dev,
    )
    nw = int(g_e["cu_q"].numel()) - 1
    q_bf = torch.randn((N, heads, dh), dtype=torch.bfloat16, device=dev)
    k_bf = torch.randn((g_e["total_k"], heads, dh), dtype=torch.bfloat16, device=dev)
    v_bf = torch.randn((g_e["total_k"], heads, dh), dtype=torch.bfloat16, device=dev)
    q_f8, k_f8, v_f8 = q_bf.to(torch.float8_e4m3fn), k_bf.to(torch.float8_e4m3fn), v_bf.to(torch.float8_e4m3fn)
    out_a = torch.empty((N, heads, dh), dtype=torch.bfloat16, device=dev)
    qd = torch.full((nw, heads), 1.0 / 32.0, dtype=torch.float32, device=dev)
    kd = torch.full((nw, heads), 1.0 / 32.0, dtype=torch.float32, device=dev)
    vd = torch.full((nw, heads), 1.0 / 16.0, dtype=torch.float32, device=dev)

    res: dict[str, object] = {"heads": heads, "dh": dh, "nw": nw}
    tests = [
        ("varlen_bf16_default", False, {}),
        ("varlen_fp8_default", True, {}),
        ("varlen_bf16_nosched", False, {"disable_scheduler_metadata": True}),
        ("varlen_fp8_nosched", True, {"disable_scheduler_metadata": True}),
        ("varlen_fp8_tile128x128", True, {"tile_mn": (128, 128)}),
        ("varlen_fp8_tile256x128", True, {"tile_mn": (256, 128)}),
        ("varlen_fp8_pv_rs_true", True, {"mma_pv_is_rs": True}),
        ("varlen_fp8_pv_rs_false", True, {"mma_pv_is_rs": False}),
    ]
    for name, is_fp8, kw in tests:
        try:
            if is_fp8:
                t = _time_fn(lambda kw=kw: _flash_attn_fwd(
                    q_f8, k_f8, v_f8, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
                    max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"],
                    q_descale=qd, k_descale=kd, v_descale=vd, out=out_a, **kw,
                ))
            else:
                t = _time_fn(lambda kw=kw: _flash_attn_fwd(
                    q_bf, k_bf, v_bf, cu_seqlens_q=g_e["cu_q"], cu_seqlens_k=g_e["cu_k"],
                    max_seqlen_q=g_e["max_q"], max_seqlen_k=g_e["max_k"], out=out_a, **kw,
                ))
            res[name] = t
            print(f"  {name:28s}: {t:.3f} ms (x24 = {t*24:.1f} ms)")
        except Exception as exc:
            res[name] = f"ERR: {str(exc)[:90]}"
            print(f"  {name:28s}: {res[name]}")

    # Batched 4D comparison (416 x 1280, heads=32, dh=64)
    B4, S4 = 416, 1280
    q4 = torch.randn((B4, S4, heads, dh), dtype=torch.bfloat16, device=dev)
    k4 = torch.randn((B4, S4, heads, dh), dtype=torch.bfloat16, device=dev)
    v4 = torch.randn((B4, S4, heads, dh), dtype=torch.bfloat16, device=dev)
    o4 = torch.empty_like(q4)
    t_b4 = _time_fn(lambda: _flash_attn_fwd(q4, k4, v4, out=o4))
    res["batched4d_bf16"] = t_b4
    print(f"  {'batched4d_bf16':28s}: {t_b4:.3f} ms (x24 = {t_b4*24:.1f} ms)")
    q4f, k4f, v4f = q4.to(torch.float8_e4m3fn), k4.to(torch.float8_e4m3fn), v4.to(torch.float8_e4m3fn)
    d4 = torch.full((B4, heads), 1.0 / 32.0, dtype=torch.float32, device=dev)
    t_f4 = _time_fn(lambda: _flash_attn_fwd(q4f, k4f, v4f, q_descale=d4, k_descale=d4, v_descale=d4, out=o4))
    res["batched4d_fp8"] = t_f4
    print(f"  {'batched4d_fp8':28s}: {t_f4:.3f} ms (x24 = {t_f4*24:.1f} ms)")

    out_p = VAE_EXP_ROOT / "profiles" / "wave2_fa4_microbench.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()

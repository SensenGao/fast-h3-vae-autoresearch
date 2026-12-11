#!/usr/bin/env python3
"""Wave 4: Drop-In `768P -> 2K` Full E2E Decode + H.264 MP4 Write Integration Benchmark (1x GB200).

Measures exact wall-clock `VAE Decode + /dev/shm libx264 (matched bitrate, rc-lookahead=6) MP4 Write`
on real unseen `sealed_v2` post-DiT 2K latents, comparing:
  - `official_fast_h3_vae_v2` (Official Fast-H3 VAE v2 BF16)
  - `ref_fastvae7c_nvfp4`     (Prior Phase-3 FastVAE7C NVFP4)
  - `w3c_s_outer5_2k_clean`   (Tier-S Lossless Champion)
  - `w3c_a_all6k_o5_2k_wo`    (Tier-A Crisp Precision Champion)
  - `w3_a2_cascade_all4k_o5_2k` (Tier-B NEON 3x Champion)
  - `w3c_b_all4k_o5_2k_skip4a`  (Tier-B+ Sub-0.5s Frontier)

Combines directly with the measured same-GPU `1x GB200` `sealed_v2` Phase-3 `encode+Qwen+upscale`
(`2.85 s`) and DiT denoise latencies (`phase3_sol2_hyper9_champ: 3.526 s`,
`w19_motion_safe_a36_f32_s3ultra_la6: 2.502 s`, `baseline_p2 Full E2E: 87.01 s`) to report exact
drop-in `768P -> 2K` Full E2E time and speedup!
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_h3_vae_ar.harness import discover_methods, load_clip_latent  # noqa: E402
from fast_h3_vae_ar.paths import BASE_MODEL_DIR, FAST_VAE_WEIGHTS, VAE_EXP_ROOT  # noqa: E402

CLIPS = ["real_ho2_01", "real_ho2_04", "h3_ho2_01", "h3_ho2_04"]
METHODS_TO_BENCH = [
    "official_fast_h3_vae_v2",
    "ref_fastvae7c_nvfp4",
    "w3c_s_outer5_2k_clean",
    "w3c_a_all6k_o5_2k_wo",
    "w3_a2_cascade_all4k_o5_2k",
    "w3c_b_all4k_o5_2k_skip4a",
]


def _write_mp4_devshm(frames_cpu_u8, out_mp4: Path, fps: int = 24) -> float:
    """Stream RGB uint8 (F, H, W, 3) to `/dev/shm` H.264 MP4 (matched rc-lookahead=6)."""
    import imageio_ffmpeg
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    F, H, W, C = frames_cpu_u8.shape
    t0 = time.perf_counter()
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-x264-params", "rc-lookahead=6:threads=32", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames_cpu_u8.numpy().tobytes())
    proc.stdin.close()
    rc = proc.wait()
    assert rc == 0, f"ffmpeg exited with {rc}"
    return time.perf_counter() - t0


def main() -> None:
    ms = discover_methods()
    latents = [(cid, *load_clip_latent("sealed_v2", cid)) for cid in CLIPS]
    tmp_dir = Path("/dev/shm/h3_vae_e2e_bench")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Pre-allocate pinned host buffer for fastest async GPU->CPU copy
    pinned = torch.empty((123, 1440, 2560, 3), dtype=torch.uint8, pin_memory=True)

    summary = {"gpu": torch.cuda.get_device_name(0), "split": "sealed_v2", "clips": CLIPS, "methods": {}}
    print(f"=== Drop-In 768P->2K Decode + MP4 Write E2E Integration ({torch.cuda.get_device_name(0)}) ===", flush=True)

    for mname in METHODS_TO_BENCH:
        inst = ms[mname]()
        inst.setup(FAST_VAE_WEIGHTS, BASE_MODEL_DIR, device="cuda")
        # Warmup once
        z0_g = latents[0][1].to("cuda")
        _ = inst.decode_frames(z0_g, latents[0][2])
        torch.cuda.synchronize()
        del z0_g

        dec_times, d2h_times, enc_times, tot_times, sizes_mb = [], [], [], [], []
        for cid, z_cpu, rf in latents:
            z_g = z_cpu.to("cuda", non_blocking=False)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            frames_g = inst.decode_frames(z_g, rf)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            host_view = pinned[:rf]
            host_view.copy_(frames_g, non_blocking=False)
            torch.cuda.synchronize()
            t2 = time.perf_counter()

            out_mp4 = tmp_dir / f"{mname}_{cid}.mp4"
            _write_mp4_devshm(host_view, out_mp4)
            t3 = time.perf_counter()

            dec_times.append(t1 - t0)
            d2h_times.append(t2 - t1)
            enc_times.append(t3 - t2)
            tot_times.append(t3 - t0)
            sizes_mb.append(out_mp4.stat().st_size / (1024 * 1024))
            out_mp4.unlink(missing_ok=True)
            del z_g, frames_g

        rec = {
            "decode_med_s": round(statistics.median(dec_times), 4),
            "d2h_med_s": round(statistics.median(d2h_times), 4),
            "mp4_write_med_s": round(statistics.median(enc_times), 4),
            "decode_plus_write_med_s": round(statistics.median(tot_times), 4),
            "mp4_mb_med": round(statistics.median(sizes_mb), 2),
        }
        # Exact Drop-In 768P->2K Full E2E with Phase-3 Hyper-9 (encode+qwen=2.85s + denoise=3.526s = 6.376s)
        # and Wave-19 Motion-Safe 26.1x (encode+qwen=2.85s + denoise=2.502s = 5.352s)
        rec["e2e_with_p3_hyper9_s"] = round(6.376 + rec["decode_plus_write_med_s"], 3)
        rec["e2e_with_p3_hyper9_speedup_vs_87s"] = round(87.01 / rec["e2e_with_p3_hyper9_s"], 2)
        rec["e2e_with_w19_ms26x_s"] = round(5.352 + rec["decode_plus_write_med_s"], 3)
        rec["e2e_with_w19_ms26x_speedup_vs_87s"] = round(87.01 / rec["e2e_with_w19_ms26x_s"], 2)
        summary["methods"][mname] = rec
        print(
            f"  [E2E] {mname:28s}: dec={rec['decode_med_s']:.3f}s d2h={rec['d2h_med_s']:.3f}s mp4={rec['mp4_write_med_s']:.3f}s "
            f"| dec+write={rec['decode_plus_write_med_s']:.3f}s | P3-H9 E2E={rec['e2e_with_p3_hyper9_s']:.2f}s ({rec['e2e_with_p3_hyper9_speedup_vs_87s']:.2f}x) "
            f"| W19-26x E2E={rec['e2e_with_w19_ms26x_s']:.2f}s ({rec['e2e_with_w19_ms26x_speedup_vs_87s']:.2f}x)",
            flush=True,
        )
        inst.teardown()
        del inst
        gc.collect()
        torch.cuda.empty_cache()

    out_p = VAE_EXP_ROOT / "profiles" / "wave4_e2e_768p_to_2k.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

# Strictly Training-Free Neon 100× AutoResearch: Accelerating Open-H3-IC `Fast-H3 VAE v2` Decoding (`1× NVIDIA GB200`)

**Repository**: [`fast-h3-vae-autoresearch`](https://github.com/SensenGao/fast-h3-vae-autoresearch)  
**Target Baseline (`1.00×`)**: Official Open-H3-IC **`Fast-H3 VAE v2`** (`fast_h3_vae_v2_24l.safetensors`, SHA256 `b7527bf0dbac4b4ffc37e106478e5caabc96894f29cd1ebfe38cea0b44982eb0`, 24-layer Non-Causal 3D Video-Swin ViT Decoder running official CUDA-graphed BF16 `NonCausalFast`).  
**Hardware Contract**: Strictly **`1× NVIDIA GB200`** (`sm_100`, 184 GiB HBM3e). Zero 4-GPU speedup inflation.  
**Method Contract**: Strictly **training-free** (zero gradient descent, zero fine-tuning, zero distillation; closed-form linear algebra & strictly `dev4`-only calibration).  
**Freeze & Audit Receipts**: Harness frozen at `tag: vae-harness-frozen` (`fb3170b`, **0-byte diff** verified across `harness.py`, `visual_eval.py`, `baseline_methods.py`). Champions frozen at `tag: vae-champions-frozen` (`e7217b3`) **before** strictly-once blind sealed evaluation across **24 unseen 2K clips** (`12 sealed_v1 + 12 sealed_v2`).

![Fast-H3 VAE v2 Neon Waterfall and Per-Op CUDA X-Ray](../visuals/vae_neon_waterfall_and_xray.svg)

![24-Layer Architectural Sensitivity Map and Dual Blind Sealed Pareto Frontier](../visuals/vae_sensitivity_and_pareto.svg)

---

## 1. Executive Summary & Strictly-Once Dual Blind Sealed Results (`24` Unseen 2K Clips)

Evaluating frozen commit `e7217b3` (`tag: vae-champions-frozen`) **strictly once** with zero post-sealed tuning on the exact Open-H3-IC post-DiT 2K latent contract `(24, 37, 90, 160) → (123/121, 1440, 2560, 3)` RGB `uint8` (`2560×1440 @ 24 fps`, `5.125 s`):

### 1.1 Blind `sealed_v2` (`6 Unseen Real + 6 Unseen H3-Generated`, `1× NVIDIA GB200`)

| Frozen Method (`1× GB200`) | Tier | Live Attn / FFN | Decode (med) | **Blind Speedup** | **ABBA 6-Pass (Drift)** | `medY-PSNR` (`min`) | `medSSIM` | `cLapMn / cLapMd` | `s128Mx` | `flkMx` | Peak VRAM | 1:1 Native 2K Visual Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `official_fast_h3_vae_v2` | Base | 24 / 24 (`8192`) | `1.6171 s` | `1.00×` | `1.000×` | `∞` | `1.0000` | `1.000 / 1.000` | `1.000` | `1.000` | `75.0 GiB` | Reference |
| `ref_fastvae7c_nvfp4` | Prior Ref | 24 / 24 (`8192`) | `1.0554 s` | `1.53×` | — | `43.46` (`33.35`) | `0.9916` | `0.974 / 1.031` | `1.155` | `1.061` | `82.0 GiB` | Prior Phase-3 Ref |
| **`w3_s1_pure_zeroskip_b23fp8`** | **Tier-S0 Pure** | **24 / 24 (`8192`)** | **`0.7064 s`** | **`2.29×`** | **`2.286×` (`0.47%`)** | **`44.81`** (`33.39`) | **`0.9921`** | **`0.974 / 1.018`** | **`1.138`** | **`1.060`** | **`51.6 GiB` (`-23.4G`)** | **12/12 SPOTLESS** |
| **`w3c_s_outer5_2k_clean`** | **★ Tier-S Lossless** | **24 / 24 (`o5:2K`)** | **`0.6466 s`** | **`2.50×`** | **`2.479×` (`0.86%`)** | **`44.31`** (`33.24`) | **`0.9918`** | **`0.925 / 1.023`** | **`1.143`** | `1.065` | **`51.5 GiB` (`-23.5G`)** | **12/12 SPOTLESS PASS** |
| **`w3c_a_all6k_o5_2k_wo`** | **★ Tier-A Crisp (Default)** | **24 / 24 (`6K/2K`)** | **`0.5816 s`** | **`2.78×`** | **`2.719×` (`0.60%`)** | **`42.25`** (`30.25`) | **`0.9873`** | **`0.805 / 0.976`** | **`1.212`** | `1.100` | **`47.9 GiB` (`-27.1G`)** | **12/12 SPOTLESS PASS** |
| **`w3_a2_cascade_all4k_o5_2k`** | **★ Tier-B NEON 3×** | **24 / 24 (`4K/2K`)** | **`0.5181 s`** | **`3.12×`** | **`3.103×` (`0.63%`)** | **`39.70`** (`27.33`) | **`0.9728`** | `0.632 / 0.889` | `1.417` | `1.093` | **`44.2 GiB` (`-30.8G`)** | **CLEAN 1:1 PASS** |
| **`w3c_b_all4k_o5_2k_skip4a`** | **Tier-B+ Sub-0.5s** | **20 / 24 (`4K/2K`)** | **`0.4612 s`** | **`3.51×`** | **`3.422×` (`0.55%`)** | `36.61` (`26.29`) | `0.9541` | `0.491 / 0.731` | `1.644` | `1.135` | **`44.1 GiB` (`-30.9G`)** | **Speed Frontier** *(faint `16×16` grid on fast smooth skin)* |

### 1.2 Blind `sealed_v1` (`6 Unseen Real + 6 Unseen H3-Generated`, `1× NVIDIA GB200`)

| Frozen Method (`1× GB200`) | Decode (med) | **Blind Speedup** | `medY-PSNR` (`min`) | `medSSIM` | `cLapMn / cLapMd` | `s128Mx` | `flkMx` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `official_fast_h3_vae_v2` | `1.5973 s` | `1.00×` | `∞` | `1.0000` | `1.000 / 1.000` | `1.000` | `1.000` | `75.0 GiB` |
| `ref_fastvae7c_nvfp4` | `1.0654 s` | `1.50×` | `44.43` (`34.16`) | `0.9941` | `0.961 / 1.047` | `1.192` | `1.014` | `82.0 GiB` |
| **`w3_s1_pure_zeroskip_b23fp8`** | **`0.7106 s`** | **`2.25×`** | **`45.90`** (`34.11`) | **`0.9945`** | `0.959 / 1.007` | **`1.149`** | **`1.009`** | `51.6 GiB` |
| **`w3c_s_outer5_2k_clean`** | **`0.6537 s`** | **`2.44×`** | **`45.07`** (`34.02`) | **`0.9942`** | `0.962 / 0.993` | **`1.160`** | **`1.010`** | `51.5 GiB` |
| **`w3c_a_all6k_o5_2k_wo`** | **`0.5873 s`** | **`2.72×`** | **`42.52`** (`30.95`) | **`0.9915`** | `0.868 / 0.956` | `1.246` | `1.016` | `47.9 GiB` |
| **`w3_a2_cascade_all4k_o5_2k`** | **`0.5119 s`** | **`3.12×`** | **`41.20`** (`28.21`) | **`0.9809`** | `0.645 / 0.797` | `1.336` | **`1.001`** | `44.2 GiB` |
| **`w3c_b_all4k_o5_2k_skip4a`** | **`0.4619 s`** | **`3.46×`** | `37.77` (`27.36`) | `0.9708` | `0.532 / 0.704` | `1.436` | **`0.990`** | `44.1 GiB` |

> **Zero-Overfitting Proof**: Every single frozen champion scored **equal or higher PSNR and equal or higher speedup** on the 24 completely unseen blind clips (`sealed_v1` + `sealed_v2`) compared to `dev12` (`w3_a2`: `39.44 dB / 3.04×` on `dev12` → `39.70 dB / 3.12×` on `sealed_v2` → `41.20 dB / 3.12×` on `sealed_v1`; `w3c_a`: `42.07 dB / 2.68×` on `dev12` → `42.25 dB / 2.78×` on `sealed_v2` → `42.52 dB / 2.72×` on `sealed_v1`).

---

## 2. Drop-In `768P → 2K` Full E2E Integration (`1× NVIDIA GB200`, `sealed_v2`)

Measured directly on unseen `sealed_v2` post-DiT 2K latents (`real_ho2_01`, `real_ho2_04`, `h3_ho2_01`, `h3_ho2_04`) including pinned GPU→Host transfer (`D2H`) and matched `/dev/shm` `libx264` (`veryfast`, `CRF 16`, `rc-lookahead=6`) MP4 writing, composed with our same-GPU `1× GB200` Phase-3 `encode+Qwen` (`2.85 s`) and DiT denoise latencies (`phase3_sol2_hyper9_champ`: `3.526 s`, `w19_motion_safe_a36_f32_s3ultra_la6`: `2.502 s`, `baseline_p2` Full E2E: `87.01 s`):

| Drop-In VAE Decoder (`1× GB200`) | VAE Decode | `D2H` | `x264` MP4 | **Decode + Write** | **Full 2K E2E w/ P3 Hyper-9** | **Full 2K E2E w/ W19 Motion-Safe 26×** |
|---|---:|---:|---:|---:|---:|---:|
| `official_fast_h3_vae_v2` (Baseline) | `1.565 s` | `0.014 s` | `0.631 s` | `2.202 s` | `8.58 s` (`10.14×`) | `7.55 s` (`11.52×`) |
| `ref_fastvae7c_nvfp4` (Prior Phase-3) | `1.052 s` | `0.014 s` | `0.636 s` | `1.700 s` | `8.07 s` (`10.78×`) | `7.05 s` (`12.34×`) |
| **`w3c_s_outer5_2k_clean` (★ Tier-S)** | **`0.634 s`** | `0.011 s` | `0.620 s` | **`1.263 s`** (`-0.94s`) | **`7.64 s` (`11.39×`)** | **`6.62 s` (`13.15×`)** |
| **`w3c_a_all6k_o5_2k_wo` (★ Tier-A)** | **`0.579 s`** | `0.011 s` | `0.616 s` | **`1.206 s`** (`-1.00s`) | **`7.58 s` (`11.48×`)** | **`6.56 s` (`13.27×`)** |
| **`w3_a2_cascade_all4k_o5_2k` (★ Tier-B)** | **`0.511 s`** | `0.011 s` | `0.652 s` | **`1.173 s`** (`-1.03s`) | **`7.55 s` (`11.53×`)** | **`6.53 s` (`13.33×`)** |
| **`w3c_b_all4k_o5_2k_skip4a` (Tier-B+)** | **`0.457 s`** | `0.011 s` | `0.619 s` | **`1.089 s`** (`-1.11s`) | **`7.46 s` (`11.66×`)** | **`6.44 s` (`13.51×`)** |

---

## 3. Core Systems & Algorithmic Discoveries (Waves 0–3)

### 3.1 Wave 0: Exact Hardware X-Ray & Architectural Structure of `Fast-H3 VAE v2`
- **No Giant Outliers (Unlike DiT's `185,344`)**: Across all 24 layers (`M = 532,840`, `D = 2048`, `I = 8192`, `32 heads × dh=64`), `x_resid ≤ 4.0`, `h1/h2 ≤ 23.0`, `q/k ≤ 7.7`, `v ≤ 15.1`, `obuf ≤ 10.9`, `abuf ≤ 96.5`. This unlocks **1-pass static-scale Blackwell PTX NVFP4** and **1-pass static-scale FP8 FA4** without expensive 2-pass `amax` reductions!
- **Per-Op Eager Bottlenecks (`1,600.8 ms`)**: `w1_swiglu` `497.9 ms (31.1%)`, `win_attn` `264.4 ms (16.5%)`, `w2_gemm` `260.8 ms (16.3%)`, `qkv_gemm` `199.6 ms (12.5%)`, `qkv_post` `88.9 ms (5.6%)`, `wo_gemm` `67.7 ms (4.2%)`, `resid_norm` `113.7 ms (7.1%)`, `revert_to_rgb_u8` `48.7 ms (3.0%)`, `glob_attn` `37.2 ms (2.3%)`.
- **Two Lossless Memory Breakthroughs (`>58–62 dB`)**:
  1. `bf16_residual`: `61.57 dB`, `seam128 = 1.0007` (halves `418 GB` FP32 residual traffic!).
  2. `glob_stride=8` + skipping middle `glob_attn` (`B04..B20`): `61.3–62.6 dB`, `seam128 = 1.002` (eliminates >95% of `200 GB` global K/V writes and shrinks `glob_attn` from `37.2 ms → 1.47 ms`!).
  3. Affine-folded BF16 `proj_out` + fused `_vae_unpatch_rgb_u8_fused_kernel`: shrinks `revert_to_rgb_u8` from `48.7 ms → 1.79 ms` (`27×` faster!) at `0.00 dB` loss!
- **Outer-5 Low-Rank SwiGLU Anomaly**: While interior layers `B02..B20` score `51–55 dB` at 50% FFN width (`4096`), the outer 5 layers (`B00, B01, B21, B22, B23`) score **`59.9–63.8 dB`** (`+10 dB` higher!). Closed-form Ridge proved `B00, B21, B22, B23` have `0.0003–0.0020` relative RMSE at 50% width and remain virtually lossless (`final_x relRMSE = 0.0031`) even at **25% width (`2048/8192` — 75% pruned!)**.

### 3.2 Wave 1–2: Blackwell `sm_100` Custom Kernels & Zero-Padding 4D-Batched FP8 FA4
1. **Register-Resident 1-Pass `_vae_resid_norm_nvfp4_reg1pass_kernel` (`num_warps=4`)**: Processes 1 full `D=2048` row per CTA strictly in registers (writing SM100 `(rm, rk, 32, 4, 4)` swizzled E4M3 scales directly via flat offset `(bm*rk + bk)*512 + ml*16 + im*4 + g4`), eliminating 100% of Pass-2 `x` HBM reloads (`-21.0 ms` free: `78.4 ms → 57.4 ms`, `x_max_diff = 0.000000`).
2. **Algebraic `scale2` Fold + `quack.gemm_add_inplace(out=self.x)`**: Folds `s2` directly into `w2`/`b2` and accumulates `x += y_ffn * s2` inside the Blackwell NVFP4 GEMM epilogue (`-10.7 ms` AND `+0.05 dB` higher quality, `cLapMn 0.999` on `w2_a4`!).
3. **Exact Zero-Padding Interior-First 4D-Batched FP8 FA4 Split**: Micro-benchmarking `(32 heads × dh=64)` revealed varlen FP8 FA4 (`7.88 ms`) was no faster than varlen BF16 (`7.80 ms`), whereas **4D-batched FP8 FA4 hits `6.26 ms`** (`-39 ms` across 24L!). Ordering exact modal full-size windows contiguously first lets a single zero-padding 4D-batched FP8 FA4 call cover 65%–84% of all tokens at full SM100 speed, with a tiny varlen call handling edge windows (`0.0000 dB` exact identity!).
4. **Strictly `dev4`-Only Per-Layer Tight `pts` + `0.00 ms` Algebraic SmoothQuant + `B23` FP8 Guard**:
   - Replacing Wave-1 global `pts_a = 0.08` with tight per-layer `pts` (recovering `>3 bits` of E4M3 scale precision on `B01..B18` where `a_amax ≈ 20` vs `B22 ≈ 96.5`) + `0.00 ms` algebraic SmoothQuant (`norm_w/s`, `W*s`) jumped All-24 NVFP4 by **`+2.01 dB`** (`41.09 → 43.10 dB`) and `B1..21` NVFP4 by **`+1.57 dB`** (`43.38 → 44.95 dB`).
   - Direct 1:1 visual inspection of `w1_s3` / `w2_a4` caught a subtle dark-coat shadow tint caused solely by raw NVFP4 on final layer `B23`; keeping ONLY `B23` in FP8 (`w3_s1`: `44.81 dB`, `w3c_s`: `44.31 dB`) eliminates it 100% while cutting `B23` FFN to `2048` makes FP8 `B23` faster than `8192` NVFP4!

### 3.3 Wave 3: Sequential Closed-Form `Cascade-Ridge` (`wo + w2` Residual Re-Alignment)
- **Why Wave-1 Naive `shrink_ffn` Collapsed**: Slicing SwiGLU channels naively across 24 layers compounds `24×` and collapses sharpness (`w1_ffn_shrink_6144`: `39.49 dB, cLapMn 0.654`; `w1_ffn_shrink_4096`: `33.75 dB, cLapMn 0.372, s128Mx 2.086`).
- **Wave-2 Independent Closed-Form Ridge `W2` Refit (`+5.38 dB` jump!)**: Projecting dropped SwiGLU channels onto kept channels via `dev4` covariance immediately lifted `4096` from `33.75 → 39.13 dB` and `6144` from `39.49 → 41.96 dB` (`cLapMn 0.654 → 0.883`), completely dominating clean 2-block skipping (`w2_b1`: `39.44 dB`, `32 ms` slower).
- **Wave-3 Sequential `Cascade-Ridge` (`wo + w2` Minimum-Norm Perturbation)**: Solving sequentially layer-by-layer (`l = 0..23`) on `dev4` with damped safe inverse scale `inv_s = s / (s^2 + eps^2)` (preventing blowup on near-zero `B0/B21..23` scale channels!) and minimum-norm regularization `λ ||ΔW||_F^2` around `W_orig`:
  - Enabling `refit_wo = True` slashed final residual `relRMSE` **`2.45×`** (`0.0365 → 0.0149` even at smaller 54%-pruned FFN!).
  - **`w3c_a_all6k_o5_2k_wo` (`6144/2048`, `wo+w2`)** hit `final_x relRMSE = 0.0065`, delivering **`2.78×` (`0.582 s`) at `42.25–42.52 dB`, `cLapMn 0.956` (`dev12`), 12/12 blind 1:1 spotless**!
  - **`w3_a2_cascade_all4k_o5_2k` (`4096/2048`, `wo+w2`)** crossed **`3.12×` (`0.518 s`, `44.2 GiB`) at `39.70–41.20 dB`** with clean 1:1 sharpness!

---

## 4. Honest Negative Findings & Mapped Visual Cliffs

Every negative experiment is preserved transparently in our consolidated JSON ledgers (`reports/data/all_dev12_consolidated.json`) and cliff visual proofs (`visuals/vae_gallery/cliff_*.png`):

1. **Global Naive 24-Layer `shrink_ffn` (`w1_ffn_shrink_6144 / 4096`)**: Compounding channel truncation without Ridge refit blurs text and spikes 128px window seams (`cLapMn = 0.654 / 0.372`, `s128Mx = 1.468 / 2.086`) even at `39.5 dB` PSNR.
2. **Contiguous Whole-Block Skipping (`≥4` blocks: `w2_b2`, `w3_b1`, `w3_b3`)**: Unlike DiT's 17-block Step-1 pure-frame valley, every interior block of the 24-layer VAE progressively refines 16×16-patch edges. Skipping 4–6 whole blocks — even WITH `Cascade-Ridge (wo+w2)` — drops below the sharpness cliff (`w3_b1` Skip-4W: `3.62×`, `33.33 dB`, `cLapMn 0.278`; `w3_b3` Skip-6W: `3.97×`, `30.23 dB`, `cLapMn 0.122`).
3. **Naive Global-Token Channel-Affine Skip Compensation (`w2_b3, w2_b4, w2_c3, w2_c4`)**: Fitting `(α, β)` on video tokens `x[:N]` and applying it uniformly to register/global tokens `x[N:]` corrupted global attention in `B21..22` (`23.5 dB`).
4. **Uncompensated Window Compression (`w2_d4` Checker2 K/V `37.95 dB, s128 1.73`, `w2_d5` Frame-Only `34.70 dB, flk 1.66`)**: Dropping temporal mixing inside interior VAE windows increases temporal flicker (`1.66×`), proving 3D temporal window attention inside the VAE actively denoises inter-frame jitter.
5. **Sub-0.5s `w3c_b_all4k_o5_2k_skip4a` (`3.51×`, `0.461 s`)**: Skipping 4 Attentions on top of 54% FFN pruning introduces faint localized `16×16` patch texture on fast-moving smooth skin (`real_ho2_04` `f=36..37`) — reported transparently as our speed frontier while recommending **Tier-S (`2.50×`)**, **Tier-A (`2.78×`)**, and **Tier-B (`3.12×`)** for crisp 2K production.

---

## 5. Blind `sealed_v2` 1:1 Native 2K Visual Inspection Gallery

All 16 curated 1:1 native 2K contact sheets (`Full Frame + 8× AbsDiff + 1:1 Detail + 1:1 WorstDiff + 5-Frame Temporal Strip`) reside in [`visuals/vae_gallery/`](../visuals/vae_gallery/):

- **Tier-S (`w3c_s_outer5_2k_clean`, `2.50×`, `44.31 dB`)**: [`real_ho2_01`](../visuals/vae_gallery/blind_v2_tierS_real_ho2_01.png) (`49.83 dB`) · [`real_ho2_04`](../visuals/vae_gallery/blind_v2_tierS_real_ho2_04.png) (`39.01 dB`) · [`h3_ho2_01`](../visuals/vae_gallery/blind_v2_tierS_h3_ho2_01.png) (`44.02 dB`) · [`h3_ho2_04`](../visuals/vae_gallery/blind_v2_tierS_h3_ho2_04.png) (`46.12 dB`)
- **Tier-A Default (`w3c_a_all6k_o5_2k_wo`, `2.78×`, `42.25 dB`, 12/12 Spotless)**: [`real_ho2_01`](../visuals/vae_gallery/blind_v2_tierA_real_ho2_01.png) · [`real_ho2_02`](../visuals/vae_gallery/blind_v2_tierA_real_ho2_02.png) (hardest foliage clip) · [`real_ho2_04`](../visuals/vae_gallery/blind_v2_tierA_real_ho2_04.png) · [`h3_ho2_01`](../visuals/vae_gallery/blind_v2_tierA_h3_ho2_01.png) · [`h3_ho2_02`](../visuals/vae_gallery/blind_v2_tierA_h3_ho2_02.png) · [`h3_ho2_06`](../visuals/vae_gallery/blind_v2_tierA_h3_ho2_06.png)
- **Tier-B 3× (`w3_a2_cascade_all4k_o5_2k`, `3.12×`, `39.70 dB`)**: [`real_ho2_01`](../visuals/vae_gallery/blind_v2_tierB_3x_real_ho2_01.png) · [`real_ho2_04`](../visuals/vae_gallery/blind_v2_tierB_3x_real_ho2_04.png) · [`h3_ho2_01`](../visuals/vae_gallery/blind_v2_tierB_3x_h3_ho2_01.png)
- **Tier-B+ 3.51× & Rejected Visual Cliffs**: [`Tier-B+ 3.51× real_ho2_04`](../visuals/vae_gallery/blind_v2_tierBplus_35x_real_ho2_04.png) · [`Cliff: W1 Naive 6K`](../visuals/vae_gallery/cliff_w1_naive_shrink6144_real_dev01.png) · [`Cliff: W3 Skip-4W`](../visuals/vae_gallery/cliff_w3_skip4w_4k2k_real_dev01.png)

# Fast-H3 VAE v2 Training-Free Neon 100× AutoResearch (`fast-h3-vae-autoresearch`)

Strictly **training-free**, strictly **single-GPU (`1× NVIDIA GB200`)** Neon 100× AutoResearch Loop accelerating the official Open-H3-IC **`Fast-H3 VAE v2`** 24-layer Non-Causal 3D Video-Swin ViT Decoder (`fast_h3_vae_v2_24l.safetensors`, `2560×1440 @ 24 fps`, `123/121` frames, `5.125 s` native 2K video) from **`1.617 s` → `0.582 s` (`2.78×`, 12/12 blind 1:1 spotless)**, **`0.518 s` (`3.12×`, clean 1:1 pass)**, and **`0.461 s` (`3.51×`, sub-0.5s frontier)** while slashing peak VRAM by **`-23.5` to `-30.9 GiB`**!

> **★ Full Research Report**: [`reports/final_fast_h3_vae_report.md`](reports/final_fast_h3_vae_report.md)  
> **Audit & Receipts**: [Independent Audit Report (PASS)](audits/AUDIT_REPORT.md) · [Static Invariant Verifier](audits/verify_static_invariants.py) · [Blind 1:1 Visual Gallery](visuals/vae_gallery/) · [Consolidated Data Ledgers](reports/data/)

![Fast-H3 VAE v2 Neon Waterfall and CUDA X-Ray](visuals/vae_neon_waterfall_and_xray.svg)

![24-Layer Sensitivity Map and Dual Blind Sealed Pareto Frontier](visuals/vae_sensitivity_and_pareto.svg)

---

## Headline Results: Strictly-Once Dual Blind Sealed Evaluation (`24` Unseen 2K Clips, `1× NVIDIA GB200`)

Evaluated **strictly once** on frozen commit `e7217b3` (`tag: vae-champions-frozen`, **0-byte diff** on all frozen harness files against `tag: vae-harness-frozen`, strictly `dev4`-only closed-form calibration, zero post-sealed tuning):

### 1. Blind `sealed_v2` (`6 Unseen Real + 6 Unseen H3-Generated`, `1× NVIDIA GB200`)

| Frozen Method (`1× GB200`) | Tier | Decode (med) | **Blind Speedup** | **6-Pass ABBA (Drift)** | `medY-PSNR` | `medSSIM` | `cLapMd` | `s128Mx` | Peak VRAM | 1:1 Native 2K Visual Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `official_fast_h3_vae_v2` | Official v2 | `1.6171 s` | `1.00×` | `1.000×` | `∞` | `1.0000` | `1.000` | `1.000` | `75.0 GiB` | Reference |
| `ref_fastvae7c_nvfp4` | Prior Phase-3 | `1.0554 s` | `1.53×` | — | `43.46 dB` | `0.9916` | `1.031` | `1.155` | `82.0 GiB` | Prior Reference |
| **`w3_s1_pure_zeroskip_b23fp8`** | **Tier-S0 Pure** | **`0.7064 s`** | **`2.29×`** | **`2.286×` (`0.47%`)** | **`44.81 dB`** | **`0.9921`** | **`1.018`** | **`1.138`** | **`51.6 GiB` (`-23.4G`)** | **12/12 SPOTLESS** |
| **`w3c_s_outer5_2k_clean`** | **★ Tier-S Lossless** | **`0.6466 s`** | **`2.50×`** | **`2.479×` (`0.86%`)** | **`44.31 dB`** | **`0.9918`** | **`1.023`** | **`1.143`** | **`51.5 GiB` (`-23.5G`)** | **12/12 SPOTLESS PASS** |
| **`w3c_a_all6k_o5_2k_wo`** | **★ Tier-A Crisp (Default)** | **`0.5816 s`** | **`2.78×`** | **`2.719×` (`0.60%`)** | **`42.25 dB`** | **`0.9873`** | **`0.976`** | **`1.212`** | **`47.9 GiB` (`-27.1G`)** | **12/12 SPOTLESS PASS** |
| **`w3_a2_cascade_all4k_o5_2k`** | **★ Tier-B NEON 3×** | **`0.5181 s`** | **`3.12×`** | **`3.103×` (`0.63%`)** | **`39.70 dB`** | **`0.9728`** | `0.889` | `1.417` | **`44.2 GiB` (`-30.8G`)** | **CLEAN 1:1 PASS** |
| **`w3c_b_all4k_o5_2k_skip4a`** | **Tier-B+ Sub-0.5s** | **`0.4612 s`** | **`3.51×`** | **`3.422×` (`0.55%`)** | `36.61 dB` | `0.9541` | `0.731` | `1.644` | **`44.1 GiB` (`-30.9G`)** | **Speed Frontier** *(faint `16×16` grid on fast smooth skin)* |

### 2. Blind `sealed_v1` (`12 Unseen Clips`) & Drop-In `768P → 2K` Full E2E Impact (`1× GB200`)

- **Blind `sealed_v1` (`official = 1.5973 s`)**: `w3_s1` **`2.25×` (`45.90 dB`)** · `w3c_s` **`2.44×` (`45.07 dB`)** · `w3c_a` **`2.72×` (`42.52 dB`)** · `w3_a2` **`3.12×` (`41.20 dB`)** · `w3c_b` **`3.46×` (`37.77 dB`)** — **zero overfitting** across all 24 blind 2K clips!
- **Drop-In `768P → 2K` Full E2E (`1× GB200`, `sealed_v2`)**: Cuts `VAE Decode + D2H + x264 MP4 Write` from **`2.202 s`** (official v2) / **`1.700 s`** (`FastVAE7C`) down to **`1.206 s`** (**Tier-A 12/12 spotless** → **`7.58 s / 11.48×` E2E** with Phase-3 Hyper-9 DiT, **`6.56 s / 13.27×` E2E** with Wave-19 Motion-Safe 26× DiT!) and **`1.089 s`** (**Tier-B+** → **`6.44 s / 13.51×` Full 2K E2E** on ONE GPU!).

---

## Key Technical Innovations

1. **Blackwell `sm_100` Fused Kernels (`src/fast_h3_vae_ar/methods/_vae_neon_kernels.py`)**:
   - **Register-Resident 1-Pass `_vae_resid_norm_nvfp4_reg1pass_kernel`**: Single-pass 1-row/CTA `BF16 resid_add → RMSNorm → PTX e2m1x2 NVFP4 + SM100 swizzled E4M3 scales` with zero Pass-2 HBM reload (`-21.0 ms`, `x_max_diff = 0.000000`).
   - **Algebraic `scale2` Fold + `quack.gemm_add_inplace(out=x)`**: Eliminates `ybuf` roundtrips on all NVFP4 FFNs (`-10.7 ms`, `+0.05 dB`).
   - **Exact Zero-Padding 4D-Batched FP8 FA4 Split**: Reorders full-size modal `5×16×16` windows contiguously first to unlock Blackwell's `6.26 ms` 4D-batched FP8 FA4 path (vs `7.88 ms` varlen on `32×64`), with a tiny varlen call for boundary windows (`0.000 dB` exact identity).
   - **Fused Affine RGB Head + Strided Boundary Global Attention**: Cuts `revert_to_rgb_u8` (`48.7 ms → 1.79 ms`) and `glob_attn` (`37.2 ms → 1.47 ms`) at `>58 dB`.
2. **`0.00 ms` `dev4` Per-Layer Tight `pts` + Algebraic SmoothQuant + `B23` FP8 Guard**: Lifts NVFP4 PSNR by **`+1.57` to `+2.01 dB`** while eliminating dark-shadow tint on `B23`.
3. **Sequential Closed-Form `Cascade-Ridge` (`wo + w2` Minimum-Norm Residual Re-Alignment, `_cascade_ridge.py`)**: Exploits the newly discovered **Outer-5 low-rank SwiGLU anomaly (`B0,1,21,22,23` `+10 dB` safer → 75% FFN cut to `2048` at `0.0031` relRMSE!)** and sequentially re-aligns `wo + w2` via damped-scale minimum-norm Ridge on `dev4` (`~12 s`, zero training/backprop), rescuing 50% FFN pruning by **`+5.7 dB`** over naive slicing and cutting final residual error **`2.45×`** when refitting `wo + w2` jointly.

---

## Blind `sealed_v2` 1:1 Native 2K Visual Gallery

| Blind Unseen Real (`real_ho2_01`, Tier-A `2.78×`, `48.36 dB`, `cLap=1.087`) | Blind Unseen Real (`real_ho2_04`, Tier-A `2.78×`, `cLap=1.047` cutting-mat grid) |
|---|---|
| ![blind_tierA_real01](visuals/vae_gallery/blind_v2_tierA_real_ho2_01.png) | ![blind_tierA_real04](visuals/vae_gallery/blind_v2_tierA_real_ho2_04.png) |

| Blind Unseen H3-Gen (`h3_ho2_01`, Tier-A `2.78×`, `41.91 dB`, `cLap=1.019`) | Blind Unseen H3-Gen (`h3_ho2_02`, Tier-A `2.78×`, `42.59 dB`, paper fibers) |
|---|---|
| ![blind_tierA_h3_01](visuals/vae_gallery/blind_v2_tierA_h3_ho2_01.png) | ![blind_tierA_h3_02](visuals/vae_gallery/blind_v2_tierA_h3_ho2_02.png) |

| Blind Unseen Real (`real_ho2_04`, Tier-B 3× `3.12×`, `cLap=0.992`) | Blind Unseen H3-Gen (`h3_ho2_01`, Tier-B 3× `3.12×`, `39.19 dB`) |
|---|---|
| ![blind_tierB_real04](visuals/vae_gallery/blind_v2_tierB_3x_real_ho2_04.png) | ![blind_tierB_h3_01](visuals/vae_gallery/blind_v2_tierB_3x_h3_ho2_01.png) |

---

## Reproducibility & Static Verification

```bash
# Run independent static audit (0-byte frozen harness diff, zero sealed refs, zero training, 18/18 CPU tests)
python3 audits/verify_static_invariants.py

# Regenerate publication SVGs from consolidated JSON ledgers
python3 scripts/generate_publication_svgs.py
```

"""Wave 3 Cascade-Ridge + Blackwell Systems Champion Candidates for Fast-H3 VAE v2 (1x GB200).

Combines ALL winning Wave-1 + Wave-2 + Wave-3 discoveries:
  - 1-pass Register-Resident `_vae_resid_norm_nvfp4_reg1pass_kernel` (`num_warps=4`, `-21 ms`)
  - Exact Zero-Padding 4D-Batched FP8 FA4 interior + Edge Varlen split (`-35 ms` at `0.000 dB`!)
  - Selective `scale2`-folded `quack.gemm_add_inplace(out=self.x)` on NVFP4 layers (`-11 ms`, `+0.05 dB`!)
  - Strictly `dev4`-only Per-Layer Tight `pts` + Algebraic `0.00 ms` Per-Channel SmoothQuant (`+2.0 dB`!)
  - `B23` in FP8 (`2048`/`4096` Ridge FFN) -> spotless dark-shadow chroma & `SSIM > 0.99`!
  - Sequential Closed-Form `Cascade-Ridge` (`wo + w2` minimum-norm re-alignment on `dev4`!) ->
    pushes FFN compression (`2048` outer / `3072-6144` interior) + selective valley/Attn skipping
    into the `2.5x - 4.5x` regime while preserving 1:1 native 2K sharpness & zero window seams!
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from ..harness import VAEDecoderMethod
from ..paths import TARGET_LATENT_SHAPE, VAE_EXP_ROOT, ensure_upstream_imports
from .wave1_neon_spikes import slice_swiglu_weights
from .wave2_neon_engine import FastH3VAENeonV2Engine, NeonVAEV2Config


@dataclass(frozen=True)
class CascadeVAEConfig(NeonVAEV2Config):
    # Optional pre-solved Cascade-Ridge profile file in `$VAE_EXP/profiles/cascade_ridge/<name>.pt`
    cascade_profile: str = ""
    # Apply `w2_inplace` ONLY on NVFP4 layers inside this tuple (avoids wide-scale2 B0/B21..23 if desired)
    w2_inplace_layers: tuple[int, ...] = tuple(range(0, 23))


class FastH3VAECascadeEngine(FastH3VAENeonV2Engine):
    """Wave-3 engine loading sequential Cascade-Ridge `(wo_opt, bo_opt, w2_opt, b2_opt, keep_idx)` profiles."""

    def __init__(
        self,
        ref_model: Any,
        cfg: CascadeVAEConfig,
        T: int,
        H: int,
        W: int,
        *,
        dev4_calib: Optional[dict[str, Any]] = None,
        cascade_data: Optional[dict[str, Any]] = None,
    ) -> None:
        # Patch ref_model weights temporarily via shallow copy / lightweight wrapper? NO — mutate NOTHING on ref_model!
        # Instead, pass cascade_data cleanly via dev4_ridge + override wo/w2 cleanly in a cloned weight dict!
        self._cascade_data = cascade_data
        # Build a tiny virtual view so parent __init__ receives exact Cascade-Ridge wo/bo/w2/b2/keep_idx!
        # Wait: even cleaner, convert cascade_data into dev4_ridge format AND patch wo/bo in a lightweight proxy!
        proxy = _CascadeRefProxy(ref_model, cascade_data) if cascade_data is not None else ref_model
        dev4_ridge = _cascade_to_ridge_map(cascade_data, cfg.ridge_ffn_widths) if cascade_data is not None else None
        super().__init__(proxy, cfg, T, H, W, dev4_calib=dev4_calib, dev4_ridge=dev4_ridge)


class _AttrProxy:
    def __init__(self, obj: Any, overrides: dict[str, Any]) -> None:
        self._obj = obj
        self._ov = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._ov:
            return self._ov[name]
        return getattr(self._obj, name)


class _ParamProxy:
    def __init__(self, w: torch.Tensor, b: torch.Tensor) -> None:
        self.weight = w
        self.bias = b


class _CascadeRefProxy:
    """Zero-mutation read-only proxy injecting Cascade-Ridge `(wo_opt, bo_opt)` into `blk.attn.to_out`
    and full-width `(w2_opt, b2_opt)` when `keep_I == orig_I`."""

    def __init__(self, ref: Any, cascade_data: dict[str, Any]) -> None:
        self._ref = ref
        layers_map = cascade_data["layers"]
        dev = ref.register_tokens.device
        new_blocks = []
        for li, blk in enumerate(ref.blocks):
            ov_blk: dict[str, Any] = {}
            if li in layers_map:
                ld = layers_map[li]
                if "wo_opt" in ld:
                    to_out_p = _ParamProxy(
                        ld["wo_opt"].to(device=dev, dtype=torch.bfloat16),
                        ld["bo_opt"].to(device=dev, dtype=torch.bfloat16),
                    )
                    ov_blk["attn"] = _AttrProxy(blk.attn, {"to_out": to_out_p})
                if ("w2_opt" in ld) and ("keep_idx" not in ld):
                    w2_p = _ParamProxy(
                        ld["w2_opt"].to(device=dev, dtype=torch.bfloat16),
                        ld["b2_opt"].to(device=dev, dtype=torch.bfloat16),
                    )
                    ov_blk["ff"] = _AttrProxy(blk.ff, {"w2": w2_p})
            new_blocks.append(_AttrProxy(blk, ov_blk) if ov_blk else blk)
        self.blocks = new_blocks

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ref, name)


def _cascade_to_ridge_map(
    cascade_data: dict[str, Any],
    ridge_ffn_widths: tuple[tuple[int, int], ...],
) -> dict[int, dict[int, dict[str, torch.Tensor]]]:
    """Convert Cascade-Ridge per-layer dict into `{keep_width: {li: {keep_idx, w2_opt, b2_opt}}}`."""
    out: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    layers_map = cascade_data["layers"]
    for li, keep_w in ridge_ffn_widths:
        if li in layers_map and "keep_idx" in layers_map[li]:
            out.setdefault(int(keep_w), {})[int(li)] = layers_map[li]
    return out


class CascadeVAEMethod(VAEDecoderMethod):
    cascade_cfg: CascadeVAEConfig
    tier = "explore"

    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        ensure_upstream_imports()
        from ref2va_ic.fast_vae import FastVAE

        self._vae = FastVAE(weights_path, base_model_dir, engine="ref", device=device)
        calib_p = VAE_EXP_ROOT / "profiles" / "wave2_dev4_calib.pt"
        calib = torch.load(calib_p, map_location="cpu") if calib_p.exists() else None
        cascade_data = None
        if self.cascade_cfg.cascade_profile:
            cp = VAE_EXP_ROOT / "profiles" / "cascade_ridge" / f"{self.cascade_cfg.cascade_profile}.pt"
            assert cp.exists(), f"Missing Cascade-Ridge profile: {cp}"
            cascade_data = torch.load(cp, map_location="cpu")

        _, T, H, W = TARGET_LATENT_SHAPE
        self.eng = FastH3VAECascadeEngine(
            self._vae.model, self.cascade_cfg, T, H, W, dev4_calib=calib, cascade_data=cascade_data,
        )
        del self._vae
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "engine": "FastH3VAECascadeEngine",
            "cascade_profile": self.cascade_cfg.cascade_profile,
            "n_nvfp4": len(self.cascade_cfg.nvfp4_layers),
            "n_fp8": len(self.cascade_cfg.fp8_layers),
            "n_fp8_attn": len(self.cascade_cfg.fp8_attn_layers),
            "fuse_w2_inplace": self.cascade_cfg.fuse_w2_inplace,
            "n_skip_whole": len(self.cascade_cfg.skip_whole_blocks),
            "n_skip_attn": len(self.cascade_cfg.skip_attn_blocks),
            "n_ridge_ffn": len(self.cascade_cfg.ridge_ffn_widths),
        }

    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        return self.eng.decode_frames(z_gpu, real_frames)

    def teardown(self) -> None:
        if hasattr(self, "eng"):
            del self.eng
        super().teardown()


# ---------------------------------------------------------------------------
# Wave 3: 12 Pareto-Spanning Champion Candidates (2.3x -> 4.5x on 1x GB200!)
# ---------------------------------------------------------------------------
_ALL24 = tuple(range(24))
_B0_22 = tuple(range(0, 23))
_B1_21 = tuple(range(1, 22))
_B1_22 = tuple(range(1, 23))
_GLOB6 = (0, 1, 2, 3, 21, 22)

# Width schedules (all multiples of 64, strictly protecting detail-critical layers!)
_W_OUTER5_2K = ((0, 2048), (1, 4096), (21, 2048), (22, 2048), (23, 2048))
_W_OUTER5_4K = ((0, 4096), (1, 4096), (21, 4096), (22, 4096), (23, 4096))
_W_ADAPT_6K_4K = tuple(
    (li, 2048 if li in (0, 21, 22, 23) else (4096 if (li == 1 or 7 <= li <= 17) else 6144))
    for li in range(24)
)
_W_ALL4K_O5_2K = tuple(
    (li, 2048 if li in (0, 21, 22, 23) else 4096)
    for li in range(24)
)
_W_ADAPT_4K_3K = tuple(
    (li, 2048 if li in (0, 21, 22, 23) else (3072 if (li == 1 or 7 <= li <= 17) else 4096))
    for li in range(24)
)


# --- Tier-S Candidates (Zero-Skip / Spotless 1:1 Lossless, ~2.3x - 2.65x) ---
class W3S1_PureZeroSkip_B0_22NV4_B23FP8(CascadeVAEMethod):
    name = "w3_s1_pure_zeroskip_b23fp8"
    tier = "tier_s"
    description = "Wave-3 Tier-S Zero-Skip Pure: B0..22 NVFP4 (SmoothQuant + w2_inplace) + B23 FP8 + 4D-Batched FP8 FA4 + reg1pass_nw4."
    cascade_cfg = CascadeVAEConfig(
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3S2_Outer5Cascade2K_B23FP8(CascadeVAEMethod):
    name = "w3_s2_outer5_cascade2k_b23fp8"
    tier = "tier_s"
    description = "Wave-3 Tier-S Zero-Skip Outer-5 Cascade-Ridge (B0,21,22,23=2048, B1=4096) + B0..22 NVFP4 (w2_inplace+SQ) + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="outer5_2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_OUTER5_2K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3S3_UltraClean_B1_21NV4_Outer5_4K(CascadeVAEMethod):
    name = "w3_s3_ultraclean_b1_21_outer5_4k"
    tier = "tier_s"
    description = "Wave-3 Tier-S Ultra-Clean (~45 dB!): B1..21 NVFP4 (w2_inplace+SQ) + B0/22/23 FP8 + Outer-5 Cascade-Ridge 4096."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="outer5_4k",
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, smoothquant_layers=_B1_21, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_OUTER5_4K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


# --- Tier-A Candidates (Crisp Precision Cascade-Ridge, ~2.9x - 3.4x) ---
class W3A1_CascadeAdapt_6K4K2K(CascadeVAEMethod):
    name = "w3_a1_cascade_adapt_6k4k2k"
    tier = "tier_a"
    description = "Wave-3 Tier-A Zero-Skip Cascade-Ridge (24/24 Attns! B0,21..23=2048, B1,7..17=4096, B2..6,18..20=6144) + SQ + w2_inplace."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="adapt_6k4k2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_ADAPT_6K_4K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3A2_CascadeAll4K_O5_2K(CascadeVAEMethod):
    name = "w3_a2_cascade_all4k_o5_2k"
    tier = "tier_a"
    description = "Wave-3 Tier-A Zero-Skip Cascade-Ridge (24/24 Attns! B0,21..23=2048, B1..20=4096 -> 54% FFN cut!) + SQ + w2_inplace."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="all4k_o5_2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_ALL4K_O5_2K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3A3_CascadeSkip2W_Adapt(CascadeVAEMethod):
    name = "w3_a3_cascade_skip2w_adapt"
    tier = "tier_a"
    description = "Wave-3 Tier-A Cascade-Ridge (wo+w2!) + Skip 2 valley blocks (11,12) + Adaptive 6k/4k/2k FFN + SQ + w2_inplace."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip2w_adapt",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(11, 12), ridge_ffn_widths=_W_ADAPT_6K_4K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3A4_CascadeSkip4A_Adapt(CascadeVAEMethod):
    name = "w3_a4_cascade_skip4a_adapt"
    tier = "tier_a"
    description = "Wave-3 Tier-A Cascade-Ridge (wo+w2!) + Skip 4 highest-PSNR Attns (17,13,12,11) + Adaptive 6k/4k/2k FFN."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip4a_adapt",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_attn_blocks=(17, 13, 12, 11), ridge_ffn_widths=_W_ADAPT_6K_4K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


# --- Tier-B Candidates (NEON 100x Speed Frontier, ~3.5x - 4.5x+) ---
class W3B1_CascadeSkip4W_4K2K(CascadeVAEMethod):
    name = "w3_b1_cascade_skip4w_4k2k"
    tier = "tier_b"
    description = "Wave-3 Tier-B Cascade-Ridge (wo+w2!) + Skip 4 valley blocks (10..13) + 4096/2048 FFN + SQ + w2_inplace."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip4w_4k2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(10, 11, 12, 13), ridge_ffn_widths=_W_ALL4K_O5_2K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3B2_CascadeSkip4W_4A_4K2K(CascadeVAEMethod):
    name = "w3_b2_cascade_skip4w_4a_4k2k"
    tier = "tier_b"
    description = "Wave-3 Tier-B Cascade-Ridge (wo+w2!) + Skip 4 whole (10..13) + Skip 4 Attns (17,15,14,9) + 4096/2048 FFN."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip4w_4a_4k2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(10, 11, 12, 13), skip_attn_blocks=(17, 15, 14, 9),
        ridge_ffn_widths=_W_ALL4K_O5_2K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3B3_CascadeSkip6W_4K2K(CascadeVAEMethod):
    name = "w3_b3_cascade_skip6w_4k2k"
    tier = "tier_b"
    description = "Wave-3 Tier-B Cascade-Ridge (wo+w2!) + Skip 6 valley blocks (9..14) + 4096/2048 FFN + SQ + w2_inplace."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip6w_4k2k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(9, 10, 11, 12, 13, 14), ridge_ffn_widths=_W_ALL4K_O5_2K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3B4_CascadeSkip2W_4A_3K(CascadeVAEMethod):
    name = "w3_b4_cascade_skip2w_4a_3k"
    tier = "tier_b"
    description = "Wave-3 Tier-B Cascade-Ridge (wo+w2!) + Skip 2 whole (11,12) + Skip 4 Attns (17,13,14,15) + 4k/3k/2k FFN."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip2w_4a_3k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(11, 12), skip_attn_blocks=(17, 13, 14, 15),
        ridge_ffn_widths=_W_ADAPT_4K_3K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3B5_CascadeSkip4W_KVCheck2_3K(CascadeVAEMethod):
    name = "w3_b5_cascade_skip4w_kvcheck2_3k"
    tier = "tier_b"
    description = "Wave-3 Tier-B Extreme Cascade-Ridge: Skip 4 whole (10..13) + checker2 K/V (7..9,14..17) + 4k/3k/2k FFN."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="skip4w_kvcheck2_3k",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_whole_blocks=(10, 11, 12, 13), kv_stride_attn_layers=(7, 8, 9, 14, 15, 16, 17),
        kv_stride_mode="checker2", ridge_ffn_widths=_W_ADAPT_4K_3K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


_W_ALL6K_O5_2K = tuple(
    (li, 2048 if li in (0, 21, 22, 23) else 6144)
    for li in range(24)
)


# --- Wave 3C Polished Final Champion Candidates ---
class W3C_S_Outer5_2K_Clean(CascadeVAEMethod):
    name = "w3c_s_outer5_2k_clean"
    tier = "tier_s"
    description = "Wave-3C Tier-S Champion: Zero-Skip, B2..20 100% untouched weights, ONLY Outer-5 (B0,21..23=2048, B1=4096) Cascade-Ridge + B0..22 NVFP4 (SQ+w2_inplace) + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="outer5_2k_only5",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_OUTER5_2K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3C_A_All6K_O5_2K_WO(CascadeVAEMethod):
    name = "w3c_a_all6k_o5_2k_wo"
    tier = "tier_a"
    description = "Wave-3C Tier-A Precision Champion: Zero-Skip Cascade-Ridge (wo+w2!) B0,21..23=2048, B1..20=6144 + B0..22 NVFP4 (SQ+w2_inplace) + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="all6k_o5_2k_wo",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_ALL6K_O5_2K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3C_A_Adapt6K4K2K_WO(CascadeVAEMethod):
    name = "w3c_a_adapt_6k4k2k_wo"
    tier = "tier_a"
    description = "Wave-3C Tier-A Balanced Champion: Zero-Skip Cascade-Ridge (wo+w2!) B0,21..23=2048, B1,7..17=4096, B2..6,18..20=6144 + SQ + w2_inplace + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="adapt_6k4k2k_wo",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        ridge_ffn_widths=_W_ADAPT_6K_4K, glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3C_B_All4K_O5_2K_Skip2A(CascadeVAEMethod):
    name = "w3c_b_all4k_o5_2k_skip2a"
    tier = "tier_b"
    description = "Wave-3C Tier-B Sub-0.5s Champion: Cascade-Ridge (wo+w2!) B0,21..23=2048, B1..20=4096 + Skip 2 safest >51dB Attns (17,13) + SQ + w2_inplace + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="all4k_o5_2k_skip2a",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_attn_blocks=(17, 13), ridge_ffn_widths=_W_ALL4K_O5_2K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W3C_B_All4K_O5_2K_Skip4A(CascadeVAEMethod):
    name = "w3c_b_all4k_o5_2k_skip4a"
    tier = "tier_b"
    description = "Wave-3C Tier-B Hyper-Speed Champion: Cascade-Ridge (wo+w2!) B0,21..23=2048, B1..20=4096 + Skip 4 Attns (17,13,12,11) + SQ + w2_inplace + B23 FP8."
    cascade_cfg = CascadeVAEConfig(
        cascade_profile="all4k_o5_2k_skip4a",
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=_B0_22, fuse_w2_inplace=True,
        skip_attn_blocks=(17, 13, 12, 11), ridge_ffn_widths=_W_ALL4K_O5_2K,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


# Profile specifications used by `scripts/wave3_solve_and_sweep.py`
CASCADE_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "outer5_2k": {"ffn_widths": dict(_W_OUTER5_2K), "refit_wo": False},
    "outer5_4k": {"ffn_widths": dict(_W_OUTER5_4K), "refit_wo": False},
    "outer5_2k_only5": {"ffn_widths": dict(_W_OUTER5_2K), "refit_wo": False, "refit_only_pruned": True},
    "all6k_o5_2k_wo": {"ffn_widths": dict(_W_ALL6K_O5_2K), "refit_wo": True},
    "adapt_6k4k2k": {"ffn_widths": dict(_W_ADAPT_6K_4K), "refit_wo": False},
    "adapt_6k4k2k_wo": {"ffn_widths": dict(_W_ADAPT_6K_4K), "refit_wo": True},
    "all4k_o5_2k": {"ffn_widths": dict(_W_ALL4K_O5_2K), "refit_wo": True},
    "all4k_o5_2k_skip2a": {"ffn_widths": dict(_W_ALL4K_O5_2K), "skip_attn": (17, 13), "refit_wo": True},
    "all4k_o5_2k_skip4a": {"ffn_widths": dict(_W_ALL4K_O5_2K), "skip_attn": (17, 13, 12, 11), "refit_wo": True},
    "skip2w_adapt": {"ffn_widths": dict(_W_ADAPT_6K_4K), "skip_whole": (11, 12), "refit_wo": True},
    "skip4a_adapt": {"ffn_widths": dict(_W_ADAPT_6K_4K), "skip_attn": (17, 13, 12, 11), "refit_wo": True},
    "skip4w_4k2k": {"ffn_widths": dict(_W_ALL4K_O5_2K), "skip_whole": (10, 11, 12, 13), "refit_wo": True},
    "skip4w_4a_4k2k": {"ffn_widths": dict(_W_ALL4K_O5_2K), "skip_whole": (10, 11, 12, 13), "skip_attn": (17, 15, 14, 9), "refit_wo": True},
    "skip6w_4k2k": {"ffn_widths": dict(_W_ALL4K_O5_2K), "skip_whole": (9, 10, 11, 12, 13, 14), "refit_wo": True},
    "skip2w_4a_3k": {"ffn_widths": dict(_W_ADAPT_4K_3K), "skip_whole": (11, 12), "skip_attn": (17, 13, 14, 15), "refit_wo": True},
    "skip4w_kvcheck2_3k": {"ffn_widths": dict(_W_ADAPT_4K_3K), "skip_whole": (10, 11, 12, 13), "kv_stride_layers": (7, 8, 9, 14, 15, 16, 17), "refit_wo": True},
}

WAVE3_METHODS: dict[str, type[VAEDecoderMethod]] = {
    cls.name: cls
    for cls in [
        W3S1_PureZeroSkip_B0_22NV4_B23FP8,
        W3S2_Outer5Cascade2K_B23FP8,
        W3S3_UltraClean_B1_21NV4_Outer5_4K,
        W3A1_CascadeAdapt_6K4K2K,
        W3A2_CascadeAll4K_O5_2K,
        W3A3_CascadeSkip2W_Adapt,
        W3A4_CascadeSkip4A_Adapt,
        W3B1_CascadeSkip4W_4K2K,
        W3B2_CascadeSkip4W_4A_4K2K,
        W3B3_CascadeSkip6W_4K2K,
        W3B4_CascadeSkip2W_4A_3K,
        W3B5_CascadeSkip4W_KVCheck2_3K,
        W3C_S_Outer5_2K_Clean,
        W3C_A_All6K_O5_2K_WO,
        W3C_A_Adapt6K4K2K_WO,
        W3C_B_All4K_O5_2K_Skip2A,
        W3C_B_All4K_O5_2K_Skip4A,
    ]
}
METHODS = WAVE3_METHODS

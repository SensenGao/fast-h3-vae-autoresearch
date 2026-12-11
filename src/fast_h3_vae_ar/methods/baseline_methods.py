"""FROZEN baseline & prior-reference methods for Fast-H3 VAE v2 AutoResearch.

1. `official_fast_h3_vae_v2` (1.00x Primary Baseline):
   Exact official Open-H3-IC `FastVAE` (`fast_h3_vae_v2_24l.safetensors`, 24-layer
   `NonCausalViTDecoder` running on `NonCausalFast3` CUDA-graphed BF16 engine).
2. `ref_fastvae7c_nvfp4` (Prior Phase-3 Intermediate Reference):
   Our Phase-3 `FastVAE7CEngine` (B1..22 unfused NVFP4 Attn+FFN, BF16 FA4 window attn,
   CUDA graph, official unpatch + revert_tensor -> uint8 RGB).
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from ..harness import VAEDecoderMethod
from ..paths import TARGET_LATENT_SHAPE, ensure_upstream_imports


class OfficialFastH3VAEv2(VAEDecoderMethod):
    name = "official_fast_h3_vae_v2"
    description = "Official Open-H3-IC Fast-H3 VAE v2 (fast_h3_vae_v2_24l.safetensors, NonCausalFast3 BF16, 1.00x baseline)."
    tier = "baseline"

    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        ensure_upstream_imports()
        from ref2va_ic.fast_vae import FastVAE

        self.vae = FastVAE(weights_path, base_model_dir, engine="fast", device=device)
        # Pre-build & capture CUDA graph for (37, 90, 160) outside per-clip decode timing
        dummy = torch.zeros(TARGET_LATENT_SHAPE, dtype=torch.bfloat16, device=device)
        _ = self.vae.decode_frames(dummy)
        torch.cuda.synchronize()
        del dummy
        return {"engine": self.vae.engine, "weights": weights_path.name, "layers": 24, "dtype": "bf16"}

    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        return self.vae.decode_frames(z_gpu)[:real_frames]

    def teardown(self) -> None:
        if hasattr(self, "vae"):
            del self.vae
        super().teardown()


class RefFastVAE7CNVFP4(VAEDecoderMethod):
    name = "ref_fastvae7c_nvfp4"
    description = "Prior Phase-3 reference: FastVAE7CEngine (B1..22 unfused NVFP4 Attn+FFN, BF16 FA4 window attn)."
    tier = "ref"

    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        ensure_upstream_imports()
        from h3_3step.methods._pipeline_7c_kernels import FastVAE7CEngine
        from ref2va_ic.fast_vae import FastVAE
        from ref2va_ic.fast_vae.noncausal_fast import _nc_unpatch_kernel
        import triton

        self._unpatch_kernel = _nc_unpatch_kernel
        self._triton = triton
        self.vae = FastVAE(weights_path, base_model_dir, engine="fast", device=device)
        _, T, H, W = TARGET_LATENT_SHAPE
        base_eng = self.vae._get(T, H, W)
        # Drop baseline CUDA graph to free memory before capturing FastVAE7CEngine graph
        base_eng.graph = None
        gc.collect()
        torch.cuda.empty_cache()

        self.eng = FastVAE7CEngine(
            base_eng,
            fp8_skip_layers=(0, 23),
            nvfp4_ffn_layers=tuple(range(1, 23)),
            nvfp4_attn_layers=tuple(range(1, 23)),
            gemm_backend="scaled_mm_fast",
            norm_fp8_1pass_scale=0.05,
            cuda_graph=True,
        )
        self.mean = self.vae.mean
        self.std = self.vae.std
        return {"engine": "FastVAE7CEngine", "nvfp4_layers": "1..22", "attn_dtype": "bf16"}

    @torch.no_grad()
    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        z5 = z_gpu.transpose(0, 1)[None].float().contiguous()
        self.eng.replay(z5)
        e = self.eng.base
        out = torch.empty((1, 3, e.NF, e.H * 16, e.W * 16), device=e.dev, dtype=torch.float32)
        self._unpatch_kernel[(e.T * e.H * 3 * 4 * 16,)](
            e.G, e.bhead, out, e.H, e.W, e.NF, e.r.block, e.r.frames_to_trim,
            BLOCK=self._triton.next_power_of_2(e.W * 16), num_warps=4,
        )
        return (out * self.std + self.mean).clamp_(0, 1).mul_(255).round_().to(torch.uint8)[0].permute(1, 2, 3, 0)[:real_frames]

    def teardown(self) -> None:
        for attr in ("eng", "vae"):
            if hasattr(self, attr):
                delattr(self, attr)
        super().teardown()


METHODS: dict[str, type[VAEDecoderMethod]] = {
    "official_fast_h3_vae_v2": OfficialFastH3VAEv2,
    "ref_fastvae7c_nvfp4": RefFastVAE7CNVFP4,
}

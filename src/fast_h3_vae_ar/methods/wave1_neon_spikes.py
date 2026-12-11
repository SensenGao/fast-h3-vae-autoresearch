"""Wave 1 Neon 100x Parallel Spikes for Strictly Training-Free Fast-H3 VAE v2 Decoding (1x GB200).

Engine: `FastH3VAENeonEngine` (CUDA-graphed, zero dynamic allocations inside replay), composing:
  - BF16 residual stream (Wave 0: 61.57 dB, seam=1.0007, 2x less residual HBM traffic!)
  - 1-pass Fused `ResidNorm -> NVFP4` (Blackwell PTX, eliminates 44 BF16 `e.h` sweeps!)
  - 1-pass Static-Scale PTX `obuf/abuf -> NVFP4` (Wave 0: amax(obuf)<=10.9, amax(abuf)<=96.5!)
  - 1-pass Fused `_vae_qkv_post_fast_kernel` -> Native `sm_100` FP8 FlashAttention-4!
  - Conditional/Strided Global-K (`skip B4..20` + `stride=8` on `B0..3, B21..22` -> >95% of 200 GB eliminated at >61 dB!)
  - Training-free SwiGLU `shrink_ffn` width pruning (`8192 -> 6144 / 4096 / 3072`, Wave 0: 52-66 dB/layer!)
  - Asymmetric whole/Attn/FFN block skipping inside the `B07..B17` redundancy valley!
  - Interior Window-Attention compression (`frame-only 1x16x16` or `spatial 8x8`, 4-5x fewer attn FLOPs!)
  - Affine-folded BF16 `proj_out` + Fused `_vae_unpatch_rgb_u8_fused_kernel` (-50ms at 0.00 dB loss!)
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import triton

from ..harness import VAEDecoderMethod
from ..paths import TARGET_LATENT_SHAPE, VAE_EXP_ROOT, ensure_upstream_imports
from ._vae_neon_kernels import (
    _vae_qkv_post_fast_kernel,
    _vae_quant_nvfp4_1pass_into_kernel,
    _vae_resid_add_only_kernel,
    _vae_resid_ln_bf16_kernel,
    _vae_resid_norm_bf16_kernel,
    _vae_resid_norm_nvfp4_1pass_kernel,
    _vae_unpatch_rgb_u8_fused_kernel,
    build_custom_window_geo,
    build_strided_global_map,
    fold_affine_rgb_head,
)


@dataclass(frozen=True)
class NeonVAEConfig:
    bf16_residual: bool = True
    fused_rgb_head: bool = True
    # Linear precision per layer: layers in nvfp4_layers -> NVFP4; in fp8_layers -> FP8 _scaled_mm; else BF16
    nvfp4_layers: tuple[int, ...] = tuple(range(1, 22))
    fp8_layers: tuple[int, ...] = (0, 22, 23)
    # Tight calibrated 1-pass NVFP4 per-tensor scales (Wave 0 exact amax: h1/h2<=22.8, o<=10.9, a<=96.5)
    pts_h: float = 0.02        # cap = 53.76 (>2.3x headroom)
    pts_o: float = 0.01        # cap = 26.88 (>2.4x headroom)
    pts_a: float = 0.08        # cap = 215.0 (>2.2x headroom)
    # FP8 FlashAttention-4 window attention layers & static 1-pass Q/K/V descales (q,k<=7.7, v<=15.1)
    fp8_attn_layers: tuple[int, ...] = ()
    fp8_q_descale: float = 1.0 / 32.0   # cap = 14.0
    fp8_k_descale: float = 1.0 / 32.0   # cap = 14.0
    fp8_v_descale: float = 1.0 / 16.0   # cap = 28.0
    # Global-token attention schedule (layers outside glob_attn_layers skip kgp/vgp write + glob FA4!)
    glob_attn_layers: tuple[int, ...] = (0, 1, 2, 3, 21, 22)
    glob_stride: int = 8
    # Training-free SwiGLU channel width pruning: {layer_idx: keep_width} (multiple of 64)
    ffn_keep_widths: tuple[tuple[int, int], ...] = ()
    # Asymmetric sub-layer & whole-block skipping (disjoint from B0, B21..23 anchors!)
    skip_whole_blocks: tuple[int, ...] = ()
    skip_attn_blocks: tuple[int, ...] = ()
    skip_ffn_blocks: tuple[int, ...] = ()
    # Interior window-attention compression (overrides default 5x16x16 window on specified layers)
    frame_only_attn_layers: tuple[int, ...] = ()   # win_t=1, win_hw=16 (256 toks -> 5x fewer FLOPs)
    spatial8_attn_layers: tuple[int, ...] = ()     # win_t=5, win_hw=8  (320 toks -> 4x fewer FLOPs)
    # GEMM tuning & CUDA graph
    quack_tuned: bool = False
    cuda_graph: bool = True


def slice_swiglu_weights(
    w1_uninterleaved: torch.Tensor,
    b1_uninterleaved: torch.Tensor,
    w2: torch.Tensor,
    keep_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice SwiGLU `[gate | up]` (`2*I, D`) and `w2` (`D, I`) to `keep_idx`, returning interleaved `(w1_int, b1_int, w2_sub)`."""
    I = int(w2.shape[1])
    gate_w = w1_uninterleaved[:I].index_select(0, keep_idx)
    up_w = w1_uninterleaved[I:].index_select(0, keep_idx)
    gate_b = b1_uninterleaved[:I].index_select(0, keep_idx)
    up_b = b1_uninterleaved[I:].index_select(0, keep_idx)
    K = int(keep_idx.numel())
    w1_int = torch.stack([gate_w, up_w], dim=1).reshape(2 * K, -1).contiguous()
    b1_int = torch.stack([gate_b, up_b], dim=1).reshape(2 * K).contiguous()
    w2_sub = w2.index_select(1, keep_idx).contiguous()
    return w1_int, b1_int, w2_sub


class FastH3VAENeonEngine:
    """CUDA-graphed Blackwell sm_100 engine for Fast-H3 VAE v2 Neon 100x acceleration."""

    def __init__(
        self,
        ref_model: Any,
        cfg: NeonVAEConfig,
        T: int,
        H: int,
        W: int,
        *,
        ch_importance: Optional[torch.Tensor] = None,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        from h3_3step.methods._blackwell_2c_kernels import to_nvfp4_operand_fast
        from h3_3step.methods._blackwell_kernels import FP8LinearWeight
        from quack.blockscaled.operand import BlockScaledOperand, NVFP4
        from ref2va_ic.fast_vae.fused_kernels import _interleave

        self.r = ref_model
        self.cfg = cfg
        self.T, self.H, self.W = T, H, W
        self.heads = int(ref_model.heads)
        self.dh = int(ref_model.dh)
        self.D = self.heads * self.dh
        self.dev = ref_model.register_tokens.device
        self.tb = int(ref_model.block)
        self.ntrim = int(ref_model.frames_to_trim)
        self.nb = (T + self.tb - 1) // self.tb
        self.S = int(ref_model.register_tokens.shape[1]) + 1
        self.N = T * H * W
        self.M = self.N + self.nb * self.S
        self.L = len(ref_model.blocks)
        self.NF = T * 4 - self.ntrim * ((T - 1) // self.tb + 1)

        # Input affine fold: z_norm -> e = A z + c (exact NonCausalFast3 input fold)
        Wc = ref_model.post_quant_conv.weight.detach().float().reshape(24, 24)
        bc = ref_model.post_quant_conv.bias.detach().float()
        We = ref_model.x_embedder.weight.detach().float()
        be = ref_model.x_embedder.bias.detach().float()
        std = ref_model.latents_std.float().to(self.dev)
        mean = ref_model.latents_mean.float().to(self.dev)
        self._A = (We @ Wc * std[None, :]).contiguous()
        self._c = (We @ (Wc @ mean + bc) + be).contiguous()

        # Global token initialization (exact match to NonCausalFast.g0)
        x_dtype = torch.bfloat16 if cfg.bf16_residual else torch.float32
        self.g0 = (
            torch.cat([ref_model.register_tokens[0].detach(), ref_model.register_tokens.new_zeros(1, self.D)], 0)
            .to(torch.bfloat16)
            .to(x_dtype)
            .repeat(self.nb, 1)
            .contiguous()
        )

        # Output head (affine-folded RGB uint8 vs official FP32 G)
        self.ln_w = ref_model.norm_out.weight.detach().float().contiguous()
        self.ln_b = ref_model.norm_out.bias.detach().float().contiguous()
        f32_eps = float(torch.finfo(torch.float32).eps)
        self.ln_eps = float(ref_model.norm_out.eps) if ref_model.norm_out.eps is not None else f32_eps
        self.pixel_mean = torch.tensor(pixel_mean, device=self.dev).view(1, 3, 1, 1, 1)
        self.pixel_std = torch.tensor(pixel_std, device=self.dev).view(1, 3, 1, 1, 1)
        if cfg.fused_rgb_head:
            self._whead_rgb, self._bhead_rgb = fold_affine_rgb_head(
                ref_model.proj_out.weight, ref_model.proj_out.bias, pixel_mean, pixel_std
            )
            self._G_bf16 = torch.empty((self.N, 3072), dtype=torch.bfloat16, device=self.dev)
            self._out_u8 = torch.empty((self.NF, H * 16, W * 16, 3), dtype=torch.uint8, device=self.dev)
        else:
            self._whead_bf = ref_model.proj_out.weight.detach().to(torch.bfloat16).contiguous()
            self._bhead_f32 = ref_model.proj_out.bias.detach().float().contiguous()
            self._G_f32 = torch.empty((self.N, 3072), dtype=torch.float32, device=self.dev)

        # Build window geometries: default even(0)/odd(1) + optional frame-only / spatial-8x8!
        self.geos: dict[str, dict[str, Any]] = {}
        self.geos["even"] = build_custom_window_geo(
            ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window, shift_t=0, shift_hw=0,
            nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
        )
        self.geos["odd"] = build_custom_window_geo(
            ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window,
            shift_t=ref_model.t_shift, shift_hw=ref_model.window // 2,
            nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
        )
        if cfg.frame_only_attn_layers:
            self.geos["frame_even"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=1, win_hw=ref_model.window, shift_t=0, shift_hw=0,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )
            self.geos["frame_odd"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=1, win_hw=ref_model.window, shift_t=0, shift_hw=ref_model.window // 2,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )
        if cfg.spatial8_attn_layers:
            self.geos["sp8_even"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=8, shift_t=0, shift_hw=0,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )
            self.geos["sp8_odd"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=8, shift_t=ref_model.t_shift, shift_hw=4,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )

        # Assign per-layer geometry key
        self.layer_geo_key: list[str] = []
        frame_set = set(cfg.frame_only_attn_layers)
        sp8_set = set(cfg.spatial8_attn_layers)
        for li in range(self.L):
            odd = (li % 2 == 1)
            if li in frame_set:
                self.layer_geo_key.append("frame_odd" if odd else "frame_even")
            elif li in sp8_set:
                self.layer_geo_key.append("sp8_odd" if odd else "sp8_even")
            else:
                self.layer_geo_key.append("odd" if odd else "even")

        max_total_k = max(int(g["total_k"]) for g in self.geos.values())

        # Strided global-attention key map (compact!)
        self.glob_set = set(cfg.glob_attn_layers)
        if self.glob_set:
            self.kgpos_map, self.g_cuq, self.g_cuk, self.g_total_k, self.g_maxk = build_strided_global_map(
                T, H, W, self.nb, self.tb, self.S, cfg.glob_stride, device=self.dev,
            )
        else:
            self.kgpos_map = torch.empty((1,), dtype=torch.int32, device=self.dev)
            self.g_cuq = self.g_cuk = torch.empty((1,), dtype=torch.int32, device=self.dev)
            self.g_total_k, self.g_maxk = 1, 1

        # Static FP8 descales per geometry (shape: (num_windows, heads))
        self.fp8_attn_set = set(cfg.fp8_attn_layers)
        self.geo_fp8_descales: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if self.fp8_attn_set:
            for gname, g in self.geos.items():
                nw = int(g["cu_q"].numel()) - 1
                qd = torch.full((nw, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev)
                kd = torch.full((nw, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev)
                vd = torch.full((nw, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev)
                self.geo_fp8_descales[gname] = (qd, kd, vd)
            self.glob_fp8_descales = (
                torch.full((self.nb, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev),
                torch.full((self.nb, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev),
                torch.full((self.nb, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev),
            )

        # Quantize & slice per-layer weights
        nvfp4_set = set(cfg.nvfp4_layers)
        fp8_set = set(cfg.fp8_layers)
        width_map = dict(cfg.ffn_keep_widths)
        self.skip_whole = set(cfg.skip_whole_blocks)
        self.skip_attn = set(cfg.skip_attn_blocks)
        self.skip_ffn = set(cfg.skip_ffn_blocks)

        self.layers: list[dict[str, Any]] = []
        used_widths: set[int] = set()
        with torch.no_grad():
            for li in range(self.L):
                blk = ref_model.blocks[li]
                if li in self.skip_whole:
                    self.layers.append({"skipped": True})
                    continue

                if li in nvfp4_set:
                    mode = "nvfp4"
                elif li in fp8_set:
                    mode = "fp8"
                else:
                    mode = "bf16"

                rec: dict[str, Any] = {
                    "skipped": False,
                    "mode": mode,
                    "do_attn": li not in self.skip_attn,
                    "do_ffn": li not in self.skip_ffn,
                    "do_glob": (li in self.glob_set) and (li < self.L - 1) and (li not in self.skip_attn),
                    "fp8_attn": li in self.fp8_attn_set,
                    "n1": blk.norm1.weight.detach().float().contiguous(),
                    "eps1": float(blk.norm1.eps) if blk.norm1.eps is not None else f32_eps,
                    "n2": blk.norm2.weight.detach().float().contiguous(),
                    "eps2": float(blk.norm2.eps) if blk.norm2.eps is not None else f32_eps,
                    "s1": blk.scale1.detach().float().contiguous(),
                    "s2": blk.scale2.detach().float().contiguous(),
                    "epsq": float(blk.attn.norm_q.eps) if blk.attn.norm_q.eps is not None else f32_eps,
                }

                # Attention weights
                if rec["do_attn"]:
                    wqkv = blk.attn.to_qkv.weight.detach().to(torch.bfloat16).contiguous()
                    bqkv = blk.attn.to_qkv.bias.detach().to(torch.bfloat16).contiguous()
                    wo = blk.attn.to_out.weight.detach().to(torch.bfloat16).contiguous()
                    bo = blk.attn.to_out.bias.detach().to(torch.bfloat16).contiguous()
                    rec["bqkv"], rec["bo"] = bqkv, bo
                    if mode == "nvfp4":
                        rec["wqkv_nv4"] = to_nvfp4_operand_fast(wqkv).mT
                        rec["wo_nv4"] = to_nvfp4_operand_fast(wo).mT
                    elif mode == "fp8":
                        q_qkv = FP8LinearWeight(wqkv, mode="tensorwise", fast_accum=True)
                        q_o = FP8LinearWeight(wo, mode="tensorwise", fast_accum=True)
                        rec["wqkv_t"], rec["sqkv"] = q_qkv.w_t, q_qkv.w_scale.float().reshape(1)
                        rec["wo_t"], rec["so"] = q_o.w_t, q_o.w_scale.float().reshape(1)
                    else:
                        rec["wqkv_t"] = wqkv.t().contiguous()
                        rec["wo_t"] = wo.t().contiguous()

                # FFN weights (with optional training-free shrink_ffn!)
                if rec["do_ffn"]:
                    w1_raw = blk.ff.w1.weight.detach().to(torch.bfloat16)
                    b1_raw = blk.ff.w1.bias.detach().to(torch.bfloat16)
                    w2_raw = blk.ff.w2.weight.detach().to(torch.bfloat16)
                    b2_raw = blk.ff.w2.bias.detach().to(torch.bfloat16).contiguous()
                    orig_I = int(w2_raw.shape[1])
                    keep_I = int(width_map.get(li, orig_I))
                    if keep_I < orig_I:
                        assert ch_importance is not None, "ch_importance required for shrink_ffn"
                        imp = ch_importance[li].to(w2_raw.device)
                        keep_idx = torch.topk(imp, keep_I).indices.sort().values
                        w1_int, b1_int, w2_sub = slice_swiglu_weights(w1_raw, b1_raw, w2_raw, keep_idx)
                    else:
                        w1_int = _interleave(w1_raw)
                        b1_int = _interleave(b1_raw)
                        w2_sub = w2_raw.contiguous()
                    rec["inter"] = keep_I
                    rec["b1"], rec["b2"] = b1_int, b2_raw
                    used_widths.add(keep_I)
                    if mode == "nvfp4":
                        rec["w1_nv4"] = to_nvfp4_operand_fast(w1_int).mT
                        rec["w2_nv4"] = to_nvfp4_operand_fast(w2_sub).mT
                    elif mode == "fp8":
                        q_1 = FP8LinearWeight(w1_int, mode="tensorwise", fast_accum=True)
                        q_2 = FP8LinearWeight(w2_sub, mode="tensorwise", fast_accum=True)
                        rec["w1_t"], rec["s1w"] = q_1.w_t, q_1.w_scale.float().reshape(1)
                        rec["w2_t"], rec["s2w"] = q_2.w_t, q_2.w_scale.float().reshape(1)
                    else:
                        rec["w1_t"] = w1_int.t().contiguous()
                        rec["w2_t"] = w2_sub.t().contiguous()

                self.layers.append(rec)

        max_inter = max(used_widths) if used_widths else 8192

        # Static pre-allocated scratch buffers (100% CUDA-Graph safe, compact!)
        self.z_in = torch.empty((1, T, 24, H, W), dtype=torch.float32, device=self.dev)
        self._zt = torch.empty((self.N, 24), dtype=torch.float32, device=self.dev)
        self._x_f32_tmp = torch.empty((self.N, self.D), dtype=torch.float32, device=self.dev) if cfg.bf16_residual else None
        self.x = torch.empty((self.M, self.D), dtype=x_dtype, device=self.dev)
        self.ybuf = torch.empty((self.M, self.D), dtype=torch.bfloat16, device=self.dev)
        self.h = torch.empty((self.M, self.D), dtype=torch.bfloat16, device=self.dev)
        self.qkv = torch.empty((self.M, 3 * self.D), dtype=torch.bfloat16, device=self.dev)
        self.obuf = torch.empty((self.M, self.D), dtype=torch.bfloat16, device=self.dev)
        self.abuf_pool = torch.empty((self.M, max_inter), dtype=torch.bfloat16, device=self.dev)
        self._hln = torch.empty((self.N, self.D), dtype=torch.bfloat16, device=self.dev)
        self.ident = torch.arange(self.M, dtype=torch.int32, device=self.dev)

        # Attention Q/K/V static buffers (BF16 and/or FP8 depending on config)
        need_bf16_attn = any((not r["skipped"]) and r["do_attn"] and (not r["fp8_attn"]) for r in self.layers)
        need_fp8_attn = any((not r["skipped"]) and r["do_attn"] and r["fp8_attn"] for r in self.layers)
        if need_bf16_attn:
            self.qo_bf = torch.empty((self.M, self.heads, self.dh), dtype=torch.bfloat16, device=self.dev)
            self.kp_bf = torch.empty((max_total_k, self.heads, self.dh), dtype=torch.bfloat16, device=self.dev)
            self.vp_bf = torch.empty((max_total_k, self.heads, self.dh), dtype=torch.bfloat16, device=self.dev)
            self.kgp_bf = torch.empty((self.g_total_k, self.heads, self.dh), dtype=torch.bfloat16, device=self.dev)
            self.vgp_bf = torch.empty((self.g_total_k, self.heads, self.dh), dtype=torch.bfloat16, device=self.dev)
        if need_fp8_attn:
            self.qo_fp8 = torch.empty((self.M, self.heads, self.dh), dtype=torch.float8_e4m3fn, device=self.dev)
            self.kp_fp8 = torch.empty((max_total_k, self.heads, self.dh), dtype=torch.float8_e4m3fn, device=self.dev)
            self.vp_fp8 = torch.empty((max_total_k, self.heads, self.dh), dtype=torch.float8_e4m3fn, device=self.dev)
            self.kgp_fp8 = torch.empty((self.g_total_k, self.heads, self.dh), dtype=torch.float8_e4m3fn, device=self.dev)
            self.vgp_fp8 = torch.empty((self.g_total_k, self.heads, self.dh), dtype=torch.float8_e4m3fn, device=self.dev)

        # Static pre-allocated FP8 linear scratch (for boundary FP8 blocks)
        need_fp8_lin = any((not r["skipped"]) and r["mode"] == "fp8" for r in self.layers)
        if need_fp8_lin:
            self._h_fp8 = torch.empty((self.M, self.D), dtype=torch.float8_e4m3fn, device=self.dev)
            self._h_sc = torch.empty((1,), dtype=torch.float32, device=self.dev)
            self._a_fp8_pool = torch.empty((self.M, max_inter), dtype=torch.float8_e4m3fn, device=self.dev)
            self._a_sc = torch.empty((1,), dtype=torch.float32, device=self.dev)
            self._slots = torch.zeros((64,), dtype=torch.int32, device=self.dev)

        # Static pre-allocated SM100 NVFP4 operand buffers (ZERO dynamic allocs inside CUDA Graph!)
        self.rm = (self.M + 127) // 128
        self._pts_h = torch.tensor([float(cfg.pts_h)], dtype=torch.float32, device=self.dev)
        self._pts_o = torch.tensor([float(cfg.pts_o)], dtype=torch.float32, device=self.dev)
        self._pts_a = torch.tensor([float(cfg.pts_a)], dtype=torch.float32, device=self.dev)

        rk_d = self.D // 64
        self._q_d_u8 = torch.empty((self.M, self.D // 2), dtype=torch.uint8, device=self.dev)
        self._sf_d = torch.empty((self.rm, rk_d, 32, 4, 4), dtype=torch.float8_e4m3fn, device=self.dev)
        q_d_fp4 = self._q_d_u8.view(torch.float4_e2m1fn_x2)
        self._op_h = BlockScaledOperand(qdata=q_d_fp4, scale=self._sf_d, format=NVFP4, per_tensor_scale=self._pts_h, orig_dtype=torch.bfloat16, quant_dim=-1)
        self._op_o = BlockScaledOperand(qdata=q_d_fp4, scale=self._sf_d, format=NVFP4, per_tensor_scale=self._pts_o, orig_dtype=torch.bfloat16, quant_dim=-1)

        # Per-width NVFP4 operands for FFN `abuf -> w2` (sharing underlying raw memory!)
        self._q_i_raw = torch.empty((self.M * (max_inter // 2),), dtype=torch.uint8, device=self.dev)
        self._sf_i_raw = torch.empty((self.rm * (max_inter // 64) * 512,), dtype=torch.float8_e4m3fn, device=self.dev)
        self._op_a_by_w: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        for w_i in used_widths:
            rk_i = w_i // 64
            qi = self._q_i_raw[: self.M * (w_i // 2)].view(self.M, w_i // 2)
            sfi = self._sf_i_raw[: self.rm * rk_i * 512].view(self.rm, rk_i, 32, 4, 4)
            op = BlockScaledOperand(
                qdata=qi.view(torch.float4_e2m1fn_x2), scale=sfi, format=NVFP4,
                per_tensor_scale=self._pts_a, orig_dtype=torch.bfloat16, quant_dim=-1,
            )
            self._op_a_by_w[w_i] = (qi, sfi, op)

        # Warmup & capture CUDA Graph
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        with torch.no_grad():
            self._step()
        torch.cuda.synchronize()
        if cfg.cuda_graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            torch.cuda.synchronize()

    def _run_resid_norm(
        self,
        want_nvfp4: bool,
        *,
        src_ptr: torch.Tensor,
        scale_ptr: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        add: bool,
        use_src: bool,
    ) -> None:
        if want_nvfp4:
            _vae_resid_norm_nvfp4_1pass_kernel[(self.rm * 4,)](
                self.x, self.ybuf, src_ptr, scale_ptr, norm_w,
                self._q_d_u8, self._sf_d.reshape(-1), self._pts_h,
                self.M, D=self.D, EPS=eps, ADD=add, USE_SRC=use_src, num_warps=4,
            )
        else:
            _vae_resid_norm_bf16_kernel[(self.M,)](
                self.x, self.ybuf, src_ptr, scale_ptr, norm_w, self.h,
                D=self.D, EPS=eps, ADD=add, USE_SRC=use_src, num_warps=8,
            )

    @torch.no_grad()
    def _step(self) -> None:
        from flash_attn.cute.interface import _flash_attn_fwd
        from h3_3step.methods._blackwell_2c_kernels import quantize_fp8_tensorwise_into
        from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act

        cfg = self.cfg
        N, M, D = self.N, self.M, self.D
        tuned = bool(cfg.quack_tuned)

        # 1. Fused input projection: z -> x[:N], global init -> x[N:]
        self._zt.copy_(self.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
        if cfg.bf16_residual:
            torch.addmm(self._c, self._zt, self._A.t(), out=self._x_f32_tmp)
            self.x[:N].copy_(self._x_f32_tmp.to(torch.bfloat16))
        else:
            torch.addmm(self._c, self._zt, self._A.t(), out=self.x[:N])
            self.x[:N].copy_(self.x[:N].to(torch.bfloat16))
        self.x[N:].copy_(self.g0)

        # Track deferred residual add so skipped sub-layers / whole blocks fuse seamlessly!
        pending_add = False
        pending_src = self.ident
        pending_use_src = False
        pending_scale = self.layers[0]["s1"] if not self.layers[0]["skipped"] else self.x[0]

        for li in range(self.L):
            rec = self.layers[li]
            if rec["skipped"]:
                continue
            mode = rec["mode"]
            gname = self.layer_geo_key[li]
            g = self.geos[gname]

            # --- Attention sub-layer ---
            if rec["do_attn"]:
                self._run_resid_norm(
                    want_nvfp4=(mode == "nvfp4"),
                    src_ptr=pending_src, scale_ptr=pending_scale,
                    norm_w=rec["n1"], eps=rec["eps1"],
                    add=pending_add, use_src=pending_use_src,
                )
                pending_add = False

                if mode == "nvfp4":
                    qgemm(self._op_h, rec["wqkv_nv4"], bias=rec["bqkv"], out=self.qkv, tuned=tuned)
                elif mode == "fp8":
                    quantize_fp8_tensorwise_into(self.h, self._h_fp8, self._h_sc, self._slots)
                    torch._scaled_mm(
                        self._h_fp8, rec["wqkv_t"], scale_a=self._h_sc, scale_b=rec["sqkv"],
                        bias=rec["bqkv"], out_dtype=torch.bfloat16, use_fast_accum=True, out=self.qkv,
                    )
                else:
                    torch.addmm(rec["bqkv"], self.h, rec["wqkv_t"], out=self.qkv)

                use_fp8_a = rec["fp8_attn"]
                do_glob = rec["do_glob"]
                if use_fp8_a:
                    qo, kp, vp, kgp, vgp = self.qo_fp8, self.kp_fp8, self.vp_fp8, self.kgp_fp8, self.vgp_fp8
                    inv_q = 1.0 / float(cfg.fp8_q_descale)
                    inv_k = 1.0 / float(cfg.fp8_k_descale)
                    inv_v = 1.0 / float(cfg.fp8_v_descale)
                else:
                    qo, kp, vp, kgp, vgp = self.qo_bf, self.kp_bf, self.vp_bf, self.kgp_bf, self.vgp_bf
                    inv_q = inv_k = inv_v = 1.0

                _vae_qkv_post_fast_kernel[(M,)](
                    self.qkv, qo, kp, vp, kgp, vgp,
                    g["cos"], g["sin"], g["qpos"], g["kpos"], self.kgpos_map, g["gwin"],
                    inv_q, inv_k, inv_v,
                    N, self.S, MAXW=g["maxw"], HEADS=self.heads, DH=self.dh, RD=g["rd"],
                    EPS=rec["epsq"], OUT_FP8=use_fp8_a, WRITE_GLOB=do_glob, num_warps=4,
                )

                if use_fp8_a:
                    qd, kd, vd = self.geo_fp8_descales[gname]
                    _flash_attn_fwd(
                        qo[:N], kp[: g["total_k"]], vp[: g["total_k"]],
                        cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                        max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                        q_descale=qd, k_descale=kd, v_descale=vd,
                        out=self.obuf[:N].view(N, self.heads, self.dh),
                    )
                    if do_glob:
                        gqd, gkd, gvd = self.glob_fp8_descales
                        _flash_attn_fwd(
                            qo[N:], kgp, vgp,
                            cu_seqlens_q=self.g_cuq, cu_seqlens_k=self.g_cuk,
                            max_seqlen_q=self.S, max_seqlen_k=self.g_maxk,
                            q_descale=gqd, k_descale=gkd, v_descale=gvd,
                            out=self.obuf[N:].view(M - N, self.heads, self.dh),
                        )
                    elif li < self.L - 1:
                        self.obuf[N:].zero_()
                else:
                    _flash_attn_fwd(
                        qo[:N], kp[: g["total_k"]], vp[: g["total_k"]],
                        cu_seqlens_q=g["cu_q"], cu_seqlens_k=g["cu_k"],
                        max_seqlen_q=g["max_q"], max_seqlen_k=g["max_k"],
                        out=self.obuf[:N].view(N, self.heads, self.dh),
                    )
                    if do_glob:
                        _flash_attn_fwd(
                            qo[N:], kgp, vgp,
                            cu_seqlens_q=self.g_cuq, cu_seqlens_k=self.g_cuk,
                            max_seqlen_q=self.S, max_seqlen_k=self.g_maxk,
                            out=self.obuf[N:].view(M - N, self.heads, self.dh),
                        )
                    elif li < self.L - 1:
                        self.obuf[N:].zero_()

                if mode == "nvfp4":
                    rk_d = D // 64
                    _vae_quant_nvfp4_1pass_into_kernel[(self.rm * 4, triton.cdiv(rk_d, 4))](
                        self.obuf, self._q_d_u8, self._sf_d.reshape(-1), self._pts_o,
                        M, K=D, stride_xm=D, rk=rk_d, UNROLL_K=4, num_warps=4,
                    )
                    qgemm(self._op_o, rec["wo_nv4"], bias=rec["bo"], out=self.ybuf, tuned=tuned)
                elif mode == "fp8":
                    quantize_fp8_tensorwise_into(self.obuf, self._h_fp8, self._h_sc, self._slots)
                    torch._scaled_mm(
                        self._h_fp8, rec["wo_t"], scale_a=self._h_sc, scale_b=rec["so"],
                        bias=rec["bo"], out_dtype=torch.bfloat16, use_fast_accum=True, out=self.ybuf,
                    )
                else:
                    qgemm(self.obuf, rec["wo_t"], bias=rec["bo"], out=self.ybuf, tuned=tuned)

                pending_add = True
                pending_src = g["src"]
                pending_use_src = True
                pending_scale = rec["s1"]

            # --- FFN sub-layer ---
            if rec["do_ffn"]:
                self._run_resid_norm(
                    want_nvfp4=(mode == "nvfp4"),
                    src_ptr=pending_src, scale_ptr=pending_scale,
                    norm_w=rec["n2"], eps=rec["eps2"],
                    add=pending_add, use_src=pending_use_src,
                )
                pending_add = False

                w_i = rec["inter"]
                abuf = self.abuf_pool[:, :w_i] if w_i == self.abuf_pool.shape[1] else self.abuf_pool.reshape(-1)[: M * w_i].view(M, w_i)

                if mode == "nvfp4":
                    qgemm_act(
                        self._op_h, rec["w1_nv4"], bias=rec["b1"], activation="swiglu",
                        store_preact=False, postact_out=abuf, tuned=tuned,
                    )
                    qi, sfi, op_a = self._op_a_by_w[w_i]
                    rk_i = w_i // 64
                    _vae_quant_nvfp4_1pass_into_kernel[(self.rm * 4, triton.cdiv(rk_i, 4))](
                        abuf, qi, sfi.reshape(-1), self._pts_a,
                        M, K=w_i, stride_xm=w_i, rk=rk_i, UNROLL_K=4, num_warps=4,
                    )
                    qgemm(op_a, rec["w2_nv4"], bias=rec["b2"], out=self.ybuf, tuned=tuned)
                elif mode == "fp8":
                    quantize_fp8_tensorwise_into(self.h, self._h_fp8, self._h_sc, self._slots)
                    qgemm_act(
                        self._h_fp8, rec["w1_t"], bias=rec["b1"], alpha=(self._h_sc * rec["s1w"]),
                        activation="swiglu", store_preact=False, postact_out=abuf, tuned=tuned,
                    )
                    a_fp8 = self._a_fp8_pool.reshape(-1)[: M * w_i].view(M, w_i)
                    quantize_fp8_tensorwise_into(abuf, a_fp8, self._a_sc, self._slots)
                    torch._scaled_mm(
                        a_fp8, rec["w2_t"], scale_a=self._a_sc, scale_b=rec["s2w"],
                        bias=rec["b2"], out_dtype=torch.bfloat16, use_fast_accum=True, out=self.ybuf,
                    )
                else:
                    qgemm_act(
                        self.h, rec["w1_t"], bias=rec["b1"], activation="swiglu",
                        store_preact=False, postact_out=abuf, tuned=tuned,
                    )
                    torch.addmm(rec["b2"], abuf, rec["w2_t"], out=self.ybuf)

                pending_add = True
                pending_src = self.ident
                pending_use_src = False
                pending_scale = rec["s2"]

        # Final residual flush (if pending_use_src=True because last FFN skipped) + Final LN
        if pending_add and pending_use_src:
            _vae_resid_add_only_kernel[(M,)](
                self.x, self.ybuf, pending_src, pending_scale, D=D, USE_SRC=True, num_warps=8,
            )
            pending_add = False

        _vae_resid_ln_bf16_kernel[(N,)](
            self.x, self.ybuf, pending_scale, self.ln_w, self.ln_b, self._hln,
            D=D, EPS=self.ln_eps, ADD=pending_add, num_warps=8,
        )

        # Output head -> RGB uint8 (fused inside CUDA graph!)
        if cfg.fused_rgb_head:
            torch.mm(self._hln, self._whead_rgb.t(), out_dtype=torch.bfloat16, out=self._G_bf16)
            _vae_unpatch_rgb_u8_fused_kernel[(self.T * self.H * 4 * 16,)](
                self._G_bf16, self._bhead_rgb, self._out_u8,
                self.H, self.W, self.NF, TB=self.tb, NTRIM=self.ntrim,
                BLOCK=triton.next_power_of_2(self.W * 16), num_warps=4,
            )
        else:
            torch.mm(self._hln, self._whead_bf.t(), out_dtype=torch.float32, out=self._G_f32)

    @torch.no_grad()
    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        z5 = z_gpu.transpose(0, 1)[None].float().contiguous()
        self.z_in.copy_(z5)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()
        if self.cfg.fused_rgb_head:
            return self._out_u8[:real_frames]
        from ref2va_ic.fast_vae.noncausal_fast import _nc_unpatch_kernel
        out = torch.empty((1, 3, self.NF, self.H * 16, self.W * 16), device=self.dev, dtype=torch.float32)
        _nc_unpatch_kernel[(self.T * self.H * 3 * 4 * 16,)](
            self._G_f32, self._bhead_f32, out, self.H, self.W, self.NF, self.tb, self.ntrim,
            BLOCK=triton.next_power_of_2(self.W * 16), num_warps=4,
        )
        return (out * self.pixel_std + self.pixel_mean).clamp_(0, 1).mul_(255).round_().to(torch.uint8)[0].permute(1, 2, 3, 0)[:real_frames]


class NeonVAEMethod(VAEDecoderMethod):
    neon_cfg: NeonVAEConfig
    tier = "explore"

    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        ensure_upstream_imports()
        from ref2va_ic.fast_vae import FastVAE

        self._vae = FastVAE(weights_path, base_model_dir, engine="ref", device=device)
        ch_imp = None
        if self.neon_cfg.ffn_keep_widths:
            imp_p = VAE_EXP_ROOT / "profiles" / "wave0_swiglu_ch_imp_dev01.pt"
            assert imp_p.exists(), f"Missing dev4 SwiGLU channel importance: {imp_p}"
            ch_imp = torch.load(imp_p, map_location="cpu")

        _, T, H, W = TARGET_LATENT_SHAPE
        self.eng = FastH3VAENeonEngine(self._vae.model, self.neon_cfg, T, H, W, ch_importance=ch_imp)
        # Drop ref model GPU weights after engine owns quantized weights to minimize VRAM!
        del self._vae
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "engine": "FastH3VAENeonEngine",
            "bf16_residual": self.neon_cfg.bf16_residual,
            "fused_rgb_head": self.neon_cfg.fused_rgb_head,
            "n_nvfp4": len(self.neon_cfg.nvfp4_layers),
            "n_fp8_attn": len(self.neon_cfg.fp8_attn_layers),
            "n_glob_attn": len(self.neon_cfg.glob_attn_layers),
            "glob_stride": self.neon_cfg.glob_stride,
            "n_skip_whole": len(self.neon_cfg.skip_whole_blocks),
            "n_skip_attn": len(self.neon_cfg.skip_attn_blocks),
            "n_skip_ffn": len(self.neon_cfg.skip_ffn_blocks),
        }

    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        return self.eng.decode_frames(z_gpu, real_frames)

    def teardown(self) -> None:
        if hasattr(self, "eng"):
            del self.eng
        super().teardown()


# ---------------------------------------------------------------------------
# Wave 1 Parallel Neon 100x Spikes (10 orthogonal hypotheses!)
# ---------------------------------------------------------------------------
_ALL_24 = tuple(range(24))
_B1_21 = tuple(range(1, 22))
_B1_22 = tuple(range(1, 23))
_GLOB_BOUNDARY = (0, 1, 2, 3, 21, 22)


def _uniform_widths(w: int) -> tuple[tuple[int, int], ...]:
    return tuple((li, w) for li in range(24))


def _adapt_widths_4k_3k() -> tuple[tuple[int, int], ...]:
    # Wave-0: B0..3 & B18..23 = 4096 (59-64 dB!), interior B4..17 = 3072 (37.5%)
    return tuple((li, 4096 if (li <= 3 or li >= 18) else 3072) for li in range(24))


class W1S0FusedHeadBF16ResGlob8(NeonVAEMethod):
    name = "w1_s0_fused_head_bf16res_glob8"
    description = "Wave-1A Lossless Memory Control (>60 dB): BF16 resid + skip mid glob_attn + glob_stride=8 + fused affine RGB head (all BF16 GEMM/Attn)."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=(), fp8_layers=(), fp8_attn_layers=(),
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
    )


class W1S1FusedNVFP4_B1_21_BF16Attn(NeonVAEMethod):
    name = "w1_s1_fused_nvfp4_b1_21_bf16attn"
    description = "Wave-1A Tier-S Fused NVFP4 (B1..21, B0/22/23 FP8) + BF16 resid + glob8 + fused RGB head + BF16 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=(),
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
    )


class W1S2FusedNVFP4_B1_21_FP8Attn(NeonVAEMethod):
    name = "w1_s2_fused_nvfp4_b1_21_fp8attn"
    description = "Wave-1A Tier-S Full Blackwell Zero-Skip: 1-pass Fused NVFP4 (B1..21, B0/22/23 FP8) + Native FP8 FA4 (B1..22) + glob8 + fused RGB head."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
    )


class W1S3FusedNVFP4_All24_FP8AttnAll24(NeonVAEMethod):
    name = "w1_s3_fused_nvfp4_all24_fp8attn24"
    description = "Wave-1A All-24/24 1-Pass Fused NVFP4 + All-24/24 Native FP8 FA4 + BF16 resid + glob8 + fused RGB head."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_ALL_24, fp8_layers=(), fp8_attn_layers=_ALL_24,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
    )


class W1FFNShrink6144(NeonVAEMethod):
    name = "w1_ffn_shrink_6144_fp8attn"
    description = "Wave-1B Training-Free shrink_ffn 6144 (75%) across all 24L + 1-pass Fused NVFP4 (B1..21) + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
        ffn_keep_widths=_uniform_widths(6144),
    )


class W1FFNShrink4096(NeonVAEMethod):
    name = "w1_ffn_shrink_4096_fp8attn"
    description = "Wave-1B Training-Free shrink_ffn 4096 (50%!) across all 24L + 1-pass Fused NVFP4 (B1..21) + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
        ffn_keep_widths=_uniform_widths(4096),
    )


class W1FFNShrinkAdapt3072(NeonVAEMethod):
    name = "w1_ffn_shrink_adapt3k_fp8attn"
    description = "Wave-1B Adaptive shrink_ffn (4096 anchors / 3072 interior B4..17) + 1-pass Fused NVFP4 + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
        ffn_keep_widths=_adapt_widths_4k_3k(),
    )


class W1TierASkip4FFN4096(NeonVAEMethod):
    name = "w1_tierA_skip4_b17a_ffn4096"
    description = "Wave-1C Tier-A Crisp (~0.30s / 5x): skip 4 valley blocks (B10..13) + B17 Attn (54.9dB) + shrink_ffn 4096 + Fused NVFP4 + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
        ffn_keep_widths=_uniform_widths(4096),
        skip_whole_blocks=(10, 11, 12, 13),
        skip_attn_blocks=(17,),
    )


class W1TierBSkip8FFN4096(NeonVAEMethod):
    name = "w1_tierB_skip8_b17a_ffn4096"
    description = "Wave-1C Tier-B NEON (~0.24s / 6.5x): skip 8 valley blocks (B7,9..15) + B17 Attn + shrink_ffn 4096 + Fused NVFP4 + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        glob_attn_layers=_GLOB_BOUNDARY, glob_stride=8,
        ffn_keep_widths=_uniform_widths(4096),
        skip_whole_blocks=(7, 9, 10, 11, 12, 13, 14, 15),
        skip_attn_blocks=(17,),
    )


class W1TierBExtremeAsymFrameWin(NeonVAEMethod):
    name = "w1_tierB_extreme_a14_f16_frame"
    description = "Wave-1C Tier-B Extreme (<0.20s / 8x Push): 14A/16F + adapt 3k/4k FFN + frame-only (1x16x16) attn on B5,6,16 + All-24 NVFP4 + FP8 FA4."
    neon_cfg = NeonVAEConfig(
        bf16_residual=True, fused_rgb_head=True,
        nvfp4_layers=_ALL_24, fp8_layers=(), fp8_attn_layers=_ALL_24,
        glob_attn_layers=(0, 1, 2, 21, 22), glob_stride=8,
        ffn_keep_widths=_adapt_widths_4k_3k(),
        skip_whole_blocks=(8, 9, 10, 11, 12, 13, 14, 15),
        skip_attn_blocks=(7, 17),
        frame_only_attn_layers=(5, 6, 16),
    )


METHODS: dict[str, type[VAEDecoderMethod]] = {
    "w1_s0_fused_head_bf16res_glob8": W1S0FusedHeadBF16ResGlob8,
    "w1_s1_fused_nvfp4_b1_21_bf16attn": W1S1FusedNVFP4_B1_21_BF16Attn,
    "w1_s2_fused_nvfp4_b1_21_fp8attn": W1S2FusedNVFP4_B1_21_FP8Attn,
    "w1_s3_fused_nvfp4_all24_fp8attn24": W1S3FusedNVFP4_All24_FP8AttnAll24,
    "w1_ffn_shrink_6144_fp8attn": W1FFNShrink6144,
    "w1_ffn_shrink_4096_fp8attn": W1FFNShrink4096,
    "w1_ffn_shrink_adapt3k_fp8attn": W1FFNShrinkAdapt3072,
    "w1_tierA_skip4_b17a_ffn4096": W1TierASkip4FFN4096,
    "w1_tierB_skip8_b17a_ffn4096": W1TierBSkip8FFN4096,
    "w1_tierB_extreme_a14_f16_frame": W1TierBExtremeAsymFrameWin,
}

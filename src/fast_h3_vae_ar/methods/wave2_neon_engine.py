"""Wave 2 Neon 100x Engine & 16 Clean Orthogonal Spikes for Fast-H3 VAE v2 (1x GB200).

Upgrades over Wave 1:
  - Single-pass register-resident `_vae_resid_norm_nvfp4_reg1pass_kernel` (0 Pass-2 HBM reload!).
  - Optional fused `w2` `scale2`-folded `quack.gemm_add_inplace(out=self.x)` (-105 GB HBM!).
  - Strictly `dev4`-only per-layer tight `pts` (eliminates wasted FP8 scale headroom at 0.00ms!).
  - Strictly `dev4`-only algebraic `0.00ms` Per-Channel SmoothQuant (`norm_w/s`, `W*s`)!
  - Strictly `dev4`-only closed-form Ridge `W2` Refit for `shrink_ffn` (`6144` / `4096`)!
  - Strictly `dev4`-only closed-form Channel-Affine `(alpha, beta)` skip compensation fused at 0.00ms!
  - Clean 3D checkerboard `checker2`/`checker4` strided K/V inside FULL `5x16x16` windows (0 seams!).
  - Clean isolated interior whole-block & Attn-only skipping (full 8192 FFN preserved!).
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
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
    _vae_resid_norm_bf16_comp_kernel,
    _vae_resid_norm_nvfp4_1pass_kernel,
    _vae_resid_norm_nvfp4_reg1pass_kernel,
    _vae_unpatch_rgb_u8_fused_kernel,
    build_custom_window_geo,
    build_kv_strided_window_geo,
    build_strided_global_map,
    compute_smoothquant_scale,
    fold_affine_rgb_head,
)
from .wave1_neon_spikes import slice_swiglu_weights


@dataclass(frozen=True)
class NeonVAEV2Config:
    bf16_residual: bool = True
    fused_rgb_head: bool = True
    use_reg1pass: bool = True
    reg1pass_nw: int = 4
    quant_uk: int = 4
    quant_nw: int = 4
    use_batched4d_fa4: bool = True
    fuse_w2_inplace: bool = False
    quack_tuned: bool = False
    # Precision schedule
    nvfp4_layers: tuple[int, ...] = tuple(range(1, 22))
    fp8_layers: tuple[int, ...] = (0, 22, 23)
    per_layer_pts: bool = True
    pts_headroom: float = 1.40
    pts_h_fallback: float = 0.02
    pts_o_fallback: float = 0.01
    pts_a_fallback: float = 0.08
    # Algebraic 0.00ms Per-Channel SmoothQuant layers (calibrated on dev4!)
    smoothquant_layers: tuple[int, ...] = ()
    smoothquant_alpha: float = 0.5
    # FP8 FlashAttention-4 layers (per-layer static descale from dev4 if per_layer_pts=True)
    fp8_attn_layers: tuple[int, ...] = tuple(range(1, 23))
    fp8_q_descale: float = 1.0 / 32.0
    fp8_k_descale: float = 1.0 / 32.0
    fp8_v_descale: float = 1.0 / 16.0
    # Global-token attention schedule
    glob_attn_layers: tuple[int, ...] = (0, 1, 2, 3, 21, 22)
    glob_stride: int = 8
    # Closed-form dev4 Ridge-refit SwiGLU widths: ((layer_idx, keep_width), ...)
    ridge_ffn_widths: tuple[tuple[int, int], ...] = ()
    # Asymmetric whole-block / Attn-only / FFN-only skipping
    skip_whole_blocks: tuple[int, ...] = ()
    skip_attn_blocks: tuple[int, ...] = ()
    skip_ffn_blocks: tuple[int, ...] = ()
    # Closed-form dev4 channel-affine skip compensation: ((target_active_layer, comp_key), ...)
    skip_comp_map: tuple[tuple[int, str], ...] = ()
    # Interior window-attention compression (isolated & clean!)
    frame_only_attn_layers: tuple[int, ...] = ()
    kv_stride_attn_layers: tuple[int, ...] = ()
    kv_stride_mode: str = "checker2"
    cuda_graph: bool = True


class FastH3VAENeonV2Engine:
    """Wave-2 Blackwell sm_100 CUDA-graphed engine for Fast-H3 VAE v2."""

    def __init__(
        self,
        ref_model: Any,
        cfg: NeonVAEV2Config,
        T: int,
        H: int,
        W: int,
        *,
        dev4_calib: Optional[dict[str, Any]] = None,
        dev4_ridge: Optional[dict[int, dict[int, dict[str, torch.Tensor]]]] = None,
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

        # Input affine fold
        Wc = ref_model.post_quant_conv.weight.detach().float().reshape(24, 24)
        bc = ref_model.post_quant_conv.bias.detach().float()
        We = ref_model.x_embedder.weight.detach().float()
        be = ref_model.x_embedder.bias.detach().float()
        std = ref_model.latents_std.float().to(self.dev)
        mean = ref_model.latents_mean.float().to(self.dev)
        self._A = (We @ Wc * std[None, :]).contiguous()
        self._c = (We @ (Wc @ mean + bc) + be).contiguous()

        x_dtype = torch.bfloat16 if cfg.bf16_residual else torch.float32
        self.g0 = (
            torch.cat([ref_model.register_tokens[0].detach(), ref_model.register_tokens.new_zeros(1, self.D)], 0)
            .to(torch.bfloat16)
            .to(x_dtype)
            .repeat(self.nb, 1)
            .contiguous()
        )

        # Output head
        self.ln_w = ref_model.norm_out.weight.detach().float().contiguous()
        self.ln_b = ref_model.norm_out.bias.detach().float().contiguous()
        f32_eps = float(torch.finfo(torch.float32).eps)
        self.ln_eps = float(ref_model.norm_out.eps) if ref_model.norm_out.eps is not None else f32_eps
        self._whead_rgb, self._bhead_rgb = fold_affine_rgb_head(
            ref_model.proj_out.weight, ref_model.proj_out.bias, pixel_mean, pixel_std
        )
        self._G_bf16 = torch.empty((self.N, 3072), dtype=torch.bfloat16, device=self.dev)
        self._out_u8 = torch.empty((self.NF, H * 16, W * 16, 3), dtype=torch.uint8, device=self.dev)

        # Window geometries: default even/odd + optional frame-only + optional 3D checkerboard K/V!
        self.geos: dict[str, dict[str, Any]] = {
            "even": build_custom_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window, shift_t=0, shift_hw=0,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            ),
            "odd": build_custom_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window,
                shift_t=ref_model.t_shift, shift_hw=ref_model.window // 2,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            ),
        }
        if cfg.frame_only_attn_layers:
            self.geos["frame_even"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=1, win_hw=ref_model.window, shift_t=0, shift_hw=0,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )
            self.geos["frame_odd"] = build_custom_window_geo(
                ref_model, T, H, W, win_t=1, win_hw=ref_model.window, shift_t=0, shift_hw=ref_model.window // 2,
                nb=self.nb, tb=self.tb, S=self.S, device=self.dev,
            )
        if cfg.kv_stride_attn_layers:
            self.geos["kvs_even"] = build_kv_strided_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window, shift_t=0, shift_hw=0,
                nb=self.nb, tb=self.tb, S=self.S, kv_mode=cfg.kv_stride_mode, device=self.dev,
            )
            self.geos["kvs_odd"] = build_kv_strided_window_geo(
                ref_model, T, H, W, win_t=self.tb, win_hw=ref_model.window,
                shift_t=ref_model.t_shift, shift_hw=ref_model.window // 2,
                nb=self.nb, tb=self.tb, S=self.S, kv_mode=cfg.kv_stride_mode, device=self.dev,
            )

        self.layer_geo_key: list[str] = []
        frame_set = set(cfg.frame_only_attn_layers)
        kvs_set = set(cfg.kv_stride_attn_layers)
        for li in range(self.L):
            odd = (li % 2 == 1)
            if li in frame_set:
                self.layer_geo_key.append("frame_odd" if odd else "frame_even")
            elif li in kvs_set:
                self.layer_geo_key.append("kvs_odd" if odd else "kvs_even")
            else:
                self.layer_geo_key.append("odd" if odd else "even")

        max_total_k = max(int(g["total_k"]) for g in self.geos.values())

        # Strided global attention
        self.glob_set = set(cfg.glob_attn_layers)
        if self.glob_set:
            self.kgpos_map, self.g_cuq, self.g_cuk, self.g_total_k, self.g_maxk = build_strided_global_map(
                T, H, W, self.nb, self.tb, self.S, cfg.glob_stride, device=self.dev,
            )
        else:
            self.kgpos_map = torch.empty((1,), dtype=torch.int32, device=self.dev)
            self.g_cuq = self.g_cuk = torch.empty((1,), dtype=torch.int32, device=self.dev)
            self.g_total_k, self.g_maxk = 1, 1

        # Static FP8 descales (full varlen + exact 4D batched interior / edge varlen split!)
        self.fp8_attn_set = set(cfg.fp8_attn_layers)
        self.geo_fp8_descales: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.geo_fp8_descales_full: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.geo_fp8_descales_edge: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if self.fp8_attn_set:
            for gname, g in self.geos.items():
                nw = int(g["cu_q"].numel()) - 1
                self.geo_fp8_descales[gname] = (
                    torch.full((nw, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev),
                    torch.full((nw, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev),
                    torch.full((nw, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev),
                )
                nf = int(g["n_full"])
                ne = int(g["edge_nw"])
                self.geo_fp8_descales_full[gname] = (
                    torch.full((nf, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev),
                    torch.full((nf, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev),
                    torch.full((nf, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev),
                )
                if ne > 0:
                    self.geo_fp8_descales_edge[gname] = (
                        torch.full((ne, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev),
                        torch.full((ne, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev),
                        torch.full((ne, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev),
                    )
            self.glob_fp8_descales = (
                torch.full((self.nb, self.heads), float(cfg.fp8_q_descale), dtype=torch.float32, device=self.dev),
                torch.full((self.nb, self.heads), float(cfg.fp8_k_descale), dtype=torch.float32, device=self.dev),
                torch.full((self.nb, self.heads), float(cfg.fp8_v_descale), dtype=torch.float32, device=self.dev),
            )

        # Quantize & prepare per-layer weights + per-layer pts + SmoothQuant + Ridge W2 + skip comps
        nvfp4_set = set(cfg.nvfp4_layers)
        fp8_set = set(cfg.fp8_layers)
        sq_set = set(cfg.smoothquant_layers)
        ridge_map = dict(cfg.ridge_ffn_widths)
        comp_map = dict(cfg.skip_comp_map)
        self.skip_whole = set(cfg.skip_whole_blocks)
        self.skip_attn = set(cfg.skip_attn_blocks)
        self.skip_ffn = set(cfg.skip_ffn_blocks)

        self._dummy_comp_a = torch.ones((self.D,), dtype=torch.float32, device=self.dev)
        self._dummy_comp_b = torch.zeros((self.D,), dtype=torch.float32, device=self.dev)

        # Static pre-allocated SM100 NVFP4 scratch (share q/sf data across per-layer pts operands!)
        self.rm = (self.M + 127) // 128
        rk_d = self.D // 64
        self._q_d_u8 = torch.empty((self.M, self.D // 2), dtype=torch.uint8, device=self.dev)
        self._sf_d = torch.empty((self.rm, rk_d, 32, 4, 4), dtype=torch.float8_e4m3fn, device=self.dev)
        q_d_fp4 = self._q_d_u8.view(torch.float4_e2m1fn_x2)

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

                n1_w = blk.norm1.weight.detach().float().contiguous()
                n2_w = blk.norm2.weight.detach().float().contiguous()
                s1_v = blk.scale1.detach().float().contiguous()
                s2_v = blk.scale2.detach().float().contiguous()

                # Optional closed-form skip affine compensation fused into this layer's first resid_norm!
                comp_a, comp_b, use_comp = self._dummy_comp_a, self._dummy_comp_b, False
                if li in comp_map:
                    assert dev4_calib is not None, "dev4_calib required for skip_comp_map"
                    sc_entry = dev4_calib["skip_comps"][comp_map[li]]
                    comp_a = sc_entry["alpha"].float().to(self.dev).contiguous()
                    comp_b = sc_entry["beta"].float().to(self.dev).contiguous()
                    use_comp = True

                # Per-layer tight NVFP4 per-tensor scales from dev4 calibration!
                if cfg.per_layer_pts and dev4_calib is not None:
                    h1_am = float(dev4_calib["h1_ch_amax"][li].max().item())
                    h2_am = float(dev4_calib["h2_ch_amax"][li].max().item())
                    o_am = float(dev4_calib["o_amax"][li].item())
                    a_am = float(dev4_calib["a_amax"][li].item())
                else:
                    h1_am = h2_am = o_am = a_am = 0.0

                def _make_pts(amax_v: float, fallback: float) -> torch.Tensor:
                    if amax_v > 0.0:
                        val = max((amax_v * cfg.pts_headroom) / (6.0 * 448.0), 1e-4)
                    else:
                        val = fallback
                    return torch.tensor([float(val)], dtype=torch.float32, device=self.dev)

                rec: dict[str, Any] = {
                    "skipped": False,
                    "mode": mode,
                    "do_attn": li not in self.skip_attn,
                    "do_ffn": li not in self.skip_ffn,
                    "do_glob": (li in self.glob_set) and (li < self.L - 1) and (li not in self.skip_attn),
                    "fp8_attn": li in self.fp8_attn_set,
                    "n1": n1_w,
                    "eps1": float(blk.norm1.eps) if blk.norm1.eps is not None else f32_eps,
                    "n2": n2_w,
                    "eps2": float(blk.norm2.eps) if blk.norm2.eps is not None else f32_eps,
                    "s1": s1_v,
                    "s2": s2_v,
                    "epsq": float(blk.attn.norm_q.eps) if blk.attn.norm_q.eps is not None else f32_eps,
                    "comp_a": comp_a,
                    "comp_b": comp_b,
                    "use_comp": use_comp,
                    "fuse_w2_inplace": bool(cfg.fuse_w2_inplace and mode == "nvfp4"),
                }

                # Attention weights + optional 0.00ms SmoothQuant fold
                if rec["do_attn"]:
                    wqkv = blk.attn.to_qkv.weight.detach().float()
                    bqkv = blk.attn.to_qkv.bias.detach().to(torch.bfloat16).contiguous()
                    wo = blk.attn.to_out.weight.detach().to(torch.bfloat16).contiguous()
                    bo = blk.attn.to_out.bias.detach().to(torch.bfloat16).contiguous()
                    if li in sq_set and dev4_calib is not None:
                        act_a = dev4_calib["h1_ch_amax"][li].to(self.dev)
                        w_a = wqkv.abs().amax(dim=0)
                        sq = compute_smoothquant_scale(act_a, w_a, alpha=cfg.smoothquant_alpha)
                        rec["n1"] = (n1_w / sq).contiguous()
                        wqkv = wqkv * sq[None, :]
                        h1_am = float((act_a / sq).max().item())
                    wqkv_bf = wqkv.to(torch.bfloat16).contiguous()
                    rec["bqkv"], rec["bo"] = bqkv, bo
                    if mode == "nvfp4":
                        rec["pts_h1"] = _make_pts(h1_am, cfg.pts_h_fallback)
                        rec["pts_o"] = _make_pts(o_am, cfg.pts_o_fallback)
                        rec["op_h1"] = BlockScaledOperand(qdata=q_d_fp4, scale=self._sf_d, format=NVFP4, per_tensor_scale=rec["pts_h1"], orig_dtype=torch.bfloat16, quant_dim=-1)
                        rec["op_o"] = BlockScaledOperand(qdata=q_d_fp4, scale=self._sf_d, format=NVFP4, per_tensor_scale=rec["pts_o"], orig_dtype=torch.bfloat16, quant_dim=-1)
                        rec["wqkv_nv4"] = to_nvfp4_operand_fast(wqkv_bf).mT
                        rec["wo_nv4"] = to_nvfp4_operand_fast(wo).mT
                    elif mode == "fp8":
                        q_qkv = FP8LinearWeight(wqkv_bf, mode="tensorwise", fast_accum=True)
                        q_o = FP8LinearWeight(wo, mode="tensorwise", fast_accum=True)
                        rec["wqkv_t"], rec["sqkv"] = q_qkv.w_t, q_qkv.w_scale.float().reshape(1)
                        rec["wo_t"], rec["so"] = q_o.w_t, q_o.w_scale.float().reshape(1)
                    else:
                        rec["wqkv_t"] = wqkv_bf.t().contiguous()
                        rec["wo_t"] = wo.t().contiguous()

                # FFN weights + optional 0.00ms SmoothQuant fold + optional Closed-Form Ridge W2!
                if rec["do_ffn"]:
                    w1_raw = blk.ff.w1.weight.detach().float()
                    b1_raw = blk.ff.w1.bias.detach().to(torch.bfloat16)
                    w2_raw = blk.ff.w2.weight.detach().to(torch.bfloat16)
                    b2_raw = blk.ff.w2.bias.detach().to(torch.bfloat16).contiguous()

                    if li in sq_set and dev4_calib is not None:
                        act_a2 = dev4_calib["h2_ch_amax"][li].to(self.dev)
                        w1_a = w1_raw.abs().amax(dim=0)
                        sq2 = compute_smoothquant_scale(act_a2, w1_a, alpha=cfg.smoothquant_alpha)
                        rec["n2"] = (n2_w / sq2).contiguous()
                        w1_raw = w1_raw * sq2[None, :]
                        h2_am = float((act_a2 / sq2).max().item())

                    w1_raw_bf = w1_raw.to(torch.bfloat16)
                    orig_I = int(w2_raw.shape[1])
                    keep_I = int(ridge_map.get(li, orig_I))
                    if keep_I < orig_I:
                        assert dev4_ridge is not None and keep_I in dev4_ridge, f"Missing dev4_ridge for keep={keep_I}"
                        rd_entry = dev4_ridge[keep_I][li]
                        keep_idx = rd_entry["keep_idx"].to(device=self.dev, dtype=torch.long)
                        w1_int, b1_int, _ = slice_swiglu_weights(w1_raw_bf, b1_raw, w2_raw, keep_idx)
                        w2_sub = rd_entry["w2_opt"].to(device=self.dev, dtype=torch.bfloat16).contiguous()
                        b2_raw = rd_entry["b2_opt"].to(device=self.dev, dtype=torch.bfloat16).contiguous()
                    else:
                        w1_int = _interleave(w1_raw_bf)
                        b1_int = _interleave(b1_raw)
                        w2_sub = w2_raw.contiguous()

                    # Optional algebraic scale2 fold into w2 & b2 for quack.gemm_add_inplace!
                    if rec["fuse_w2_inplace"]:
                        w2_sub = (w2_sub.float() * s2_v[:, None]).to(torch.bfloat16).contiguous()
                        b2_raw = (b2_raw.float() * s2_v).to(torch.bfloat16).contiguous()

                    rec["inter"] = keep_I
                    rec["b1"], rec["b2"] = b1_int, b2_raw
                    used_widths.add(keep_I)
                    if mode == "nvfp4":
                        rec["pts_h2"] = _make_pts(h2_am, cfg.pts_h_fallback)
                        rec["pts_a"] = _make_pts(a_am, cfg.pts_a_fallback)
                        rec["op_h2"] = BlockScaledOperand(qdata=q_d_fp4, scale=self._sf_d, format=NVFP4, per_tensor_scale=rec["pts_h2"], orig_dtype=torch.bfloat16, quant_dim=-1)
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

        # Static pre-allocated scratch buffers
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

        need_fp8_lin = any((not r["skipped"]) and r["mode"] == "fp8" for r in self.layers)
        if need_fp8_lin:
            self._h_fp8 = torch.empty((self.M, self.D), dtype=torch.float8_e4m3fn, device=self.dev)
            self._h_sc = torch.empty((1,), dtype=torch.float32, device=self.dev)
            self._a_fp8_pool = torch.empty((self.M, max_inter), dtype=torch.float8_e4m3fn, device=self.dev)
            self._a_sc = torch.empty((1,), dtype=torch.float32, device=self.dev)
            self._slots = torch.zeros((64,), dtype=torch.int32, device=self.dev)

        # Shared NVFP4 FFN `abuf` scratch bound per layer to each layer's tight `pts_a`!
        self._q_i_raw = torch.empty((self.M * (max_inter // 2),), dtype=torch.uint8, device=self.dev)
        self._sf_i_raw = torch.empty((self.rm * (max_inter // 64) * 512,), dtype=torch.float8_e4m3fn, device=self.dev)
        for rec in self.layers:
            if (not rec["skipped"]) and rec["do_ffn"] and rec["mode"] == "nvfp4":
                w_i = rec["inter"]
                rk_i = w_i // 64
                qi = self._q_i_raw[: self.M * (w_i // 2)].view(self.M, w_i // 2)
                sfi = self._sf_i_raw[: self.rm * rk_i * 512].view(self.rm, rk_i, 32, 4, 4)
                rec["qi"], rec["sfi"] = qi, sfi
                rec["op_a"] = BlockScaledOperand(
                    qdata=qi.view(torch.float4_e2m1fn_x2), scale=sfi, format=NVFP4,
                    per_tensor_scale=rec["pts_a"], orig_dtype=torch.bfloat16, quant_dim=-1,
                )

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
        comp_a: torch.Tensor,
        comp_b: torch.Tensor,
        use_comp: bool,
        norm_w: torch.Tensor,
        eps: float,
        pts_ptr: Optional[torch.Tensor],
        add: bool,
        use_src: bool,
    ) -> None:
        if want_nvfp4:
            assert pts_ptr is not None
            if self.cfg.use_reg1pass:
                _vae_resid_norm_nvfp4_reg1pass_kernel[(self.rm * 128,)](
                    self.x, self.ybuf, src_ptr, scale_ptr, comp_a, comp_b, norm_w,
                    self._q_d_u8, self._sf_d.reshape(-1), pts_ptr,
                    self.M, D=self.D, EPS=eps, ADD=add, USE_SRC=use_src, USE_COMP=use_comp,
                    num_warps=self.cfg.reg1pass_nw,
                )
            else:
                _vae_resid_norm_nvfp4_1pass_kernel[(self.rm * 4,)](
                    self.x, self.ybuf, src_ptr, scale_ptr, norm_w,
                    self._q_d_u8, self._sf_d.reshape(-1), pts_ptr,
                    self.M, D=self.D, EPS=eps, ADD=add, USE_SRC=use_src, num_warps=4,
                )
        else:
            _vae_resid_norm_bf16_comp_kernel[(self.M,)](
                self.x, self.ybuf, src_ptr, scale_ptr, comp_a, comp_b, norm_w, self.h,
                D=self.D, EPS=eps, ADD=add, USE_SRC=use_src, USE_COMP=use_comp, num_warps=8,
            )

    @torch.no_grad()
    def _step(self) -> None:
        from flash_attn.cute.interface import _flash_attn_fwd
        from h3_3step.methods._blackwell_2c_kernels import quantize_fp8_tensorwise_into
        from quack.gemm_interface import gemm as qgemm, gemm_act as qgemm_act, gemm_add_inplace

        cfg = self.cfg
        N, M, D = self.N, self.M, self.D
        tuned = bool(cfg.quack_tuned)

        # 1. Input fold
        self._zt.copy_(self.z_in[0].permute(0, 2, 3, 1).reshape(N, 24))
        if cfg.bf16_residual:
            torch.addmm(self._c, self._zt, self._A.t(), out=self._x_f32_tmp)
            self.x[:N].copy_(self._x_f32_tmp.to(torch.bfloat16))
        else:
            torch.addmm(self._c, self._zt, self._A.t(), out=self.x[:N])
            self.x[:N].copy_(self.x[:N].to(torch.bfloat16))
        self.x[N:].copy_(self.g0)

        pending_add = False
        pending_src = self.ident
        pending_use_src = False
        pending_scale = self._dummy_comp_a

        for li in range(self.L):
            rec = self.layers[li]
            if rec["skipped"]:
                continue
            mode = rec["mode"]
            gname = self.layer_geo_key[li]
            g = self.geos[gname]
            comp_pending = rec["use_comp"]

            # --- Attention sub-layer ---
            if rec["do_attn"]:
                self._run_resid_norm(
                    want_nvfp4=(mode == "nvfp4"),
                    src_ptr=pending_src, scale_ptr=pending_scale,
                    comp_a=rec["comp_a"], comp_b=rec["comp_b"], use_comp=comp_pending,
                    norm_w=rec["n1"], eps=rec["eps1"], pts_ptr=rec.get("pts_h1"),
                    add=pending_add, use_src=pending_use_src,
                )
                pending_add = False
                comp_pending = False

                if mode == "nvfp4":
                    qgemm(rec["op_h1"], rec["wqkv_nv4"], bias=rec["bqkv"], out=self.qkv, tuned=tuned)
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
                    inv_q, inv_k, inv_v = 1.0 / cfg.fp8_q_descale, 1.0 / cfg.fp8_k_descale, 1.0 / cfg.fp8_v_descale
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
                    if cfg.use_batched4d_fa4 and int(g["n_full"]) > 0:
                        nf, fq, fk = int(g["n_full"]), int(g["full_q"]), int(g["full_k"])
                        fnq, fnk = int(g["full_n_q"]), int(g["full_n_k"])
                        qdf, kdf, vdf = self.geo_fp8_descales_full[gname]
                        _flash_attn_fwd(
                            qo[:fnq].view(nf, fq, self.heads, self.dh),
                            kp[:fnk].view(nf, fk, self.heads, self.dh),
                            vp[:fnk].view(nf, fk, self.heads, self.dh),
                            q_descale=qdf, k_descale=kdf, v_descale=vdf,
                            out=self.obuf[:fnq].view(nf, fq, self.heads, self.dh),
                        )
                        if int(g["edge_nw"]) > 0:
                            qde, kde, vde = self.geo_fp8_descales_edge[gname]
                            _flash_attn_fwd(
                                qo[fnq:N], kp[fnk: g["total_k"]], vp[fnk: g["total_k"]],
                                cu_seqlens_q=g["edge_cu_q"], cu_seqlens_k=g["edge_cu_k"],
                                max_seqlen_q=g["edge_max_q"], max_seqlen_k=g["edge_max_k"],
                                q_descale=qde, k_descale=kde, v_descale=vde,
                                out=self.obuf[fnq:N].view(N - fnq, self.heads, self.dh),
                            )
                    else:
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
                    if cfg.use_batched4d_fa4 and int(g["n_full"]) > 0:
                        nf, fq, fk = int(g["n_full"]), int(g["full_q"]), int(g["full_k"])
                        fnq, fnk = int(g["full_n_q"]), int(g["full_n_k"])
                        _flash_attn_fwd(
                            qo[:fnq].view(nf, fq, self.heads, self.dh),
                            kp[:fnk].view(nf, fk, self.heads, self.dh),
                            vp[:fnk].view(nf, fk, self.heads, self.dh),
                            out=self.obuf[:fnq].view(nf, fq, self.heads, self.dh),
                        )
                        if int(g["edge_nw"]) > 0:
                            _flash_attn_fwd(
                                qo[fnq:N], kp[fnk: g["total_k"]], vp[fnk: g["total_k"]],
                                cu_seqlens_q=g["edge_cu_q"], cu_seqlens_k=g["edge_cu_k"],
                                max_seqlen_q=g["edge_max_q"], max_seqlen_k=g["edge_max_k"],
                                out=self.obuf[fnq:N].view(N - fnq, self.heads, self.dh),
                            )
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
                    _vae_quant_nvfp4_1pass_into_kernel[(self.rm * 4, triton.cdiv(rk_d, cfg.quant_uk))](
                        self.obuf, self._q_d_u8, self._sf_d.reshape(-1), rec["pts_o"],
                        M, K=D, stride_xm=D, rk=rk_d, UNROLL_K=cfg.quant_uk, num_warps=cfg.quant_nw,
                    )
                    qgemm(rec["op_o"], rec["wo_nv4"], bias=rec["bo"], out=self.ybuf, tuned=tuned)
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
                    comp_a=rec["comp_a"], comp_b=rec["comp_b"], use_comp=comp_pending,
                    norm_w=rec["n2"], eps=rec["eps2"], pts_ptr=rec.get("pts_h2"),
                    add=pending_add, use_src=pending_use_src,
                )
                pending_add = False
                comp_pending = False

                w_i = rec["inter"]
                abuf = self.abuf_pool[:, :w_i] if w_i == self.abuf_pool.shape[1] else self.abuf_pool.reshape(-1)[: M * w_i].view(M, w_i)

                if mode == "nvfp4":
                    qgemm_act(
                        rec["op_h2"], rec["w1_nv4"], bias=rec["b1"], activation="swiglu",
                        store_preact=False, postact_out=abuf, tuned=tuned,
                    )
                    rk_i = w_i // 64
                    _vae_quant_nvfp4_1pass_into_kernel[(self.rm * 4, triton.cdiv(rk_i, cfg.quant_uk))](
                        abuf, rec["qi"], rec["sfi"].reshape(-1), rec["pts_a"],
                        M, K=w_i, stride_xm=w_i, rk=rk_i, UNROLL_K=cfg.quant_uk, num_warps=cfg.quant_nw,
                    )
                    if rec["fuse_w2_inplace"]:
                        gemm_add_inplace(rec["op_a"], rec["w2_nv4"], out=self.x, bias=rec["b2"], tuned=tuned)
                        pending_add = False
                    else:
                        qgemm(rec["op_a"], rec["w2_nv4"], bias=rec["b2"], out=self.ybuf, tuned=tuned)
                        pending_add = True
                        pending_src = self.ident
                        pending_use_src = False
                        pending_scale = rec["s2"]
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
                    pending_add = True
                    pending_src = self.ident
                    pending_use_src = False
                    pending_scale = rec["s2"]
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

        if pending_add and pending_use_src:
            _vae_resid_add_only_kernel[(M,)](
                self.x, self.ybuf, pending_src, pending_scale, D=D, USE_SRC=True, num_warps=8,
            )
            pending_add = False

        _vae_resid_ln_bf16_kernel[(N,)](
            self.x, self.ybuf, pending_scale, self.ln_w, self.ln_b, self._hln,
            D=D, EPS=self.ln_eps, ADD=pending_add, num_warps=8,
        )
        torch.mm(self._hln, self._whead_rgb.t(), out_dtype=torch.bfloat16, out=self._G_bf16)
        _vae_unpatch_rgb_u8_fused_kernel[(self.T * self.H * 4 * 16,)](
            self._G_bf16, self._bhead_rgb, self._out_u8,
            self.H, self.W, self.NF, TB=self.tb, NTRIM=self.ntrim,
            BLOCK=triton.next_power_of_2(self.W * 16), num_warps=4,
        )

    @torch.no_grad()
    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        self.z_in.copy_(z_gpu.transpose(0, 1)[None].float().contiguous())
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()
        return self._out_u8[:real_frames]


class NeonVAEV2Method(VAEDecoderMethod):
    neon_cfg: NeonVAEV2Config
    tier = "explore"

    def setup(self, weights_path: Path, base_model_dir: Path, device: str = "cuda") -> dict[str, Any]:
        ensure_upstream_imports()
        from ref2va_ic.fast_vae import FastVAE

        self._vae = FastVAE(weights_path, base_model_dir, engine="ref", device=device)
        calib = None
        calib_p = VAE_EXP_ROOT / "profiles" / "wave2_dev4_calib.pt"
        if calib_p.exists():
            calib = torch.load(calib_p, map_location="cpu")
        ridge = None
        if self.neon_cfg.ridge_ffn_widths:
            ridge_p = VAE_EXP_ROOT / "profiles" / "wave2_dev4_ridge_w2.pt"
            assert ridge_p.exists(), f"Missing dev4 Ridge W2 file: {ridge_p}"
            ridge = torch.load(ridge_p, map_location="cpu")

        _, T, H, W = TARGET_LATENT_SHAPE
        self.eng = FastH3VAENeonV2Engine(
            self._vae.model, self.neon_cfg, T, H, W, dev4_calib=calib, dev4_ridge=ridge,
        )
        del self._vae
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "engine": "FastH3VAENeonV2Engine",
            "reg1pass": self.neon_cfg.use_reg1pass,
            "fuse_w2_inplace": self.neon_cfg.fuse_w2_inplace,
            "quack_tuned": self.neon_cfg.quack_tuned,
            "per_layer_pts": self.neon_cfg.per_layer_pts,
            "n_smoothquant": len(self.neon_cfg.smoothquant_layers),
            "n_nvfp4": len(self.neon_cfg.nvfp4_layers),
            "n_fp8_attn": len(self.neon_cfg.fp8_attn_layers),
            "n_ridge_ffn": len(self.neon_cfg.ridge_ffn_widths),
            "n_skip_whole": len(self.neon_cfg.skip_whole_blocks),
            "n_skip_attn": len(self.neon_cfg.skip_attn_blocks),
            "n_kv_stride": len(self.neon_cfg.kv_stride_attn_layers),
            "n_frame_only": len(self.neon_cfg.frame_only_attn_layers),
        }

    def decode_frames(self, z_gpu: torch.Tensor, real_frames: int) -> torch.Tensor:
        return self.eng.decode_frames(z_gpu, real_frames)

    def teardown(self) -> None:
        if hasattr(self, "eng"):
            del self.eng
        super().teardown()


# ---------------------------------------------------------------------------
# Wave 2: 16 Clean Orthogonal Spikes across 4 Research Axes!
# ---------------------------------------------------------------------------
_ALL24 = tuple(range(24))
_B1_21 = tuple(range(1, 22))
_B1_22 = tuple(range(1, 23))
_B0_22 = tuple(range(0, 23))
_GLOB6 = (0, 1, 2, 3, 21, 22)
_OUTER5 = (0, 1, 21, 22, 23)


# --- Axis A: Zero-Skip Blackwell Systems + SmoothQuant + Per-Layer Tight PTS (24/24 intact!) ---
class W2A1_All24NVFP4_Smooth_PerLayerPTS(NeonVAEV2Method):
    name = "w2_a1_all24_nvfp4_smooth_pts"
    description = "Wave-2A Zero-Skip All-24 NVFP4 + dev4 Per-Layer PTS + SmoothQuant(B0,22,23) + reg1pass + FP8 FA4."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_ALL24, fp8_layers=(), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=(0, 1, 21, 22, 23),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2A2_B0_22_NVFP4_B23FP8_Smooth(NeonVAEV2Method):
    name = "w2_a2_b0_22_nvfp4_b23fp8_smooth"
    description = "Wave-2A Zero-Skip 23/24 NVFP4 (B0..22 + SmoothQuant) + ONLY B23 FP8 + dev4 Per-Layer PTS + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B0_22, fp8_layers=(23,), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=(0, 1, 21, 22),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2A3_B1_21_NVFP4_PerLayerPTS_Reg1Pass(NeonVAEV2Method):
    name = "w2_a3_b1_21_nvfp4_pts_reg1pass"
    description = "Wave-2A Zero-Skip Tier-S Upgrade: B1..21 NVFP4 + B0/22/23 FP8 + dev4 Per-Layer PTS + SmoothQuant + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, smoothquant_layers=_B1_21,
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2A4_All24NVFP4_W2Inplace_Tuned(NeonVAEV2Method):
    name = "w2_a4_all24_nvfp4_w2inplace"
    description = "Wave-2A Systems Fusion Test: All-24 NVFP4 + SmoothQuant + reg1pass + fused scale2-folded w2 gemm_add_inplace!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_ALL24, fp8_layers=(), fp8_attn_layers=_ALL24,
        per_layer_pts=True, smoothquant_layers=(0, 1, 21, 22, 23),
        fuse_w2_inplace=True, glob_attn_layers=_GLOB6, glob_stride=8,
    )


# --- Axis B: Clean Interior Valley Whole-Block Skipping (FULL 8192 FFN KEPT!) ---
class W2B1_CleanSkip2(NeonVAEV2Method):
    name = "w2_b1_clean_skip2_b11_12"
    description = "Wave-2B Clean Valley Skip-2 (B11,B12) + FULL 8192 FFN + Per-Layer PTS + SmoothQuant + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, smoothquant_layers=(1, 21),
        skip_whole_blocks=(11, 12), glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2B2_CleanSkip4(NeonVAEV2Method):
    name = "w2_b2_clean_skip4_b10_13"
    description = "Wave-2B Clean Valley Skip-4 (B10..13) + FULL 8192 FFN + Per-Layer PTS + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_whole_blocks=(10, 11, 12, 13),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2B3_CleanSkip6_Comp(NeonVAEV2Method):
    name = "w2_b3_clean_skip6_b9_14_comp"
    description = "Wave-2B Clean Valley Skip-6 (B9..14) + dev4 Channel-Affine Comp (0ms!) + FULL 8192 FFN + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_whole_blocks=(9, 10, 11, 12, 13, 14),
        skip_comp_map=((15, "skip6_9_14"),),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2B4_CleanSkip8_Comp(NeonVAEV2Method):
    name = "w2_b4_clean_skip8_b8_15_comp"
    description = "Wave-2B Clean Valley Skip-8 (B8..15) + dev4 Channel-Affine Comp (0ms!) + FULL 8192 FFN + reg1pass."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_whole_blocks=(8, 9, 10, 11, 12, 13, 14, 15),
        skip_comp_map=((16, "skip8_8_15"),),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


# --- Axis C: Clean Asymmetric Attn-Only & Mixed Sub-Layer Skipping (FULL 8192 FFN!) ---
class W2C1_AttnSkip6_FullFFN(NeonVAEV2Method):
    name = "w2_c1_attn_skip6_full_ffn"
    description = "Wave-2C Asymmetric Skip-6 Highest-PSNR Attns (17,13,12,11,15,14) keeping ALL 24 full 8192 FFNs!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_attn_blocks=(17, 13, 12, 11, 15, 14),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2C2_AttnSkip10_FullFFN(NeonVAEV2Method):
    name = "w2_c2_attn_skip10_full_ffn"
    description = "Wave-2C Asymmetric Skip-10 Attns (17,13,12,11,15,14,10,9,23,8) keeping ALL 24 full 8192 FFNs!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_attn_blocks=(17, 13, 12, 11, 15, 14, 10, 9, 23, 8),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2C3_MixedSkip4W_4A(NeonVAEV2Method):
    name = "w2_c3_mixed_skip4w_4a"
    description = "Wave-2C Mixed Clean Skip: 4 whole (10..13) + 4 extra Attns (17,15,14,9) -> 16 Attns / 20 full 8192 FFNs!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_whole_blocks=(10, 11, 12, 13), skip_attn_blocks=(17, 15, 14, 9),
        skip_comp_map=((14, "skip4_10_13"),),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2C4_MixedSkip6W_4A(NeonVAEV2Method):
    name = "w2_c4_mixed_skip6w_4a"
    description = "Wave-2C Mixed Clean Skip: 6 whole (9..14) + 4 extra Attns (17,15,8,23) -> 14 Attns / 18 full 8192 FFNs!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, skip_whole_blocks=(9, 10, 11, 12, 13, 14), skip_attn_blocks=(17, 15, 8, 23),
        skip_comp_map=((15, "skip6_9_14"),),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


# --- Axis D: Closed-Form dev4 Ridge W2 Refit & Clean Window Attention Compression! ---
class W2D1_RidgeFFN6144_All24(NeonVAEV2Method):
    name = "w2_d1_ridge_ffn6144_all24"
    description = "Wave-2D Closed-Form dev4 Ridge W2 Refit (keep=6144 all 24L) vs Wave-1 naive 6144 (39.5dB, cLap 0.65)!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, ridge_ffn_widths=tuple((i, 6144) for i in range(24)),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2D2_RidgeFFN4096_All24(NeonVAEV2Method):
    name = "w2_d2_ridge_ffn4096_all24"
    description = "Wave-2D Closed-Form dev4 Ridge W2 Refit (keep=4096 all 24L!) vs Wave-1 naive 4096 (33.8dB, cLap 0.37)!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, ridge_ffn_widths=tuple((i, 4096) for i in range(24)),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2D3_Outer5_Ridge4096(NeonVAEV2Method):
    name = "w2_d3_outer5_ridge4096"
    description = "Wave-2D Targeted Outer-5 (B0,1,21,22,23, +10dB safer!) Ridge W2 keep=4096 + full 8192 interior!"
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, ridge_ffn_widths=tuple((i, 4096) for i in _OUTER5),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2D4_CleanKVChecker2_B7_17(NeonVAEV2Method):
    name = "w2_d4_kv_checker2_b7_17"
    description = "Wave-2D Clean 3D Checkerboard 50% K/V inside FULL 5x16x16 windows on B7..17 (zero shrink/skip, zero seams!)."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, kv_stride_attn_layers=tuple(range(7, 18)), kv_stride_mode="checker2",
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


class W2D5_CleanFrameOnly_B7_17(NeonVAEV2Method):
    name = "w2_d5_frame_only_b7_17"
    description = "Wave-2D Clean Isolated Frame-Only (1x16x16, 5x Attn FLOP cut) on interior B7..17 (zero shrink/skip!)."
    neon_cfg = NeonVAEV2Config(
        nvfp4_layers=_B1_21, fp8_layers=(0, 22, 23), fp8_attn_layers=_B1_22,
        per_layer_pts=True, frame_only_attn_layers=tuple(range(7, 18)),
        glob_attn_layers=_GLOB6, glob_stride=8,
    )


WAVE2_METHODS: dict[str, type[VAEDecoderMethod]] = {
    cls.name: cls
    for cls in [
        W2A1_All24NVFP4_Smooth_PerLayerPTS,
        W2A2_B0_22_NVFP4_B23FP8_Smooth,
        W2A3_B1_21_NVFP4_PerLayerPTS_Reg1Pass,
        W2A4_All24NVFP4_W2Inplace_Tuned,
        W2B1_CleanSkip2,
        W2B2_CleanSkip4,
        W2B3_CleanSkip6_Comp,
        W2B4_CleanSkip8_Comp,
        W2C1_AttnSkip6_FullFFN,
        W2C2_AttnSkip10_FullFFN,
        W2C3_MixedSkip4W_4A,
        W2C4_MixedSkip6W_4A,
        W2D1_RidgeFFN6144_All24,
        W2D2_RidgeFFN4096_All24,
        W2D3_Outer5_Ridge4096,
        W2D4_CleanKVChecker2_B7_17,
        W2D5_CleanFrameOnly_B7_17,
    ]
}
METHODS = WAVE2_METHODS

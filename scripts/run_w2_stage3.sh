#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/haozhel/miniconda3/pkgs/openssl-3.6.2-h546c87b_0/lib:${LD_LIBRARY_PATH:-}"
export HSG_BASE="/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/haozhel/senseng/H3-Refiner/tasks/h3-ic-3step-phase3-hsg"
export H3_EXP_ROOT="$HSG_BASE/h3-ic-3step-neon-20261209"
export VAE_EXP_ROOT="$HSG_BASE/fast-h3-vae-neon-20261211"
export H3_KEF_TASKS="$HSG_BASE"
export H3_SOL2_ROOT="$H3_EXP_ROOT/third_party/sol_attn2_v2"
export H3_PY="$HSG_BASE/ic-attention-kef-20261129/runtime/bin/python"
export PYTHONPATH="$VAE_EXP_ROOT/repo/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== Wave 2 Stage 3: 17-Spike Parallel dev12 Sweep (4D-Batched FA4 + reg1pass_nw4 + dev4 SmoothQuant/PTS/Ridge) ($(date -u)) ==="

CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave2_parallel_sweep.py" --methods \
  w2_a1_all24_nvfp4_smooth_pts w2_a2_b0_22_nvfp4_b23fp8_smooth w2_a3_b1_21_nvfp4_pts_reg1pass w2_a4_all24_nvfp4_w2inplace \
  > "$VAE_EXP_ROOT/logs/w2_g0.log" 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave2_parallel_sweep.py" --methods \
  w2_b1_clean_skip2_b11_12 w2_b2_clean_skip4_b10_13 w2_b3_clean_skip6_b9_14_comp w2_b4_clean_skip8_b8_15_comp \
  > "$VAE_EXP_ROOT/logs/w2_g1.log" 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave2_parallel_sweep.py" --methods \
  w2_c1_attn_skip6_full_ffn w2_c2_attn_skip10_full_ffn w2_c3_mixed_skip4w_4a w2_c4_mixed_skip6w_4a \
  > "$VAE_EXP_ROOT/logs/w2_g2.log" 2>&1 &
P2=$!

CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave2_parallel_sweep.py" --methods \
  w2_d1_ridge_ffn6144_all24 w2_d2_ridge_ffn4096_all24 w2_d3_outer5_ridge4096 w2_d4_kv_checker2_b7_17 w2_d5_frame_only_b7_17 \
  > "$VAE_EXP_ROOT/logs/w2_g3.log" 2>&1 &
P3=$!

for p in $P0 $P1 $P2 $P3; do wait "$p"; done
echo "=== Wave 2 Stage 3 COMPLETE ($(date -u)) ==="
cat "$VAE_EXP_ROOT/logs/w2_g0.log" "$VAE_EXP_ROOT/logs/w2_g1.log" "$VAE_EXP_ROOT/logs/w2_g2.log" "$VAE_EXP_ROOT/logs/w2_g3.log" | grep -E "\[W2\]|Saved|Error|Traceback" || true

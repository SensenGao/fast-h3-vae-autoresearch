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

echo "=== [Wave 3A] Parallel 4-GPU Strictly-dev4 Cascade-Ridge Solving (11 profiles) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names outer5_2k outer5_4k adapt_6k4k2k > "$VAE_EXP_ROOT/logs/w3_s0.log" 2>&1 &
S0=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names all4k_o5_2k skip2w_adapt skip4a_adapt > "$VAE_EXP_ROOT/logs/w3_s1.log" 2>&1 &
S1=$!
CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names skip4w_4k2k skip4w_4a_4k2k skip6w_4k2k > "$VAE_EXP_ROOT/logs/w3_s2.log" 2>&1 &
S2=$!
CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names skip2w_4a_3k skip4w_kvcheck2_3k > "$VAE_EXP_ROOT/logs/w3_s3.log" 2>&1 &
S3=$!
for p in $S0 $S1 $S2 $S3; do wait "$p"; done
echo "=== Wave 3A Solving COMPLETE ($(date -u)) ==="
cat "$VAE_EXP_ROOT/logs/w3_s0.log" "$VAE_EXP_ROOT/logs/w3_s1.log" "$VAE_EXP_ROOT/logs/w3_s2.log" "$VAE_EXP_ROOT/logs/w3_s3.log" | grep -E "\[Cascade-Ridge\]|Saved|Error|Traceback" || true

echo "=== [Wave 3B] Parallel 4-GPU dev12 Champion Sweep (12 candidates, 1x GB200 each) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names \
  w3_s1_pure_zeroskip_b23fp8 w3_s2_outer5_cascade2k_b23fp8 w3_s3_ultraclean_b1_21_outer5_4k \
  > "$VAE_EXP_ROOT/logs/w3_g0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names \
  w3_a1_cascade_adapt_6k4k2k w3_a2_cascade_all4k_o5_2k w3_a3_cascade_skip2w_adapt \
  > "$VAE_EXP_ROOT/logs/w3_g1.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names \
  w3_a4_cascade_skip4a_adapt w3_b1_cascade_skip4w_4k2k w3_b2_cascade_skip4w_4a_4k2k \
  > "$VAE_EXP_ROOT/logs/w3_g2.log" 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names \
  w3_b3_cascade_skip6w_4k2k w3_b4_cascade_skip2w_4a_3k w3_b5_cascade_skip4w_kvcheck2_3k \
  > "$VAE_EXP_ROOT/logs/w3_g3.log" 2>&1 &
P3=$!
for p in $P0 $P1 $P2 $P3; do wait "$p"; done
echo "=== Wave 3 COMPLETE ($(date -u)) ==="
cat "$VAE_EXP_ROOT/logs/w3_g0.log" "$VAE_EXP_ROOT/logs/w3_g1.log" "$VAE_EXP_ROOT/logs/w3_g2.log" "$VAE_EXP_ROOT/logs/w3_g3.log" | grep -E "\[W3\]|Saved|Error|Traceback" || true

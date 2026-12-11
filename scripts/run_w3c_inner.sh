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

echo "=== [Wave 3C-1] Parallel 4-GPU Cascade-Ridge Solve (5 polished champion profiles) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names outer5_2k_only5 all6k_o5_2k_wo > "$VAE_EXP_ROOT/logs/w3c_s0.log" 2>&1 &
S0=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names adapt_6k4k2k_wo > "$VAE_EXP_ROOT/logs/w3c_s1.log" 2>&1 &
S1=$!
CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names all4k_o5_2k_skip2a > "$VAE_EXP_ROOT/logs/w3c_s2.log" 2>&1 &
S2=$!
CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode solve --names all4k_o5_2k_skip4a > "$VAE_EXP_ROOT/logs/w3c_s3.log" 2>&1 &
S3=$!
for p in $S0 $S1 $S2 $S3; do wait "$p"; done
cat "$VAE_EXP_ROOT/logs/w3c_s0.log" "$VAE_EXP_ROOT/logs/w3c_s1.log" "$VAE_EXP_ROOT/logs/w3c_s2.log" "$VAE_EXP_ROOT/logs/w3c_s3.log" | grep -E "\[Cascade-Ridge\]|Saved|Error|Traceback" || true

echo "=== [Wave 3C-2] Parallel 4-GPU dev12 Evaluation (5 polished champion candidates) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names w3c_s_outer5_2k_clean w3c_a_all6k_o5_2k_wo > "$VAE_EXP_ROOT/logs/w3c_g0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names w3c_a_adapt_6k4k2k_wo > "$VAE_EXP_ROOT/logs/w3c_g1.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names w3c_b_all4k_o5_2k_skip2a > "$VAE_EXP_ROOT/logs/w3c_g2.log" 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave3_solve_and_sweep.py" --mode eval --names w3c_b_all4k_o5_2k_skip4a > "$VAE_EXP_ROOT/logs/w3c_g3.log" 2>&1 &
P3=$!
for p in $P0 $P1 $P2 $P3; do wait "$p"; done
cat "$VAE_EXP_ROOT/logs/w3c_g0.log" "$VAE_EXP_ROOT/logs/w3c_g1.log" "$VAE_EXP_ROOT/logs/w3c_g2.log" "$VAE_EXP_ROOT/logs/w3c_g3.log" | grep -E "\[W3\]|Saved|Error|Traceback" || true

echo "=== [Wave 3C-3] Uncontended 1x GB200 Mirrored 6-Pass ABBA Verification ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/run_abba_benchmark.py" --cycles 3 --candidates \
  w3_s1_pure_zeroskip_b23fp8 \
  w3c_s_outer5_2k_clean \
  w3c_a_all6k_o5_2k_wo \
  w3c_a_adapt_6k4k2k_wo \
  w3_a2_cascade_all4k_o5_2k \
  w3c_b_all4k_o5_2k_skip2a \
  w3c_b_all4k_o5_2k_skip4a \
  > "$VAE_EXP_ROOT/logs/w3c_abba.log" 2>&1
cat "$VAE_EXP_ROOT/logs/w3c_abba.log" | grep -E "===|\[ABBA\]|Saved|Error|Traceback" || true
echo "=== Wave 3C COMPLETE ($(date -u)) ==="

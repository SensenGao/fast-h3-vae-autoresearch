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

echo "=== [Wave 4A] Official Fast-H3 VAE v2 Reference Cache on sealed_v1 (GPU 0) || sealed_v2 (GPU 1) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v1 --methods official_fast_h3_vae_v2 > "$VAE_EXP_ROOT/logs/w4_ref1.log" 2>&1 &
R1=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v2 --methods official_fast_h3_vae_v2 > "$VAE_EXP_ROOT/logs/w4_ref2.log" 2>&1 &
R2=$!
wait "$R1"; wait "$R2"
cat "$VAE_EXP_ROOT/logs/w4_ref1.log" "$VAE_EXP_ROOT/logs/w4_ref2.log" | grep -E "\[SEALED:|Saved|Error|Traceback" || true

echo "=== [Wave 4B] Strictly-Once Parallel 4-GPU Dual Blind Sealed Eval (24 Unseen 2K Clips!) ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v2 --save-all-sheets --methods \
  ref_fastvae7c_nvfp4 w3c_s_outer5_2k_clean w3c_a_all6k_o5_2k_wo \
  > "$VAE_EXP_ROOT/logs/w4_g0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v2 --save-all-sheets --methods \
  w3_s1_pure_zeroskip_b23fp8 w3_a2_cascade_all4k_o5_2k w3c_b_all4k_o5_2k_skip4a \
  > "$VAE_EXP_ROOT/logs/w4_g1.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v1 --methods \
  ref_fastvae7c_nvfp4 w3_s1_pure_zeroskip_b23fp8 w3c_s_outer5_2k_clean \
  > "$VAE_EXP_ROOT/logs/w4_g2.log" 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_blind_sealed_eval.py" --split sealed_v1 --methods \
  w3c_a_all6k_o5_2k_wo w3_a2_cascade_all4k_o5_2k w3c_b_all4k_o5_2k_skip4a \
  > "$VAE_EXP_ROOT/logs/w4_g3.log" 2>&1 &
P3=$!
for p in $P0 $P1 $P2 $P3; do wait "$p"; done
echo "=== Wave 4B Blind Sealed Eval COMPLETE ($(date -u)) ==="
cat "$VAE_EXP_ROOT/logs/w4_g0.log" "$VAE_EXP_ROOT/logs/w4_g1.log" "$VAE_EXP_ROOT/logs/w4_g2.log" "$VAE_EXP_ROOT/logs/w4_g3.log" | grep -E "\[SEALED:|Saved|Error|Traceback" || true

echo "=== [Wave 4C] Uncontended 1x GB200 Drop-In 768P->2K Full E2E Integration + Skip4A ABBA ($(date -u)) ==="
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/wave4_e2e_768p_to_2k.py" > "$VAE_EXP_ROOT/logs/w4_e2e.log" 2>&1
cat "$VAE_EXP_ROOT/logs/w4_e2e.log" | grep -E "===|\[E2E\]|Saved|Error|Traceback" || true
CUDA_VISIBLE_DEVICES=0 "$H3_PY" "$VAE_EXP_ROOT/repo/scripts/run_abba_benchmark.py" --cycles 3 --candidates w3c_b_all4k_o5_2k_skip4a --out "$VAE_EXP_ROOT/profiles/wave4_abba_skip4a.json" > "$VAE_EXP_ROOT/logs/w4_abba.log" 2>&1
cat "$VAE_EXP_ROOT/logs/w4_abba.log" | grep -E "===|\[ABBA\]|Saved|Error|Traceback" || true
echo "=== Wave 4 COMPLETE ($(date -u)) ==="

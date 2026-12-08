#!/usr/bin/env bash
# RT6c: placed memory is now pinned (cudaHostRegister) at finalize.
# (1) unit test incl. Triton reads of pinned placed memory; (2) FP8 MoE offload with
# the default (Triton) backend; (3) regressions with pinning: BF16 `on` (same config
# as step3 `on`: 123.2 / 656.1 tok/s) and GPTQ `moe` (223.1 / 2599.0 tok/s).
# Run on a GH200 node, from anywhere:   bash moe_offload/gh200/step6c.sh
# Env: MM (/workspace/master-research/moe_measurement), PYTHON (python3)
# Output: results/step6c.txt (+ results/m6c_*.{json,log})
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MM="${MM:-/workspace/master-research/moe_measurement}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline
  echo "==== unit test ===="
  "$PY" "$here/step3_unit_test.py"; echo "UNIT_EXIT=$?"
  run() {  # name, model, engine-args JSON
    echo "---- $1: $3"
    VLLM_LOGGING_LEVEL=DEBUG "$PY" "$here/e2e_run.py" --model "$2" --passage "$R/passage.txt" \
      --out "$R/m6c_$1.json" --engine-args "$3" > "$R/m6c_$1.log" 2>&1
    echo "exit=$?"
    grep -E "MoE expert offload placed|Error|error:" "$R/m6c_$1.log" | grep -v -E "deep_gemm|DEBUG" | cut -c1-300 | tail -4
  }
  compare() {  # off-json, name, counts, experts, GB
    [ -f "$R/m6c_$2.json" ] || return
    (cd "$R" && "$PY" "$here/e2e_compare.py" --off "$1" --on "m6c_$2.json" --on-log "m6c_$2.log" \
      --counts "$3" --num-experts "$4" --cpu-offload-gb "$5" --oracle "$here/plan_placement.py" 2>&1 \
      | grep -v "^ \|^{\|^}")
  }
  run fp8_moe "$MM/Qwen3-30B-A3B-Thinking-FP8" "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": 13, \"cpu_offload_moe_counts\": \"$R/counts_m6_fp8.json\"}"
  compare m6_fp8_off.json fp8_moe "$R/counts_m6_fp8.json" 128 13
  echo "fp8 reference: off bs1 266.6 bs32 3650.6; whole-tensor uva bs1 167.0 bs32 1110.6"
  run bf16_on Qwen/Qwen3-30B-A3B "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": 27, \"cpu_offload_moe_counts\": \"$R/counts_SYNTHETIC_qwen3_30b_a3b.json\"}"
  compare e2e_off.json bf16_on "$R/counts_SYNTHETIC_qwen3_30b_a3b.json" 128 27
  echo "bf16 reference (unpinned on): bs1 123.2 bs32 656.1"
  run gptq_moe Qwen/Qwen3-30B-A3B-GPTQ-Int4 "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": 6, \"cpu_offload_moe_counts\": \"$R/counts_m6_gptq.json\"}"
  compare m6_gptq_off.json gptq_moe "$R/counts_m6_gptq.json" 128 6
  echo "gptq reference (unpinned moe): bs1 223.1 bs32 2599.0 (perplexity is nondeterministic, RT6b)"
} > "$R/step6c.txt" 2>&1
echo "wrote $R/step6c.txt"

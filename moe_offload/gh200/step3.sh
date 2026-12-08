#!/usr/bin/env bash
# RT3: unit test of the placed-memory module + end-to-end vLLM check on Qwen3-30B-A3B.
# Run on a GH200 node, in the env you run vLLM with, from anywhere:
#   bash moe_offload/gh200/step3.sh
# Env overrides: MODEL (default Qwen/Qwen3-30B-A3B), GB (cpu-offload-gb, default 27),
#                POLICY (global), MOE_BACKEND (unset = vLLM default), PYTHON (python3),
#                RUNS (e2e runs to do, default "off on uva_whole_tensor on_w13 shifted"),
#                SKIP_UNIT=1 (skip RT3a)
# Output: moe_offload/gh200/results/step3.txt (+ e2e_*.json / e2e_*.log next to it)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
mkdir -p "$R"; PY="${PYTHON:-python3}"
RUNS=" ${RUNS:-off on uva_whole_tensor on_w13 shifted} "
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"; GB="${GB:-27}"; POLICY="${POLICY:-global}"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline; git -C "$repo" status --short | head -20
  echo "==== RT3a unit test ===="
  [ -z "${SKIP_UNIT:-}" ] && { "$PY" "$here/step3_unit_test.py"; echo "UNIT_EXIT=$?"; }
  echo "==== RT3b e2e ===="
  export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
  if ! "$PY" -c "import vllm, vllm._C_stable_libtorch; print('vllm from', vllm.__file__)"; then
    echo "E2E SKIPPED: this checkout of vLLM is not runnable here (needs vllm._C_stable_libtorch: run step2b_build.sh)."; exit 0
  fi
  counts="$R/counts_SYNTHETIC_qwen3_30b_a3b.json"
  "$PY" "$here/make_synthetic_counts.py" --layers 48 --experts 128 -o "$counts"
  "$PY" "$here/make_synthetic_counts.py" --layers 48 --experts 128 --first-layer 1 -o "$R/counts_SYNTHETIC_shifted.json"
  head -c 6000 "$repo/README.md" > "$R/passage.txt"
  extra=""; [ -n "${MOE_BACKEND:-}" ] && extra=", \"moe_backend\": \"$MOE_BACKEND\""
  run() {  # name, engine-args JSON, [env...]
    local name=$1 ea=$2; shift 2
    [[ "$RUNS" == *" $name "* ]] || { echo "---- skip $name"; return; }
    echo "---- run $name: $ea"
    env "$@" "$PY" "$here/e2e_run.py" --model "$MODEL" --passage "$R/passage.txt" \
      --out "$R/e2e_$name.json" --engine-args "$ea" > "$R/e2e_$name.log" 2>&1
    echo "exit=$? (log $R/e2e_$name.log)"; grep -E "MoE expert offload|Total CPU offloaded|GPU KV cache size|WROTE|Error|error" "$R/e2e_$name.log" | grep -v "GPU experts:" | tail -25
  }
  run off "{\"gpu_memory_utilization\": 0.85$extra}"
  run on "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$counts\", \"cpu_offload_moe_policy\": \"$POLICY\"$extra}" VLLM_LOGGING_LEVEL=DEBUG
  run uva_whole_tensor "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts.w13_weight\", \"routed_experts.w2_weight\"]$extra}"
  echo "---- --cpu-offload-params selects which expert weights MoE offload places: w13 only"
  run on_w13 "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$counts\", \"cpu_offload_params\": [\"routed_experts.w13_weight\"]$extra}"
  [[ "$RUNS" == *" on_w13 "* ]] && { grep -q "B per expert over \['w13_weight'\]" "$R/e2e_on_w13.log" && echo "PASS on_w13 placed w13_weight only" || echo "FAIL on_w13 did not place exactly w13_weight"; }
  echo "---- negative: count file numbered 1..48 (layer 0 missing) must fail at startup"
  run shifted "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$R/counts_SYNTHETIC_shifted.json\"}"
  [[ "$RUNS" == *" shifted "* ]] && { grep -m1 "has no layer 0" "$R/e2e_shifted.log" && echo "PASS shifted count file rejected" || echo "FAIL shifted count file not rejected"; }
  echo "==== compare off vs on ===="
  (cd "$R" && "$PY" "$here/e2e_compare.py" --off e2e_off.json --on e2e_on.json --on-log e2e_on.log \
     --counts "$counts" --num-experts 128 --cpu-offload-gb "$GB" --policy "$POLICY" --oracle "$here/plan_placement.py")
  echo "COMPARE_EXIT=$?"
  "$PY" - "$R" <<'PY'
import json, sys
r = sys.argv[1]
for n in ["off", "on", "uva_whole_tensor", "on_w13"]:
    try:
        d = json.load(open(f"{r}/e2e_{n}.json"))
        print(n, {k: d[k] for k in ["perplexity", "load_seconds", "peak_gpu_used_during_load_gib", "decode_tok_per_s_bs1", "decode_tok_per_s_bs32"]})
    except Exception as e:
        print(n, "missing:", e)
PY
} > "$R/step3.txt" 2>&1
echo "wrote $R/step3.txt"

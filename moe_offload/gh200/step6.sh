#!/usr/bin/env bash
# RT6: quantized models. Per model: off, MoE offload (counts from the user's
# transformers router logs), whole-tensor UVA at the same budget (~half the experts).
# Run on a GH200 node, in the env you run vLLM with, from anywhere:
#   bash moe_offload/gh200/step6.sh
# Env: MM (moe_measurement dir, default /workspace/master-research/moe_measurement),
#      MODELS (default "fp8 gptq mxfp4"), PYTHON (python3)
# Output: results/step6.txt (+ results/m6_<model>_<run>.{json,log}, counts_m6_<model>.json)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MM="${MM:-/workspace/master-research/moe_measurement}"
MODELS="${MODELS:-fp8 gptq mxfp4}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
# name: model | router-log dir (layer_<i>.txt) | layers | experts | cpu-offload-gb
declare -A SPEC=(
  [fp8]="$MM/Qwen3-30B-A3B-Thinking-FP8|$MM/qwen_router_logs_allgenre_thinking|48|128|13"
  [gptq]="Qwen/Qwen3-30B-A3B-GPTQ-Int4|$MM/qwen_router_logs_allgenre_thinking|48|128|6"
  [mxfp4]="$MM/gpt-oss-20b|$MM/router_logs|24|32|5"
)
{
  date -Is; hostname; git -C "$repo" log -1 --oneline; git -C "$repo" status --short | grep -v "^??" | head
  [ -d "$MM" ] || { echo "MM=$MM not found: set MM to the moe_measurement directory"; exit 1; }
  for m in $MODELS; do
    IFS="|" read -r model logs L E GB <<< "${SPEC[$m]}"
    counts="$R/counts_m6_$m.json"
    echo; echo "================ $m: $model, $L layers x $E experts, GB=$GB ================"
    "$PY" - "$logs" "$L" "$counts" <<'PY'
import collections, json, re, sys
logs, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
c = {str(l): collections.Counter(re.findall(r"\d+", open(f"{logs}/layer_{l}.txt").read()))
     for l in range(n)}
json.dump({l: dict(v) for l, v in c.items()}, open(out, "w"))
print("wrote", out, "from", logs, "accesses/layer", sum(c["0"].values()))
PY
    run() {  # run-name, engine-args JSON, [env...]
      local name=$1 ea=$2; shift 2
      echo "---- $m/$name: $ea"
      env "$@" "$PY" "$here/e2e_run.py" --model "$model" --passage "$R/passage.txt" \
        --out "$R/m6_${m}_$name.json" --engine-args "$ea" > "$R/m6_${m}_$name.log" 2>&1
      echo "exit=$?"
      grep -E "MoE expert offload: |MoE expert offload placed|Total CPU offloaded|Using .*(MoE|Moe|moe).*(backend|Experts)|quant_method|Error|error:" \
        "$R/m6_${m}_$name.log" | grep -v -E "GPU experts:|deep_gemm|DEBUG" | cut -c1-400 | tail -12
    }
    run off '{"gpu_memory_utilization": 0.85}'
    run moe "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$counts\"}" VLLM_LOGGING_LEVEL=DEBUG
    run uva "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts\"]}"
    if [ -f "$R/m6_${m}_moe.json" ] && [ -f "$R/m6_${m}_off.json" ]; then
      (cd "$R" && "$PY" "$here/e2e_compare.py" --off "m6_${m}_off.json" --on "m6_${m}_moe.json" \
        --on-log "m6_${m}_moe.log" --counts "$counts" --num-experts "$E" --cpu-offload-gb "$GB" \
        --oracle "$here/plan_placement.py" 2>&1 | grep -v "^ \|^{\|^}")
    fi
    "$PY" - "$R" "$m" <<'PY'
import json, sys
r, m = sys.argv[1:]
d = {}
for n in ["off", "moe", "uva"]:
    try:
        d[n] = json.load(open(f"{r}/m6_{m}_{n}.json"))
    except Exception as e:
        print(f"{m}/{n}: no result ({type(e).__name__})")
for n, x in d.items():
    same = {k: x["texts"] == y["texts"] for k, y in d.items() if k != n}
    print(f"{m}/{n:4} ppl {x['perplexity']:.6f} bs1 {x['decode_tok_per_s_bs1']:7.1f} "
          f"bs32 {x['decode_tok_per_s_bs32']:7.1f} texts equal {same}")
PY
  done
} > "$R/step6.txt" 2>&1
echo "wrote $R/step6.txt"

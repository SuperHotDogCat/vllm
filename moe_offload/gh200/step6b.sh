#!/usr/bin/env bash
# RT6b: (1) Triton vs placed memory probe; (2) FP8 MoE offload with a non-Triton MoE
# backend (FlashInfer CUTLASS); (3) GPTQ determinism: a second `off` run.
# Run on a GH200 node, from anywhere:   bash moe_offload/gh200/step6b.sh
# Env: MM (/workspace/master-research/moe_measurement), PYTHON (python3)
# Output: results/step6b.txt (+ results/m6b_*.{json,log})
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MM="${MM:-/workspace/master-research/moe_measurement}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline
  echo "==== probe ===="
  "$PY" "$here/step6b_probe.py"; echo "PROBE_EXIT=$?"
  run() {  # name, model, engine-args JSON, [env...]
    local name=$1 model=$2 ea=$3; shift 3
    echo "---- $name: $ea"
    env "$@" "$PY" "$here/e2e_run.py" --model "$model" --passage "$R/passage.txt" \
      --out "$R/m6b_$name.json" --engine-args "$ea" > "$R/m6b_$name.log" 2>&1
    echo "exit=$?"
    grep -E "MoE expert offload placed|Error|error:" "$R/m6b_$name.log" | grep -v -E "deep_gemm|DEBUG" | cut -c1-300 | tail -4
  }
  fp8="$MM/Qwen3-30B-A3B-Thinking-FP8"
  run fp8_fic_off "$fp8" '{"gpu_memory_utilization": 0.85, "moe_backend": "flashinfer_cutlass"}'
  run fp8_fic_moe "$fp8" "{\"gpu_memory_utilization\": 0.85, \"moe_backend\": \"flashinfer_cutlass\", \"cpu_offload_gb\": 13, \"cpu_offload_moe_counts\": \"$R/counts_m6_fp8.json\"}"
  run gptq_off2 Qwen/Qwen3-30B-A3B-GPTQ-Int4 '{"gpu_memory_utilization": 0.85}'
  "$PY" - "$R" <<'PY'
import json, sys
r = sys.argv[1]
def load(n):
    try:
        return json.load(open(f"{r}/{n}.json"))
    except Exception as e:
        print(n, "missing:", type(e).__name__)
for a, b in [("m6_fp8_off", "m6b_fp8_fic_off"), ("m6b_fp8_fic_off", "m6b_fp8_fic_moe"),
             ("m6_gptq_off", "m6b_gptq_off2")]:
    x, y = load(a), load(b)
    if x and y:
        d = max(abs(p - q) for p, q in zip(x["prompt_logprobs"], y["prompt_logprobs"]))
        print(f"{a} vs {b}: texts equal {x['texts'] == y['texts']}, ppl {x['perplexity']:.6f} "
              f"vs {y['perplexity']:.6f}, max |dlogprob| {d:.3g}, bs1 {x['decode_tok_per_s_bs1']} "
              f"vs {y['decode_tok_per_s_bs1']}, bs32 {x['decode_tok_per_s_bs32']} vs {y['decode_tok_per_s_bs32']}")
PY
} > "$R/step6b.txt" 2>&1
echo "wrote $R/step6b.txt"

#!/usr/bin/env bash
# RT5: decode speed on held-out in-domain prompts (odd docs chunks, never used for
# counts_calib.json), MoE offload with calibration counts vs whole-tensor UVA vs off.
# Needs step4's results/counts_calib.json. Run on a GH200 node, from anywhere:
#   bash moe_offload/gh200/step5.sh
# Env: MODEL (Qwen/Qwen3-30B-A3B), GB (27), PYTHON (python3)
# Output: results/step5.txt (+ e2e_docs_*.json/log, prompts_eval.json)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"; GB="${GB:-27}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline
  (cd "$here" && "$PY" -c "import json, collect_counts as c; json.dump(c.doc_chunks()[1::2][:32], open('$R/prompts_eval.json', 'w'))") \
    && echo "wrote $R/prompts_eval.json"
  run() {  # name, engine-args JSON
    echo "---- run $1: $2"
    "$PY" "$here/e2e_run.py" --model "$MODEL" --passage "$R/passage.txt" --out "$R/e2e_docs_$1.json" \
      --timing-prompts "$R/prompts_eval.json" --engine-args "$2" > "$R/e2e_docs_$1.log" 2>&1
    echo "exit=$?"; grep -E "MoE expert offload placed|Total CPU offloaded|Error" "$R/e2e_docs_$1.log" | cut -c1-300
  }
  run off '{"gpu_memory_utilization": 0.85}'
  run uva_whole_tensor "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts.w13_weight\", \"routed_experts.w2_weight\"]}"
  run calib_global "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$R/counts_calib.json\"}"
  "$PY" - "$R" <<'PY'
import json, sys
r = sys.argv[1]
print(f"{'run':18} {'ppl':>9} {'bs1':>7} {'bs32':>7}")
for n in ["off", "uva_whole_tensor", "calib_global"]:
    try:
        d = json.load(open(f"{r}/e2e_docs_{n}.json"))
        print(f"{n:18} {d['perplexity']:9.6f} {d['decode_tok_per_s_bs1']:7.1f} {d['decode_tok_per_s_bs32']:7.1f}")
    except Exception as e:
        print(n, "missing:", e)
PY
} > "$R/step5.txt" 2>&1
echo "wrote $R/step5.txt"

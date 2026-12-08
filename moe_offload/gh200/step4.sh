#!/usr/bin/env bash
# RT4: real routing counts, then MoE offload throughput with them.
# Run on a GH200 node, in the env you run vLLM with, from anywhere:
#   bash moe_offload/gh200/step4.sh
# Env: MODEL (Qwen/Qwen3-30B-A3B), GB (27), PYTHON (python3)
# Output: results/step4.txt (+ counts_{calib,eval,e2e}.json, e2e_real_*.json/log)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"; GB="${GB:-27}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline
  echo "==== collect routing counts ===="
  "$PY" "$here/collect_counts.py" --model "$MODEL" --out-dir "$R" > "$R/collect_counts.log" 2>&1
  echo "exit=$?"; grep -E "doc chunks|wrote|policy|global|per-layer|Error" "$R/collect_counts.log" | tail -20
  run() {  # name, counts file, policy
    echo "---- run $1: counts $2, policy $3"
    "$PY" "$here/e2e_run.py" --model "$MODEL" --passage "$R/passage.txt" --out "$R/e2e_$1.json" \
      --engine-args "{\"gpu_memory_utilization\": 0.85, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$2\", \"cpu_offload_moe_policy\": \"$3\"}" \
      > "$R/e2e_$1.log" 2>&1
    echo "exit=$?"; grep -E "MoE expert offload: |MoE expert offload placed|Error" "$R/e2e_$1.log" | cut -c1-300
  }
  run real_global "$R/counts_calib.json" global
  run real_perlayer "$R/counts_calib.json" per-layer
  run real_oracle "$R/counts_e2e.json" global
  "$PY" - "$R" <<'PY'
import json, sys
r = sys.argv[1]
off = json.load(open(f"{r}/e2e_off.json"))
print(f"{'run':18} {'ppl':>9} {'bs1':>7} {'bs32':>7}  texts==off")
for n in ["off", "uva_whole_tensor", "on", "real_global", "real_perlayer", "real_oracle"]:
    try:
        d = json.load(open(f"{r}/e2e_{n}.json"))
        print(f"{n:18} {d['perplexity']:9.6f} {d['decode_tok_per_s_bs1']:7.1f} "
              f"{d['decode_tok_per_s_bs32']:7.1f}  {d['texts'] == off['texts']}")
    except Exception as e:
        print(n, "missing:", e)
PY
} > "$R/step4.txt" 2>&1
echo "wrote $R/step4.txt"

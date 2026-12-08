#!/usr/bin/env bash
# RT9: Qwen3.5-122B-A10B-FP8 (118 GiB, does not fit in HBM). No all-HBM run exists,
# so the reference is whole-tensor UVA offload at the same budget (same weights, same
# kernels: texts and perplexity must match MoE offload exactly).
# (1) routing counts on docs (calibration half), collected under whole-tensor offload;
# (2) whole-tensor UVA; (3) MoE offload with the calibration counts; both timed on the
# held-out docs prompts; (4) compare: texts, perplexity, placement vs oracle, pages.
# Run on a GH200 node, from anywhere:   bash moe_offload/gh200/step9.sh
# Env: MM (/workspace/master-research/moe_measurement), GB (cpu-offload-gb, 60),
#      SKIP_COUNTS=1 (reuse results/counts_q122_calib.json), PYTHON (python3)
# Output: results/step9.txt (+ results/m9_*.{json,log}, collect_counts_q122.log)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MM="${MM:-/workspace/master-research/moe_measurement}"; GB="${GB:-60}"
MODEL="$MM/Qwen3.5-122B-A10B-FP8"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
# max_num_seqs: the hybrid model needs one Mamba cache block per sequence (380 fit).
base='"gpu_memory_utilization": 0.85, "language_model_only": true, "max_num_seqs": 128'
uva="{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts\"]}"
counts="$R/counts_q122_calib.json"
{
  date -Is; hostname; git -C "$repo" log -1 --oneline; git -C "$repo" status --short | grep -v "^??"
  echo "model $MODEL, GB=$GB"
  if [ -z "${SKIP_COUNTS:-}" ]; then
    echo "==== collect routing counts (under whole-tensor offload) ===="
    "$PY" "$here/collect_counts.py" --model "$MODEL" --out-dir "$R" --prefix q122_ \
      --num-chunks 256 --engine-args "$uva" > "$R/collect_counts_q122.log" 2>&1
    echo "exit=$?"; grep -E "doc chunks|wrote|dropped|policy|global|per-layer|Error|error:" \
      "$R/collect_counts_q122.log" | cut -c1-300 | tail -20
  fi
  [ -f "$R/prompts_eval.json" ] || { echo "results/prompts_eval.json missing (made by step5.sh)"; exit 1; }
  run() {  # name, engine-args JSON, [env...]
    local name=$1 ea=$2; shift 2
    echo "---- $name: $ea"
    env "$@" "$PY" "$here/e2e_run.py" --model "$MODEL" --passage "$R/passage.txt" \
      --timing-prompts "$R/prompts_eval.json" --out "$R/m9_$name.json" --engine-args "$ea" \
      > "$R/m9_$name.log" 2>&1
    echo "exit=$?"
    grep -E "MoE expert offload: |MoE expert offload placed|Total CPU offloaded|GPU KV cache size|Model loading took|Error|error:" \
      "$R/m9_$name.log" | grep -v -E "deep_gemm|DEBUG" | cut -c1-300 | tail -8
  }
  run uva "$uva"
  run moe "{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$counts\"}" VLLM_LOGGING_LEVEL=DEBUG
  echo "==== compare: whole-tensor UVA (as reference) vs MoE offload ===="
  [ -f "$R/m9_uva.json" ] && [ -f "$R/m9_moe.json" ] && (cd "$R" && "$PY" "$here/e2e_compare.py" \
    --off m9_uva.json --on m9_moe.json --on-log m9_moe.log --counts "$counts" --num-experts 256 \
    --cpu-offload-gb "$GB" --oracle "$here/plan_placement.py" 2>&1 | grep -v "^ \|^{\|^}")
  "$PY" - "$R" <<'PY'
import json, sys
r = sys.argv[1]
for n in ["uva", "moe"]:
    try:
        d = json.load(open(f"{r}/m9_{n}.json"))
        print(f"{n:4} ppl {d['perplexity']:.6f} bs1 {d['decode_tok_per_s_bs1']:7.1f} "
              f"bs32 {d['decode_tok_per_s_bs32']:7.1f} load {d['load_seconds']} s, "
              f"placed pages after serving {d.get('placed_pages_after_serving')}")
    except Exception as e:
        print(n, "missing:", type(e).__name__)
PY
} > "$R/step9.txt" 2>&1
echo "wrote $R/step9.txt"

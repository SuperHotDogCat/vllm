#!/usr/bin/env bash
# Round 3 on the GH200 (inside the container), from the vLLM repo root:
#   bash moe_offload/gh200/step3_e2e.sh
# Per model: offload off vs on (half of all expert pairs on GPU, SYNTHETIC
# counts, global policy): greedy outputs, perplexity, placement vs
# plan_placement.py, page residency after generation, HBM / KV cache, release.
# Models: local copies under <home>/master-research/moe_measurement (home =
# three levels above the repo, so the same on gh1 and the login node) where
# present; Hugging Face ids are downloaded (HF_HOME / HF_TOKEN honoured).
# Set MODELS to a space-separated list of paths / ids to override.
# Output: moe_offload/gh200/results/step3.txt (+ results/e2e/*.json).
# No rebuild: run after step2 passed on the same commit (Python-only changes
# since then are picked up by the editable install).
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step3.txt"; PY="${PYTHON:-python}"
e2e="$here/results/e2e"; mkdir -p "$e2e" "$here/results/counts"
mroot="$(cd "$repo/../../.." && pwd)/master-research/moe_measurement"
MODELS="${MODELS:-$mroot/gpt-oss-20b Qwen/Qwen3-30B-A3B-GPTQ-Int4 $mroot/Qwen3-30B-A3B-Thinking-FP8 $mroot/Qwen3-30B-A3B-Instruct}"
EGM_MODEL="${EGM_MODEL:-$mroot/gpt-oss-20b}"  # one extra run with --moe-offload-memory egm
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo "models: $MODELS"
  if [ "${SKIP_SANITIZER:-1}" = 1 ]; then echo "(compute-sanitizer skipped; SKIP_SANITIZER=0 to run)"; else
  echo; echo "==== 0. compute-sanitizer leak origins (helper_test, full log: results/sanitizer.log)"
  if command -v compute-sanitizer >/dev/null; then
    compute-sanitizer --tool memcheck --leak-check full --show-backtrace host \
      "$PY" "$here/helper_test.py" > "$here/results/sanitizer.log" 2>&1
    grep -E "failure\(s\)|LEAK SUMMARY|ERROR SUMMARY" "$here/results/sanitizer.log" | tail -3
    grep -A14 "Leaked" "$here/results/sanitizer.log" | grep -E "Leaked|Host Frame" | cut -c1-200 | head -60
  else echo "compute-sanitizer not found"; fi
  fi

  echo; echo "==== 0b. unit tests"
  "$PY" -m pytest -q tests/model_executor/offloader/test_expert_placement.py 2>&1 | tail -2

  for model in $MODELS; do
    tag="$(basename "$model")"
    echo; echo "==== model $model"
    if [ -d "$model" ]; then
      [ -f "$model/config.json" ] || { echo "SKIP $model: no config.json"; continue; }
      echo "local: $model"
    elif ! dl="$("$PY" -c "import sys; from huggingface_hub import snapshot_download as d; print('local:', d(sys.argv[1]))" "$model" 2>&1)"; then
      echo "SKIP $model: download failed: $(echo "$dl" | tail -3)"; continue
    else
      echo "$dl" | tail -1
    fi
    counts="$here/results/counts/${tag}_SYNTHETIC.json"
    "$PY" "$here/make_synthetic_counts.py" "$model" "$counts" || { echo "SKIP $model: counts"; continue; }
    read -r L E < <("$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(len(c), max(len(v) for v in c.values()))" "$counts")
    N=$(( L * E / 2 ))
    echo "MoE layers $L, experts $E, GPU expert pairs $N (half)"
    "$PY" "$here/plan_placement.py" "$counts" --num-experts "$E" --gpu-experts "$N" --policy global \
      -o "$e2e/${tag}_oracle.json" > /dev/null || { echo "SKIP $model: oracle"; continue; }
    echo "-- offload off"
    "$PY" "$here/e2e_check.py" "$model" "$e2e/${tag}_off.json" > "$e2e/${tag}_off.log" 2>&1
    echo "exit $?: $(grep -E '^wrote|Error|error' "$e2e/${tag}_off.log" | tail -3)"
    echo "-- offload on (memory auto)"
    "$PY" "$here/e2e_check.py" "$model" "$e2e/${tag}_on.json" --counts "$counts" --gpu-experts "$N" \
      > "$e2e/${tag}_on.log" 2>&1
    rc=$?
    echo "exit $rc"
    grep -E "MoE offload" "$e2e/${tag}_on.log" | grep -v "^  layer" | cut -c1-300 | head -12
    if [ $rc -ne 0 ]; then
      grep -E "Error|error|Traceback" "$e2e/${tag}_on.log" | tail -8
      tail -25 "$e2e/${tag}_on.log"
      continue
    fi
    [ -f "$e2e/${tag}_off.json" ] && "$PY" "$here/compare_e2e.py" "$e2e/${tag}_off.json" "$e2e/${tag}_on.json" "$e2e/${tag}_oracle.json" \
      | grep -v "^  layer"
    if [ "$model" = "$EGM_MODEL" ]; then
      echo "-- offload on (memory egm)"
      if "$PY" "$here/e2e_check.py" "$model" "$e2e/${tag}_egm.json" --counts "$counts" --gpu-experts "$N" \
           --memory egm > "$e2e/${tag}_egm.log" 2>&1; then
        "$PY" "$here/compare_e2e.py" "$e2e/${tag}_off.json" "$e2e/${tag}_egm.json" "$e2e/${tag}_oracle.json" \
          | grep -v "^  layer"
      else
        echo "egm run failed:"; tail -20 "$e2e/${tag}_egm.log"
      fi
    fi
  done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

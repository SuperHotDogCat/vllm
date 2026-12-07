#!/usr/bin/env bash
# Round 4 on the GH200, from the vLLM repo root (after step3 on this commit):
#   bash moe_offload/gh200/step4_triton_access.sh
# 1) probe: can Triton (pointer loads, TMA) read placed memory for numa as
#    placed today / with cudaHostRegister of the base granule / of everything,
#    and egm; read bandwidth of the GPU and CPU halves; page residency.
# 2) the three models whose Triton MoE kernels failed on numa, rerun with
#    --moe-offload-memory egm and compared with step3's offload-off runs.
# Output: moe_offload/gh200/results/step4.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step4.txt"; PY="${PYTHON:-python}"; e2e="$here/results/e2e"
mroot="$(cd "$repo/../../.." && pwd)/master-research/moe_measurement"
MODELS="${MODELS:-$mroot/gpt-oss-20b $mroot/Qwen3-30B-A3B-Thinking-FP8 $mroot/Qwen3-30B-A3B-Instruct}"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo; echo "==== 1. Triton access probe"
  "$PY" "$here/probe_triton_access.py" 2>&1 | grep -v "^W12"
  for model in $MODELS; do
    tag="$(basename "$model")"
    counts="$here/results/counts/${tag}_SYNTHETIC.json"
    echo; echo "==== 2. $tag with --moe-offload-memory egm"
    [ -f "$e2e/${tag}_off.json" ] && [ -f "$counts" ] || { echo "SKIP: run step3 first"; continue; }
    read -r L E < <("$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(len(c), max(len(v) for v in c.values()))" "$counts")
    N=$(( L * E / 2 ))
    if "$PY" "$here/e2e_check.py" "$model" "$e2e/${tag}_egm.json" --counts "$counts" --gpu-experts "$N" \
         --memory egm > "$e2e/${tag}_egm.log" 2>&1; then
      grep -E "MoE offload" "$e2e/${tag}_egm.log" | grep -v "^  layer" | cut -c1-250 | head -6
      "$PY" "$here/compare_e2e.py" "$e2e/${tag}_off.json" "$e2e/${tag}_egm.json" "$e2e/${tag}_oracle.json" \
        | grep -v "^  layer"
    else
      echo "egm run failed:"
      grep -E "MoE offload" "$e2e/${tag}_egm.log" | cut -c1-250 | head -6
      grep -E "Error|error:" "$e2e/${tag}_egm.log" | grep -v "^W12" | tail -6 | cut -c1-300
      grep -E "^\[rank0\]:   File" "$e2e/${tag}_egm.log" | tail -6 | cut -c1-200
    fi
  done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

#!/usr/bin/env bash
# Round 10 on the GH200, from the vLLM repo root (no rebuild needed):
#   bash moe_offload/gh200/step10_footprint.sh
# fused_experts timing with all experts in HBM at 4, 16 and 32 layers
# (~4.7 / 19 / 38 GiB of BF16 experts): does numa's cost vs cudaMalloc grow
# with the weight footprint? Node-1 free memory and dmesg OOM lines recorded.
# Output: moe_offload/gh200/results/step10.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step10.txt"; PY="${PYTHON:-python}"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo "node1 before: $(grep -E 'MemTotal|MemFree' /sys/devices/system/node/node1/meminfo | tr -s ' ' | tr '\n' ' ')"
  for L in 4 16 32; do
    echo; echo "==== $L layers"
    PROBE_LAYERS=$L PROBE_FRACTIONS="1.0" PROBE_VARIANTS="cudamalloc numa egm" \
      "$PY" "$here/probe_hybrid.py" 2>&1 | grep -v "^W12"
    echo "node1 after: $(grep -E 'MemFree' /sys/devices/system/node/node1/meminfo | tr -s ' ')"
  done
  echo; echo "dmesg OOM lines (if readable):"; dmesg 2>/dev/null | grep -iE "oom|killed process" | tail -5
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

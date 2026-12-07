#!/usr/bin/env bash
# Round 8 on the GH200, from the vLLM repo root (no rebuild needed):
#   bash moe_offload/gh200/step8_hybrid_probe.sh
# Hybrid placement probe (VMM device memory for GPU ranges + Grace system
# pages for CPU ranges in one virtual range) vs cudaMalloc / numa / egm, timed
# with vLLM's Triton fused_experts at Qwen3-30B-A3B shapes.
# Output: moe_offload/gh200/results/step8.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step8.txt"; PY="${PYTHON:-python}"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  "$PY" "$here/probe_hybrid.py" 2>&1 | grep -v "^W12"
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

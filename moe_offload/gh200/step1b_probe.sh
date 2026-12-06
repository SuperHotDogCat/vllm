#!/usr/bin/env bash
# Round 1b on the GH200: rerun only the placement probe in the new container.
# From the vLLM repo root:   bash moe_offload/gh200/step1b_probe.sh
# Output: moe_offload/gh200/results/step1b.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/results/step1b.txt"
PY="${PYTHON:-python}"
{
  echo "date: $(date -Is)  host: $(hostname)  python: $(command -v "$PY")"
  "$PY" -c 'import torch, sys; print(sys.version); print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))' 2>&1
  "$PY" -m pip list 2>/dev/null | grep -iE '^(torch|triton|flashinfer|nvidia-cutlass-dsl|vllm) ' || true
  echo "nvcc: $(nvcc --version 2>/dev/null | tail -1)"
  echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  "$PY" "$here/probe_placement.py" 2>&1
  echo "probe exit code: $?"
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

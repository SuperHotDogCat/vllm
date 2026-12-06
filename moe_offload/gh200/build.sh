#!/usr/bin/env bash
# Build this vLLM checkout from source against the container's existing torch
# (NGC 2.14.0a0). Editable install; only SM90 is compiled.
# The torch pins in requirements/ and pyproject.toml are stripped for the build
# by tools/use_existing_torch.py and restored afterwards (git keeps them clean).
set -uo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo"
PY="${PYTHON:-python}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-48}" NVCC_THREADS="${NVCC_THREADS:-2}"
export CCACHE_NOHASHDIR=true VLLM_TARGET_DEVICE=cuda
echo "build: $(date -Is) python=$(command -v "$PY") arch=$TORCH_CUDA_ARCH_LIST jobs=$MAX_JOBS"
"$PY" tools/use_existing_torch.py
"$PY" -m pip install -r requirements/build/cuda.txt 2>&1 | tail -3
start=$(date +%s)
"$PY" -m pip install --no-build-isolation -e . -v > "$repo/moe_offload/gh200/results/build.log" 2>&1
rc=$?
git checkout -- requirements pyproject.toml
echo "pip install rc=$rc in $(( $(date +%s) - start )) s (full log: moe_offload/gh200/results/build.log)"
[ $rc -eq 0 ] || { grep -nE "error|Error" "$repo/moe_offload/gh200/results/build.log" | tail -40; exit $rc; }
"$PY" -c 'import vllm, vllm._custom_ops, torch; print("vllm", vllm.__version__, vllm.__file__); print("ops:", [o for o in ("placed_alloc","placed_granularity","placed_memory_stats","placed_device_numa") if hasattr(torch.ops._C, o)])'

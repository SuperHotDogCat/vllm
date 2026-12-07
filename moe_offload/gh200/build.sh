#!/usr/bin/env bash
# Build this vLLM checkout from source against the container's existing torch
# (NGC 2.14.0a0; base 8f93c6486 so the pinned DeepGEMM needs no 2.14-release
# stable ABI). Editable install; only SM90 is compiled.
# The torch pins in requirements/ and pyproject.toml are stripped for the build
# by tools/use_existing_torch.py and restored afterwards (git keeps them clean).
set -uo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo"
PY="${PYTHON:-python}"
# The NGC container presets TORCH_CUDA_ARCH_LIST to six archs; GH200 needs only 9.0.
export TORCH_CUDA_ARCH_LIST="${MOE_OFFLOAD_CUDA_ARCH:-9.0}"
export MAX_JOBS="${MAX_JOBS:-48}" NVCC_THREADS="${NVCC_THREADS:-2}"
export CCACHE_NOHASHDIR=true VLLM_TARGET_DEVICE=cuda
echo "build: $(date -Is) python=$(command -v "$PY") arch=$TORCH_CUDA_ARCH_LIST jobs=$MAX_JOBS"
# DeepGEMM (built for SM90) includes <elfutils/libdwfl.h>; ccache makes rebuilds incremental.
if [ ! -e /usr/include/elfutils/libdwfl.h ] || ! command -v ccache >/dev/null; then
  if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
    echo "installing libdw-dev ccache (apt)"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libdw-dev ccache | tail -2
  fi
  [ -e /usr/include/elfutils/libdwfl.h ] || { echo "missing /usr/include/elfutils/libdwfl.h: install libdw-dev"; exit 1; }
fi
echo "ccache: $(command -v ccache || echo none)"
# FetchContent keeps .deps/*-src checkouts when their pinned tags change, so a
# branch switch would build stale dependencies; refetch when the pins changed.
pins="$(cat CMakeLists.txt cmake/*.cmake cmake/external_projects/*.cmake 2>/dev/null | sha1sum | cut -c1-12)"
if [ -d .deps ] && [ "$(cat .deps/.pins 2>/dev/null)" != "$pins" ]; then
  echo "removing .deps (pins $(cat .deps/.pins 2>/dev/null || echo unknown) -> $pins)"
  rm -rf .deps
fi
"$PY" tools/use_existing_torch.py
"$PY" -m pip install -r requirements/build/cuda.txt 2>&1 | tail -3
start=$(date +%s)
"$PY" -m pip install --no-build-isolation -e . -v > "$repo/moe_offload/gh200/results/build.log" 2>&1
rc=$?
git checkout -- requirements pyproject.toml
echo "pip install rc=$rc in $(( $(date +%s) - start )) s (full log: moe_offload/gh200/results/build.log)"
[ -d .deps ] && echo "$pins" > .deps/.pins
[ $rc -eq 0 ] || { grep -nE "error|Error" "$repo/moe_offload/gh200/results/build.log" | tail -40; exit $rc; }
"$PY" -c 'import vllm, vllm._custom_ops, torch; print("vllm", vllm.__version__, vllm.__file__); print("ops:", [o for o in ("placed_alloc","placed_granularity","placed_memory_stats","placed_device_numa") if hasattr(torch.ops._C, o)])'

#!/usr/bin/env bash
# Phase 4 prerequisite: build vLLM from source (editable) against the container's existing torch.
# Run on a GH200 node, inside the same container as step1, from anywhere:
#   bash moe_offload/gh200/step2_build.sh
# Output: moe_offload/gh200/results/step2_build.txt  (takes a while: CUDA kernels for sm_90 only)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$here/results/step2_build.txt"
mkdir -p "$here/results"
cd "$repo"
{
  set -x
  date -Is; hostname; git -C "$repo" log -1 --oneline
  python3 -c 'import torch; print(torch.__version__, torch.version.cuda)'
  export TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS="${MAX_JOBS:-32}" CCACHE_NOHASHDIR=true
  # Strip torch pins so the container's NGC torch is kept (tracked files; restored below).
  python3 tools/use_existing_torch.py
  if command -v uv >/dev/null; then PIP="uv pip"; else PIP="python3 -m pip"; fi
  $PIP install -r requirements/build/cuda.txt
  $PIP install --no-build-isolation -e . -v 2>&1 | tail -n 200
  rc=${PIPESTATUS[0]}
  echo "BUILD_EXIT=$rc"
  # Keep the working tree clean: the torch-pin edits are build-only.
  git -C "$repo" checkout -- requirements pyproject.toml
  python3 - <<'PY'
import torch, vllm, vllm._C  # noqa: F401
print("vllm", vllm.__version__)
cpu = torch.arange(8, dtype=torch.float32).pin_memory()
v = torch.ops._C.get_cuda_view_from_cpu_tensor(cpu)
print("uva view ok:", v.device, (v * 2).sum().item() == 56.0)
PY
  echo "SMOKE_EXIT=$?"
} > "$out" 2>&1
echo "wrote $out"

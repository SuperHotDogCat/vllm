#!/usr/bin/env bash
# Phase 1: read-only GH200 environment probe. Run on a GH200 compute node from the repo root:
#   bash moe_offload/gh200/step1_env_check.sh
# Output: moe_offload/gh200/results/step1.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/results/step1.txt"
mkdir -p "$here/results"
{
  echo "date: $(date -Is)  host: $(hostname)"
  bash -x "$here/gh200_env_check.sh" 2>&1
  echo; echo "==== python / torch / vllm ===="
  python3 - <<'PY' 2>&1
import sys; print("python", sys.version)
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(i, torch.cuda.get_device_name(i), torch.cuda.mem_get_info(i))
except Exception as e: print("torch import failed:", e)
try:
    import vllm, os; print("vllm", vllm.__version__, os.path.dirname(vllm.__file__))
except Exception as e: print("vllm import failed:", e)
PY
  echo; echo "==== how vllm is installed (editable/source vs wheel) ===="
  pip show -f vllm 2>/dev/null | grep -iE '^(Version|Location|Editable)' || true
  ls "$(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))' 2>/dev/null)"/_C*.so 2>/dev/null || true
  echo; echo "==== build toolchain ===="
  which nvcc cmake ninja gcc 2>&1; gcc --version 2>&1 | head -1
  ldconfig -p 2>/dev/null | grep -E 'libnuma' || echo "libnuma: not in ldconfig"
  ls /usr/include/numaif.h 2>&1
} > "$out" 2>&1
echo "wrote $out"

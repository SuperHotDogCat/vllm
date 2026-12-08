#!/usr/bin/env bash
# Round 1: GH200 environment check + numa-backend mechanism probe.
# Run on a GH200 node, from the vLLM checkout root, in the Python env you will serve vLLM from:
#   bash moe_offload/gh200/step1_env_check.sh
# Writes everything to moe_offload/gh200/results/step1.txt. Keeps going past failures.
set -u
cd "$(dirname "$0")/../.."
OUT=moe_offload/gh200/results/step1.txt
mkdir -p "$(dirname "$OUT")"
PY=${PY:-python3}
{
  echo "==== step1 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null)"
  echo "PY=$PY ($(command -v "$PY"))"
  bash moe_offload/gh200/gh200_env_check.sh

  echo; echo "==== CUDA header enum values (to cross-check the probe's ctypes constants)"
  for inc in ${CUDA_HOME:+$CUDA_HOME/include} /usr/local/cuda/include; do
    [ -r "$inc/cuda.h" ] || continue
    grep -nE 'CU_DEVICE_ATTRIBUTE_(HOST_NUMA_ID|PAGEABLE_MEMORY_ACCESS(_USES_HOST_PAGE_TABLES)?) ' "$inc/cuda.h"
    break
  done

  echo; echo "==== Python env: vLLM, torch, triton, triton_kernels, NVML"
  "$PY" - <<'EOF'
import importlib, os, sys
print("python", sys.version.split()[0], sys.executable)
for mod in ["torch", "triton", "triton_kernels", "vllm", "pynvml", "flashinfer", "deep_gemm", "humming"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod}: {getattr(m, '__version__', '?')} at {os.path.dirname(getattr(m, '__file__', '') or '')}")
    except Exception as ex:
        print(f"{mod}: NOT importable ({type(ex).__name__}: {str(ex)[:120]})")
try:
    import vllm, glob
    d = os.path.dirname(vllm.__file__)
    print("vllm native libs:", sorted(os.path.basename(p) for p in glob.glob(d + "/*.so")))
    from vllm.utils.import_utils import get_triton_kernels_version
    print("vllm get_triton_kernels_version():", get_triton_kernels_version())
except Exception as ex:
    print("vllm detail check failed:", repr(ex)[:200])
EOF
  pip list 2>/dev/null | grep -iE '^(vllm|torch|triton|flashinfer|nvidia-ml-py|pynvml) ' || true
  echo "GPUs:"; nvidia-smi topo -m 2>/dev/null | head -20
  ls /sys/devices/system/node/ | grep node; echo "THP defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"

  echo; echo "==== numa probe (2 GiB, alternating 256 MiB runs)"
  "$PY" moe_offload/gh200/probe_numa.py --gib 2 --run-mib 256 2>&1
  echo "probe exit=$?"
  echo; echo "==== numactl -H after probe"; numactl -H 2>/dev/null | tail -5
} 2>&1 | tee "$OUT"
echo; echo "Done. Please paste $OUT (or commit/push it)."

#!/usr/bin/env bash
# Round 1 on the GH200: environment facts + placement probe.
# Run on a GH200 node from the vLLM repo root, inside the Python env that has
# torch (and vLLM, if installed):   bash moe_offload/gh200/step1_env_check.sh
# Output: moe_offload/gh200/results/step1.txt  (paste it back, or commit+push it)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/results/step1.txt"
mkdir -p "$here/results"
PY="${PYTHON:-python}"
{
  echo "date: $(date -Is)  host: $(hostname)  pwd: $(pwd)"
  echo "git: $(git rev-parse HEAD 2>/dev/null) $(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
  bash "$here/gh200_env_check.sh"

  printf '\n==== Python env / vLLM install ====\n'
  echo "python: $(command -v "$PY")  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  "$PY" - <<'EOF' 2>&1
import importlib.util, os, sys
print(sys.version)
spec = importlib.util.find_spec("vllm")
print("vllm spec:", spec.origin if spec else None)
try:
    import vllm
    print("vllm", vllm.__version__, vllm.__file__)
    so = [f for f in os.listdir(os.path.dirname(vllm.__file__)) if f.startswith("_C")]
    print("vllm native libs:", so)
except Exception as e:
    print("vllm import failed:", repr(e))
EOF
  "$PY" -m pip show vllm 2>/dev/null | grep -iE '^(Name|Version|Location|Editable)'
  "$PY" -m pip list 2>/dev/null | grep -iE '^(torch|triton|flashinfer|humming|nvidia-cutlass-dsl) ' || true
  echo "nproc: $(nproc)"; free -g | head -2
  echo; echo "numastat -m (MemTotal/MemFree per node):"
  numastat -m 2>/dev/null | grep -E 'Node|MemTotal|MemFree' || echo "numastat not found"
  echo; echo "NVIDIA driver params (coherent mode, ATS, access counters):"
  grep -iE 'coherent|ats|access' /proc/driver/nvidia/params 2>/dev/null || echo "(not readable)"
  grep -H . /sys/module/nvidia_uvm/parameters/uvm_perf_access_counter* 2>/dev/null || true
  echo "THP defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"

  printf '\n==== Placement probe (python, torch only) ====\n'
  "$PY" "$here/probe_placement.py" 2>&1
  echo "probe exit code: $?"
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

#!/usr/bin/env bash
# Build vLLM's native extensions for this checkout (sm_90 only) with vLLM's incremental
# CMake workflow (docs/contributing/incremental_build.md): persistent build dir
# cmake-build-release/, so a rerun only recompiles what failed or changed. `-k 0` keeps
# going past failures so one run reports every failing unit; each extension is installed
# into the source tree on its own, so an optional one failing does not block the rest.
# Run on a GH200 node, in the vLLM container, from anywhere:
#   bash moe_offload/gh200/step2b_build.sh
# Env: PYTHON (python3), MAX_JOBS (32)
# Output: results/step2b_build.txt (summary + extracted errors),
#         results/step2b_build_full.log (full compiler output), results/step2b_pip.log
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
mkdir -p "$R"; out="$R/step2b_build.txt"; full="$R/step2b_build_full.log"
PY="$(command -v "${PYTHON:-python3}")"; J="${MAX_JOBS:-32}"
cd "$repo"
{
  date -Is; hostname; git log -1 --oneline
  "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
  command -v ccache sccache || echo "no ccache/sccache"
  export TORCH_CUDA_ARCH_LIST="9.0"

  echo "==== python deps (torch pins stripped, then restored) ===="
  "$PY" tools/use_existing_torch.py > /dev/null
  "$PY" -m pip install -r requirements/build/cuda.txt -r requirements/cuda.txt > "$R/step2b_pip.log" 2>&1
  echo "PIP_EXIT=$?"; tail -n 3 "$R/step2b_pip.log"
  git checkout -- requirements pyproject.toml

  echo "==== configure ===="
  launcher=()
  if command -v ccache > /dev/null; then
    launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
              -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
  fi
  cmake -S . -B cmake-build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVLLM_TARGET_DEVICE=cuda -DVLLM_PYTHON_EXECUTABLE="$PY" \
    -DFETCHCONTENT_BASE_DIR="$repo/.deps" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_JOB_POOL_COMPILE:STRING=compile -DCMAKE_JOB_POOLS:STRING=compile="$J" \
    "${launcher[@]}" > "$full" 2>&1
  echo "CONFIGURE_EXIT=$?"; grep -n "CMake Error" -A5 "$full" | head -30

  echo "==== build (-k 0) ===="
  targets=(_C_stable_libtorch _moe_C_stable_libtorch cumem_allocator spinloop fs_io_C
           _vllm_fa2_C _vllm_fa3_C triton_kernels _vllm_fa4_cutedsl_C _flashmla_C
           _flashmla_extension_C _deepselect_C _flashkda_C _deep_gemm_C fmha_sm100 tml_fa4)
  t0=$(date +%s)
  cmake --build cmake-build-release -j "$J" --target "${targets[@]}" -- -k 0 >> "$full" 2>&1
  echo "BUILD_EXIT=$? ($(( $(date +%s) - t0 )) s)"
  echo "---- failed units ----"
  grep -n "^FAILED:" "$full" | cut -c1-300 | head -40
  echo "---- first compiler errors ----"
  grep -n -E "error:|error [A-Z]+[0-9]+|\berror\b.*:|undefined reference|Killed|No space left" "$full" \
    | grep -v -E "Wdeprecated|-Werror|warning" | cut -c1-400 | head -60

  echo "==== install each extension into the source tree ===="
  for t in "${targets[@]}"; do
    if cmake --install cmake-build-release --prefix "$repo" --component "$t" >> "$full" 2>&1; then
      echo "INSTALLED $t"
    else
      echo "NOT INSTALLED $t"
    fi
  done
  ls "$repo"/vllm/*.so "$repo"/vllm/vllm_flash_attn/*.so 2>/dev/null

  echo "==== smoke test ===="
  PYTHONPATH="$repo" "$PY" - <<'PY'
import torch
import vllm._C_stable_libtorch  # noqa: F401  (what vllm/platforms/cuda.py imports)
import vllm._moe_C_stable_libtorch  # noqa: F401
cpu = torch.arange(8, dtype=torch.float32).pin_memory()
v = torch.ops._C.get_cuda_view_from_cpu_tensor(cpu)
print("uva view ok:", v.device, (v * 2).sum().item() == 56.0)
from vllm import LLM  # noqa: F401  (python deps importable)
print("vllm python import ok")
PY
  echo "SMOKE_EXIT=$?"
} > "$out" 2>&1
echo "wrote $out (full log: $full)"

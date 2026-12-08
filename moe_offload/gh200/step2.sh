#!/usr/bin/env bash
# Round 2 on GH200: build this checkout in place, unit tests, GPU helper test,
# routing-count collection, and the end-to-end check for BF16, FP8 and MXFP4.
#   bash moe_offload/gh200/step2.sh
# Env knobs: SKIP_BUILD=1, SKIP_OFF=1 (reuse e2e off results), STEPS="build unit helper counts e2e negative" (subset),
#   FORMATS="bf16 fp8 mxfp4", MODEL_ROOT=<dir with the checkpoints>, MAX_JOBS=64.
# Summary -> moe_offload/gh200/results/step2.txt; full logs -> results/step2/*.log
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
LOGS=$RES/step2
mkdir -p "$LOGS" moe_offload/counts
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
STEPS=${STEPS:-"build unit helper counts e2e negative"}
FORMATS=${FORMATS:-"bf16 fp8 mxfp4"}
MODEL_ROOT=${MODEL_ROOT:-$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement}
declare -A MODEL=([bf16]=Qwen3-30B-A3B-Thinking [fp8]=Qwen3-30B-A3B-Thinking-FP8 [mxfp4]=gpt-oss-20b)
# About half of each model's routed expert bytes, per GPU.
declare -A CPU_GB=([bf16]=27 [fp8]=13.5 [mxfp4]=4.7)
SUMMARY=$RES/step2.txt
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "$*" | tee -a "$SUMMARY"; }
run() {  # run NAME CMD...: full output to $LOGS/NAME.log, status + tail to summary
  local name=$1; shift
  log "---- $name: $*"
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  log "---- $name: exit=$rc ($((SECONDS - t0))s)"
  grep -E "^(HELPER|PROBE) |PASS|FAIL|Error|error:|Traceback|MoE expert placement|collected|ppl=|passed|failed" \
    "$LOGS/$name.log" | grep -v "^  warnings" | tail -n 40 | tee -a "$SUMMARY"
  [ $rc -ne 0 ] && tail -n 30 "$LOGS/$name.log" | tee -a "$SUMMARY"
  return $rc
}

: > "$SUMMARY"
log "==== step2 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
log "STEPS=$STEPS FORMATS=$FORMATS MODEL_ROOT=$MODEL_ROOT"
for f in $FORMATS; do [ -d "$MODEL_ROOT/${MODEL[$f]}" ] || log "MISSING model dir $MODEL_ROOT/${MODEL[$f]}"; done

if has build && [ "${SKIP_BUILD:-0}" != 1 ]; then
  [ -f vllm/_version.py ] || printf '__version__ = version = "0.1.dev0+g%s.moeoffload"\n__version_tuple__ = version_tuple = (0, 1, "dev0", "g%s")\n' \
    "$(git rev-parse --short HEAD)" "$(git rev-parse --short HEAD)" > vllm/_version.py
  if ! $PY -c "import setuptools_rust, setuptools_scm, cmake, ninja" 2>/dev/null; then
    $PY -m pip install -q --target "$REPO/moe_offload/gh200/.buildtools" setuptools-rust setuptools-scm >> "$LOGS/build.log" 2>&1
    export PYTHONPATH=$PYTHONPATH:$REPO/moe_offload/gh200/.buildtools
  fi
  export VLLM_TARGET_DEVICE=cuda TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} MAX_JOBS=${MAX_JOBS:-64} NVCC_THREADS=${NVCC_THREADS:-2}
  if ! run build $PY setup.py build_ext --inplace; then
    # The optional DeepGEMM extension does not compile against the NGC torch
    # 2.14.0a0 headers (missing torch::stable ops); build every other target of
    # the configured tree and install them like setup.py does.
    bt=$(ls -d build/temp.*/ | head -n 1)
    targets=$(grep -o -- "--target=[A-Za-z0-9_]*" "$LOGS/build.log" | sort -u | grep -v _deep_gemm_C | tr '\n' ' ')
    log "retrying without _deep_gemm_C in $bt: $targets"
    run build_no_deepgemm bash -c "cd $bt && cmake --build . -j=$MAX_JOBS $targets && \
      for t in ${targets//--target=/}; do cmake --install . --prefix $REPO --component \$t || exit 1; done" \
      || { log "BUILD FAILED: see $LOGS/build_no_deepgemm.log"; exit 1; }
  fi
  ls vllm/*.so | tee -a "$SUMMARY"
fi

log "---- import check"
$PY -c "import vllm, vllm._C_stable_libtorch; print('vllm from', vllm.__file__, vllm.__version__)" 2>&1 | tail -n 3 | tee -a "$SUMMARY"
$PY -m vllm.entrypoints.cli.main serve --help=OffloadConfig 2>&1 | grep -A6 -- "--cpu-offload-moe" | head -n 30 | tee -a "$SUMMARY"

if has unit; then
  run unit_pytest $PY -m pytest -q -p no:cacheprovider tests/model_executor/offloader/test_moe_placement.py
  run unit_replace_parameter $PY -m pytest -q -p no:cacheprovider tests/model_executor/test_utils.py -k replace_parameter
  run unit_oracle $PY moe_offload/test_against_oracle.py
fi

if has helper; then
  run helper $PY moe_offload/gh200/helper_test.py
  if command -v compute-sanitizer >/dev/null; then
    PYTORCH_NO_CUDA_MEMORY_CACHING=1 run helper_sanitizer compute-sanitizer --tool memcheck --leak-check full \
      --error-exitcode 9 $PY moe_offload/gh200/helper_test.py --quick
    grep -E "ERROR SUMMARY|LEAK SUMMARY|bytes leaked" "$LOGS/helper_sanitizer.log" | tail -n 4 | tee -a "$SUMMARY"
    # Leaks are reported with their allocation's first frame; torch's pinned
    # host cache (used by .item()) keeps 1 byte, which is not ours.
    grep -A3 "Leaked [0-9]* bytes" "$LOGS/helper_sanitizer.log" | head -n 20 | tee -a "$SUMMARY"
    echo "memcheck access errors: $(grep -cE '^========= (Invalid|Program hit|Error)' "$LOGS/helper_sanitizer.log")" | tee -a "$SUMMARY"
  fi
fi

if has counts; then
  for f in $FORMATS; do
    for split in calib heldout; do
      out=moe_offload/counts/${f}_${split}.json
      [ -s "$out" ] && { log "counts $out exists"; continue; }
      run counts_${f}_${split} $PY moe_offload/collect_counts.py --model "$MODEL_ROOT/${MODEL[$f]}" \
        --prompts moe_offload/data/sharegpt_${split}.jsonl --out "$out" \
      || run counts_${f}_${split}_unfused $PY moe_offload/collect_counts.py --model "$MODEL_ROOT/${MODEL[$f]}" \
        --prompts moe_offload/data/sharegpt_${split}.jsonl --out "$out" --engine-args '{"moe_backend": "triton_unfused"}'
    done
  done
fi

if has e2e; then
  for f in $FORMATS; do
    m=$MODEL_ROOT/${MODEL[$f]}
    [ -n "${SKIP_OFF:-}" ] && [ -s $RES/e2e_${f}_off.json ] && log "e2e_${f}_off: reusing $RES/e2e_${f}_off.json" \
      || run e2e_${f}_off $PY moe_offload/e2e_check.py --model "$m" --mode off --out $RES/e2e_${f}_off.json
    cycles=1; [ "$f" = mxfp4 ] && cycles=3
    run e2e_${f}_on $PY moe_offload/e2e_check.py --model "$m" --mode on --counts moe_offload/counts/${f}_calib.json \
      --cpu-offload-gb "${CPU_GB[$f]}" --load-cycles $cycles --out $RES/e2e_${f}_on.json
    grep -m1 "MoE expert placement" "$LOGS/e2e_${f}_on.log" > "$RES/placement_log_${f}.txt"
  done
  log "==== e2e comparison"
  $PY moe_offload/compare_e2e.py $RES $FORMATS 2>&1 | tee -a "$SUMMARY"
fi

if has negative; then
  f=mxfp4; m=$MODEL_ROOT/${MODEL[$f]}
  $PY - <<'EOF'
import json
c = json.load(open("moe_offload/counts/mxfp4_calib.json"))
json.dump({str(int(l) + 1): v for l, v in c.items()}, open("moe_offload/counts/neg_shifted.json", "w"))
c["0"]["32"] = 5
json.dump(c, open("moe_offload/counts/neg_bad_expert.json", "w"))
EOF
  run neg_shifted $PY moe_offload/e2e_check.py --model "$m" --mode on --counts moe_offload/counts/neg_shifted.json \
    --cpu-offload-gb 4.7 --expect-error "has no counts" --out $RES/neg_shifted.json
  run neg_bad_expert $PY moe_offload/e2e_check.py --model "$m" --mode on --counts moe_offload/counts/neg_bad_expert.json \
    --cpu-offload-gb 4.7 --expect-error "expert ids" --out $RES/neg_bad_expert.json
  run neg_no_budget $PY moe_offload/e2e_check.py --model "$m" --mode on --counts moe_offload/counts/mxfp4_calib.json \
    --cpu-offload-gb 0 --expect-error "cpu_offload_gb must be > 0" --out $RES/neg_no_budget.json
fi
log "==== step2 done $(date -Is)"
echo "Please paste $SUMMARY (full logs in $LOGS/)."

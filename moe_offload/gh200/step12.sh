#!/usr/bin/env bash
# Iteration 2, round 1 on GH200.
#   bash moe_offload/gh200/step12.sh
# 0. build: this checkout in place against the current torch (a fresh CMake tree; the old
#    one is moved to build.old.<time>); import check that vllm comes from this checkout
# 1. env: Humming kernels (installed with --user --no-deps if missing), versions
# 2. unit: pytest of the changed tests; GPU helper test of numa_memory
# 3. counts for Qwen3-30B-A3B-GPTQ-Int4 (calib + heldout)
# 4. e2e, offload off vs on, per format x MoE backend (Humming: off twice, it is
#    nondeterministic): greedy ids + logprobs, wikitext ppl, oracle placement, page
#    residency after load and after serving, teardown counters, per-tensor formats
# 5. bench (only if in STEPS): no offload, placement and whole-tensor UVA at the same CPU budget
# 6. spread (only if in STEPS): SPREAD_N runs each of off and on for the configs matching
#    SPREAD_ONLY (default marlin), then moe_offload/spread.py (permutation test, digests)
# 7. peak (only if in STEPS): HBM-node peak while loading and processing the weights, off and on,
#    per config plus Qwen3.5-122B-A10B-FP8 at 54 GiB (larger than HBM: off is expected to fail)
# Knobs: STEPS="build env unit counts e2e [bench]", STEP (results name), OFF2 (regex of backends
#   run off twice), CYCLES (load cycles with offload on), MAX_JOBS, ONLY=regex over config tags,
#   MODEL_ROOT, INT4_MODEL. Re-runs skip results that exist.
# Summary -> results/$STEP.txt; logs -> results/$STEP/
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
STEP=${STEP:-step12}
OFF2=${OFF2:-humming}
CYCLES=${CYCLES:-2}
OUT=$RES/$STEP
mkdir -p $OUT
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
STEPS=${STEPS:-"build env unit counts e2e"}
ROOT=$(cd "$REPO/../../.." && pwd)
MODEL_ROOT=${MODEL_ROOT:-$ROOT/master-research/moe_measurement}
INT4_MODEL=${INT4_MODEL:-$(ls -d $ROOT/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/snapshots/*/ 2>/dev/null | head -n 1)}
C=moe_offload/counts
SUMMARY=$RES/$STEP.txt
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "$*" | tee -a $SUMMARY; }
run() {  # run NAME RESULT_FILE CMD...: skipped if RESULT_FILE exists
  local name=$1 out=$2; shift 2
  [ -s "$out" ] && { log "$name: exists"; return 0; }
  log "---- $name: ${*:2}"
  local t0=$SECONDS
  "$@" > $OUT/$name.log 2>&1
  local rc=$?
  log "---- $name exit=$rc ($((SECONDS - t0))s)"
  grep -hE "^(HELPER|BENCH) |MoE expert placement|Total CPU offloaded|Using .*(MoE|Moe)|Selected .*backend|backend.*selected|Model loading took|^ppl=|^cycle|passed|failed|PASS:|FAIL:" \
    $OUT/$name.log | cut -c1-900 | tail -n 30 | tee -a $SUMMARY
  [ $rc -ne 0 ] && grep -vE "^\s*(\^|\[rank0\]:\s+(File|\^|return|result|self\.))" $OUT/$name.log \
    | tail -n 30 | tee -a $SUMMARY
  return $rc
}

log "==== $STEP $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | grep -v '^??' | wc -l)"
log "STEPS=$STEPS OFF2=$OFF2 CYCLES=$CYCLES MODEL_ROOT=$MODEL_ROOT INT4_MODEL=$INT4_MODEL"

if has build; then
  [ -f vllm/_version.py ] || printf '__version__ = version = "0.1.dev0+g%s.moeoffload"\n__version_tuple__ = version_tuple = (0, 1, "dev0", "g%s")\n' \
    "$(git rev-parse --short HEAD)" "$(git rev-parse --short HEAD)" > vllm/_version.py
  if ! $PY -c "import setuptools_rust, setuptools_scm, cmake, ninja" 2>/dev/null; then
    $PY -m pip install -q --target "$REPO/moe_offload/gh200/.buildtools" setuptools-rust setuptools-scm >> $OUT/build.log 2>&1
    export PYTHONPATH=$PYTHONPATH:$REPO/moe_offload/gh200/.buildtools
  fi
  [ -d build ] && mv build build.old.$(date +%Y%m%d%H%M%S)  # CMake cache points at the old torch
  export VLLM_TARGET_DEVICE=cuda TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} MAX_JOBS=${MAX_JOBS:-64} NVCC_THREADS=${NVCC_THREADS:-2}
  rm -f $OUT/build.done
  if ! run build $OUT/build.done $PY setup.py build_ext --inplace; then
    # The optional DeepGEMM extension did not compile against the NGC torch headers in
    # round 2; build every other configured target and install them like setup.py does.
    bt=$(ls -d build/temp.*/ | head -n 1)
    targets=$(grep -o -- "--target=[A-Za-z0-9_]*" $OUT/build.log | sort -u | grep -v _deep_gemm_C | tr '\n' ' ')
    log "retrying without _deep_gemm_C in $bt: $targets"
    run build_no_deepgemm $OUT/build.done bash -c "cd $bt && cmake --build . -j=$MAX_JOBS $targets && \
      for t in ${targets//--target=/}; do cmake --install . --prefix $REPO --component \$t || exit 1; done" \
      || { log "BUILD FAILED: see $OUT/build*.log"; exit 1; }
  fi
  touch $OUT/build.done
  ls -l --time-style=+%F_%T vllm/*.so | tee -a $SUMMARY
fi
log "---- import check"
$PY - "$REPO" > $OUT/import_check.log 2>&1 <<'PY'
import sys, torch, vllm, vllm._C_stable_libtorch
print("vllm from", vllm.__file__, vllm.__version__, "torch", torch.__version__)
sys.exit(0 if vllm.__file__.startswith(sys.argv[1] + "/") else "vllm is NOT this checkout")
PY
rc=$?
tail -n 5 $OUT/import_check.log | tee -a $SUMMARY
[ $rc -eq 0 ] || { log "IMPORT CHECK FAILED"; exit 1; }

if has env; then
  if ! $PY -c "import humming" 2>/dev/null; then
    log "installing humming-kernels==0.1.20 (--user --no-deps) and its missing pure deps"
    $PY -m pip install --user --no-deps "humming-kernels==0.1.20" 2>&1 | tail -n 2 | tee -a $SUMMARY
    for spec in jinja2:jinja2 tabulate:tabulate tqdm:tqdm safetensors:safetensors \
                cuda.bindings:"cuda-bindings<14"; do
      $PY -c "import ${spec%%:*}" 2>/dev/null || $PY -m pip install --user "${spec#*:}" 2>&1 | tail -n 1 | tee -a $SUMMARY
    done
  fi
  $PY - <<'PY' 2>&1 | tee -a $SUMMARY
import importlib.metadata as md
import torch, triton
for p in ("humming-kernels", "triton", "triton_kernels", "cuda-bindings"):
    try:
        print(f"{p} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p} MISSING")
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
import humming  # noqa: F401  (import errors show here)
print("humming import OK")
PY
  numactl -H 2>&1 | head -n 6 | tee -a $SUMMARY
fi

if has unit; then
  run pytest $OUT/pytest.done $PY -m pytest -q -p no:cacheprovider \
    tests/model_executor/offloader/test_moe_placement.py \
    tests/model_executor/offloader/test_numa_memory.py \
    "tests/model_executor/test_utils.py" \
    "tests/basic_correctness/cpu_offload/test_cpu_offload.py::test_uva_offloader_skips_meta_weights" \
    "tests/basic_correctness/cpu_offload/test_cpu_offload.py::test_uva_offloaded_weight_stays_offloaded_after_repack" \
    "tests/basic_correctness/cpu_offload/test_cpu_offload.py::test_non_uva_offloaded_weight_stays_on_device_while_processing" \
    "tests/engine/test_arg_utils.py" \
    tests/model_executor/model_loader/test_direct_reload.py \
    && touch $OUT/pytest.done
  run helper $OUT/helper.done $PY moe_offload/gh200/helper_test.py && touch $OUT/helper.done
fi

if has counts && [ -n "$INT4_MODEL" ]; then
  for split in calib heldout; do
    run counts_int4_$split $C/int4_$split.json $PY moe_offload/collect_counts.py --model $INT4_MODEL \
      --prompts moe_offload/data/sharegpt_$split.jsonl --out $C/int4_$split.json
  done
fi

# tag model counts cpu_offload_gb moe_backend
CONFIGS="
bf16_triton    $MODEL_ROOT/Qwen3-30B-A3B-Thinking     $C/bf16_calib.json  27   triton
fp8_triton     $MODEL_ROOT/Qwen3-30B-A3B-Thinking-FP8 $C/fp8_calib.json   13.5 triton
fp8_marlin     $MODEL_ROOT/Qwen3-30B-A3B-Thinking-FP8 $C/fp8_calib.json   13.5 marlin
fp8_humming    $MODEL_ROOT/Qwen3-30B-A3B-Thinking-FP8 $C/fp8_calib.json   13.5 humming
mxfp4_triton   $MODEL_ROOT/gpt-oss-20b                $C/mxfp4_calib.json 4.7  triton
mxfp4_marlin   $MODEL_ROOT/gpt-oss-20b                $C/mxfp4_calib.json 4.7  marlin
mxfp4_humming  $MODEL_ROOT/gpt-oss-20b                $C/mxfp4_calib.json 4.7  humming
int4_marlin    $INT4_MODEL                            $C/int4_calib.json  7    marlin
int4_humming   $INT4_MODEL                            $C/int4_calib.json  7    humming
"
if has e2e; then
  tags=()
  while read -r tag model counts gb backend; do
    [ -z "$tag" ] && continue
    [[ $tag =~ ${ONLY:-.} ]] || continue
    tags+=($tag)
    ea="{\"moe_backend\": \"$backend\"}"
    offs="off"; [[ $backend =~ ^($OFF2)$ ]] && offs="off off2"
    for o in $offs; do
      run e2e_${tag}_$o $OUT/e2e_${tag}_$o.json $PY moe_offload/e2e_check.py --model $model --mode off \
        --engine-args "$ea" --out $OUT/e2e_${tag}_$o.json
    done
    run e2e_${tag}_on $OUT/e2e_${tag}_on.json $PY moe_offload/e2e_check.py --model $model --mode on \
      --counts $counts --cpu-offload-gb $gb --load-cycles $CYCLES --engine-args "$ea" --out $OUT/e2e_${tag}_on.json
    grep -h "MoE expert placement kernel weights" $OUT/e2e_${tag}_on.log | head -n 1 | cut -c1-1500 | tee -a $SUMMARY
  done <<< "$CONFIGS"
  log "==== e2e comparison"
  $PY moe_offload/compare_e2e.py $OUT ${tags[@]} 2>&1 | tee -a $SUMMARY
fi
if has bench; then
  while read -r tag model counts gb backend; do
    [ -z "$tag" ] && continue
    [[ $tag =~ ${ONLY:-.} ]] || continue
    ea="{\"moe_backend\": \"$backend\"}"
    uva=w13_weight,w2_weight; [[ $tag == int4_* ]] && uva=w13_qweight,w2_qweight
    run bench_${tag}_base $OUT/bench_${tag}_base.json $PY moe_offload/bench.py --model $model --mode base \
      --engine-args "$ea" --label ${tag}_base --out $OUT/bench_${tag}_base.json
    run bench_${tag}_place $OUT/bench_${tag}_place.json $PY moe_offload/bench.py --model $model --mode place \
      --cpu-offload-gb $gb --counts $counts --engine-args "$ea" --label ${tag}_place --out $OUT/bench_${tag}_place.json
    run bench_${tag}_uva $OUT/bench_${tag}_uva.json $PY moe_offload/bench.py --model $model --mode uva \
      --cpu-offload-gb $gb --uva-params $uva --engine-args "$ea" --label ${tag}_uva --out $OUT/bench_${tag}_uva.json
  done <<< "$CONFIGS"
fi
if has spread; then
  tags=()
  while read -r tag model counts gb backend; do
    [ -z "$tag" ] && continue
    [[ $tag =~ ${SPREAD_ONLY:-marlin} ]] || continue
    tags+=($tag)
    ea="{\"moe_backend\": \"$backend\"}"
    for i in $(seq 1 ${SPREAD_N:-4}); do
      run e2e_${tag}_off$i $OUT/e2e_${tag}_off$i.json $PY moe_offload/e2e_check.py --model $model --mode off \
        --engine-args "$ea" --out $OUT/e2e_${tag}_off$i.json
      run e2e_${tag}_on$i $OUT/e2e_${tag}_on$i.json $PY moe_offload/e2e_check.py --model $model --mode on \
        --counts $counts --cpu-offload-gb $gb --engine-args "$ea" --out $OUT/e2e_${tag}_on$i.json
    done
  done <<< "$CONFIGS"
  log "==== spread"
  $PY moe_offload/spread.py $OUT ${tags[@]} 2>&1 | tee -a $SUMMARY
fi
if has peak; then
  PEAK_CONFIGS="$CONFIGS
q122_triton    $MODEL_ROOT/Qwen3.5-122B-A10B-FP8      $C/q122_calib.json  54   triton"
  while read -r tag model counts gb backend; do
    [ -z "$tag" ] && continue
    [[ $tag =~ ${ONLY:-.} ]] || continue
    ea="{\"moe_backend\": \"$backend\", \"max_num_seqs\": 256}"
    run peak_${tag}_off $OUT/peak_${tag}_off.json $PY moe_offload/load_peak.py --model $model --mode off \
      --engine-args "$ea" --out $OUT/peak_${tag}_off.json
    run peak_${tag}_on $OUT/peak_${tag}_on.json $PY moe_offload/load_peak.py --model $model --mode on \
      --counts $counts --cpu-offload-gb $gb --engine-args "$ea" --out $OUT/peak_${tag}_on.json
  done <<< "$PEAK_CONFIGS"
  log "==== load peak (GiB on the HBM node above the base; load = build + checkpoint, process = repack)"
  $PY - $OUT <<'PY' 2>&1 | tee -a $SUMMARY
import glob, json, sys
print(f"{'run':24} {'peak load':>9} {'before proc':>11} {'peak proc':>9} {'after':>7} {'placed GPU':>10} {'torch max':>9}  error")
for p in sorted(glob.glob(f"{sys.argv[1]}/peak_*.json")):
    r = json.load(open(p)); b = r["base_hbm_node_gib"]; pk = r["peak_hbm_node_gib"]
    f = lambda v: f"{v - b:.2f}" if v is not None else "-"
    print(f"{p.split('/')[-1][5:-5]:24} {f(pk.get('load')):>9} {f(r.get('before_process_hbm_node_gib')):>11} "
          f"{f(pk.get('process')):>9} {f(r.get('after_hbm_node_gib')):>7} {r.get('after_placed_gpu_gib', '-'):>10} "
          f"{r.get('torch_max_reserved_gib', '-'):>9}  {r.get('error', '')[:120]}")
PY
fi
log "==== $STEP done $(date -Is)"

#!/usr/bin/env bash
# Round 6 on GH200: benchmarks. Per format: no offload; count-based placement at ~25/50/75 %
# of routed expert bytes on CPU; per-layer policy and count-free placement (uniform counts, per-layer)
# at 50 %; whole-tensor UVA offload of w13/w2 at 50 % (same CPU bytes).
#   bash moe_offload/gh200/step6.sh        (FORMATS="bf16 fp8 mxfp4" to subset)
# Summary -> moe_offload/gh200/results/$STEP.txt; json/logs -> results/$STEP/
# STEP=step7 BENCH_ARGS=--skip-decode reruns prefill only; ONLY=regex selects configs by name.
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
STEP=${STEP:-step6}
BENCH_ARGS=${BENCH_ARGS:-}
OUT=$RES/$STEP
mkdir -p $OUT
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL_ROOT=${MODEL_ROOT:-$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement}
FORMATS=${FORMATS:-"bf16 fp8 mxfp4"}
declare -A MODEL=([bf16]=Qwen3-30B-A3B-Thinking [fp8]=Qwen3-30B-A3B-Thinking-FP8 [mxfp4]=gpt-oss-20b)
# routed expert bytes: bf16 54 GiB, fp8 27 GiB, mxfp4 9.45 GiB
declare -A BUDGETS=([bf16]="13.5 27 40.5" [fp8]="6.75 13.5 20.25" [mxfp4]="2.36 4.7 7.1")
declare -A HALF=([bf16]=27 [fp8]=13.5 [mxfp4]=4.7)
SUMMARY=$RES/$STEP.txt
: > $SUMMARY
log() { echo "$*" | tee -a $SUMMARY; }
bench() {  # bench NAME ARGS...
  local name=$1; shift
  [[ $name =~ ${ONLY:-.} ]] || return 0
  [ -s $OUT/$name.json ] && { log "$name: exists"; return; }
  local t0=$SECONDS
  $PY moe_offload/bench.py "$@" $BENCH_ARGS --label $name --out $OUT/$name.json > $OUT/$name.log 2>&1
  local rc=$?
  log "---- $name exit=$rc ($((SECONDS - t0))s)"
  grep -E "^BENCH|MoE expert placement|Total CPU offloaded" $OUT/$name.log | cut -c1-700 | tee -a $SUMMARY
  [ $rc -ne 0 ] && tail -n 20 $OUT/$name.log | tee -a $SUMMARY
}
log "==== $STEP $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)"
for f in $FORMATS; do
  m=$MODEL_ROOT/${MODEL[$f]}
  c=moe_offload/counts/${f}_calib.json
  $PY -c "import json,sys; c=json.load(open('$c')); json.dump({l:{e:1 for e in v} for l,v in c.items()}, open('moe_offload/counts/${f}_uniform.json','w'))"
  bench ${f}_base --model $m --mode base
  for b in ${BUDGETS[$f]}; do
    bench ${f}_place_${b} --model $m --mode place --cpu-offload-gb $b --counts $c
  done
  bench ${f}_place_perlayer_${HALF[$f]} --model $m --mode place --cpu-offload-gb ${HALF[$f]} --counts $c --policy per-layer
  bench ${f}_place_uniform_${HALF[$f]} --model $m --mode place --cpu-offload-gb ${HALF[$f]} \
    --counts moe_offload/counts/${f}_uniform.json --policy per-layer
  bench ${f}_uva_${HALF[$f]} --model $m --mode uva --cpu-offload-gb ${HALF[$f]}
done
log "==== $STEP done $(date -Is)"

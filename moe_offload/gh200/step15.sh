#!/usr/bin/env bash
# Round 15: does placement itself shift MXFP4 Marlin's numerics? (probe_marlin.py, one process each)
#   bash moe_offload/gh200/step15.sh      (about 15 min)
# mxfp4_marlin on: placed (A) / all experts in plain GPU memory (B) / re-placed by GPU copy (A2), 4 ppl each;
# mxfp4_marlin off: 12 ppl; controls: fp8_marlin on (passed round 14), mxfp4_triton on (deterministic).
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} VLLM_ENABLE_V1_MULTIPROCESSING=0
PY=${PY:-python3}
ROOT=$(cd "$REPO/../../.." && pwd)
M=${MODEL_ROOT:-$ROOT/master-research/moe_measurement}
C=moe_offload/counts
OUT=moe_offload/gh200/results/step15
SUMMARY=$OUT.txt
mkdir -p $OUT
echo "==== step15 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)" | tee -a $SUMMARY
probe() {  # name model counts gb backend mode
  local f=$OUT/$1.json
  [ -s $f ] && { echo "$1: exists" | tee -a $SUMMARY; return; }
  echo "---- $1" | tee -a $SUMMARY
  $PY moe_offload/gh200/probe_marlin.py --model $2 --mode $6 --counts $3 --cpu-offload-gb $4 \
    --engine-args "{\"moe_backend\": \"$5\"}" --out $f > $OUT/$1.log 2>&1
  echo "exit=$?" | tee -a $SUMMARY
  grep -E "^PROBE|Error|error" $OUT/$1.log | tail -n 12 | cut -c1-600 | tee -a $SUMMARY
}
probe mxfp4_marlin_on  $M/gpt-oss-20b                $C/mxfp4_calib.json 4.7  marlin on
probe mxfp4_marlin_off $M/gpt-oss-20b                $C/mxfp4_calib.json 4.7  marlin off
probe fp8_marlin_on    $M/Qwen3-30B-A3B-Thinking-FP8 $C/fp8_calib.json   13.5 marlin on
probe mxfp4_triton_on  $M/gpt-oss-20b                $C/mxfp4_calib.json 4.7  triton on
echo "==== step15 done $(date -Is)" | tee -a $SUMMARY

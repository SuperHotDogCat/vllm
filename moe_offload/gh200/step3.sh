#!/usr/bin/env bash
# Round 3 on GH200: helper re-check, then find when/why MXFP4 placed expert pages leave
# the GPU node (538+ pages after load in step2). Probe variants separate memory pressure
# (gpu_memory_utilization) from CUDA graphs, with BF16 (no drift seen) as control.
#   bash moe_offload/gh200/step3.sh
# Summary -> moe_offload/gh200/results/step3.txt; logs/json -> results/step3/
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
LOGS=$RES/step3
mkdir -p "$LOGS"
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL_ROOT=${MODEL_ROOT:-$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement}
SUMMARY=$RES/step3.txt
log() { echo "$*" | tee -a "$SUMMARY"; }
run() {
  local name=$1; shift
  log "---- $name: $*"
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  log "---- $name: exit=$rc ($((SECONDS - t0))s)"
  grep -E "^HELPER |^\[probe\]|MoE expert placement|Traceback|Error" "$LOGS/$name.log" | cut -c1-1500 | tail -n 30 | tee -a "$SUMMARY"
  [ $rc -ne 0 ] && tail -n 25 "$LOGS/$name.log" | tee -a "$SUMMARY"
  return 0
}

: > "$SUMMARY"
log "==== step3 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
log "uname $(uname -r); driver $(cat /sys/module/nvidia/version 2>/dev/null)"
for p in uvm_ats_mode uvm_disable_sam_migration uvm_perf_access_counter_migration_enable \
         uvm_perf_access_counter_threshold uvm_perf_access_counter_mimc_migration_enable; do
  log "  nvidia_uvm $p=$(cat /sys/module/nvidia_uvm/parameters/$p 2>/dev/null)"
done
for f in /proc/sys/kernel/numa_balancing /sys/kernel/mm/numa/demotion_enabled /proc/sys/vm/zone_reclaim_mode \
         /proc/sys/vm/watermark_scale_factor /proc/sys/vm/min_free_kbytes /proc/sys/vm/swappiness; do
  log "  $f=$(cat $f 2>/dev/null)"
done
log "  swap: $(swapon --show --noheadings 2>/dev/null | tr '\n' ' ')"
grep -i "coherent\|numa" /proc/driver/nvidia/params 2>/dev/null | tee -a "$SUMMARY"

run helper $PY moe_offload/gh200/helper_test.py

M=$MODEL_ROOT/gpt-oss-20b
C=moe_offload/counts/mxfp4_calib.json
run probe_mxfp4_u90 $PY moe_offload/gh200/probe_migration.py --model "$M" --counts $C --cpu-offload-gb 4.7 \
  --gpu-mem-util 0.9 --out $LOGS/probe_mxfp4_u90.json
run probe_mxfp4_u90_eager $PY moe_offload/gh200/probe_migration.py --model "$M" --counts $C --cpu-offload-gb 4.7 \
  --gpu-mem-util 0.9 --enforce-eager --out $LOGS/probe_mxfp4_u90_eager.json
run probe_mxfp4_u50 $PY moe_offload/gh200/probe_migration.py --model "$M" --counts $C --cpu-offload-gb 4.7 \
  --gpu-mem-util 0.5 --out $LOGS/probe_mxfp4_u50.json
run probe_bf16_u90 $PY moe_offload/gh200/probe_migration.py \
  --model "$MODEL_ROOT/Qwen3-30B-A3B-Thinking" --counts moe_offload/counts/bf16_calib.json --cpu-offload-gb 27 \
  --gpu-mem-util 0.9 --out $LOGS/probe_bf16_u90.json
log "==== step3 done $(date -Is)"

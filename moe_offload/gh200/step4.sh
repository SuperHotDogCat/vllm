#!/usr/bin/env bash
# Round 4 on GH200: who changes the mempolicy of placed MXFP4 expert pages to
# `prefer (many):0` and moves them to node 0 (step3), and which access type triggers it.
#   bash moe_offload/gh200/step4.sh
# Summary -> moe_offload/gh200/results/step4.txt; logs -> results/step4/
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
LOGS=$RES/step4
mkdir -p "$LOGS"
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL_ROOT=${MODEL_ROOT:-$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement}
M=$MODEL_ROOT/gpt-oss-20b
C=moe_offload/counts/mxfp4_calib.json
SUMMARY=$RES/step4.txt
log() { echo "$*" | tee -a "$SUMMARY"; }
run() {
  local name=$1; shift
  log "---- $name: $*"
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  log "---- $name: exit=$rc ($((SECONDS - t0))s)"
  grep -E "^POLICY |^\[probe\]|Traceback|Error" "$LOGS/$name.log" | cut -c1-900 | tail -n 30 | tee -a "$SUMMARY"
  [ $rc -ne 0 ] && tail -n 15 "$LOGS/$name.log" | tee -a "$SUMMARY"
  return 0
}

: > "$SUMMARY"
log "==== step4 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)"
log "strace: $(command -v strace) $(strace -V 2>/dev/null | head -1)"

# 1. Access type, standalone (seconds).
run policy_access $PY moe_offload/gh200/probe_policy.py

# 2. Memory-policy syscalls with user stacks during the MXFP4 eager probe. Our own
#    place_experts calls are mbind(..., MPOL_BIND, ...); anything else is the culprit.
if command -v strace >/dev/null; then
  K=-k; strace -k -e trace=getpid true >/dev/null 2>&1 || K=
  run strace_policy strace -f -qq $K -tt -e trace=mbind,set_mempolicy,set_mempolicy_home_node,migrate_pages \
    -o $LOGS/strace_policy.txt $PY moe_offload/gh200/probe_migration.py --model "$M" --counts $C \
    --cpu-offload-gb 4.7 --enforce-eager --out $LOGS/probe_strace_policy.json
  log "policy syscalls by kind (MPOL_BIND are ours):"
  grep -oE "(mbind|set_mempolicy_home_node|set_mempolicy|migrate_pages)\([^)]*\)" $LOGS/strace_policy.txt \
    | sed -E 's/0x[0-9a-f]+/ADDR/g; s/[0-9]{5,}/N/g' | sort | uniq -c | sort -rn | head -20 | tee -a "$SUMMARY"
  log "first non-BIND policy calls with stacks:"
  grep -n -E "mbind|set_mempolicy|migrate_pages" $LOGS/strace_policy.txt | grep -v MPOL_BIND | head -5 | tee -a "$SUMMARY"
  first=$(grep -n -E "mbind|set_mempolicy|migrate_pages" $LOGS/strace_policy.txt | grep -v MPOL_BIND | head -1 | cut -d: -f1)
  [ -n "$first" ] && sed -n "${first},$((first + 40))p" $LOGS/strace_policy.txt | tee -a "$SUMMARY"

  # 3. nvidia-uvm ioctls by request code and time (no stacks: too many calls).
  run strace_uvm strace -f -qq -tt -y -e trace=ioctl -o $LOGS/strace_uvm.txt \
    $PY moe_offload/gh200/probe_migration.py --model "$M" --counts $C \
    --cpu-offload-gb 4.7 --enforce-eager --out $LOGS/probe_strace_uvm.json
  log "nvidia-uvm ioctl request codes (count):"
  grep "nvidia-uvm" $LOGS/strace_uvm.txt | grep -oE "ioctl\([0-9]+<[^>]*>, [^,)]+" | awk '{print $NF}' \
    | sort | uniq -c | sort -rn | head -20 | tee -a "$SUMMARY"
  log "nvidia-uvm ioctls per minute:second window:"
  grep "nvidia-uvm" $LOGS/strace_uvm.txt | awk '{print substr($2,1,8)}' | uniq -c | tail -n 60 | tee -a "$SUMMARY"
else
  log "strace not available; skipping syscall traces"
fi

# 4. Policies of BF16 placed mappings at each step (control: did its policy change too?).
run probe_bf16_policy $PY moe_offload/gh200/probe_migration.py --model "$MODEL_ROOT/Qwen3-30B-A3B-Thinking" \
  --counts moe_offload/counts/bf16_calib.json --cpu-offload-gb 27 --enforce-eager --out $LOGS/probe_bf16_policy.json
log "==== step4 done $(date -Is)"

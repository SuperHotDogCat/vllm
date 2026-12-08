#!/usr/bin/env bash
# Round 5 on GH200: placement keeps its mbind policy after cudaHostRegister (re-bind),
# checked standalone (registration variants, access types incl. uint8 TMA) and end to end.
#   bash moe_offload/gh200/step5.sh
# Summary -> moe_offload/gh200/results/step5.txt, then step2.txt for helper + e2e.
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
mkdir -p $RES/step5
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
SUMMARY=$RES/step5.txt
: > $SUMMARY
echo "==== step5 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)" | tee -a $SUMMARY
for probe in probe_register probe_policy; do
  echo "---- $probe" | tee -a $SUMMARY
  $PY moe_offload/gh200/$probe.py > $RES/step5/$probe.log 2>&1
  echo "---- $probe exit=$?" | tee -a $SUMMARY
  grep -E "^(REG|POLICY) |Traceback|Error" $RES/step5/$probe.log | cut -c1-700 | tee -a $SUMMARY
done
SKIP_BUILD=1 SKIP_OFF=1 STEPS="helper e2e" bash moe_offload/gh200/step2.sh

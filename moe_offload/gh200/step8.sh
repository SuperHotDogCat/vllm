#!/usr/bin/env bash
# Round 8 on GH200: UVA offloader keeps repacked weights offloaded (`_vllm_reoffload` hook).
#   bash moe_offload/gh200/step8.sh
# 1. new unit test fails on the original uva.py and passes with the fix; related tests pass
# 2. MXFP4 base vs UVA w13/w2 at 4.7 GiB: decode + prefill, greedy bs8 tokens compared
# Summary -> moe_offload/gh200/results/step8.txt
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
SUMMARY=$RES/step8.txt
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
UVA=vllm/model_executor/offloader/uva.py
T=tests/basic_correctness/cpu_offload/test_cpu_offload.py
{
echo "==== step8 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)"
echo "---- new test on ORIGINAL uva.py (expect 2 failed)"
cp $UVA $UVA.fixed
trap 'mv -f $UVA.fixed $UVA' EXIT
git show HEAD:$UVA > $UVA
$PY -m pytest -q -p no:cacheprovider "$T::test_uva_offloader_keeps_repacked_weights_offloaded" 2>&1 | grep -E "assert|passed|failed|Error" | head -20
mv -f $UVA.fixed $UVA; trap - EXIT
echo "---- with the fix (expect all passed)"
$PY -m pytest -q -p no:cacheprovider "$T::test_uva_offloader_keeps_repacked_weights_offloaded" \
  "$T::test_uva_offloader_skips_meta_weights" tests/model_executor/test_utils.py -k "uva or replace_parameter" 2>&1 | tail -5
} 2>&1 | tee $SUMMARY

STEP=step8_bench FORMATS=mxfp4 ONLY='^mxfp4_(base|uva_4.7)$' bash moe_offload/gh200/step6.sh
$PY - <<'PY' | tee -a $SUMMARY
import json
r = {n: json.load(open(f"moe_offload/gh200/results/step8_bench/mxfp4_{n}.json")) for n in ("base", "uva_4.7")}
for n, d in r.items():
    print(n, "load_s", d["load_s"], "kv", d["kv_tokens"], {b: v["tok_s"] for b, v in d["decode"].items()},
          "prefill", d["prefill_2048x32"]["tok_s"])
a, b = r["base"]["greedy_bs8"], r["uva_4.7"]["greedy_bs8"]
print("greedy bs8 identical:", sum(x == y for x, y in zip(a, b)), "/", len(a))
PY
grep -h "Model loading took\|Total CPU offloaded" $RES/step8_bench/*.log | tee -a $SUMMARY

#!/usr/bin/env bash
# Round 9 on GH200: is MXFP4 UVA offload exact? (Round 8: bench bs8 greedy 7/8, seq 6 diverges at token 184)
#   bash moe_offload/gh200/step9.sh
# 1. e2e_check with UVA w13/w2 at 4.7 GiB vs the Round 5 offload-off reference: greedy ids, logprobs, perplexity
# 2. bench base rerun: is base bs8 greedy itself reproducible across processes?
# Summary -> moe_offload/gh200/results/step9.txt
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
SUMMARY=$RES/step9.txt
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
M=$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement/gpt-oss-20b
echo "==== step9 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)" | tee $SUMMARY
$PY moe_offload/e2e_check.py --model $M --mode off --out $RES/e2e_mxfp4_uva.json \
  --engine-args '{"cpu_offload_gb": 4.7, "cpu_offload_params": ["w13_weight", "w2_weight"]}' \
  > $RES/e2e_mxfp4_uva.log 2>&1; echo "e2e uva exit=$?" | tee -a $SUMMARY
grep -h "Model loading took\|Total CPU offloaded" $RES/e2e_mxfp4_uva.log | tee -a $SUMMARY
STEP=step9_bench FORMATS=mxfp4 ONLY='^mxfp4_base$' bash moe_offload/gh200/step6.sh > /dev/null
$PY - <<'PY' | tee -a $SUMMARY
import json
R = "moe_offload/gh200/results/"
off, uva = (json.load(open(R + f"e2e_mxfp4_{n}.json")) for n in ("off", "uva"))
same = dlp = 0
for a, b in zip(off["greedy"], uva["greedy"]):
    same += a["ids"] == b["ids"]
    k = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), len(a["ids"]))
    d = max((abs(x - y) for x, y in zip(a["logprobs"][:k], b["logprobs"][:k])), default=0)
    dlp = max(dlp, d)
    if k < len(a["ids"]):
        print(f"  diverge at {k}: off lp {a['logprobs'][k]:.4f} id {a['ids'][k]} / uva lp {b['logprobs'][k]:.4f} id {b['ids'][k]}")
print(f"e2e greedy identical {same}/{len(off['greedy'])}, max |dlogprob| before divergence {dlp:.3g}")
print(f"ppl off {off['ppl']:.6f} uva {uva['ppl']:.6f}")
g = [json.load(open(R + f"{s}/mxfp4_base.json"))["greedy_bs8"] for s in ("step8_bench", "step9_bench")]
print("bench base bs8 greedy reproducible across processes:", sum(x == y for x, y in zip(*g)), "/ 8")
PY

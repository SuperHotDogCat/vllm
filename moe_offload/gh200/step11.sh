#!/usr/bin/env bash
# Round 11 on GH200: large models.  bash moe_offload/gh200/step11.sh   (MODELS="oss120 q122" to subset;
# re-runs skip finished steps)
#  oss120  gpt-oss-120b (MXFP4, experts ~56.7 GiB, fits HBM): downloads the weights if missing; counts;
#          e2e off vs placement 50 % vs UVA 50 %; bench base, placement 25/50/75 %, count-free and UVA 50 %
#  q122    Qwen3.5-122B-A10B-FP8 (experts ~108 GiB > HBM; max_num_seqs 256 for the GDN state cache): counts
#          collected under count-free placement at 54 GiB; e2e placement vs UVA at 54 GiB; bench placement
#          at 40/54/81 GiB, count-free and UVA at 54 GiB
# Summary -> moe_offload/gh200/results/step11.txt; files -> results/step11/
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
OUT=$RES/step11
mkdir -p $OUT
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
ROOT=$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement
C=moe_offload/counts
MODELS=${MODELS:-"oss120 q122"}
SUMMARY=$RES/step11.txt
log() { echo "$*" | tee -a $SUMMARY; }
run() {  # run NAME RESULT_FILE CMD...
  local name=$1 out=$2; shift 2
  [ -s $out ] && { log "$name: exists"; return 0; }
  local t0=$SECONDS
  "$@" > $OUT/$name.log 2>&1
  local rc=$?
  log "---- $name exit=$rc ($((SECONDS - t0))s)"
  grep -hE "^BENCH|MoE expert placement|Total CPU offloaded|Model loading took|GPU KV cache size|routed per layer|^ppl=" \
    $OUT/$name.log | cut -c1-600 | tee -a $SUMMARY
  [ $rc -ne 0 ] && grep -vE "^\s*(\^|\[rank0\]:\s+(File|\^|return|result|self\.|kv_cache|cudagraph))" $OUT/$name.log \
    | tail -n 25 | tee -a $SUMMARY
  return $rc
}
counts() {  # counts TAG MODEL ENGINE_ARGS_JSON
  for split in calib heldout; do
    local o=$C/$1_$split.json p="--model $2 --prompts moe_offload/data/sharegpt_$split.jsonl --out $C/$1_$split.json"
    run counts_$1_$split $o $PY moe_offload/collect_counts.py $p --engine-args "$3" \
      || run counts_$1_${split}_unfused $o $PY moe_offload/collect_counts.py $p \
           --engine-args "$($PY -c "import json,sys; d=json.loads(sys.argv[1]); d['moe_backend']='triton_unfused'; print(json.dumps(d))" "$3")" \
      || return 1
  done
  $PY - $1 <<'PY' | tee -a $SUMMARY
import json, sys
c, h = (json.load(open(f"moe_offload/counts/{sys.argv[1]}_{s}.json")) for s in ("calib", "heldout"))
E = max(int(e) for d in (c, h) for v in d.values() for e in v) + 1
pairs = [(l, str(e)) for l in sorted(set(c) | set(h), key=int) for e in range(E)]
cal = {p: c.get(p[0], {}).get(p[1], 0) for p in pairs}
held = {p: h.get(p[0], {}).get(p[1], 0) for p in pairs}
tot = sum(held.values())
for share in (0.75, 0.5, 0.25):
    n = round(share * len(pairs))
    pick = sorted(pairs, key=lambda p: -cal[p])[:n]
    best = sorted(held.values(), reverse=True)[:n]
    print(f"{sys.argv[1]} heldout hit rate, {share:.0%} of experts on GPU: calib placement "
          f"{sum(held[p] for p in pick) / tot:.3f}, heldout oracle {sum(best) / tot:.3f}")
PY
}
bench() {  # bench NAME MODEL ENGINE_ARGS_JSON ARGS...
  run $1 $OUT/$1.json $PY moe_offload/bench.py --model $2 --engine-args "$3" "${@:4}" --label $1 --out $OUT/$1.json
}
UVA_P='"cpu_offload_params": ["w13_weight", "w2_weight"]'
log "==== step11 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD) models=$MODELS"
for m in $MODELS; do
  if [ $m = oss120 ]; then
    M=$ROOT/gpt-oss-120b
    if [ ! -s $M/model-00014-of-00014.safetensors ]; then
      log "---- downloading openai/gpt-oss-120b safetensors into $M"
      $PY -c "from huggingface_hub import snapshot_download as d; d('openai/gpt-oss-120b', local_dir='$M', allow_patterns=['model-*.safetensors'])" \
        2>&1 | tail -n 3 | tee -a $SUMMARY
      ls $M/model-*.safetensors | wc -l | xargs -I{} echo "shards present: {}/15" | tee -a $SUMMARY
      du -sh $M | tee -a $SUMMARY
    fi
    E='{}'; HALF=28.4; BUDGETS="14.2 28.4 42.5"
    counts oss120 $M '{}' || continue
    run e2e_oss120_off $OUT/e2e_oss120_off.json $PY moe_offload/e2e_check.py --model $M --mode off \
      --engine-args '{"max_model_len": 8192}' --out $OUT/e2e_oss120_off.json
    run e2e_oss120_on $OUT/e2e_oss120_on.json $PY moe_offload/e2e_check.py --model $M --mode on --counts $C/oss120_calib.json \
      --cpu-offload-gb $HALF --load-cycles 2 --engine-args '{"max_model_len": 8192}' --out $OUT/e2e_oss120_on.json
    run e2e_oss120_uva $OUT/e2e_oss120_uva.json $PY moe_offload/e2e_check.py --model $M --mode off \
      --engine-args "{\"max_model_len\": 8192, \"cpu_offload_gb\": $HALF, $UVA_P}" --out $OUT/e2e_oss120_uva.json
    for o in on uva; do $PY moe_offload/compare_pair.py $OUT/e2e_oss120_off.json $OUT/e2e_oss120_$o.json 2>&1 | tee -a $SUMMARY; done
    bench oss120_base $M "$E" --mode base
  else
    M=$ROOT/Qwen3.5-122B-A10B-FP8
    E='{"max_num_seqs": 256}'; HALF=54; BUDGETS="40 54 81"
    $PY -c "import json; json.dump({str(l): {str(e): 1 for e in range(256)} for l in range(48)}, open('$C/q122_uniform.json', 'w'))"
    counts q122 $M '{"max_num_seqs": 256, "cpu_offload_gb": 54, "cpu_offload_moe_counts": "'$C'/q122_uniform.json", "cpu_offload_moe_policy": "per-layer"}' || continue
    run e2e_q122_on $OUT/e2e_q122_on.json $PY moe_offload/e2e_check.py --model $M --mode on --counts $C/q122_calib.json \
      --cpu-offload-gb $HALF --engine-args '{"max_model_len": 8192, "max_num_seqs": 256}' --out $OUT/e2e_q122_on.json
    run e2e_q122_uva $OUT/e2e_q122_uva.json $PY moe_offload/e2e_check.py --model $M --mode off \
      --engine-args "{\"max_model_len\": 8192, \"max_num_seqs\": 256, \"cpu_offload_gb\": $HALF, $UVA_P}" --out $OUT/e2e_q122_uva.json
    $PY moe_offload/compare_pair.py $OUT/e2e_q122_uva.json $OUT/e2e_q122_on.json 2>&1 | tee -a $SUMMARY
  fi
  [ -s $C/${m}_uniform.json ] || $PY -c "import json; c=json.load(open('$C/${m}_calib.json')); json.dump({l: {str(e): 1 for e in range(max(int(e) for v in c.values() for e in v) + 1)} for l in c}, open('$C/${m}_uniform.json', 'w'))"
  for b in $BUDGETS; do bench ${m}_place_$b $M "$E" --mode place --cpu-offload-gb $b --counts $C/${m}_calib.json; done
  bench ${m}_place_uniform_$HALF $M "$E" --mode place --cpu-offload-gb $HALF --counts $C/${m}_uniform.json --policy per-layer
  bench ${m}_uva_$HALF $M "$E" --mode uva --cpu-offload-gb $HALF
done
log "==== step11 done $(date -Is)"

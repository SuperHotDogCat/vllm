#!/usr/bin/env bash
# Round 10 on GH200: Qwen3.5-122B-A10B-FP8 (experts ~108 GiB > 95 GiB HBM; no offload-off run possible).
#   bash moe_offload/gh200/step10.sh        (re-runs skip finished steps)
# 1. routing counts (calib, heldout), collected while serving with count-free placement at 54 GiB on CPU
# 2. correctness: placement from counts vs whole-tensor UVA at the same 54 GiB (both exact elsewhere):
#    greedy ids + logprobs, perplexity, residency
# 3. bench: placement at 30/54/81 GiB on CPU, count-free and UVA at 54 GiB
# Summary -> moe_offload/gh200/results/step10.txt; files -> results/step10/
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
RES=moe_offload/gh200/results
OUT=$RES/step10
mkdir -p $OUT
PY=${PY:-python3}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
M=$(cd "$REPO/../../.." && pwd)/master-research/moe_measurement/Qwen3.5-122B-A10B-FP8
C=moe_offload/counts
SUMMARY=$RES/step10.txt
log() { echo "$*" | tee -a $SUMMARY; }
run() {  # run NAME RESULT_FILE CMD...
  local name=$1 out=$2; shift 2
  [ -s $out ] && { log "$name: exists"; return 0; }
  local t0=$SECONDS
  "$@" > $OUT/$name.log 2>&1
  local rc=$?
  log "---- $name exit=$rc ($((SECONDS - t0))s)"
  grep -hE "^BENCH|MoE expert placement|Total CPU offloaded|Model loading took|GPU KV cache size|routed per layer|^ppl=|^PASS|^FAIL" \
    $OUT/$name.log | cut -c1-600 | tee -a $SUMMARY
  [ $rc -ne 0 ] && tail -n 30 $OUT/$name.log | tee -a $SUMMARY
  return $rc
}
log "==== step10 $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv | tee -a $SUMMARY
$PY -c "import json; json.dump({str(l): {str(e): 1 for e in range(256)} for l in range(48)}, open('$C/q122_uniform.json', 'w'))"
UNI='"cpu_offload_gb": 54, "cpu_offload_moe_counts": "'$C'/q122_uniform.json", "cpu_offload_moe_policy": "per-layer"'
for split in calib heldout; do
  run counts_$split $C/q122_$split.json $PY moe_offload/collect_counts.py --model $M \
    --prompts moe_offload/data/sharegpt_$split.jsonl --out $C/q122_$split.json --engine-args "{$UNI}" || exit 1
done
$PY - <<'PY' | tee -a $SUMMARY
import json
c, h = (json.load(open(f"moe_offload/counts/q122_{s}.json")) for s in ("calib", "heldout"))
pairs = [(l, e) for l in range(48) for e in range(256)]
cal = {p: c.get(str(p[0]), {}).get(str(p[1]), 0) for p in pairs}
held = {p: h.get(str(p[0]), {}).get(str(p[1]), 0) for p in pairs}
tot = sum(held.values())
for share in (0.72, 0.5, 0.25):
    n = round(share * len(pairs))
    pick = sorted(pairs, key=lambda p: -cal[p])[:n]
    best = sorted(held.values(), reverse=True)[:n]
    print(f"heldout hit rate, {share:.0%} of experts on GPU: calib placement {sum(held[p] for p in pick) / tot:.3f}, heldout oracle {sum(best) / tot:.3f}")
PY
E2E="--model $M --max-tokens 128 --serve-prompts 32"
run e2e_place $OUT/e2e_place.json $PY moe_offload/e2e_check.py $E2E --mode on --counts $C/q122_calib.json \
  --cpu-offload-gb 54 --engine-args '{"max_model_len": 8192}' --out $OUT/e2e_place.json
run e2e_uva $OUT/e2e_uva.json $PY moe_offload/e2e_check.py $E2E --mode off --out $OUT/e2e_uva.json \
  --engine-args '{"max_model_len": 8192, "cpu_offload_gb": 54, "cpu_offload_params": ["w13_weight", "w2_weight"]}'
$PY - <<'PY' | tee -a $SUMMARY
import json
R = "moe_offload/gh200/results/step10/"
try:
    p, u = (json.load(open(R + f"e2e_{n}.json")) for n in ("place", "uva"))
except FileNotFoundError as e:
    raise SystemExit(f"compare skipped: {e}")
same, dlp = 0, 0.0
for a, b in zip(p["greedy"], u["greedy"]):
    same += a["ids"] == b["ids"]
    k = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), len(a["ids"]))
    dlp = max([dlp] + [abs(x - y) for x, y in zip(a["logprobs"][:k], b["logprobs"][:k])])
    if k < len(a["ids"]):
        print(f"  diverge at {k}: place lp {a['logprobs'][k]:.4f} / uva lp {b['logprobs'][k]:.4f}")
print(f"place vs uva: greedy identical {same}/{len(p['greedy'])}, max |dlogprob| before divergence {dlp:.3g}, "
      f"ppl {p['ppl']:.6f} vs {u['ppl']:.6f}")
for cyc in p["cycles"]:
    r = cyc.get("residency_load", {})
    print("place residency after load:", {k: r.get(k) for k in ("misplaced", "not_present", "unbound_vmas")},
          "oracle_equal", cyc.get("oracle_equal"), "live bytes after teardown", cyc.get("live_bytes_after_teardown"),
          "peak HBM node during load GiB", round(cyc["peak_hbm_node_load"] / 2**30, 1))
PY
bench() {  # bench NAME ARGS...
  run $1 $OUT/$1.json $PY moe_offload/bench.py --model $M "${@:2}" --label $1 --out $OUT/$1.json
}
for b in 30 54 81; do bench q122_place_$b --mode place --cpu-offload-gb $b --counts $C/q122_calib.json; done
bench q122_place_uniform_54 --mode place --cpu-offload-gb 54 --counts $C/q122_uniform.json --policy per-layer
bench q122_uva_54 --mode uva --cpu-offload-gb 54
log "==== step10 done $(date -Is)"

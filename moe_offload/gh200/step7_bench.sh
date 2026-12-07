#!/usr/bin/env bash
# Round 7 on the GH200, from the vLLM repo root (no rebuild needed):
#   bash moe_offload/gh200/step7_bench.sh
# 1) Qwen3-30B-A3B-Instruct (BF16): egm at GPU fraction 1.0 and 0.5 (is the
#    numa all-on-GPU slowdown at batch 64 a page-size effect? egm maps 2 MiB)
# 2) gpt-oss-20b: real counts collected with the non-monolithic triton_unfused
#    MXFP4 kernel (routed-experts capture), then the step6 sweep
# 3) summary tables, hit rates re-evaluated on the real counts
# Output: moe_offload/gh200/results/step7.txt (+ results/bench/*)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step7.txt"; PY="${PYTHON:-python}"
bench="$here/results/bench"; cnt="$here/results/counts"; mkdir -p "$bench" "$cnt"
mroot="$(cd "$repo/../../.." && pwd)/master-research/moe_measurement"
cd "$repo"
run() {  # model tag name args...
  local model="$1" tag="$2" name="$3"; shift 3
  if ! "$PY" "$here/bench_offload.py" "$model" "$bench/${tag}_$name.json" "$@" > "$bench/${tag}_$name.log" 2>&1; then
    echo "FAIL $name:"; grep -E "Error|error" "$bench/${tag}_$name.log" | grep -v "^W12" | tail -3 | cut -c1-250
  else
    grep "^RESULT" "$bench/${tag}_$name.log" | cut -c1-200
  fi
}
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  m="$mroot/Qwen3-30B-A3B-Instruct"; tag=Qwen3-30B-A3B-Instruct; real="$cnt/${tag}_alpaca512.json"
  echo; echo "==== 1. $tag on egm"
  for f in 1.0 0.5; do run "$m" "$tag" "real_${f}_egm" --counts "$real" --gpu-fraction "$f" --memory egm; done

  m="$mroot/gpt-oss-20b"; tag=gpt-oss-20b; real="$cnt/${tag}_alpaca512.json"
  echo; echo "==== 2. $tag"
  if [ ! -f "$real" ]; then
    "$PY" "$here/collect_counts.py" "$m" "$real" --moe-backend triton_unfused > "$bench/${tag}_collect.log" 2>&1 \
      || { echo "count collection failed:"; grep -E "Error|error" "$bench/${tag}_collect.log" | tail -5; }
  fi
  grep "^wrote" "$bench/${tag}_collect.log" | cut -c1-250
  if [ -f "$real" ]; then
    "$PY" "$here/make_synthetic_counts.py" "$m" "$cnt/${tag}_random_SYNTHETIC.json" --seed 1 > /dev/null
    run "$m" "$tag" off
    for f in 1.0 0.75 0.5 0.25 0.0; do run "$m" "$tag" "real_$f" --counts "$real" --gpu-fraction "$f"; done
    run "$m" "$tag" random_0.5 --counts "$cnt/${tag}_random_SYNTHETIC.json" --gpu-fraction 0.5
  fi

  echo; echo "==== 3. summaries (batch-1 TPOT and batch-64 throughput relative to offload off)"
  for tag in Qwen3-30B-A3B-Instruct gpt-oss-20b; do
    echo "-- $tag"
    [ -f "$cnt/${tag}_alpaca512.json" ] && "$PY" "$here/summarize_bench.py" "$cnt/${tag}_alpaca512.json" \
      $(ls "$bench/${tag}"_off.json "$bench/${tag}"_real_*.json "$bench/${tag}"_random_*.json 2>/dev/null)
  done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

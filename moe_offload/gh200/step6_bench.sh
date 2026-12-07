#!/usr/bin/env bash
# Round 6 on the GH200, from the vLLM repo root (no rebuild needed):
#   bash moe_offload/gh200/step6_bench.sh
# Per model: 1) real routing counts from 512 alpaca instructions (calibration
# slice 0:512)  2) decode benchmark on a disjoint alpaca slice: offload off,
# real counts with GPU fractions 1.0 / 0.75 / 0.5 / 0.25 / 0.0, and a SYNTHETIC
# random-order placement at 0.5 (what counts buy over an uninformed choice)
# 3) gpt-oss on egm must now be refused with a clear error.
# Output: moe_offload/gh200/results/step6.txt (+ results/bench/*.json, counts/)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step6.txt"; PY="${PYTHON:-python}"
bench="$here/results/bench"; cnt="$here/results/counts"; mkdir -p "$bench" "$cnt"
mroot="$(cd "$repo/../../.." && pwd)/master-research/moe_measurement"
MODELS="${MODELS:-$mroot/Qwen3-30B-A3B-Instruct $mroot/gpt-oss-20b}"
FRACTIONS="${FRACTIONS:-1.0 0.75 0.5 0.25 0.0}"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  "$PY" -c "import datasets" 2>/dev/null || "$PY" -m pip install -q datasets 2>&1 | tail -1
  for model in $MODELS; do
    tag="$(basename "$model")"
    echo; echo "==== $tag"
    real="$cnt/${tag}_alpaca512.json"
    if [ ! -f "$real" ]; then
      "$PY" "$here/collect_counts.py" "$model" "$real" > "$bench/${tag}_collect.log" 2>&1 \
        || { echo "count collection failed:"; grep -E "Error|error" "$bench/${tag}_collect.log" | tail -5; continue; }
    fi
    grep "^wrote" "$bench/${tag}_collect.log" 2>/dev/null | cut -c1-250
    rnd="$cnt/${tag}_random_SYNTHETIC.json"
    "$PY" "$here/make_synthetic_counts.py" "$model" "$rnd" --seed 1 > /dev/null
    run() {  # name, extra args...
      local name="$1"; shift
      if ! "$PY" "$here/bench_offload.py" "$model" "$bench/${tag}_$name.json" "$@" > "$bench/${tag}_$name.log" 2>&1; then
        echo "FAIL $name:"; grep -E "Error|error" "$bench/${tag}_$name.log" | grep -v "^W12" | tail -3 | cut -c1-250
      else
        grep "^RESULT" "$bench/${tag}_$name.log"
      fi
    }
    run off
    for f in $FRACTIONS; do run "real_$f" --counts "$real" --gpu-fraction "$f"; done
    run "random_0.5" --counts "$rnd" --gpu-fraction 0.5
  done
  echo; echo "==== gpt-oss-20b on egm must be refused"
  m="$mroot/gpt-oss-20b"; c="$cnt/gpt-oss-20b_SYNTHETIC.json"
  "$PY" "$here/e2e_check.py" "$m" "$bench/gpt-oss-20b_egm_refused.json" --counts "$c" --gpu-experts 384 \
    --memory egm > "$bench/gpt-oss-20b_egm_refused.log" 2>&1
  echo "exit $?: $(grep -oE "RuntimeError: MoE offload[^\"]*" "$bench/gpt-oss-20b_egm_refused.log" | head -1 | cut -c1-250)"
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

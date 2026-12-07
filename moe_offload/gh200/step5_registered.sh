#!/usr/bin/env bash
# Round 5 on the GH200, from the vLLM repo root:
#   bash moe_offload/gh200/step5_registered.sh
# numa mappings are now cudaHostRegister'ed (Triton's launcher needs CUDA to
# know the pointer). 1) rebuild  2) helper test (residency, leaks with
# registration)  3) Triton access probe  4) step3 end-to-end on all models
# (numa default + gpt-oss egm)  5) gpt-oss diagnostics: every expert on the GPU
# (placement mechanics without Grace residency), numa and egm.
# Output: moe_offload/gh200/results/step5.txt (+ step3.txt, e2e/*)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step5.txt"; PY="${PYTHON:-python}"; e2e="$here/results/e2e"
mroot="$(cd "$repo/../../.." && pwd)/master-research/moe_measurement"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo; echo "==== 1. build"
  bash "$here/build.sh" > "$here/results/build_step5.log" 2>&1 || { tail -30 "$here/results/build_step5.log"; echo "BUILD FAILED"; exit 1; }
  tail -3 "$here/results/build_step5.log"
  echo; echo "==== 2. helper test"
  "$PY" "$here/helper_test.py" 2>&1 | grep -E "^(PASS|FAIL)|failure" | cut -c1-250
  echo; echo "==== 3. Triton access probe (numa = as placed now)"
  "$PY" "$here/probe_triton_access.py" numa 2>&1 | grep -E "^RESULT"
  "$PY" "$here/probe_triton_access.py" egm 2>&1 | grep -E "^RESULT"
  echo; echo "==== 4. end-to-end (step3_e2e.sh; full output in results/step3.txt)"
  bash "$here/step3_e2e.sh"
  grep -E "^==== model|^PASS|^FAIL|^INFO (HBM|KV|load)|^exit|Error|^-- " "$here/results/step3.txt" | cut -c1-250
  echo; echo "==== 5. gpt-oss-20b diagnostics: all 768 expert pairs on GPU"
  m="$mroot/gpt-oss-20b"; c="$here/results/counts/gpt-oss-20b_SYNTHETIC.json"
  "$PY" "$here/plan_placement.py" "$c" --num-experts 32 --gpu-experts 768 -o "$e2e/gpt-oss-20b_oracle_all.json" > /dev/null
  for mem in numa egm; do
    echo "-- memory $mem"
    if "$PY" "$here/e2e_check.py" "$m" "$e2e/gpt-oss-20b_all_$mem.json" --counts "$c" --gpu-experts 768 \
         --memory "$mem" > "$e2e/gpt-oss-20b_all_$mem.log" 2>&1; then
      "$PY" "$here/compare_e2e.py" "$e2e/gpt-oss-20b_off.json" "$e2e/gpt-oss-20b_all_$mem.json" \
        "$e2e/gpt-oss-20b_oracle_all.json" | grep -E "^(PASS|FAIL)" | cut -c1-200
    else
      echo "run failed:"; grep -E "Error|error:" "$e2e/gpt-oss-20b_all_$mem.log" | grep -v "^W12" | tail -4 | cut -c1-300
    fi
    grep -E "storage hook" "$e2e/gpt-oss-20b_all_$mem.log" | cut -c1-400 | head -2
  done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

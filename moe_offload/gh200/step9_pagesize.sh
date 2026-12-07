#!/usr/bin/env bash
# Round 9 on the GH200, from the vLLM repo root (no rebuild needed):
#   bash moe_offload/gh200/step9_pagesize.sh
# Does the numa backend's all-in-HBM overhead appear at full model footprint
# (48 layers, ~54 GiB of BF16 experts) and do large folios (mTHP/THP, no
# MADV_NOHUGEPAGE) remove it? fused_experts timing as in round 8.
# Output: moe_offload/gh200/results/step9.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step9.txt"; PY="${PYTHON:-python}"
thp=/sys/kernel/mm/transparent_hugepage
stats() { for d in "$thp"/hugepages-*; do printf '%s alloc=%s fallback=%s  ' "$(basename "$d")" \
  "$(cat "$d/stats/anon_fault_alloc" 2>/dev/null)" "$(cat "$d/stats/anon_fault_fallback" 2>/dev/null)"; done; echo; }
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo "page size: $(getconf PAGESIZE)  THP enabled: $(cat $thp/enabled)  defrag: $(cat $thp/defrag)"
  for d in "$thp"/hugepages-*; do echo "  $(basename "$d"): $(cat "$d/enabled")"; done
  echo "mTHP fault stats before: $(stats)"
  PROBE_LAYERS=48 PROBE_FRACTIONS="1.0 0.5" PROBE_VARIANTS="cudamalloc numa numa-thp egm" \
    "$PY" "$here/probe_hybrid.py" 2>&1 | grep -v "^W12"
  echo "mTHP fault stats after: $(stats)"
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

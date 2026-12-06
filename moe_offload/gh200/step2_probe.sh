#!/usr/bin/env bash
# RT2: pure-Python numa-placed tensor probe (no build). Run on a GH200 node, in the env you
# normally run vLLM with:   bash moe_offload/gh200/step2_probe.sh
# Output: moe_offload/gh200/results/step2_probe.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/results/step2_probe.txt"
{
  date -Is; hostname; which python3; python3 --version
  python3 "$here/step2_probe.py"
  echo "EXIT=$?"
} > "$out" 2>&1
echo "wrote $out"

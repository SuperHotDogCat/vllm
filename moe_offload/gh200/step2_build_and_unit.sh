#!/usr/bin/env bash
# Round 2 on the GH200 (inside the new container), from the vLLM repo root:
#   bash moe_offload/gh200/step2_build_and_unit.sh
# 1) build vLLM from source (long: tens of minutes)  2) CPU unit tests
# 3) placement vs reference oracle  4) placed-memory helper test on the GPU
# (+ compute-sanitizer leak check). Output: moe_offload/gh200/results/step2.txt
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
out="$here/results/step2.txt"; PY="${PYTHON:-python}"
cd "$repo"
{
  echo "date: $(date -Is) host: $(hostname) git: $(git rev-parse --short HEAD) $(git status --short | wc -l) changed files"
  echo; echo "==== 1. build"; bash "$here/build.sh" || { echo "BUILD FAILED"; exit 1; }
  echo; echo "==== 2. unit tests (CPU)"
  "$PY" -m pip install -q pytest tblib 2>&1 | tail -1
  "$PY" -m pytest -q tests/model_executor/offloader/test_expert_placement.py 2>&1 | tail -5
  echo; echo "==== 3. selection vs plan_placement.py oracle (synthetic 48x128 counts)"
  mkdir -p "$here/results/counts"
  printf '{"num_hidden_layers":48,"num_experts":128}' > "$here/results/counts/config.json"
  "$PY" "$here/make_synthetic_counts.py" "$here/results/counts" "$here/results/counts/oracle_48x128_SYNTHETIC.json"
  "$PY" "$here/compare_with_oracle.py" "$here/results/counts/oracle_48x128_SYNTHETIC.json" 128
  echo; echo "==== 3b. import changed modules + parse the new CLI options"
  "$PY" - "$here/results/counts/oracle_48x128_SYNTHETIC.json" <<'PYEOF' 2>&1 | tail -8
import sys
import vllm.model_executor.model_loader.utils, vllm.model_executor.layers.fused_moe.routed_experts  # noqa
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
args = parser.parse_args(["--moe-offload-counts", sys.argv[1], "--moe-offload-gpu-budget-gib", "12",
                          "--moe-offload-policy", "per-layer", "--moe-offload-numa-rounding", "gpu-down"])
print("parsed:", {k: v for k, v in vars(args).items() if k.startswith("moe_offload")})
from vllm.config import MoEOffloadConfig
for bad in (dict(moe_offload_counts=sys.argv[1]), dict(moe_offload_gpu_experts=3),
            dict(moe_offload_counts="/nonexistent.json", moe_offload_gpu_experts=3)):
    try: MoEOffloadConfig(**bad); print("FAIL accepted", bad)
    except Exception as e: print("PASS rejected", bad, "->", str(e).splitlines()[-1][:120])
PYEOF
  echo; echo "==== 4. placed-memory helper test (GPU)"
  "$PY" "$here/helper_test.py"; echo "helper_test exit code: $?"
  echo; echo "==== 5. compute-sanitizer memcheck + leak check (egm/cuda allocations)"
  if command -v compute-sanitizer >/dev/null; then
    compute-sanitizer --tool memcheck --leak-check full "$PY" "$here/helper_test.py" 2>&1 | grep -E "ERROR SUMMARY|LEAK|Leaked|FAIL|failure" | tail -10
  else echo "compute-sanitizer not found"; fi
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"

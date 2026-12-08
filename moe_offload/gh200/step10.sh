#!/usr/bin/env bash
# RT10: MXFP4 (gpt-oss-20b, triton_kernels matmul_ogs on SM90). The container's
# site-packages triton_kernels failed even with offload off (RT6: HopperMXValueLayout
# asserts mx_axis in [-1, -2]; vLLM passes 1 and expects the (class, kwargs) API).
# (0) pick a triton_kernels: for each of TK_CANDIDATES, pip-install that tag into
#     tk/<tag> (--target, --no-deps: the container's site-packages is not touched; the
#     directory is put first on PYTHONPATH), then a small _swizzle_mxfp4 on the GPU; the
#     first that passes is used; "vendored" = vLLM's vllm/third_party copy;
# (1) off; (2) MoE offload with the user's router-log counts; (3) whole-tensor UVA at the
#     same budget; all timed on the generic prompts (counts are from another corpus);
# (4) routing counts on docs (calibration half) via --enable-return-routed-experts with
#     the triton_unfused backend (optional: skipped on failure), then MoE offload with them,
#     plus off and UVA, timed on the held-out docs prompts.
# Run on a GH200 node, from anywhere:   bash moe_offload/gh200/step10.sh
# Env: MM (/workspace/master-research/moe_measurement), GB (cpu-offload-gb, 5),
#      TK_CANDIDATES (default "v3.6.0 v3.8.0 vendored"), RUNS (default "off moe uva"),
#      SKIP_DOCS=1 (skip part 2), PYTHON (python3)
# Output: results/step10.txt (+ results/m10_*.{json,log}, tk_<tag>.log, collect_counts_oss.log)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"; R="$here/results"
PY="${PYTHON:-python3}"; MM="${MM:-/workspace/master-research/moe_measurement}"; GB="${GB:-5}"
MODEL="$MM/gpt-oss-20b"; RUNS="${RUNS:-off moe uva}"
TK_CANDIDATES="${TK_CANDIDATES:-v3.6.0 v3.8.0 vendored}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
base='"gpu_memory_utilization": 0.85'
counts_logs="$R/counts_m6_mxfp4.json"   # from $MM/router_logs (RT6)
tk_check() {  # in the current env: which triton_kernels, vLLM's version guess, a GPU swizzle
  "$PY" - <<'PY'
import os, sys
sys.path.insert(0, os.environ["E2E_DIR"])
import e2e_run  # noqa: F401  (applies the vendored alias if E2E_VENDORED_TRITON_KERNELS=1)
import torch, triton, triton_kernels
from vllm.utils.import_utils import get_triton_kernels_version
print("  triton", triton.__version__, "| triton_kernels", triton_kernels.__file__,
      "| vLLM infers", get_triton_kernels_version())
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4
E, N, K = 2, 256, 256  # w (E, N, K/2) packed fp4, scale (E, N, K/32)
w = torch.randint(0, 255, (E, N, K // 2), dtype=torch.uint8, device="cuda")
s = torch.randint(118, 130, (E, N, K // 32), dtype=torch.uint8, device="cuda")
out = _swizzle_mxfp4(w, s)
print("  swizzle OK:", type(out[0]).__name__, tuple(out[0].storage.data.shape),
      tuple(out[0].storage.data.stride()))
PY
}
{
  date -Is; hostname; git -C "$repo" log -1 --oneline; git -C "$repo" status --short | grep -v "^??"
  echo "model $MODEL, GB=$GB"
  echo "==== (0) choose triton_kernels ===="
  export E2E_DIR="$here"
  echo "container site-packages:"; tk_check 2>&1 | grep -E "^  |Error" | tail -3
  chosen=""
  for tag in $TK_CANDIDATES; do
    echo "-- candidate $tag"
    if [ "$tag" = vendored ]; then
      E2E_VENDORED_TRITON_KERNELS=1 tk_check > "$R/tk_$tag.log" 2>&1 && chosen=vendored
    else
      dir="$here/tk/$tag"
      if [ ! -d "$dir/triton_kernels" ]; then
        "$PY" -m pip install --no-deps --target "$dir" \
          "triton_kernels@git+https://github.com/triton-lang/triton.git@$tag#subdirectory=python/triton_kernels" \
          > "$R/tk_$tag.log" 2>&1 || { echo "  pip install failed:"; tail -3 "$R/tk_$tag.log"; continue; }
      fi
      PYTHONPATH="$dir:$PYTHONPATH" tk_check >> "$R/tk_$tag.log" 2>&1 && chosen=$tag
    fi
    grep -E "^  |Error|assert" "$R/tk_$tag.log" | tail -4
    [ -n "$chosen" ] && break
  done
  case "$chosen" in
    "") echo "no triton_kernels candidate passed; stopping"; exit 1 ;;
    vendored) export E2E_VENDORED_TRITON_KERNELS=1 ;;
    *) export PYTHONPATH="$here/tk/$chosen:$PYTHONPATH" ;;
  esac
  echo "==> using triton_kernels $chosen"
  run() {  # name, engine-args JSON, extra e2e_run args, [env...]
    local name=$1 ea=$2 extra=$3; shift 3
    echo "---- $name: $ea $extra"
    env "$@" "$PY" "$here/e2e_run.py" --model "$MODEL" --passage "$R/passage.txt" \
      --out "$R/m10_$name.json" --engine-args "$ea" $extra > "$R/m10_$name.log" 2>&1
    echo "exit=$?"
    grep -E "MoE expert offload: |MoE expert offload placed|Total CPU offloaded|Using .*(MoE|Moe|moe|Mxfp4|MXFP4).*(backend|Experts|kernel)|GPU KV cache size|Model loading took|Error|error:|Traceback" \
      "$R/m10_$name.log" | grep -v -E "GPU experts:|deep_gemm|DEBUG" | cut -c1-400 | tail -10
    grep -B2 -A0 -E "^[A-Za-z]*Error" "$R/m10_$name.log" | tail -6
  }
  summary() {  # prefix, names...
    local p=$1; shift
    "$PY" - "$R" "$p" "$@" <<'PY'
import json, sys
r, p, names = sys.argv[1], sys.argv[2], sys.argv[3:]
d = {}
for n in names:
    try:
        d[n] = json.load(open(f"{r}/{p}{n}.json"))
    except Exception as e:
        print(f"{n}: no result ({type(e).__name__})")
for n, x in d.items():
    same = {k: x["texts"] == y["texts"] for k, y in d.items() if k != n}
    print(f"{n:10} ppl {x['perplexity']:.6f} bs1 {x['decode_tok_per_s_bs1']:7.1f} "
          f"bs32 {x['decode_tok_per_s_bs32']:7.1f} texts equal {same} "
          f"placed pages after serving {x.get('placed_pages_after_serving')}")
PY
  }
  compare() {  # off-name, on-name, counts
    [ -f "$R/m10_$1.json" ] && [ -f "$R/m10_$2.json" ] && (cd "$R" && "$PY" "$here/e2e_compare.py" \
      --off "m10_$1.json" --on "m10_$2.json" --on-log "m10_$2.log" --counts "$3" --num-experts 32 \
      --cpu-offload-gb "$GB" --oracle "$here/plan_placement.py" 2>&1 | grep -v "^ \|^{\|^}")
  }
  echo "==== part 1: router-log counts, generic prompts ===="
  for r in $RUNS; do
    case $r in
      off) run off "{$base}" "" ;;
      moe) run moe "{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$counts_logs\"}" "" VLLM_LOGGING_LEVEL=DEBUG ;;
      uva) run uva "{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts\"]}" "" ;;
    esac
  done
  compare off moe "$counts_logs"
  summary m10_ off moe uva

  if [ -z "${SKIP_DOCS:-}" ]; then
    echo; echo "==== part 2: docs counts (triton_unfused capture), held-out docs prompts ===="
    "$PY" "$here/collect_counts.py" --model "$MODEL" --out-dir "$R" --prefix oss_ \
      --engine-args "{$base, \"moe_backend\": \"triton_unfused\"}" > "$R/collect_counts_oss.log" 2>&1
    echo "exit=$?"; grep -E "doc chunks|wrote|dropped|policy|global|per-layer|Error|error:" \
      "$R/collect_counts_oss.log" | cut -c1-300 | tail -12
    if [ -f "$R/counts_oss_calib.json" ] && [ -f "$R/prompts_eval.json" ]; then
      t="--timing-prompts $R/prompts_eval.json"
      run docs_off "{$base}" "$t"
      run docs_moe "{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_moe_counts\": \"$R/counts_oss_calib.json\"}" "$t" VLLM_LOGGING_LEVEL=DEBUG
      run docs_uva "{$base, \"cpu_offload_gb\": $GB, \"cpu_offload_params\": [\"routed_experts\"]}" "$t"
      compare docs_off docs_moe "$R/counts_oss_calib.json"
      summary m10_ docs_off docs_moe docs_uva
    else
      echo "part 2 skipped: no counts_oss_calib.json (see collect_counts_oss.log) or prompts_eval.json"
    fi
  fi
} > "$R/step10.txt" 2>&1
echo "wrote $R/step10.txt"

#!/usr/bin/env python3
"""Checks one model's offload-on run against its offload-off run and the
plan_placement.py oracle. Prints PASS/FAIL/INFO lines; exit 1 on any FAIL.

usage: compare_e2e.py OFF.json ON.json ORACLE.json
"""
import json
import sys

off, on, oracle = (json.load(open(p)) for p in sys.argv[1:4])
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


def info(name, detail):
    print(f"INFO {name} {detail}")


gib = lambda b: f"{b / 2**30:.2f} GiB"  # noqa: E731

# offload off is the unchanged default path
s_off = off["snapshot_after_generate"]
check("default launch: offload inactive", s_off.get("active") is False)
check("default launch: no placed memory mapped",
      s_off["memory_stats"]["numa_mapped"] == 0 and s_off["memory_stats"]["egm_mapped"] == 0,
      str(s_off["memory_stats"]))

s_on = on["snapshot_after_generate"]
check("offload active", s_on.get("active") is True)
if not s_on.get("active"):
    sys.exit(1)

# placement == oracle (layer ids as strings in JSON)
mine = {str(k): sorted(v) for k, v in s_on["layers"].items()}
want = {k: sorted(v["gpu"]) for k, v in oracle["layers"].items()}
diff = [k for k in sorted(set(mine) | set(want), key=int) if mine.get(k) != want.get(k)]
check("placement matches plan_placement.py", not diff,
      f"{len(mine)} layers; differing layers: {diff[:8]}")

# everything placed, nothing silently left on GPU
tensors = s_on["tensors"]
layers_with_tensors = {t["layer"] for t in tensors}
check("every MoE layer has placed tensors", set(map(int, mine)) <= layers_with_tensors,
      f"{len(tensors)} tensors over {len(layers_with_tensors)} layers")
eff = sum(t["effective_gpu_bytes"] for t in tensors)
req = sum(t["requested_gpu_bytes"] for t in tensors)
tot = sum(t["nbytes"] for t in tensors)
info("expert bytes", f"total {gib(tot)}, GPU effective {gib(eff)} vs requested {gib(req)}, "
     f"CPU {gib(tot - eff)}; backends {sorted({t['backend'] for t in tensors})}")

res = s_on.get("residency", {})
check("page residency after generate",
      res.get("gpu_pages_off_gpu_node") == 0 and res.get("cpu_pages_off_cpu_node") == 0,
      f"{res.get('gpu_pages_off_gpu_node')} GPU-range pages off GPU node, "
      f"{res.get('cpu_pages_off_cpu_node')} CPU-range pages off CPU node {res.get('samples', [])[:3]}")

# outputs
same = sum(a["token_ids"] == b["token_ids"] for a, b in zip(off["outputs"], on["outputs"]))
n = len(off["outputs"])
first_div = []
for a, b in zip(off["outputs"], on["outputs"]):
    ta, tb = a["token_ids"], b["token_ids"]
    first_div.append(next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y),
                          None if len(ta) == len(tb) else min(len(ta), len(tb))))
rel = abs(on["ppl"] - off["ppl"]) / off["ppl"]
check("perplexity within 0.5% of offload off", rel < 0.005,
      f"off {off['ppl']:.4f} on {on['ppl']:.4f} ({rel * 100:+.3f}%) over {on['ppl_tokens']} tokens")
if same == n:
    check("greedy outputs identical", True, f"{same}/{n} prompts")
else:
    # placement changes no arithmetic; a divergence needs an explanation
    check("greedy outputs identical", False,
          f"{same}/{n} prompts; first differing token per prompt: {first_div}")
    for a, b in zip(off["outputs"], on["outputs"]):
        if a["token_ids"] != b["token_ids"]:
            print(f"  off: {a['text'][:120]!r}\n  on:  {b['text'][:120]!r}")

# memory: HBM saved, KV cache gained, release on shutdown
info("HBM in use when weights loaded (before KV cache)",
     f"off {gib(off['used_at_weights_loaded'])} on {gib(on['used_at_weights_loaded'])} "
     f"(saved {gib(off['used_at_weights_loaded'] - on['used_at_weights_loaded'])}; "
     f"CPU-resident experts {gib(tot - eff)})")
saved = off["used_at_weights_loaded"] - on["used_at_weights_loaded"]
check("HBM saved >= 90% of CPU-resident expert bytes", saved >= 0.9 * (tot - eff),
      f"saved {gib(saved)} of {gib(tot - eff)}")
info("peak HBM until weights loaded",
     f"off {gib(off['peak_used_until_weights_loaded'])} on {gib(on['peak_used_until_weights_loaded'])}")
check("load-time peak HBM below offload-off peak",
      on["peak_used_until_weights_loaded"] < off["peak_used_until_weights_loaded"])
info("vLLM 'Model loading took' (torch allocator only, excludes placed memory)",
     f"off: {off['vllm_model_loading_msg']} | on: {on['vllm_model_loading_msg']}")
info("KV cache blocks", f"off {off['num_gpu_blocks']} on {on['num_gpu_blocks']}")
info("load / generate time", f"off {off['load_s']:.0f}s/{off['generate_s']:.1f}s "
     f"on {on['load_s']:.0f}s/{on['generate_s']:.1f}s")
ms = on["memory_stats_after_del"]
check("placed memory released after LLM is deleted", ms["numa_live"] == 0 and ms["egm_live"] == 0, str(ms))
print(s_on["report"])
sys.exit(1 if fails else 0)

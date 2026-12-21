#!/usr/bin/env bash
# Iteration 2, round 2 on GH200: fixed unit test; e2e again with expert weight digests
# (sha1 of every MoE kernel parameter, off vs on) and Marlin + Humming run off twice
# (backend run-to-run spread); benchmarks: no offload / placement / whole-tensor UVA at the
# same CPU budget, per format x MoE backend.   bash moe_offload/gh200/step13.sh
# Summary -> moe_offload/gh200/results/step13.txt; logs -> results/step13/
cd "$(dirname "$0")"
STEP=step13 STEPS="${STEPS:-unit e2e bench}" OFF2="marlin|humming" CYCLES=1 exec bash step12.sh

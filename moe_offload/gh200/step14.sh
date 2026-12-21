#!/usr/bin/env bash
# Round 14: Marlin run-to-run spread (4 x off, 4 x on per Marlin config) and HBM peak during load.
#   bash moe_offload/gh200/step14.sh        (about 50 min spread + 25 min peak)
cd "$(dirname "$0")"
STEP=step14 STEPS="${STEPS:-spread peak}" exec bash step12.sh

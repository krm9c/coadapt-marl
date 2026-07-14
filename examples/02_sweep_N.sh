#!/usr/bin/env bash
# Sweep the network size N and consolidate random / REINFORCE / oracle for two conditions:
#   static (nu=0, delay=0)  vs  wall (nu>0, delay>0).
# Shows the information-arrival wall: the oracle ceiling collapses as N grows.
#
# Usage:  bash examples/02_sweep_N.sh [env]
#   env : relay_discrete (default) | robot_consensus
#
# Output:  results/sweeps/<env>_sweep_N.{json,png}
set -euo pipefail
cd "$(dirname "$0")/.."

ENV="${1:-relay_discrete}"

PYTHONPATH=src python3 scripts/sweep_N.py \
    --env "$ENV" \
    --Ns 3 5 8 12 16 \
    --seeds 16 --horizon 60 --iters 250 \
    --nu 0.2 --delay 2               # the "wall" condition (static is added automatically)

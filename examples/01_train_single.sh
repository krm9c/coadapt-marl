#!/usr/bin/env bash
# Train ONE solver on ONE environment and plot its learning curve vs random/oracle.
#
# Usage:  bash examples/01_train_single.sh [env] [solver] [iters]
#   env    : relay_discrete (default) | robot_consensus
#   solver : ppo (default) | reinforce | grpo | trpo | recurrent
#   iters  : training iterations (default 300)
#
# Output:  results/<env>/<solver>.{json,npz,png}
set -euo pipefail
cd "$(dirname "$0")/.."          # repo root

ENV="${1:-relay_discrete}"
SOLVER="${2:-ppo}"
ITERS="${3:-300}"

PYTHONPATH=src python3 scripts/run.py \
    --env "$ENV" --solver "$SOLVER" \
    --N 8 --seeds 16 --horizon 60 --iters "$ITERS" \
    --nu 0.0 --delay 0            # static control; set --nu 0.2 --delay 2 for the "wall"

#!/usr/bin/env bash
# Run EVERY registered solver (reinforce, ppo, grpo, trpo, recurrent) across an env x N grid
# under the "wall" condition, and emit a Markdown comparison table with the fraction of the
# random->oracle gap each solver captures. This is the baselines table.
#
# Usage:  bash examples/04_compare_solvers.sh [iters] [seeds]
#   iters : training iterations per solver (default 300; use 400+ on GPU)
#   seeds : parallel episodes (default 16; use 32+ on GPU)
#
# Output:  results/compare/comparison.{json,md}
set -euo pipefail
cd "$(dirname "$0")/.."

ITERS="${1:-300}"
SEEDS="${2:-16}"

PYTHONPATH=src python3 scripts/compare.py \
    --Ns 4 8 16 \
    --seeds "$SEEDS" --horizon 60 --iters "$ITERS" \
    --nu 0.2 --delay 2

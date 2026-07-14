#!/usr/bin/env bash
# Build the 3-D collapse surface: achievable (oracle) reward over (delay x drift nu),
# one surface per network size N. As N grows the surface sinks toward the random floor.
# This uses the ORACLE (no learning) so it is exact and cheap to grid densely.
#
# Usage:  bash examples/03_surface_delay_nu.sh [env]
#   env : relay_discrete (default) | robot_consensus
#
# Output:  results/surfaces/<env>_surface_delay_nu.{json,png}
set -euo pipefail
cd "$(dirname "$0")/.."

ENV="${1:-relay_discrete}"

PYTHONPATH=src python3 scripts/surface_delay_nu.py \
    --env "$ENV" \
    --Ns 4 8 16 \
    --delays 0 1 2 3 4 5 \
    --nus 0.0 0.1 0.2 0.3 0.4 0.5 \
    --seeds 32 --horizon 60

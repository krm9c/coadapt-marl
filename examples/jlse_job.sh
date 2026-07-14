#!/usr/bin/env bash
# Template for running the sweeps on a JLSE A100 GPU node.
#
# JLSE requires Duo two-factor auth, so you must open the connection interactively:
#
#   1. From your laptop:            jlse            # (ssh; approve the Duo push)
#   2. On the JLSE login node, get an interactive A100 job:
#          qsub -q gpu_a100 -I -n 1 -t 60           # 1 node, 60 min (adjust -t as needed)
#   3. Inside the job, cd to the rsync'd repo and activate the pre-installed python env:
#          cd /path/to/pomdp_marl_portable
#          conda activate jaxss                      # the JLSE JAX env
#   4. Confirm the GPU is visible to JAX:
#          python3 -c "import jax; print(jax.devices())"      # expect a Gpu/cuda device
#   5. Run the examples (they auto-use the GPU; no code change needed):
#          bash examples/04_compare_solvers.sh 400 32          # the full baselines table
#          bash examples/02_sweep_N.sh relay_discrete
#          bash examples/02_sweep_N.sh robot_consensus
#          bash examples/03_surface_delay_nu.sh relay_discrete
#
# Nothing in the code is GPU-specific: JAX auto-detects the A100. Bigger --seeds / --iters
# is where the GPU pays off (more parallel episodes per rollout).
#
# This file is documentation you run by hand step by step; it is intentionally NOT a
# batch script, because step 1-2 need your interactive Duo auth.

echo "This is a step-by-step template — read the comments; run the steps by hand on JLSE."
echo "Queue: gpu_a100   |   interactive: qsub -q gpu_a100 -I -n 1 -t 60"

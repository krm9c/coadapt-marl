"""Solvers: things that learn a policy for the N agents, and reference bounds.

Every learning solver is a MODULE exposing the same two entry points, so the runner and the
comparison script can treat them uniformly and a new baseline plugs in by adding one line
to SOLVERS below:

    solve(env, net, key, *, n_seeds, horizon, n_iters, **hp)
        -> {"return_curve": [...], "final_return": float, ...}
    default_hparams(env_name) -> dict     # sensible per-env hyperparameters

Learning solvers (each an independent learner PER AGENT, no parameter sharing):
    reinforce  — vanilla policy gradient (baseline of baselines)
    ppo        — clipped surrogate + per-agent critic + GAE
    grpo       — critic-free, group-relative advantage over the seed batch
    trpo       — KL-constrained natural-gradient step (conjugate gradient + line search)
    recurrent  — PPO whose policy carries its OWN GRU hidden state (a belief over stale
                 messages); self-contained, does not touch agent.py

Reference bounds (not learners): random floor and oracle ceiling, in random_oracle.py.
"""

from . import reinforce, ppo, grpo, trpo, recurrent
from .random_oracle import random_return, oracle_return

# name -> solver module. Add a baseline here and it is picked up everywhere (runner + compare).
SOLVERS = {
    "reinforce": reinforce,   # vanilla policy gradient
    "ppo": ppo,               # clipped surrogate + per-agent critic + GAE
    "grpo": grpo,             # critic-free, group-relative advantage
    "trpo": trpo,             # KL-constrained natural gradient
    "recurrent": recurrent,   # PPO with a self-contained GRU belief (partial-observability)
}

# kept for backwards compatibility with earlier scripts/tests
reinforce_solve = reinforce.solve

__all__ = ["SOLVERS", "reinforce_solve", "random_return", "oracle_return"]

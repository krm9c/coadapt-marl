# coadapt-marl

**A small, readable, decentralized multi-agent RL harness under partial observability.**

Each environment is a world of **N actors**; the agent setup is **N independent local
policies**, bound one-to-one to the actors (actor `i` ↔ agent `i`). Every agent sees only its
own measurement plus **delayed** messages relayed from its graph neighbours — so information
about a moving target arrives later the farther an agent is from the source, and coordination
degrades. Every solver is an independent learner **per agent** (no parameter sharing), written
from scratch in JAX.

📖 **Documentation website:** https://krm9c.github.io/coadapt-marl/
(generated from the source docstrings; run `python3 scripts/build_docs.py` to rebuild).

---

## Install & test

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -q          # 23 tests, pure JAX/CPU
```

## The pipeline

```
spaces   -> action types (Discrete / MultiDiscrete / Box)
env      -> the Env contract + EnvSpec
envs/    -> the N-actor worlds (task state, per-actor measurement, team reward)
network  -> the communication layer: who hears whom, and how stale (partial observability)
agent    -> N independent local policies (no parameter sharing)
rollout  -> the observe -> act -> step -> communicate loop (scan over time, vmap over seeds)
solvers  -> from-scratch learners (reinforce, ppo, grpo, trpo, recurrent)
storage  -> save a run as a structured dict file
plotting -> read those files and draw the standard figures
```

## Environments

| name | actions | reward |
|---|---|---|
| `relay_discrete`  | Discrete(K) | `1 - \|a - θ\|` (graded tracking) |
| `robot_consensus` | Box (continuous) | `exp(-error)` (formation quality) |

## Solvers (baselines)

`reinforce` · `ppo` · `grpo` · `trpo` · `recurrent` (PPO with a self-contained GRU belief —
the partial-observability baseline). All share one interface, so adding a solver to the
registry makes it appear in every script automatically.

## Run the examples

```bash
bash examples/01_train_single.sh      relay_discrete ppo 300   # one solver, one env + curve
bash examples/02_sweep_N.sh           relay_discrete           # collapse vs network size N
bash examples/03_surface_delay_nu.sh  relay_discrete           # 3-D (delay×drift) surface per N
bash examples/04_compare_solvers.sh   300 16                   # ALL solvers -> comparison table
```

Or call the entry points directly (any solver via `--solver`):

```bash
PYTHONPATH=src python3 scripts/run.py --env robot_consensus --solver grpo --seeds 16 --iters 300
PYTHONPATH=src python3 scripts/compare.py --Ns 4 8 16 --iters 400 --seeds 32
```

`--seeds`, `--horizon`, `--iters`, `--N` are all arbitrary — the rollout is `scan` over time
and `vmap` over seeds, so the same code scales on a GPU by raising them.

## Repository layout

```
src/coadapt/     the package (spaces, env, envs/, network, agent, rollout, solvers/, storage, plotting)
scripts/         entry points (run.py, compare.py, sweep_N.py, surface_delay_nu.py, build_docs.py)
examples/        one shell wrapper per task
tests/           23 tests
results/         pre-computed figures + the comparison table
docs/            the documentation website (served via GitHub Pages) + TUTORIAL.md
```

## Extending

- **New solver:** add `src/coadapt/solvers/<name>.py` with `solve(...)` and
  `default_hparams(env_name)`, then register it in `solvers/__init__.py`. See the
  [guide](https://krm9c.github.io/coadapt-marl/guide_solvers.html).
- **New environment:** implement the `Env` contract (`reset`/`step` returning a per-actor
  measurement + shared team reward) and register it in `envs/__init__.py`. See the
  [guide](https://krm9c.github.io/coadapt-marl/guide_environments.html).

## License

MIT — see `LICENSE`.

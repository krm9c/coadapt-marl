# coadapt-marl

**A small, readable, decentralized multi-agent RL harness under partial observability.**

Each environment is a world of **N actors**; the agent setup is **N independent local
policies**, bound one-to-one to the actors (actor `i` ↔ agent `i`). Every agent sees only its
own measurement plus **delayed** messages relayed from its graph neighbours — so information
about a moving target arrives later the farther an agent is from the source, and coordination
degrades. This is the **information-arrival wall**. Every solver is an independent learner
**per agent** (no parameter sharing), written from scratch in JAX.

📖 **Documentation website:** https://krm9c.github.io/coadapt-marl/
(generated from the source docstrings; run `python3 scripts/build_docs.py` to rebuild).

---

## New here? Start with this

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -q                                  # expect: 32 passed
bash examples/01_train_single.sh relay_discrete ppo 300      # train PPO, get a learning curve
```

Then, in order:
1. **This README** — the mental model (below) and how to run things.
2. **`docs/TUTORIAL.md`** — a hands-on walk-through from one rollout to the full comparison.
3. **`src/coadapt/__init__.py`** — the module order / architecture in one screen.

**Your first goal is not to invent a new method — it is to *reproduce the wall*.** Train PPO
on `relay_discrete`, sweep `N` (`examples/02_sweep_N.sh`), and render the delay×drift surface
(`examples/03_surface_delay_nu.sh`). Once you can explain *why the oracle itself collapses as
the network grows*, you understand the setting — then add a new solver or environment.

## The mental model

Two halves, joined one-to-one:
- an **environment** = a world of **N actors** (each senses only itself + the target if it is
  the source), and
- an **agent setup** = **N independent local policies**, one per actor.

Between them sits the **network**: each agent hears its graph neighbours only through
**delayed** messages. That delay is the whole story — information about a moving target is
stale by ~(distance × delay) by the time it arrives, so coordination collapses with network
size. Two key terms in plain words:
- **Partial observability** — an agent never sees the global state; only its own measurement
  plus stale neighbour messages.
- **Decentralized training & execution** — each agent *acts* on its own observation and
  *learns* from its own trajectory with its own parameters; no shared policy, no shared critic.
  (These properties are guarded by `tests/test_decentralization.py`.)

## The pipeline

```
spaces   -> action types (Discrete / MultiDiscrete / Box)
env      -> the Env contract + EnvSpec
envs/    -> the N-actor worlds (task state, per-actor measurement, team reward)
network  -> the communication layer: who hears whom, and how stale (partial observability)
agent    -> N independent local policies (no parameter sharing)
rollout  -> the observe -> act -> step -> communicate loop (scan over time, vmap over seeds)
solvers  -> per-agent learners (all from scratch): reinforce, ppo, grpo, trpo, recurrent
storage  -> save a run as a structured dict file
plotting -> read those files and draw the standard figures
```

## Environments (fixed benchmark definitions)

| name | actions | reward |
|---|---|---|
| `relay_discrete`  | Discrete(K) | `1 - \|a - θ\|` (graded tracking) |
| `robot_consensus` | Box (continuous) | `exp(-error)` (formation quality) |

**Do not change an environment's dynamics or reward when adding a solver** — they are the
fixed benchmark, so cross-solver comparisons stay valid.

## Solvers (baselines)

All are independent per-agent learners written from scratch (no parameter sharing). The
simplest is vanilla `reinforce`; the others are stronger baselines:
`ppo` (clipped surrogate + per-agent critic + GAE) · `grpo` (critic-free, group-relative) ·
`trpo` (per-agent KL trust region) · `recurrent` (PPO with a self-contained GRU belief — the
partial-observability baseline). All share one interface, so adding a solver to the registry
makes it appear in every script automatically.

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

**Reading the numbers.** A run reports `random`, the solver's return, and `oracle`
(the best a decentralized relay policy can do). The comparison table adds
`p = (solver − random) / (oracle − random)` — the fraction of the achievable gap captured
(`p=0` no better than random, `p=1` reaches the oracle ceiling).

## Repository layout

```
src/coadapt/     the package (spaces, env, envs/, network, agent, rollout, solvers/, storage, plotting)
scripts/         entry points (run.py, compare.py, sweep_N.py, surface_delay_nu.py, build_docs.py)
examples/        one shell wrapper per task
tests/           32 tests (incl. tests/test_decentralization.py — the guarantees, as checks)
results/         pre-computed figures + the comparison table
docs/            the documentation website (served via GitHub Pages) + TUTORIAL.md
```

## Extending

- **New solver:** add `src/coadapt/solvers/<name>.py` with `solve(...)` and
  `default_hparams(env_name)`, then register it in `solvers/__init__.py`. See the
  [guide](https://krm9c.github.io/coadapt-marl/guide_solvers.html).
- **New environment:** implement the `Env` contract (`reset`/`step` returning a per-actor
  measurement + shared team reward, with `info["per_actor_error"]`) and register it in
  `envs/__init__.py`. See the
  [guide](https://krm9c.github.io/coadapt-marl/guide_environments.html).

## License

MIT — see `LICENSE`.

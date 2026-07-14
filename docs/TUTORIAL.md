# Tutorial: the coadapt harness end to end

This walks through the whole pipeline, from a single rollout to the full solver-comparison
table. It assumes you have run `pip install -r requirements.txt`. Every command is run from
the repo root. This file is about *running* the harness; the README covers the science briefly.

---

## 0. The mental model (one minute)

The code has two tightly-coupled halves, joined 1:1:

- an **environment** = a world of **N actors** (`src/coadapt/envs/`), and
- an **agent setup** = **N independent local policies**, one per actor (`src/coadapt/agent.py`).

Between them sits the **network** (`src/coadapt/network.py`): each agent sees only its *own*
measurement plus **delayed** messages relayed from its graph neighbours. That delay is the
whole story — information about a moving target arrives later the farther an agent is from the
source, so coordination collapses (the "information-arrival wall").

The pipeline, in file order:

```
spaces → envs → network → agent → rollout → solvers → storage → plotting
```

Each solver is an **independent learner per agent** (no parameter sharing), written from
scratch in `src/coadapt/solvers/`.

---

## 1. A single rollout ("ping the env")

```python
import jax
from coadapt.envs import RelayDiscreteEnv
from coadapt.network import Network
from coadapt.agent import init_agents
from coadapt.rollout import rollout, obs_dim

env = RelayDiscreteEnv(N=6, K=5, nu=0.2, horizon=40)          # 6 actors, drifting target
net = Network(N=6, action_space=env.spec.action_space, topology="line", delay=2)
agents = init_agents(jax.random.PRNGKey(0), 6, obs_dim(env, net),
                     env.spec.action_space.param_size)         # 6 independent MLP policies
traj = rollout(env, net, agents, jax.random.PRNGKey(1), horizon=40)
print(traj["reward"].shape)     # (40,)  per-step team reward
```

`horizon` and (for `rollout_batch`) `n_seeds` are arguments, so any run uses an arbitrary
episode length and an arbitrary number of parallel seeds. This is what scales on a GPU.

---

## 2. Train one solver (example 01)

```bash
bash examples/01_train_single.sh relay_discrete ppo 300
```

This builds the env + network, computes the **random floor** and **oracle ceiling**, trains
PPO, and writes `results/relay_discrete/ppo.{json,npz,png}`. The console prints three raw
per-step team rewards, e.g.:

```
random=0.660  ppo=0.877  oracle=0.921
```

Read it as: `random` = a uniform-random policy (the floor); `oracle` = the best a decentralized
relay policy can do (the ceiling given the staleness); `ppo` = the trained solver. The fraction
of the gap PPO captured is `p = (0.877 − 0.660) / (0.921 − 0.660) ≈ 0.83` — the `compare.py`
table reports this `p` for every solver. Swap `ppo` for `reinforce`, `grpo`, `trpo`, or
`recurrent` — they all use the same command.

The static control (`--nu 0 --delay 0`, the default in this script) is the easy case. Edit
the script (or call `scripts/run.py` directly) with `--nu 0.2 --delay 2` for the wall.

---

## 3. Sweep the network size N (example 02)

```bash
bash examples/02_sweep_N.sh relay_discrete
```

Runs N = 3,5,8,12,16 for two conditions — **static** and **wall** — and consolidates
random/REINFORCE/oracle into `results/sweeps/relay_discrete_sweep_N.{json,png}`. The point:
under the wall the *oracle itself* sinks toward the random floor as N grows. That collapse is
a property of the setting, not of any learner.

---

## 4. The 3-D collapse surface (example 03)

```bash
bash examples/03_surface_delay_nu.sh relay_discrete
```

Grids the achievable (oracle) reward over **delay × drift**, one surface per N, into
`results/surfaces/`. As N grows the surface caves in — the full manifold of the wall. This
uses the oracle only (no learning), so it is exact and cheap.

---

## 5. Compare every solver (example 04) — the baselines table

```bash
bash examples/04_compare_solvers.sh 300 16      # iters seeds
```

Runs **every registered solver** across an env×N grid under the wall condition and writes a
Markdown table to `results/compare/comparison.md`, plus the raw numbers in `comparison.json`.
Columns per solver: its final return and `p` = fraction of the random→oracle gap captured
(1.0 = reaches the oracle). This is the table to grow as you add baselines.

---

## 6. Storage & plotting (how results are kept)

Nothing above plots inline. Solvers/scripts only call `storage.save_run(path, run)`, which
writes a structured dict file (`config` / `metrics` / `curves` / `meta`) as readable JSON,
with any bulky arrays in a sidecar `.npz`. `plotting.py` is a **pure consumer**: it reads a
stored dict and draws a figure, never running a simulation. So any figure can be regenerated
from a saved run without recomputation.

```python
from coadapt.storage import load_run
from coadapt.plotting import plot_learning_curve
plot_learning_curve(load_run("results/relay_discrete/ppo.json"), "out.png")
```

---

## 7. Running on a JLSE A100

The code is pure JAX and auto-detects the GPU — no code change. Because JLSE needs Duo
two-factor auth, you drive it interactively (see `examples/jlse_job.sh`):

```bash
jlse                                        # ssh + approve Duo push
qsub -q gpu_a100 -I -n 1 -t 60              # interactive A100 job
cd /path/to/pomdp_marl_portable            # rsync the repo here first
conda activate jaxss                        # the JLSE JAX env
python3 -c "import jax; print(jax.devices())"   # expect a GPU device
bash examples/04_compare_solvers.sh 400 32       # the full table, big budget
```

The GPU pays off with larger `--seeds` (more parallel episodes per rollout) and `--iters`.

---

## 8. Adding a new solver (for later)

1. Add `src/coadapt/solvers/<name>.py` exposing `solve(env, net, key, *, n_seeds, horizon,
   n_iters, **hp)` and `default_hparams(env_name)`.
2. Register it in `src/coadapt/solvers/__init__.py` (`SOLVERS[...] = <module>`).

It then appears automatically in `scripts/run.py` and `scripts/compare.py`. The constraint we
follow: solvers may add machinery inside `solvers/` (even recurrence, as `recurrent.py` does
with its own GRU), but the environments, network, and agent contract stay fixed.

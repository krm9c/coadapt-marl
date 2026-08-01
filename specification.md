# Specification — Networked Robust Interactive-POMDP demonstration harness

**DO NOT EDIT THIS DOCUMENT**

1. See Problem_statement.md for the basic problem statement first. 
2. Then, plan.md for the how to build this, 
3. Metrics.md for the verification metrics for the harness.


## 1. Framing: an Interactive POMDP
- See the problem_statement.md for a formal framing standard, including the two axes over which the system evolves. 

- **Identity = POMDP.** Each agent acts on a        
  *belief* over a hidden, drifting state and a
  finitely-tracked view of its immediate k-hop neighbors and a partial view of the rest o the graph. 
  
  - Partial observability is intrinsic due to the fact that, an agent can only see their immediate neighbors and all other information about other agents are achieved through communication with neighbors.

- **The two controlled disturbance axes:**
  - `η` — environment **non-stationarity** = drift of the world kernel `T_t.`
  - `ε` — **co-adaptation** = responsive drift of neighbors' action distributions. This can be reflected through a delay in when the information is achieved through the neighbors.
- **Topology defines the interactive neighbourhood** (who co-adapts with whom / whose model is tracked) which also defines how fast information about the target is achieved at any particular agent.
- **Standard-MARL solvers (IPPO/PPO/…) are baselines we expect to COLLAPSE** under `η`/`ε`; they are thecontrast for future belief/robust solvers, not a leaderboard. We borrow the standard *interface*, not the standard *framing*. 
- **Standard-POMDP solvers are also expected to collapse.


## 3. Overarching workflow (data flow)

```
config ─▶ env.reset(key)
         └▶ rollout scan over t:
            observe: meas(state) ++ delayed parent message   (reuse network buffer)
              act:     agents.act(obs) → actions, dist_params   (reuse agent.act / solver policy)
              step:    dynamics_step + drift_reference + reward (NEW env)
              comm:    net.push(make_message(feature, dist_params)) (reuse network)
         └▶ metrics: evaluate(greedy) + normalized_skill vs random/oracle
         └▶ sweep over (η × ε) per topology/solver → surfaces → plots (reuse collapse_sweep, plotting)
```
The harness = portable's env→rollout→sweep→metrics→plot flow. We add: one realistic env, two knobs
(`η`,`ε`), one fixed metric, one solver shim. Everything else is reused.

## 4. The realistic environment: `PlatoonEnv` (robotic, jittable) for testing purposes. **The basic formalizm does not require only one source of drifting reference.**
N robots on a **configurable topology** (`line`, `ring`, `star`, `grid`, `tree`). The `source` robot
holds a drifting reference `ref_t`; every other robot's formation target is its **BFS parent** (neighbor toward the source), so the objective generalizes across topologies automatically. Each robot is an **independent double integrator** (`pos`, `vel`); robots are **coupled through the formation objective and delayed neighbor sensing** (honest framing: independent plants, coupling via objective + information; spring-coupled plants are an optional extension). Topology is a demonstration variable: `star` (short
paths) vs `line`/`ring` (long chains) → collapse depends on graph diameter.

- `world`: `pos[N]`, `vel[N]`, `ref` (scalar), `t`. Delay handled by the reused network buffer.
- action: `Box(shape=(1,))` per agent = bounded acceleration `u_i`.
- config: `N, horizon, dt, damping c, nu (=η), gap, source=0, topology, low, high`.
- dynamics: `v' = (1−c·dt)·v + dt·u ; p' = p + dt·v'` (semi-implicit Euler).
- drift: `ref' = clip(ref + nu·N(0,1), low, high)` (martingale).
- reward: `target_source = ref`, `target_i = pos_{parent(i)} − gap`; `err_i = |pos_i − target_i|`;
  `team_r = mean(exp(−err_i)) ∈ (0,1]`.
- obs: `meas_i = [is_leader, ref if leader else 0, own_pos, own_vel]` + delayed parent pos via channel.

## 5. Solver interface & extensibility
Decouples three things through one contract so any solver works on any env:

    ENV (EnvSpec + reset/step, via rollout) ⇄ SOLVER (contract) ⇄ AGENT (owned by solver)

Contract (extend portable's `solvers/__init__.py` registry):
- `solve(env, net, key, *, n_seeds, horizon, n_iters, **hp) -> {policy, return_curve, final_return}`
- `evaluate(env, net, policy, key, *, n_seeds, horizon, greedy=True) -> float`  (uniform; fixes the
  sampled-vs-greedy metric split — the harness never trusts a solver's own training curve)
- `default_hparams(env_name) -> dict`
- register under a name.

`policy` is **opaque** (MLP pytree / GRU state / Q-net / future belief-robust controller). A thin shim
matches the JaxMARL/PettingZoo I/O convention so typical solvers attach as collapse-baselines. Adding a
new solver = drop a module implementing the 3 functions + register.

## 6. Test solvers (grouped by belief structure = the tracking ladder)

- **References:** `random` (floor), `oracle` (full-info ceiling).
- **Memoryless / level-0:** `reinforce, ppo, grpo, trpo, dec_ac, local_ac, dpg3, idrqn` (reuse portable).
- **Implicit belief:** `recurrent` (GRU), `ippo` (port `coadapt_demo/ippo.py`).
- **Explicit belief — the POMDP solver:** `belief_filter` (Kalman/consensus, adapt `coadapt_demo/belief.py`
  to continuous platoon). Predicted role: reaches oracle at `η=0`, still collapses along `η` (martingale ⇒ no belief beats the freshest sample) — separates solver limitation from task limitation.
- **Classical planners (optional, NOT implemented — bibliography only):** QMDP/PBVI/SARSOP/POMCP/DESPOT.
- **Research target (later):** finitely-tracked robust / DR-belief solver — the eventual contrast that should partly escape the `ε` collapse.

## 7. Forward-compatibility: the LLM/agentic env (built later, interfaced now)
Same spine via the non-jittable branch portable already has, IF the robotic build keeps these general:
- **Dispatch on `EnvSpec.jittable`** — jax `rollout_batch` (robotic) vs `rollout_python` /
  `sweep_nonjittable_trained` (LLM).
- **Solver contract unchanged** — LLM policy = opaque (prompt+model / LoRA); `solve` = no-op / in-context
  / fine-tune (`llm_grpo` precedent); `evaluate(greedy)` = temperature-0 calls.
- **Message API representation-neutral** — numeric vector now, NL string later.
- **`normalized_skill` oracle-optional** — LLM has no oracle → normalize vs a baseline floor.

## 8. Reuse map + external references

Reuse (portable, do NOT rebuild): `network.py` (topology/delay/messaging), `spaces.py` (Box),
`rollout.py` (`rollout`/`rollout_batch`), `agent.py` (MLP/`act`), `solvers/__init__.py` (registry),
`solvers/common.py` (GAE/Adam), `solvers/random_oracle.py`, `storage.py`, `plotting.py`,
`scripts/collapse_sweep.py`. Port from non-stationarity: `coadapt_demo/ippo.py`, `coadapt_demo/belief.py`.

External design references (mined, not imported): JaxMARL (interface + baselines), MEAL (arXiv 2506.14990,
`ε` changing-partners mechanism), DNA-MARL (arXiv 2501.08778, switching topology), gym-pybullet-drones /
DRL platoon gyms (optional real physics).

## 9. Prior-art / coverage (web, verified 2026-07 — found/not-found; novelty is the user's call)

No single existing harness provides the full combination (networked topology + controllable `η` +
controllable `ε` + solver-agnostic + robotics-realistic + LLM-extensible). Pieces exist separately
(JaxMARL: interface+solvers, no networked/non-stat/delay; MEAL: both axes, no topology/messaging;
DNA-MARL: switching topology, algorithm not harness; platoon gyms: realism). Verdict: **assemble on
`portable`** (uniquely holds topology + delay + `nu` drift).

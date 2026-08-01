# Plan — step-by-step build (function by function, verify each)

The **HOW**. Sibling docs (repo root): `problem_statement.md` (the formalism / WHAT the math is),
`specification.md` (harness design — **DO NOT EDIT**), `metrics.md` (S/F/P verification checks),
`agent.log` (append-only handoff log). Every step below cites the formalism §, the spec §, and the
metrics checks it must pass, so the plan captures **all** aspects of the other three documents.

Code location: `unverified/pomdp_marl_portable/src/coadapt/realistic/` (imports sibling `env`, `spaces`,
`network`, `rollout`, `agent`, `solvers.common`, `storage`, `plotting`). Tests: `pomdp_marl_portable/tests/`.

---

## A. Coding profile (CLAUDE.md + metrics P1–P7 — the implementing agent MUST follow)

- **Unverified-folder:** all new code under `unverified/`; nothing promoted to main until the user verifies.
- **Structure:** `src/` layout; group by role; scripts in `scripts/`; tests at project root.
- **Files:** minimize new files; extend existing; no file > ~500–800 lines; split only on clear divisions.
- **Reuse:** maximize reuse of portable primitives; no duplicated logic; absolute imports with package prefix.
- **Comments/docstrings:** comment all new code; docstrings on functions/classes; `# Added by Claude:` on significant additions.
- **Verifiable outputs only:** every claim backed by a test/number; double-check before reporting.
- **Research-driven & readable (P7):** prioritize algorithmic/research correctness and clarity over cleverness.
- **Minimal, focused changes:** no unrequested features; ask before new markdown/docs.

### Notation (math ↔ code) — new code MUST use the formalism names

| Math (`problem_statement.md`) | Meaning | Code name |
|---|---|---|
| `η` (eta) | non-stationarity budget / ref drift rate (§5) | `eta` (portable alias: `nu`) |
| `ε` (eps) | co-adaptation budget / teammate drift (§5) | `eps` |
| `s` | world state (§2) | `world` |
| `a_i`, `u_i` | agent action (here: acceleration) | `actions` / `u` |
| `N_i` | neighborhood (§1) | `neighbors` (via `parents`, `dist`) |
| `ρ_j` | neighbor action distribution (§2) | `rho` / `dist_params` |
| `b_i^in` (mean `m`, var `P`) | tracked belief (§3) | `b_in` (`m`, `P`) |
| `μ_i` | local agent measure (§4) | `mu` |
| `r_i` | per-agent reward / tracking error (§4) | `team_r`, `err` |
| `θ / ref_t` | drifting reference target | `ref` |
| `p`, `v` | position, velocity | `pos`, `vel` |
| `c` | linear drag | `damping` |
| `γ` | discount | `gamma` |
| `k`, `r` | reasoning depth, neighborhood radius | `k`, `radius` |

### Commenting standard (every function — enforced by P1/P7)

- **Module header:** WHERE THIS FITS in the **code flow** AND the **problem/formalism flow**.
- **Each function:** a header comment/docstring stating (a) its place in the rollout/code flow,
  (b) which `problem_statement.md` § / axis it realizes, (c) the `metrics.md` checks that verify it.
- **Significant inline steps** numbered/annotated (e.g. `# (1) velocity update …`).
- Variable names follow the notation table above; where a reused portable name differs (e.g. `nu`),
  note the alias in a comment.

---

## B. Formalism → implementation map (proves nothing in `problem_statement.md` is dropped)

| problem_statement § | Concept | Realized by | Baseline scope / deferred |
|---|---|---|---|
| §1 agent space, metric `d`, neighborhoods `N_i`, graph `G` | who is a neighbor | Step 0 (reuse `network` topology) | **frozen `G`** baseline; metric-induced movement / time-varying `G_t` **deferred** (spec §4) |
| §2 world `s`, time-varying kernel `T_t`; visible `ρ_i`; delayed messages `m_{j→i}` (delay τ); interactive state `IS_i^{(k)}`, radius `r` × depth `k` | the POMDP + partial obs | Steps 1–6 (env), Step 3 (delayed parent = obs of neighbor `ρ_j`) | baseline spatial `k=1` (immediate neighbor); **reasoning depth `k>1` deferred** to belief solvers |
| §3 belief field `b:X→Δ(IS)`, tracked `b^in` (Bayesian SE) / untracked `b~^out` (Wasserstein ball) | explicit belief | Step 10 `belief_filter` = Bayesian SE of `b^in` | **Wasserstein untracked ball / robust belief deferred** to research-target DR-belief solver |
| §4 coupled reward `r_i(s,a_{N_i},μ_i)`; interactive game; robust value; DRO→Lipschitz duality; local robust equilibrium | the objective | Step 4 (coupled reward), Step 11 (interactive-game co-adaptation via BR) | **robust `max–min` value / DR solver deferred** (research target); baselines carry no robustness |
| §5 two axes: `η` (=`T_t` drift, TV budget), `ε` (=responsive `ρ_j` drift, BR map) | the disturbances | Step 2 (`η`=`drift_reference`), Step 11 (`ε`=`coadapt_train`); Step 3 delay = `ε`-staleness (spec §1) | full |
| §6 W1 finite budgets, W2 containment, W3 existence-without-convergence | well-posedness | metrics F3/F4/F5 (budgets/containment), F11 (Step 11/12 detect **non-convergence** = the phenomenon) | full |

**Environment-generality note (spec §4):** `PlatoonEnv` is ONE instantiation for testing; the formalism
does **not** require a single drifting source. The env is written so `source` can generalize to a *set*
of drifting references later; the baseline uses one source. Standard-MARL **and** standard-POMDP solvers
are expected to collapse (spec §1) — they are the contrast for the future robust/belief solver, not a
leaderboard.

---

## C. Build order — detailed steps

Protocol: implement one step → run its S/F/P checks (`metrics.md`) with numeric evidence → append an
`agent.log` entry → **STOP for user sign-off** → next. Any agent's first action: read `agent.log`.

### Step 0 — Topology & delayed messaging (REUSE ONLY)
- **Realizes:** formalism §1 (graph `G` from metric/neighborhoods), §2 (delayed neighbor messages); spec §3 (comm), §8 (reuse).
- **Reuse:** `network.make_adjacency(N, topology)`, `bfs_parent_dist(adj, source)`, `NetState`, `push`, `ping_channel`, `make_message`.
- **Verify:** S1 — parent/dist hand-checked on **line** (parent=i−1, dist=i), **ring**, **star** (non-source parent=hub, dist=1). No new code.

### Step 1 — `dynamics_step(world, actions, dt, damping) -> world`  ✅ DONE
- **Realizes:** the REAL second-order plant (spec §4 dynamics) — the thing the old `pos=action` envs lacked.
- **File:** `realistic/platoon.py` (`PlatoonWorld` + `dynamics_step`). Semi-implicit Euler `v'=(1−c·dt)v+dt·u ; p'=p+dt·v'`; `ref`,`t` untouched.
- **Verified (agent.log ENTRY 002, 5/5):** S1 undamped analytic (vel=0.5, pos=0.15=u·dt²·T(T+1)/2), S1 damped (vel→u/c), S2/S3 (jit==eager), F6 (finite), purity.

### Step 2 — `drift_reference(ref, key, nu, low, high) -> ref`  (the `η` knob)
- **Realizes:** formalism §5 non-stationarity (`∂_t T_t≠0`, TV budget `η`), §2 time-varying kernel; spec §4 drift.
- **Description:** `ref' = clip(ref + nu·N(0,1), low, high)` — a clipped **martingale** (unbiased mean).
- **Reuse:** `jax.random.normal`.
- **Verify:** S1 (`nu=0` ⇒ ref unchanged), S5 (`nu=0` constant), S4 (many seeds: `E[ref_t−ref_0]≈0`, pre-clip `Var∝nu²·t`), **F2** (martingale `E[ref'|ref]=ref`), **F3** (per-step drift std = `nu` ≤ budget), F6 (finite, in `[low,high]`).

### Step 3 — `observe(world, channel, source) -> meas[N,4]`  (partial obs + delayed neighbor)
- **Realizes:** formalism §2 (obs `o_i`, delayed messages carrying neighbor `ρ_j`; partial obs); spec §1 (intrinsic partial obs, k-hop), §4 obs. **Delay here = the `ε`-staleness channel** (spec §1: co-adaptation reflected as delayed neighbor info).
- **Description:** `meas_i=[is_leader, ref if leader else 0, norm(own_pos), own_vel]`; the delayed **parent** message arrives via `channel` (reused buffer) and is concatenated by `rollout`.
- **Reuse:** `rollout.observation` (concat meas ++ channel), `network.ping_channel`.
- **Verify:** S1 (leader sees `ref`; follower sees 0), S3 (shape `[N,4]`), **F10** locality (follower meas independent of non-neighbor state), edge: delay=0 ⇒ parent field current; delay=d ⇒ d-steps-old.

### Step 4 — `reward(world, parents, source, gap) -> (team_r, err[N])`  (coupled, topology-general)
- **Realizes:** formalism §4 (nonlinearly coupled reward `r_i(s,a_{N_i},μ_i)`, coupling via interaction state); spec §4 reward.
- **Description:** `target_source=ref`, `target_i=pos_{parent(i)}−gap` (BFS parent ⇒ works on line/ring/star/grid/tree unchanged); `err_i=|pos_i−target_i|`; `team_r=mean(exp(−err))∈(0,1]`.
- **Verify:** S1 (perfect formation ⇒ team_r=1, err=0; known offset ⇒ hand-computed value; correct targets on line vs star since parent differs), **F6** (∈(0,1]).

### Step 5 — `step(key, world, actions, cfg) -> (meas, world', r, done, info)`  (compose 1–4; add `PlatoonConfig`)
- **Realizes:** the full env transition (formalism §2 kernel `T_t`); spec §3 step.
- **Description:** compose dynamics_step → drift_reference → reward → observe; `t+=1`; `info["per_actor_error"]=err`. **Introduce `PlatoonConfig`** (`N, horizon, dt, damping, nu, gap, source, topology, low, high`) here — deferred from Step 1, now needed.
- **Verify:** S1 (full step from a fixed state matches hand-computed pos/vel/ref/reward), S3 (`jax.jit` compiles), F6.

### Step 6 — `PlatoonEnv` + `EnvSpec` + envs-registry entry  (interface conformance)
- **Realizes:** spec §3/§5 (drops into the reused harness); `env.py` contract.
- **Description:** `reset(key)->(meas, world)`; `spec=EnvSpec(num_agents=N, meas_dim=4, action_space=Box((1,),low,high), horizon, jittable=True)`.
- **Reuse:** `env.Env`, `EnvSpec`, `spaces.Box`; runs under **unmodified** `rollout.rollout_batch`.
- **Verify:** S3 (rollout_batch end-to-end, shapes correct), **S7** (works across `N∈{4,8,16}`), F6 (random policy ⇒ bounded nonzero return).

### Step 7 — `random_return` / `oracle_return`  (baselines: floor & ceiling)
- **Realizes:** spec §6 references; anchors metrics F7/F12.
- **Description:** oracle = full-info formation controller (each robot drives to its **current true** target, no delay/lag) ⇒ ceiling; random ⇒ floor.
- **Reuse:** `solvers/random_oracle.py` pattern.
- **Verify:** **F7** (`oracle ≥ random`; at `η=0` oracle team_r→~1), **F12** (literature-expected: oracle ≈ near-optimal tracking, random ≈ chance), S4 (stable over seeds), P7.

### Step 8 — Solver interface & registry  (POMDP-agent contract + JaxMARL shim)
- **Realizes:** spec §5 contract.
- **Description:** formalize `solve` / `evaluate(greedy=True)` / `default_hparams` for a **POMDP agent** (policy MAY carry belief/recurrent state); uniform `evaluate` (fixes the sampled-vs-greedy split); thin JaxMARL/PettingZoo I/O shim so typical solvers attach as collapse-baselines; opaque `policy`.
- **Reuse:** extend `solvers/__init__.py` registry; `solvers/common.py`.
- **Verify:** S1 (register a trivial `random` solver → `solve`→`evaluate` via the registry only, no solver-specific harness code), P2 (reuse/imports), a JaxMARL-style signature attaches through the shim.

### Step 9 — `normalized_skill(m, r, o=None)`  (metric fix, oracle-optional)
- **Realizes:** metrics F7; spec §7 (oracle-optional for the later LLM env).
- **Description:** `(m−r)/(o−r)`; when `o is None` normalize vs the random/baseline floor.
- **Verify:** S1 (`m=r→0`, `m=o→1`; oracle-optional path sane with `o=None`), F12, P7.

### Step 10 — Attach the test solvers (the belief ladder)
- **Realizes:** spec §6 test-solver ladder; formalism §3 (`belief_filter` = Bayesian SE of `b^in`); metrics F8.
- **Description:** run one per group — memoryless (`ppo`/`reinforce`), implicit belief (`recurrent`/`ippo`, port `coadapt_demo/ippo.py`), **explicit-belief POMDP solver** `belief_filter` (adapt `coadapt_demo/belief.py` Kalman/consensus to the continuous platoon) — plus `random`/`oracle`.
- **Verify:** **F7** (each beats random at `η=0, ε=0`), solver-agnostic across the ladder, **F8** (`belief_filter ≈ oracle` at `η=0`, still collapses along `η`), **F1** (belief valid: `P≥0`, mean finite), **S7** (across methods), F12.

### Step 11 — `coadapt_train(base_solver_name, eps, ...)`  (the `ε` knob; interactive game)
- **Realizes:** formalism §4 (interactive game, mutual BR) & §5 (`ε` = responsive `ρ_j` drift) & §6 W3.
- **Description:** train the ego agent while teammates = `interpolate(oracle, co-learning, eps)`; `eps=0` pins teammates to oracle (isolate `η`), `eps=1` = full co-learning. Solver-agnostic (wraps any registered solver).
- **Verify:** S1 (`eps=0` reproduces single-learner-vs-oracle), **F4** (realized teammate action-dist drift/step scales with/≤ `ε`), runs with ≥2 base solvers, **F11** (detect oscillation / non-convergence of BR at `eps>0` — diagnostic, not failure).

### Step 12 — `sweep(env_cfg, nus, epss, seeds, topology, solver) -> grids`  (the demonstration)
- **Realizes:** spec §3 sweep; metrics demonstration-acceptance; F9, F11.
- **Description:** primary **`(η × ε)`** surface per topology (`line/ring/star`) and per solver; delay a fixed secondary parameter; save via reused `storage`.
- **Reuse:** mirror `scripts/collapse_sweep.py`.
- **Verify:** S1 (one grid cell == a direct `coadapt_train`+`evaluate` run), **F9** (star collapses less than line/ring at matched `(η,ε)`), **S6** regression, **F11** non-convergence flagged, F12.

### Step 13 — `plot_surface(grid)`  (reporting)
- **Realizes:** spec §3 (surfaces → plots).
- **Reuse:** `plotting.py`.
- **Verify:** S1 (figure from a known grid), P7 (readable).

---

## D. Demonstration acceptance (end-to-end; from metrics.md)

The `(η × ε)` surface per topology/solver shows normalized skill decreasing along `η` and/or `ε`, the
`η=0, ε=0` corner ≈ oracle (harness **not** confounded like the old near-floor data), and diameter
monotonicity (F9). Cross-solver: collapse worsens as belief structure weakens (explicit → implicit →
memoryless), while `η`-collapse persists even for explicit belief (F8). All methods show
literature-expected behavior (F12) and reproduce across `N`/methods within margin (S7).

## E. Explicitly deferred (formalism aspects NOT in this first baseline)
- Metric-induced movement / time-varying `G_t` (§1 remark) — baseline freezes `G`.
- Reasoning depth `k>1` nesting (§2) — baseline tracks spatial neighbors (`k=1`).
- Wasserstein untracked ball + robust `max–min` value / DRO solver (§3, §4) — the research-target DR-belief solver.
- Multiple drifting sources (spec §4 note) — baseline uses one source; `source` is generalizable.
- LLM/agentic env (spec §7) — later, same interface via the non-jittable branch.

## F. Execution protocol & status
1. Docs + `agent.log` created (done). 2. One function at a time; run S/F/P; append `agent.log`; STOP for sign-off. 3. First action of any agent: read `agent.log`, resume from the last entry's `next`.

**Status:** Step 1 DONE & verified (agent.log ENTRY 002). Awaiting sign-off → Step 2 (`drift_reference`).

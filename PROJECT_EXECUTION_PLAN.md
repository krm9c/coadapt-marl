# Project Execution Plan: Decentralized Regime Recovery

## Required Reading Order For Any Implementing Agent

Before writing or editing code, the implementing agent must read these files in order:

1. `unverified/networked_agentic_macl_formalism_gaps.html` — the broad theme, examples, algorithms, and demonstrations.
2. `unverified/PROJECT_EXECUTION_PLAN.md` — the function-by-function implementation order.
3. `unverified/GATED_METRICS.md` — S/F/P-style gates and pass/fail metrics.
4. `unverified/VERIFICATION_PROTOCOL.md` — how to verify each iteration.
5. `unverified/FINAL_REPORT_REQUIREMENTS.md` — final HTML report pass criteria.
6. Existing project files for style reference: `plan.md`, `metrics.md`, `specification.md`.

No implementation step is valid unless it is traceable to the HTML formalism and verified against the gated metrics.

## Coding Protocol

The construction method is staged:

1. Build the common structure first.
2. Use a toy smoke-test domain only to verify the common structure.
3. Freeze the common structure as locally verified once it passes the gates.
4. Build the three realistic examples on top of that locally verified common structure.
5. Do not write new domain-specific code on top of unverified common code.

Implement one function or method at a time. For each function/method:

1. State which formal object it implements.
2. State which plan step it belongs to.
3. State which previously verified code it depends on.
4. Add a docstring explaining its role, inputs, outputs, side effects, and hidden-state access rules.
5. Add tests for the applicable S/F/P checks in `GATED_METRICS.md`.
6. Run the tests.
7. Log numeric or assertion evidence.
8. Stop for review before moving to the next function group.

## Purpose

This project demonstrates a structural bottleneck in adaptive networked systems:

> Known algorithms can perform well in a fixed regime but fail to recover prior coordination under latent regime switches when agents have only local observations and local communication.

The project should not begin by proposing a new algorithm. The first objective is to build realistic-but-controlled environments and show where existing methods fail. Toy examples may be used only for unit tests and debugging. They are not acceptable as the final demonstration.

## Core Formal Object

Each environment instantiates a regime

\[
\rho_k = (z_k, G_k^{\mathrm{int}}, G_k^{\mathrm{comm}}),
\]

where:

- \(z_k\) is a hidden mode, such as tool failure, relay failure, resource degradation, or task shift.
- \(G_k^{\mathrm{int}}\) is the interaction, dependency, physical, or workflow graph.
- \(G_k^{\mathrm{comm}}\) is the communication/information graph.

Each agent \(i\) observes only a local history

\[
h_t^i=(o_1^i,a_1^i,m_1^i,r_1^i,\ldots,o_t^i),
\]

and receives messages only from neighbors in \(G_k^{\mathrm{comm}}\).

Centralized information is allowed only for logging and oracle baselines.

## Non-Negotiable Demonstration Principle

The final deliverable is an HTML report, generated from experiment outputs, that demonstrates the bottleneck on realistic examples in all three setups:

1. robotics;
2. agentic AI workflow;
3. scientific scheduling workflow.

The HTML report must include plain-language explanations, diagrams, common metrics, failure criteria, plots, and a short interpretation for each example. A toy-only report is not acceptable.

The demonstration must show that failure is structural, not merely poor tuning:

> The same known algorithm succeeds in fixed regimes but fails or recovers slowly under \(\rho_A \to \rho_B \to \rho_A\).

A successful project demonstrates at least one of these bottlenecks:

- Local histories do not identify the hidden cause of performance degradation.
- Memory helps only when the local history contains diagnostic information.
- Communication helps only when the relevant signal can pass through \(G_k^{\mathrm{comm}}\).
- Centralized oracle closes the gap, proving that failure is due to local information constraints.
- Static graph policies fail under graph shifts even when each fixed graph is easy.

## Implementation Location

All generated code must remain under:

```text
unverified/regime_recovery/
```

No generated code should be copied into the verified source tree until explicitly reviewed and approved.

Recommended structure:

```text
unverified/regime_recovery/
  pyproject.toml
  README.md
  src/
    regime_recovery/
      core/
        regimes.py
        graphs.py
        env_base.py
        metrics.py
        logging.py
      algorithms/
        static.py
        local_adaptive.py
        recurrent.py
        communication.py
        belief.py
        oracle.py
      domains/
        robotics.py
        agentic_workflow.py
        scientific_scheduling.py
      experiments/
        protocol.py
        runners.py
        plots.py
  scripts/
    run_robotics_phase.py
    run_agentic_phase.py
    run_scientific_scheduling_phase.py
    run_all_diagnostics.py
  tests/
    test_regimes.py
    test_metrics.py
    test_local_information.py
    test_protocol.py
```

Start smaller if necessary, but preserve the conceptual separation:

- `core/`: formal regime object, graph/message/observation boundaries, shared metrics, and logging schema.
- `algorithms/`: known algorithms and baselines.
- `domains/`: robotics, agentic workflow, scientific scheduling, and domain-owned regime processes.
- `experiments/`: shared runner utilities and common plotting.

All three domains must preserve the same information-boundary structure:

- each domain represents its active regime as `Regime(z, G_int, G_comm)` or a documented extension;
- each domain owns its own regime-change process, including the number/timing of changes, agent additions/removals, and weighted communication-matrix changes;
- each domain implements or subclasses `NetworkedGameEnv` when local observations/messages are naturally represented by the shared shell;
- each domain returns `LocalObservation` objects to non-oracle agents;
- each domain routes messages through `MessageRouter` when using graph-based message passing;
- each domain logs the same `EvaluationRecord` schema for common metrics;
- each domain may add sidecar logs/plots for domain-specific dynamics such as rounds, active agent count, matrix id, consensus error, or queue state.

Domain-specific code may define different state variables, actions, rewards, and regime processes, but it must preserve the shared local/oracle information boundary and common metric/logging outputs.

## Function-By-Function Build Order

Each step must pass its applicable S/F/P gates before the next step begins.

### Step 0.1 — `Regime`

File: `src/regime_recovery/core/regimes.py`

Purpose:

- Represents \(\rho_k=(z_k,G_k^{\mathrm{int}},G_k^{\mathrm{comm}})\).
- Stores hidden mode and graph identifiers.
- Provides safe public metadata for logging without exposing hidden mode to non-oracle agents.

Required tests:

- Regime equality and naming are deterministic.
- Hidden mode is present in the regime object but not in local observations.
- `safe_metadata()` omits `z` and exposes only non-hidden graph labels.

### Step 0.2 — `GraphBundle`

File: `src/regime_recovery/core/graphs.py`

Purpose:

- Stores `G_int` and `G_comm` separately.
- Provides local neighbor queries only.
- Prevents non-oracle agents from accessing the full graph.

Required tests:

- `comm_neighbors(i)` returns only communication neighbors.
- `int_neighbors(i)` returns only interaction neighbors.
- Environment reset rejects graph ids outside the active domain agent set.

### Step 0.3 — `LocalObservation`

File: `src/regime_recovery/core/env_base.py`

Purpose:

- Represents what one agent can observe.
- Must not contain hidden mode or full graph unless explicitly oracle.

Required tests:

- Non-oracle observation has no `z`, no full graph, no global state.
- Oracle observation explicitly contains hidden fields and is labeled oracle.

### Step 0.4 — `Message` and `MessageRouter`

File: `src/regime_recovery/core/env_base.py` or `core/messages.py` if the file grows too large.

Purpose:

- Routes messages only along `G_comm`.
- Supports communication-radius experiments.

Required tests:

- No message is delivered across a missing edge.
- Radius 0 equals no communication.
- Radius 1 and radius 2 expose only the correct neighborhoods.

### Step 0.5 — `NetworkedGameEnv`

File: `src/regime_recovery/core/env_base.py`

Purpose:

- Base class for all domains.
- Defines `reset(regime)`, `observe(agent_id)`, `step(actions, messages)`, `evaluate(policy, regime)`.
- Enforces local information boundaries.

Required tests:

- All non-oracle agents receive local observations only.
- Environment can run one rollout in a dummy domain.
- Step output is deterministic under fixed seed.

### Step 0.6 — Shared Metrics

File: `src/regime_recovery/core/metrics.py`

Purpose:

- Implements normalized return, recovery gap, recovery time, decentralization gap, communication cost, diagnostic accuracy, wrong intervention rate.

Required tests:

- Hand-computed metric examples.
- Edge cases: oracle equals random, missing recovery, zero communication.
- Metrics computed from evaluation logs, not training-only logs.

### Step 0.7 — `EvaluationRecord` and shared logging schema

File: `src/regime_recovery/core/logging.py`

Purpose:

- Defines the common row schema emitted by every domain and every algorithm.
- Ensures metrics are computed from common fields rather than domain-specific ad hoc logs.

Required fields:

- `run_id`
- `seed`
- `domain`
- `algorithm`
- `phase`
- `schedule_type`
- `train_regime`
- `eval_regime`
- `normalized_return`
- `recovery_gap`
- `recovery_time`
- `communication_cost`
- `decentralization_gap`
- `wrong_intervention_rate`
- `diagnostic_accuracy`

Required tests:

- Every field exists for a synthetic record.
- Missing non-applicable metrics are encoded as `NA`, not silently dropped.
- The same schema is accepted for robotics, agentic workflow, and scientific scheduling workflow.

### Step 0.8 — Domain-Owned Regime Process Contract

Files:

- `src/regime_recovery/core/regimes.py`
- domain modules under `src/regime_recovery/domains/`

Purpose:

- Keep the core `Regime` object as the active-regime representation `rho=(z,G_int,G_comm)`.
- Do not put a universal `RegimeSchedule` in core.
- Require each domain to own its regime-change process: simple `rho_A -> rho_B -> rho_A`, random changes, growing agent sets, weighted communication matrices, or more complex event processes.
- Require domain-owned regime processes to emit `schedule_type`/event labels into `EvaluationRecord` or sidecar logs.

Required tests:

- Domain-owned simple schedules change only their claimed components when used for smoke tests.
- Dynamic domain processes log event labels, active regime identifiers, and sidecar fields needed to audit the process.
- Shared core tests continue to verify `Regime` and local/oracle boundaries without assuming a universal schedule object.

### Step 0.9 — Baseline Algorithm Interface

File: `src/regime_recovery/algorithms/base.py`

Purpose:

- Defines common `act`, `update`, `reset`, and `is_oracle` interface.
- Documents hidden-state access rules.

Required tests:

- Local algorithm cannot access hidden fields.
- Oracle algorithm can access hidden fields but is logged separately.

### Step 0.10 — Static, Local Adaptive, Oracle Baselines

Files:

- `algorithms/static.py`
- `algorithms/local_adaptive.py`
- `algorithms/oracle.py`

Purpose:

- Establish floor, local baseline, and upper bound before neural/recurrent methods.

Required tests:

- Static policy deterministic.
- Local adaptive uses only local observations.
- Oracle has access to hidden regime and outperforms random in fixed easy regimes.

### Step 0.11 — Shared Experiment Runner

File: `src/regime_recovery/experiments/protocol.py`

Purpose:

- Runs a domain-provided sequence of active `Regime` objects and evaluates on regimes observed so far after each phase.
- Keeps the runner domain-agnostic: domains provide `regimes`, `schedule_type`, `adapt`, and `evaluate` callbacks.
- Does not own the regime-change process.

Required tests:

- Evaluation matrix contains train phase × eval regime cells for a domain-provided sequence.
- Every row logs seed, algorithm, domain, phase, train regime, eval regime, and schedule type.
- Runner rejects malformed regime sequences but does not enforce a universal `rho_A -> rho_B -> rho_A` pattern.

### Step 0.12 — Shared Plotting

File: `src/regime_recovery/experiments/plots.py`

Purpose:

- Produces common plots required by the verification protocol.

Required tests:

- Plot functions accept a small synthetic metrics table.
- Output files are created in the expected directory.

### Step 0.13 — Toy Smoke-Test Domain For Common Structure Only

File: `src/regime_recovery/domains/smoke_test.py`

Purpose:

- Verifies that the common class structure, domain-owned simple regime sequences, algorithms, metrics, logging, and plots work before realistic domains are implemented.
- Includes problem-specific toys, such as growing doubly stochastic consensus, when useful for checking formal properties of communication.
- This is not a final demonstration and must never be used as final evidence.

Allowed scope:

- anonymous small graph;
- simple hidden mode;
- simple local observations;
- static, local adaptive, and oracle baselines only.

Required tests:

- smoke-test domain-owned regime sequences run;
- all shared metrics compute;
- the shared runner produces a phase × eval-regime matrix for simple domain-provided sequences;
- dynamic toys can use sidecar logs/plots instead of the shared runner when the process is not phase-based;
- non-oracle agents cannot access hidden mode or full graph;
- final report generation can ingest the toy output, but the output is labeled `smoke_test_only`.

Exit criterion:

- The common structure is marked locally verified only after the smoke-test domain passes Gates 0-5 and Gate 9.

### Tensor/Array Boundary For Future Torch/JAX Baselines

The common harness is framework-neutral. It accepts NumPy array payloads at observation/message/trajectory boundaries, snapshots them as read-only arrays, and rejects object dtype. Torch/JAX algorithms convert these NumPy payloads to device tensors inside `act`, `update`, or `update_batch`. Metrics and `EvaluationRecord` remain scalar CPU-side outputs.

### Step 0.14 — `Transition` and `TrajectoryBatch`

File: `src/regime_recovery/core/trajectory.py`

Purpose:

- Provides framework-neutral rollout payloads for Torch/JAX/PPO/DQN-style learners.
- Keeps metrics/logging scalar while allowing NumPy observations/rewards in training batches.
- Validates that observation, next_observation, action, and info do not become hidden-state side channels.

Required tests:

- NumPy reward arrays are copied and made read-only.
- Object dtype arrays are rejected.
- `action` and `info` reject hidden keys such as `z` and `global_state`.

### Step 0.15 — Rollout Collection

File: `src/regime_recovery/experiments/rollout.py`

Purpose:

- Implements `collect_trajectory(...) -> TrajectoryBatch` using `BaseAlgorithm.act` and a domain-owned step function.
- Produces the batch data needed by neural and batched algorithms without coupling core code to Torch/JAX.

Required tests:

- A dummy environment step produces a valid TrajectoryBatch.
- Local/oracle observation access remains enforced through `BaseAlgorithm.act`.

### Step 0.16 — Batched Algorithm Update Contract

File: `src/regime_recovery/algorithms/base.py`

Purpose:

- Adds `update_batch(TrajectoryBatch, regime=None)` for batch-capable learners.
- Keeps `update(...)` for simple scalar baselines.

Required tests:

- `update_batch` rejects hidden Regime for local algorithms.
- `update_batch` validates every transition observation and next_observation.

### Step 0.17 — Inner Adaptation-Step Runner

File: `src/regime_recovery/experiments/protocol.py`

Purpose:

- Supports `adaptation_steps`, optional `collect_batch`, `adapt_step`, and `evaluate_step` callbacks.
- Enables real recovery traces, seed variation, and future radius/budget sweeps.

Required tests:

- Runner calls `collect_batch` and `update_batch` once per adaptation step.
- `EvaluationRecord` logs `adaptation_step`.

### Step 0.18 — Stochastic / Multi-Seed Harness Regression

Files: domain tests and consensus regression tests.

Purpose:

- Ensures multi-seed experiments actually produce per-seed variation when stochasticity is claimed.
- Locks consensus expected behavior as a backward-compatibility test.

Required tests:

- Growing consensus stores common metrics, sidecar NPZ arrays, and mean/variance plots.
- Slow changes recover; fast changes lag; oracle remains upper bound.

After Step 0.18, implement realistic domain phases in this order: robotics, agentic workflow, scientific scheduling workflow.

### Consistency Audit Before Any Domain Code

Before implementing a domain, verify:

- the domain subclasses or conforms to `NetworkedGameEnv` when local observations/messages fit that shell;
- the domain uses `Regime` and `GraphBundle` or a documented weighted/dynamic extension rather than ad hoc hidden state;
- the domain owns and tests its own regime-change process;
- the domain emits `EvaluationRecord` rows using the shared schema for common metrics and writes `outputs/<domain>/<run_id>/metrics.csv` through the shared writer when claiming harness evidence;
- phase-based domains are runnable by the shared experiment runner; dynamic domains may use a domain-specific runner that still emits common records, common plots, and sidecar logs;
- the domain plots include the common plot set when applicable plus domain-specific diagnostic plots needed for scientific verification;
- recovery-time claims require an actual post-shift adaptation trace; if no trace exists, `recovery_time` must be `NA`.
- the domain computes the shared metrics before adding domain-specific metrics.

If any answer is no, do not implement domain logic yet; fix the shared core first.

## Phase 0: Formalism And Skeleton

### Goal

Implement the shared abstractions before any domain-specific experiment.

### Required objects

- `Regime`
- `NetworkedGameEnv`
- `LocalObservation`
- `Message`
- `MessageRouter`
- `EvaluationRecord`
- common metrics

### Domain-Owned Regime Processes

The core harness does not define a universal regime schedule. Domains own their own regime-change processes. A domain may implement:

- simple `rho_A -> rho_B -> rho_A` recovery sequences;
- random mode/graph/communication events;
- growing or shrinking active agent sets;
- weighted communication matrices `W_t`;
- event streams with more than three changes.

Every domain process must still expose the active regime or event labels in terms of `rho=(z,G_int,G_comm)` or a documented weighted/dynamic extension, and it must preserve local/oracle information boundaries.

### Exit criteria

- A dummy domain can run domain-owned regime sequences.
- Dynamic toys can run domain-owned event processes with sidecar logs.
- Metrics compute without domain-specific assumptions.
- Tests prove agents cannot access hidden global regime unless they are oracle agents.

## Phase 1: Robotics Diagnostic Environment

### Goal

Show the bottleneck in an embodied, control-facing setting.

### Realistic controlled environment

A gridworld with:

- scout robot;
- relay robot;
- carrier robot;
- inspector robot;
- target region.

### Hidden modes

- normal operation;
- relay failure;
- blocked region;
- sensor degradation;
- communication interference.

### Graphs

- \(G^{\mathrm{int}}\): physical/role dependency graph.
- \(G^{\mathrm{comm}}\): which robots can communicate.

### Algorithms

- fixed-role controller;
- local reactive policy;
- independent Q-learning or independent PPO;
- recurrent local policy;
- one-hop communication;
- two-hop communication;
- local belief estimator;
- centralized oracle.

### Plots

Use the common plot set:

- normalized domain return over regime sequence;
- recovery gap;
- recovery time;
- performance versus communication radius or budget;
- wrong intervention / diagnostic confusion matrix;
- decentralization gap.

Domain-specific y-axes should additionally include task completion, energy, collision/failure rate, and message cost.

### Demonstration target

Show that local robots cannot distinguish relay failure, blocked region, sensor drift, and communication loss from local progress degradation alone.

## Phase 2: Agentic AI Workflow Simulator

### Goal

Show the same bottleneck in a current AI setting without relying on open-ended LLM behavior.

### Realistic controlled environment

A simulated graph with:

- planner;
- worker;
- tool;
- memory/retriever;
- verifier;
- monitor;
- output.

### Hidden modes

- tool reliable;
- tool unreliable;
- memory stale;
- verifier needed;
- worker drift;
- task shift.

### Algorithms

- static routing graph;
- rule-based fallback;
- bandit router;
- contextual bandit router;
- recurrent router;
- memory-augmented router;
- verifier-heavy route;
- local message passing;
- oracle mode router.

### Plots

Use the common plot set:

- normalized domain return over regime sequence;
- recovery gap;
- recovery time;
- performance versus communication radius or budget;
- wrong intervention / diagnostic confusion matrix;
- decentralization gap.

Domain-specific y-axes should additionally include task success, wrong-answer penalty, tool/verifier/memory cost, and latency.

### Demonstration target

Show that planner-level performance degradation does not reveal whether the tool, worker, verifier, memory, or task distribution changed.

## Phase 3: Scientific Scheduling Workflow Simulator

### Goal

Connect the formalism to the strongest application base: scientific workflows.

### Realistic controlled environment

A workflow simulator with:

- workflow DAG;
- resource graph;
- communication graph;
- local scheduler agents;
- local monitor agents;
- anomaly detector agent;
- recovery agent.

### Hidden modes

- normal workflow;
- site slowdown;
- data-transfer degradation;
- task-type failure;
- queue surge;
- monitor drift.

### Algorithms

- static heuristic scheduler;
- local adaptive scheduler;
- GNN detector;
- LLM/log detector surrogate;
- online fine-tuning;
- replay/memory scheduler;
- local message-passing scheduler;
- belief/mode-aware scheduler;
- centralized oracle.

### Plots

Use the common plot set:

- normalized domain return over regime sequence;
- recovery gap;
- recovery time;
- performance versus communication radius or budget;
- wrong intervention / diagnostic confusion matrix;
- decentralization gap.

Domain-specific y-axes should additionally include makespan, throughput, wasted compute, missed anomaly rate, false intervention rate, and communication cost.

### Demonstration target

Show that local schedulers cannot infer whether delay is caused by site slowdown, upstream transfer degradation, task failure, queue surge, or monitor drift without sufficient local communication.

## Phase 4: Final HTML Bottleneck Demonstration Report

### Goal

Generate the final reader-facing HTML report:

```text
unverified/regime_recovery/outputs/final_bottleneck_report.html
```

This report is the finish line of the project.

### Required sections

1. **One-page thesis**
   - State the bottleneck: known methods fail under decentralized regime recovery when hidden mode and graph change.
   - State the common formalism \(\rho_k=(z_k,G_k^{\mathrm{int}},G_k^{\mathrm{comm}})\).

2. **Common protocol boundary**
   - Show the shared regime object \(\rho=(z,G^{\mathrm{int}},G^{\mathrm{comm}})\).
   - Explain that regime-change processes are domain-owned.
   - Show common algorithm classes.
   - Show common metrics, logging schema, and failure criteria.

3. **Robotics demonstration**
   - Realistic robot-team setup.
   - Diagram.
   - Regimes.
   - Known algorithms.
   - Plots.
   - Explanation of which methods fail and why.

4. **Agentic AI workflow demonstration**
   - Realistic planner-worker-tool-verifier-memory setup.
   - Diagram.
   - Regimes.
   - Known algorithms.
   - Plots.
   - Explanation of which methods fail and why.

5. **Scientific scheduling workflow demonstration**
   - Realistic workflow DAG/resource/communication setup.
   - Diagram.
   - Regimes.
   - Known algorithms.
   - Plots.
   - Explanation of which methods fail and why.

6. **Cross-domain comparison**
   - One table comparing recovery gap, recovery time, communication cost, and decentralization gap across all three domains.
   - One paragraph explaining why the same formal bottleneck appears in all three.

7. **Conclusion**
   - State what is structural.
   - State what the next algorithmic research question is.

### Final pass criteria

The final report passes only if:

- all three domains use the same protocol;
- all three domains report the same common metrics;
- at least one known method fails in each domain by predefined criteria;
- an oracle or additional information reduces the failure, showing an information-structure bottleneck;
- the report uses realistic setups, not toy-only examples;
- each example has a simple explanation suitable for a non-specialist reader;
- all plots are generated from logged experiment outputs.

## Shared Algorithmic Ladder

Do not skip levels.

1. Static baseline.
2. Local greedy or local adaptive baseline.
3. Local memory baseline.
4. Local communication baseline.
5. Belief/context baseline.
6. Graph-aware baseline.
7. Online fine-tuning baseline.
8. Replay/memory baseline.
9. Centralized oracle.

The purpose of the ladder is to show which assumption repairs which failure.

## Common Failure Statement

The final demonstration should support this sentence:

> Known methods perform well in fixed regimes but fail under \(\rho_A\to\rho_B\to\rho_A\) when the hidden cause of degradation is not locally identifiable. Memory and communication reduce but do not eliminate the recovery gap unless the relevant information is available through the communication graph. Centralized oracles close the gap, showing that the bottleneck is information-structural rather than simply algorithmic.

## Execution Order

1. Implement Phase 0 skeleton.
2. Implement robotics because it is small and exposes the control bottleneck.
3. Implement agentic workflow because it is timely and discrete.
4. Implement scientific scheduling workflow because it is the strongest application but has the most moving parts.
5. Only after all three domains use the same metrics, consider proposing a new algorithm.

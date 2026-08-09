# Gated Metrics For Regime Recovery Experiments

This document defines gates that must be passed before moving to the next implementation phase.

A phase is not complete because code runs. A phase is complete only when the code is minimal, commented, tested, and demonstrates the intended bottleneck under the common protocol.

## Required Context Gate

Before applying any metric below, the implementing agent must read:

1. `unverified/networked_agentic_macl_formalism_gaps.html`
2. `unverified/PROJECT_EXECUTION_PLAN.md`
3. `unverified/GATED_METRICS.md`
4. `unverified/VERIFICATION_PROTOCOL.md`
5. `unverified/FINAL_REPORT_REQUIREMENTS.md`

Fail condition:

- Any implementation starts without explicitly mapping the function/method to the HTML formalism and the plan step.

## Per-Function S/F/P Verification Map

| Plan step | Function/class | Standard checks | Formalism checks | Preference checks |
|---|---|---|---|---|
| 0.1 | `Regime` | S1, S2, S5 | F1, F2 | P1, P4, P6 |
| 0.2 | `GraphBundle` | S1, S2, S5 | F1, F3, F4 | P1, P2, P6 |
| 0.3 | `LocalObservation` | S1, S2, S5 | F1, F5 | P1, P4, P6 |
| 0.4 | `MessageRouter` | S1, S2, S5 | F4, F6 | P1, P2, P6 |
| 0.5 | `NetworkedGameEnv` | S1, S2, S5 | F1-F6 | P1, P2, P6, P7 |
| 0.6 | shared metrics | S1, S5, S6 | F7-F12 | P1, P4, P6 |
| 0.7 | `EvaluationRecord` / logging schema | S1, S2, S6 | F8-F12 | P1, P4, P6 |
| 0.8 | domain-owned regime process contract | S1, S2, S5 | F2, F3 | P1, P4, P6 |
| 0.9 | algorithm interface | S1, S2 | F5, F11 | P1, P2, P6 |
| 0.10 | static/local/oracle | S1, S2, S4 | F7, F11, F12 | P1, P4, P6, P7 |
| 0.11 | experiment runner | S1, S2, S6 | F8-F12 | P1, P2, P6, P7 |
| 0.12 | plotting | S1, S6 | F8-F12 | P1, P4, P6 |
| 0.13 | smoke-test domain | S1, S2, S5, S6 | F1-F12 | P1, P2, P4, P6, P7 |

## Gate 0: Repository Hygiene

Status: required for every phase.

Pass criteria:

- All generated code is under `unverified/regime_recovery/`.
- No generated code is placed in verified source directories.
- No generated markdown, figures, or scripts are placed outside `unverified/` unless explicitly approved.
- No large generated data files are committed or stored without explicit approval.
- Every script has a deterministic output directory under `unverified/regime_recovery/outputs/`.

Fail criteria:

- Any generated code appears outside `unverified/`.
- Scripts overwrite source files or verified data.
- Outputs are not reproducible or are scattered across the repository.

## Gate 1: Minimal Code And Verified Dependencies

The first version of each component must do only what is necessary to test the bottleneck.

Each new function/method must state which previously verified functions/classes it depends on. New domain code must not depend on common-structure code that has not passed its gates.

Pass criteria:

- Each module has a single clear responsibility.
- No domain-specific code leaks into `core/`.
- No algorithm has access to hidden global regime unless it is explicitly named oracle.
- The implementation avoids unnecessary neural-network frameworks until the tabular/simple baseline works.
- The first working version uses simple data structures before adding abstractions.
- Each function lists its verified dependencies in the docstring or adjacent implementation note.
- Realistic domain code depends only on common core components that have already passed their gates.

Fail criteria:

- Complex framework before minimal demonstration.
- MAPPO/PPO implementation before static/local/recurrent/message-passing baselines.
- Domain logic mixed into metrics or protocol code.
- Global state accidentally passed to local agents.
- New realistic-domain code depends on common code that has not been verified.
- Toy smoke-test code is used as final evidence.

## Gate 2: Comprehensive Commenting

Every function and method must explain its place in the codebase.

Required standard:

- Every public class has a docstring stating:
  - what formal object it represents;
  - which phase/domain uses it;
  - whether it has access to hidden regime variables.
- Every public method has a docstring stating:
  - inputs;
  - outputs;
  - side effects;
  - whether it is allowed to access hidden state.
- Every nontrivial private helper has a short comment explaining why it exists.
- Every algorithm class explicitly states whether it is local, message-passing, belief-based, graph-aware, or oracle.

Example required comment:

```python
class LocalSchedulerAgent:
    """Local scheduler baseline for decentralized regime recovery.

    This agent observes only its local queue/resource state and incoming
    neighbor messages. It must not access the hidden mode z_k, the full
    workflow graph, or global resource state. It is used to test whether
    local adaptation is sufficient under regime shifts.
    """
```

Fail criteria:

- Function without docstring or comment.
- Comment says what the code literally does but not why it exists.
- Agent access level is unclear.
- Hidden-state access is not documented.

## Gate 3: Formalism Correctness

The implementation must match the formal object.

Pass criteria:

- Each domain defines regimes as `rho = (z, G_int, G_comm)` or a documented extension.
- Hidden mode `z` is not included in local observations except for oracle baselines.
- Agents receive messages only along `G_comm`.
- Interaction/dependency effects use `G_int` or a domain-specific graph explicitly mapped to `G_int`.
- Domain-owned regime processes document which components change and preserve `rho=(z,G_int,G_comm)` semantics or a documented weighted/dynamic extension.

Fail criteria:

- Agents can inspect full graph or hidden mode without being oracle.
- Communication is effectively all-to-all in non-oracle baselines.
- Domain-owned regime process changes multiple objects in an experiment labeled as single-source shift.
- The implementation cannot separate `G_int` and `G_comm` where the domain requires it.

## Formalism Metrics (F)

These are the problem-statement math turned into code checks.

- **F1 Regime validity** — every run has a regime `rho=(z,G_int,G_comm)` or documented extension; `z` is hidden from non-oracle agents.
- **F2 Regime-process isolation** — domain-owned single-source events change only the intended objects; dynamic/multi-source events are explicitly labeled and logged.
- **F3 Graph separation** — `G_int` and `G_comm` are separate unless explicitly collapsed with justification; local neighbor queries use the correct graph.
- **F4 Communication locality** — messages pass only along `G_comm`; radius-limited communication exposes exactly the allowed neighborhood.
- **F5 Local observability** — non-oracle observations contain no hidden mode, full graph, or global state.
- **F6 Oracle isolation** — oracle access is explicit, named, and logged separately.
- **F7 Fixed-regime solvability** — at least one known algorithm and the oracle perform nontrivially in each fixed regime before switching tests.
- **F8 Regime recovery gap** — `rho_A -> rho_B -> rho_A` produces a measured recovery gap for each algorithm.
- **F9 Communication-radius monotonicity** — increasing communication radius should not worsen access to diagnostic information; performance/recovery should be nondecreasing in easy diagnostic cases or deviations must be explained.
- **F10 Decentralization gap** — centralized oracle outperforms or matches local methods; a nonzero gap indicates information constraints.
- **F11 Wrong-intervention detectability** — each domain defines hidden causes and interventions so diagnostic confounding can be measured.
- **F12 Known-algorithm expected behavior** — static methods should work in fixed/easy regimes and fail under appropriate shifts; oracle should upper-bound; random should lower-bound.
- **F13 Trajectory boundary** — non-oracle trajectory fields (`observation`, `next_observation`, `action`, `info`) must not carry hidden mode, full graph, global state, or hidden carrier objects.
- **F14 Array-payload immutability** — NumPy array observation/message/trajectory leaves are copied, read-only, and reject object dtype.
- **F15 Adaptation-step provenance** — `recovery_time` must come from real adaptation-step or post-return traces, never fabricated constants.
- **F16 Radius-sweep provenance** — communication-radius claims require at least two logged radius/budget settings; otherwise radius plots must be marked `NA`.

## Preference Metrics (P)

- **P1 Comments/docstrings** — every public class/function/method is documented according to its role in the formalism.
- **P2 Reuse/no duplication** — shared protocol and metrics are reused across all domains.
- **P3 File size** — files stay below roughly 500-800 lines unless there is a clear reason.
- **P4 Verifiable output** — every claim is backed by a test, metric, or plot.
- **P5 Minimal new files** — create new files only for clear roles.
- **P6 Unverified only** — all generated code remains under `unverified/`.
- **P7 Research readability** — code should expose the bottleneck clearly rather than hide it in framework complexity.

## Gate 4: Common Protocol Compliance

Every domain must preserve the same abstract information and logging protocol.

Pass criteria:

- Every domain owns and documents its regime-change process; simple phase-based domains may use `rho_A -> rho_B -> rho_A`, while dynamic domains may use event/time processes.
- Every phase-based algorithm is evaluated on previous regimes after each phase; dynamic domains provide comparable time/event evaluations and sidecar logs.
- Every run logs algorithm, domain, phase, train regime, eval regime, seed, and metric values.
- Every run includes at least one centralized oracle and one local-only baseline.
- Every run includes at least three random seeds.

Fail criteria:

- Evaluation occurs only on the current regime.
- Different domains use incompatible metric definitions.
- Oracle and local baselines are missing.
- No seed control.

## Gate 5: Common Metrics

Every domain must report the shared metrics.

Required metrics:

1. Normalized domain return:

\[
\bar J_\rho(\pi)=\frac{J_\rho(\pi)-J_\rho^{\mathrm{random}}}{J_\rho^{\mathrm{oracle}}-J_\rho^{\mathrm{random}}}.
\]

2. Regime recovery gap:

\[
\Delta_{\mathrm{rec}}=\bar J_{\rho_A}(\pi_A)-\bar J_{\rho_A}(\pi_{B\to A}).
\]

3. Recovery time:

\[
T_{\mathrm{rec}}=\min\{t:\bar J_{\rho_A}(\pi_t)\geq(1-\epsilon)\bar J_{\rho_A}(\pi_A)\}.
\]

4. Decentralization gap:

\[
\Delta_{\mathrm{dec}}=\bar J_\rho^{\mathrm{central\ oracle}}-\bar J_\rho^{\mathrm{local}}.
\]

5. Communication cost:

\[
C_{\mathrm{comm}}=\sum_t\sum_{(i,j)\in E_k^{\mathrm{comm}}}\mathrm{bits}(m_t^{i\to j}).
\]

6. Wrong intervention rate, where an explicit intervention task exists:

\[
P_{\mathrm{wrong}}=\mathbb{P}[\text{action chosen for wrong hidden cause}].
\]

This metric is applicable only when the domain defines hidden causes and named corrective interventions. Coverage/search domains that only choose motion/frontier actions should log `NA`.

7. Local diagnostic accuracy, where an explicit diagnosis task exists:

\[
\mathrm{Acc}_{\mathrm{cause}}=\mathbb{P}[\hat z_i=z_k].
\]

This metric is applicable only when algorithms produce diagnostic labels. If a domain does not ask algorithms to predict the hidden cause, log `NA`.

Pass criteria:

- All shared metrics are computed for every domain or marked explicitly as not applicable with justification.
- Metrics are computed from logged evaluation data, not training data only.
- Normalization uses random and oracle baselines computed in the same domain.

Fail criteria:

- Only raw return is reported.
- Recovery gap is not reported.
- Communication cost is omitted for communication algorithms.
- Centralized oracle is missing.

## Gate 6: Realistic Example Requirement

Toy examples are allowed only for unit tests and debugging. They do not satisfy the demonstration requirement.

A domain example is realistic enough if it satisfies all of the following:

- It uses domain-relevant entities, not abstract anonymous nodes only.
- Its hidden modes correspond to plausible real failures or shifts.
- Its actions correspond to plausible domain interventions.
- Its rewards/metrics correspond to quantities people in that domain care about.
- Its plots can be explained without relying on toy-game terminology.

### Robotics realism requirements

- Agents are robots with roles such as scout, relay, carrier, inspector.
- Hidden modes include plausible failures such as relay failure, blocked region, sensor degradation, communication interference.
- Metrics include task completion, energy, communication cost, and wrong intervention.

### Agentic AI workflow realism requirements

- Nodes include planner, worker/tool, verifier, memory/retriever, monitor/output.
- Hidden modes include tool unreliability, memory staleness, verifier need, worker drift, task shift.
- Metrics include task success, wrong-answer penalty, verifier/tool/memory cost, latency, and recovery.

### Scientific scheduling workflow realism requirements

- The setup includes workflow DAG, resource graph, scheduler/monitor agents, anomaly/failure modes.
- Hidden modes include site slowdown, transfer degradation, task-type failure, queue surge, monitor drift.
- Metrics include makespan, throughput, wasted compute, missed anomaly rate, false intervention, communication cost, recovery.

Fail criteria:

- Match/anti-match games as final evidence.
- Anonymous graph games as final evidence.
- No domain-specific actions.
- No domain-specific cost/reward.
- No explanation of why people in the domain care.

## Gate 7: Clear Failure Demonstration

A domain phase passes only if at least one predefined failure mode is demonstrated.

Failure types:

1. Recovery failure:

\[
\Delta_{\mathrm{rec}}>\delta_{\mathrm{rec}}.
\]

2. Slow recovery:

\[
T_{\mathrm{rec}}>T_{\max}.
\]

3. Centralization dependence:

\[
\Delta_{\mathrm{dec}}>\delta_{\mathrm{dec}}.
\]

4. Communication explosion:

\[
C_{\mathrm{comm}}>C_{\max}.
\]

5. Diagnostic confounding:

\[
\mathrm{Acc}_{\mathrm{cause}}<\alpha.
\]

6. Wrong intervention:

\[
P_{\mathrm{wrong}}>\beta.
\]

Default thresholds for initial diagnostics:

- \(\delta_{\mathrm{rec}}=0.20\) normalized return.
- \(\delta_{\mathrm{dec}}=0.20\) normalized return.
- \(\alpha=0.70\) diagnostic accuracy.
- \(\beta=0.20\) wrong intervention rate.
- \(T_{\max}\) should be set to 25 percent of a training phase.

Pass criteria:

- At least one known algorithm fails by a predefined criterion.
- Oracle or added information improves the failure metric.
- The failure can be traced to a hidden mode, graph shift, or communication constraint.

Fail criteria:

- Failure is only due to obvious under-training.
- Oracle also fails.
- The environment is too hard even in fixed regimes.
- The experiment cannot isolate which shift caused the failure.

## Gate 8: Domain-Specific Correctness

### Robotics

Pass criteria:

- Robot agents have local observations only.
- Communication is restricted by `G_comm`.
- Hidden modes include at least relay failure and blocked region.
- Wrong intervention labels are defined.
- Task completion and energy/communication cost are logged.

Fail criteria:

- Robots see full map in non-oracle settings.
- Communication is global by default.
- Hidden mode is directly observed.

### Agentic AI Workflow

Pass criteria:

- Modules have local observations and local message links.
- Hidden modes include at least tool unreliability and memory staleness.
- Wrong-answer penalty and routing cost are logged.
- Static routing and oracle routing baselines exist.

Fail criteria:

- Planner sees all module reliabilities in non-oracle settings.
- The simulation makes every module failure directly observable.
- All routes have equal cost, removing the bottleneck.

### Scientific Scheduling Workflow

Pass criteria:

- Workflow DAG, resource graph, and communication graph are represented separately or explicitly mapped.
- Hidden modes include at least site slowdown and transfer degradation.
- Local schedulers do not see global queues/resources.
- Makespan, throughput, wasted compute, missed anomaly rate, and communication cost are logged.

Fail criteria:

- Scheduler has global state in non-oracle setting.
- Site slowdown and transfer degradation are trivially distinguishable locally.
- No dependency graph is represented.

## Gate 9: Plot Requirements

Every domain must produce:

1. Performance over regime sequence.
2. Recovery gap bar chart.
3. Recovery time bar chart.
4. Performance versus communication radius/budget when a radius or budget sweep exists; otherwise the plot must mark the metric as `NA` and must not substitute communication cost.
5. Wrong intervention or diagnostic confusion matrix.
6. Decentralization gap plot.

Pass criteria:

- Plots include confidence intervals or per-seed markers when multiple seeds are logged.
- Axes are labeled with shared metric names.
- Regime switches are visibly marked.
- Oracle and local-only baselines are included.

Fail criteria:

- Plots are domain-specific and not comparable.
- No indication of regime switch points.
- No uncertainty reporting.

## Gate 10: Final HTML Report

The final pass criterion for the entire project is an HTML report at:

```text
unverified/regime_recovery/outputs/final_bottleneck_report.html
```

Pass criteria:

- The report explains the common formalism before showing results.
- The report contains three realistic examples: robotics, agentic AI workflow, scientific scheduling workflow.
- Each example has a diagram, regime definition, algorithm table, metric table, and failure explanation.
- Each example includes plots generated from experiment outputs.
- The report includes a cross-domain comparison table using the common metrics.
- The report explicitly marks centralized oracle as upper bound only.
- The report states which known algorithms fail, by which predefined failure criteria, in each domain.
- The report contains simple non-specialist explanations of the bottleneck for each domain.

Fail criteria:

- The report uses only toy examples.
- The report uses different metrics across domains without justification.
- The report has plots not backed by logged experiment outputs.
- The report does not show at least one known-method failure in each domain.
- The report suggests centralization as the main solution.

## Gate 11: Verification Before Next Phase

Before moving from one phase to the next:

- All tests pass.
- All shared metrics are computed.
- At least one failure criterion is met.
- Oracle outperforms local-only baseline.
- Local communication or memory improves at least one recovery metric.
- Code comments/docstrings satisfy Gate 2.
- Verification document is filled out for the phase.

No phase should proceed because the next domain is more interesting. Proceed only when the current domain demonstrates the bottleneck cleanly.

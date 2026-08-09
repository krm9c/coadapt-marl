# Verification Protocol For Claude-Assisted Coding Loops

This document defines how to verify each coding iteration for the decentralized regime recovery project.

The goal is to prevent drift from the formal problem. Every iteration must preserve local information constraints, common metrics, and the demonstration of known-algorithm failure.

The finish line is not a collection of scripts. The finish line is an HTML report at `unverified/regime_recovery/outputs/final_bottleneck_report.html` demonstrating the bottleneck on realistic robotics, agentic AI workflow, and scientific scheduling workflow examples.

## Workflow Rule

All code written by Claude remains under:

```text
unverified/regime_recovery/
```

No generated code is copied into verified project directories until explicitly reviewed and approved.

## Context Acquisition Requirement

Before every coding loop, the agent must read:

1. `unverified/networked_agentic_macl_formalism_gaps.html` for the conceptual context and three examples.
2. `unverified/PROJECT_EXECUTION_PLAN.md` for the function-by-function plan.
3. `unverified/GATED_METRICS.md` for applicable S/F/P checks.
4. This verification protocol.
5. `unverified/FINAL_REPORT_REQUIREMENTS.md` for the final HTML report pass criteria.

The agent must state which HTML section and which plan step the next code change implements. If this mapping is missing, the iteration fails verification.

The agent must also state which previously verified functions/classes the new code depends on. If the dependency has not passed its gate, the new code must not be built on it.

## Iteration Structure

Each coding loop should follow this sequence:

1. Select one function/method step from `PROJECT_EXECUTION_PLAN.md`.
2. Select one gate from `GATED_METRICS.md`.
3. Implement the smallest code change needed for that gate.
4. Run tests.
5. Run the relevant diagnostic script.
6. Inspect metrics and plots.
7. Fill out the verification checklist below.
8. Only then proceed.

Do not combine multiple domains in one iteration unless the shared core is already stable.

The toy smoke-test domain is permitted only after the common structure exists and only to verify shared infrastructure. It must be labeled `smoke_test_only` in logs and must not appear as final evidence in the HTML report.

## Required Verification Summary Per Iteration

Each iteration must produce a short summary with these fields:

```text
Iteration ID:
Date:
Phase:
Gate targeted:
Files changed:
Tests run:
Experiments run:
Metrics produced:
Failure criterion checked:
Result:
Next action:
```

## Code Review Checklist

### 1. Formalism Preservation

Check:

- Does the code still represent active regimes as `rho = (z, G_int, G_comm)` or a documented extension?
- Does the domain own and test its own regime-change process rather than relying on a universal core schedule?
- Are hidden modes inaccessible to non-oracle agents?
- Are global graphs inaccessible to non-oracle agents?
- Are messages restricted to neighbors in `G_comm` or a documented weighted communication matrix extension?
- Are interaction/dependency effects tied to `G_int`?

Pass / fail:

```text
Formalism preservation: PASS / FAIL
Notes:
```

### 2. Local Information Constraint

For every non-oracle algorithm, verify:

- `act()` receives only local observation and allowed messages.
- `update()` does not receive hidden mode labels unless the algorithm is explicitly a supervised diagnostic baseline.
- No global state is stored inside the agent object.
- No full graph object is passed to the agent unless the algorithm is marked graph-aware and the graph is locally observed.

Pass / fail:

```text
Local information constraint: PASS / FAIL
Offending files/functions:
```

### 3. Oracle Separation

Check:

- Oracle classes are named with `Oracle`.
- Oracle metrics are logged separately.
- Oracle results are never mixed with deployable algorithm results.
- Captions and plot labels mark oracle as upper bound.

Pass / fail:

```text
Oracle separation: PASS / FAIL
Notes:
```

### 4. Minimal Code

Check:

- Does the implementation solve only the current gate?
- Are there unnecessary abstractions?
- Are neural networks avoided until simple baselines exist?
- Is the domain code separated from core metrics/protocol?

Pass / fail:

```text
Minimal code: PASS / FAIL
Refactor needed:
```

### 5. Comments And Docstrings

Every public class/function/method must answer:

- What formal object does this implement?
- What phase/domain uses this?
- Does it access hidden state?
- Does it mutate environment/agent state?

Pass / fail:

```text
Commenting/docstrings: PASS / FAIL
Missing comments:
```

## Test Requirements

### Unit Tests

Required test classes:

1. `test_regimes.py`

Must verify:

- mode shift only changes `z`;
- interaction graph shift only changes `G_int`;
- communication graph shift only changes `G_comm`;
- coupled shift changes the intended objects.

2. `test_local_information.py`

Must verify:

- non-oracle agent does not receive hidden mode;
- non-oracle agent does not receive full graph;
- messages only arrive from communication neighbors;
- oracle agent receives explicit hidden information.

3. `test_metrics.py`

Must verify:

- normalized return is correct;
- recovery gap is correct;
- recovery time is correct;
- communication cost is correct;
- decentralization gap is correct.

4. `test_protocol.py`

Must verify:

- every phase-based algorithm is evaluated on the intended regime/eval-regime cells;
- dynamic domains can opt out of previous-regime evaluation when it would mislabel records;
- every run logs seed, algorithm, domain, phase, train regime, eval regime;
- oracle and local-only baselines are present;
- optional adaptation-step and batch-collection callbacks feed `update_batch`.

5. `test_trajectory.py`

Must verify:

- `Transition` and `TrajectoryBatch` validate observations and next observations;
- non-oracle `action` and `info` fields cannot carry hidden mode, full graph, global state, or hidden carrier objects;
- NumPy rewards are copied/read-only and object dtype is rejected.

6. `test_rollout.py`

Must verify:

- `collect_trajectory` emits a valid `TrajectoryBatch`;
- the shared runner can collect batches and call `BaseAlgorithm.update_batch` over adaptation steps.

### Test Gate

A phase cannot proceed unless:

```text
pytest tests
```

passes, or every failing test is documented as intentionally pending.

## Experiment Verification

Every experimental run must produce a machine-readable metrics file:

```text
outputs/<domain>/<run_id>/metrics.csv
```

Required columns:

```text
run_id
seed
domain
algorithm
phase
train_regime
eval_regime
schedule_type
normalized_return
recovery_gap
recovery_time
communication_cost
decentralization_gap
wrong_intervention_rate
diagnostic_accuracy
```

If a metric is not applicable, use `NA` and document why. `wrong_intervention_rate` and `diagnostic_accuracy` are applicable only for domains with explicit diagnosis/intervention labels; coverage/search domains should log `NA` unless they define such a task. Domains may add extra columns such as `communication_radius`, `round`, `active_agent_count`, `matrix_id`, or consensus/mixing errors, but the required common columns must still be present and written through the shared `EvaluationRecord`/`metrics.csv` path when the run is used as harness evidence.

## Plot Verification

Every domain phase must generate:

```text
outputs/<domain>/<run_id>/plots/performance_sequence.png
outputs/<domain>/<run_id>/plots/recovery_gap.png
outputs/<domain>/<run_id>/plots/recovery_time.png
outputs/<domain>/<run_id>/plots/communication_radius.png
outputs/<domain>/<run_id>/plots/diagnostic_confusion.png
outputs/<domain>/<run_id>/plots/decentralization_gap.png
```

A plot passes verification if:

- regime switch points are marked;
- oracle is labeled upper bound;
- local-only baseline is included;
- axes use common metric names;
- seeds or confidence intervals are visible for metrics with multiple seeds;
- `communication_radius.png` plots actual communication radius/budget when available, or clearly marks the metric as `NA` rather than substituting communication cost;
- plot title names the domain and schedule type or event-process label.

## Demonstration Verification

For every domain, fill out this table.

| Question | Answer |
|---|---|
| Does static/fixed policy succeed in fixed regime? | |
| Does static/fixed policy fail after shift? | |
| Does local adaptive policy recover? | |
| Does recurrent/memory improve recovery? | |
| Does local communication improve recovery? | |
| Does central oracle close the gap? | |
| Is the failure attributable to hidden mode, graph shift, or communication constraint? | |
| Is there a wrong-intervention or diagnostic-confounding example? | |

A domain demonstration is valid only if:

- fixed-regime performance is nontrivial;
- at least one known method fails under regime recurrence;
- oracle closes or substantially reduces the gap;
- memory or communication changes the failure mode;
- failure is not caused only by insufficient training.

## Phase Verification Templates

### Phase 1: Robotics

```text
Domain: Robotics
Regime A:
Regime B:
Schedule types run:
Algorithms run:
Known method that failed:
Failure criterion met:
Oracle performance:
Communication radius effect:
Wrong intervention example:
Conclusion:
```

Required conclusion sentence:

> In the robotics diagnostic environment, local agents fail to distinguish ____ from ____ using local observations alone; memory/communication changes recovery by ____; the centralized oracle shows a decentralization gap of ____.

### Phase 2: Agentic AI Workflow

```text
Domain: Agentic AI workflow
Regime A:
Regime B:
Schedule types run:
Algorithms run:
Known method that failed:
Failure criterion met:
Oracle performance:
Communication/message effect:
Wrong intervention example:
Conclusion:
```

Required conclusion sentence:

> In the agentic workflow simulator, degraded task success is locally confounded between ____ and ____; static/rule-based routing fails by ____; memory/communication changes recovery by ____.

### Phase 3: Scientific Scheduling Workflow

```text
Domain: Scientific scheduling workflow
Regime A:
Regime B:
Schedule types run:
Algorithms run:
Known method that failed:
Failure criterion met:
Oracle performance:
Communication radius effect:
Wrong intervention example:
Workflow metric affected:
Conclusion:
```

Required conclusion sentence:

> In the scientific scheduling workflow simulator, local schedulers cannot distinguish ____ from ____ using local queue/log signals alone; this causes ____ wasted compute/makespan/recovery gap; communication or belief reduces the gap by ____.

## Claude Coding Loop Prompt Template

Use this prompt for iterative implementation:

```text
We are working only under unverified/regime_recovery/. Do not modify verified source files.

Current phase: <Phase 0/1/2/3>
Current gate from GATED_METRICS.md: <Gate number/name>
Current target: <specific target>

Implement the smallest code change needed to pass this gate.
Every public function/method/class must include a docstring explaining its role in the formalism and whether it has access to hidden state.
Non-oracle agents must not access hidden mode, full graph, or global state.

After implementation:
1. Run relevant tests.
2. Run the smallest diagnostic experiment if applicable.
3. Report changed files, tests run, metrics produced, and whether the gate passed.
```

## Reviewer-2 Checks

Before accepting an iteration, ask:

1. Did we accidentally centralize the problem?
2. Did we accidentally make the hidden mode directly observable?
3. Did we accidentally make the graph shift irrelevant?
4. Did transition `action` or `info` introduce a new hidden-state side channel?
5. Did we show fixed-regime success before claiming regime-shift failure?
6. Did the oracle close the gap?
7. Did we demonstrate a wrong intervention or diagnostic confounding?
8. Are the same metrics used across domains?
9. Is the code minimal enough that the bottleneck is interpretable?
10. Is every function/method commented according to its role?
11. Does this iteration move toward demonstrating a bottleneck people care about?

If any answer is no, the iteration is not complete.

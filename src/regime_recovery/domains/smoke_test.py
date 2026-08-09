"""Smoke-test-only domain for shared infrastructure.

This module implements Step 0.13 from PROJECT_EXECUTION_PLAN.md. It is a small
anonymous domain used only to verify shared schedules, algorithms, metrics,
logging, runner, and plotting. It is explicitly labeled ``smoke_test_only`` and
must not be used as final evidence.
"""

from __future__ import annotations

from pathlib import Path
from random import Random
from typing import Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.algorithms.local_adaptive import LocalAdaptiveBaseline
from regime_recovery.algorithms.oracle import OracleBaseline
from regime_recovery.algorithms.static import StaticBaseline
from regime_recovery.core.env_base import LocalObservation, NetworkedGameEnv
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.metrics import (
    communication_cost,
    decentralization_gap,
    diagnostic_accuracy,
    normalized_return,
    recovery_gap,
    recovery_time,
    wrong_intervention_rate,
)
from regime_recovery.core.regimes import Regime
from regime_recovery.experiments.protocol import run_regime_recovery_protocol

SMOKE_TEST_DOMAIN = "smoke_test_only"


class SmokeTestDomain(NetworkedGameEnv):
    """Minimal domain for testing the shared regime-recovery spine.

    Formal object: small NetworkedGameEnv subclass with regimes
    rho=(z,G_int,G_comm), local observations, oracle observations, and shared
    metric outputs.

    Phase/domain: Step 0.13 smoke-test-only domain. This is not a final robotics,
    agentic workflow, or scheduling demonstration.

    Hidden-state access: non-oracle algorithms receive only local cue features.
    Oracle algorithms receive explicit oracle observations and full Regime only
    through the oracle update path.

    Verified dependencies: Steps 0.1-0.12 author/reviewer PASS.
    """

    def __init__(self) -> None:
        """Construct and reset the smoke-test domain shell."""

        super().__init__(agent_ids=("agent_0", "agent_1"), communication_radius=1)

    def adapt_algorithm(self, algorithm: BaseAlgorithm, phase: int, train_regime: Regime, seed: int) -> None:
        """Adapt one algorithm on the current train regime.

        Inputs: algorithm, phase, train regime, and seed.
        Outputs: none.
        Side effects: calls algorithm.update with local or oracle observation.
        Hidden-state access: only oracle algorithms receive hidden z/full Regime.
        """

        self.reset(train_regime, _graphs_for_regime(train_regime))
        reward = float(phase + seed)
        if algorithm.is_oracle:
            observation = self.build_oracle_observation("agent_0", features={"z": train_regime.identifier})
            algorithm.update(observation, reward=reward, regime=train_regime)
        else:
            observation = self.build_local_observation("agent_0", features={"local_cue": _local_cue_for_regime(train_regime)})
            algorithm.update(observation, reward=reward)

    def evaluate_algorithm(self, algorithm: BaseAlgorithm, phase: int, train_regime: Regime, eval_regime: Regime, seed: int) -> Mapping[str, float | None]:
        """Evaluate one algorithm/regime pair with shared metrics.

        Inputs: algorithm, phase, train regime, eval regime, and seed.
        Outputs: mapping containing every shared metric key.
        Side effects: resets environment to eval regime.
        Hidden-state access: oracle algorithms receive explicit oracle
        observations; local algorithms receive only local features.
        """

        self.reset(eval_regime, _graphs_for_regime(eval_regime))
        raw_return, correct = _raw_return_for_algorithm(algorithm, eval_regime)
        norm = normalized_return(raw_return, random_value=0.0, oracle_value=1.0)
        dec_gap = None if algorithm.is_oracle else decentralization_gap(1.0, norm)
        is_return_to_current_regime = phase >= 2 and eval_regime == train_regime
        rec_gap = recovery_gap(1.0 if algorithm.is_oracle else 0.8, norm) if is_return_to_current_regime else None
        rec_time = None
        wrong_count = 0 if correct else 1
        diagnostic_correct = 5 if algorithm.is_oracle else (4 if correct else 2)
        return {
            "normalized_return": norm,
            "recovery_gap": rec_gap,
            "recovery_time": None if rec_time is None else float(rec_time),
            "communication_cost": communication_cost([]),
            "decentralization_gap": dec_gap,
            "wrong_intervention_rate": wrong_intervention_rate(wrong_count, 5),
            "diagnostic_accuracy": diagnostic_accuracy(diagnostic_correct, 5),
        }

    def step(self, actions, messages=()):
        """Advance one smoke-test step.

        Inputs: action mapping and optional messages.
        Outputs: deterministic smoke-test step summary.
        Side effects: increments time.
        Hidden-state access: none.
        """

        routed = self.route_messages(messages)
        self._advance_time()
        return {"t": self.t, "delivered": routed, "actions": tuple(sorted(actions))}

    def evaluate(self, policy, regime: Regime):
        """Return a minimal smoke-test evaluation summary.

        Inputs: unused policy object and regime.
        Outputs: mapping with domain label and regime identifier.
        Side effects: none.
        Hidden-state access: full regime is used only for environment/evaluation
        setup in this smoke-test method.
        """

        return {"domain": SMOKE_TEST_DOMAIN, "regime": regime.identifier}


def smoke_test_schedules() -> tuple[Mapping[str, object], ...]:
    """Return domain-owned smoke-test regime sequences.

    These are simple rho_A -> rho_B -> rho_A sequences used only by the smoke
    domain. They are intentionally not a core harness abstraction: future
    domains own their regime-change processes.
    """

    rho_a = Regime(z="z_a", g_int="int_a", g_comm="comm_a")
    return (
        _smoke_schedule("mode_shift_only", rho_a, Regime(z="z_b", g_int=rho_a.g_int, g_comm=rho_a.g_comm)),
        _smoke_schedule("interaction_graph_shift_only", rho_a, Regime(z=rho_a.z, g_int="int_b", g_comm=rho_a.g_comm)),
        _smoke_schedule("communication_graph_shift_only", rho_a, Regime(z=rho_a.z, g_int=rho_a.g_int, g_comm="comm_b")),
        _smoke_schedule("coupled_shift", rho_a, Regime(z="z_b", g_int="int_b", g_comm="comm_b")),
    )


def _smoke_schedule(schedule_type: str, rho_a: Regime, rho_b: Regime) -> Mapping[str, object]:
    """Create a smoke-test schedule mapping with local validation."""

    expected = {
        "mode_shift_only": (True, False, False),
        "interaction_graph_shift_only": (False, True, False),
        "communication_graph_shift_only": (False, False, True),
        "coupled_shift": (True, True, True),
    }
    changed = (rho_a.z != rho_b.z, rho_a.g_int != rho_b.g_int, rho_a.g_comm != rho_b.g_comm)
    if expected[schedule_type] != changed:
        raise ValueError(f"invalid smoke-test schedule pattern: {schedule_type}")
    return {"schedule_type": schedule_type, "regimes": (rho_a, rho_b, rho_a)}


def smoke_test_algorithms() -> tuple[BaseAlgorithm, ...]:
    """Return minimal local/static/oracle smoke-test algorithms."""

    return (
        StaticBaseline({"choice": "low"}),
        LocalAdaptiveBaseline("local_cue", 1.0, {"choice": "low"}, {"choice": "high"}),
        OracleBaseline(
            {
                "z=z_a|g_int=int_a|g_comm=comm_a": {"choice": "low"},
                "z=z_b|g_int=int_a|g_comm=comm_a": {"choice": "high"},
                "z=z_a|g_int=int_b|g_comm=comm_a": {"choice": "high"},
                "z=z_a|g_int=int_a|g_comm=comm_b": {"choice": "high"},
                "z=z_b|g_int=int_b|g_comm=comm_b": {"choice": "high"},
            }
        ),
    )


def run_smoke_test_protocol() -> Mapping[str, tuple[EvaluationRecord, ...]]:
    """Run all four smoke-test schedules through the shared protocol.

    The legacy smoke_test is EXPLICITLY non-evidence (Req 14). It is a plumbing
    check for the common protocol/runner only, is not registered as an evidence
    domain, and MUST NOT write the common evidence bundle (metrics.csv + six
    plots + manifest). It therefore takes no output directory and writes nothing
    to the evidence layout. It returns in-memory records for unit assertions.

    Outputs: mapping schedule_type -> EvaluationRecord rows.
    Side effects: none.
    Hidden-state access: hidden regimes are used only inside SmokeTestDomain and
    oracle paths; local algorithms receive local observations only.
    """

    results: dict[str, tuple[EvaluationRecord, ...]] = {}
    for schedule in smoke_test_schedules():
        schedule_type = str(schedule["schedule_type"])
        regimes = schedule["regimes"]
        domain = SmokeTestDomain()
        records = _fill_smoke_recovery_time(
            run_regime_recovery_protocol(
                run_id=f"smoke_{schedule_type}",
                domain=SMOKE_TEST_DOMAIN,
                schedule_type=schedule_type,
                regimes=regimes,
                algorithms=smoke_test_algorithms(),
                seeds=(0, 1, 2),
                adapt=domain.adapt_algorithm,
                evaluate=domain.evaluate_algorithm,
            )
        )
        results[schedule_type] = records
    return results


def _fill_smoke_recovery_time(records: tuple[EvaluationRecord, ...]) -> tuple[EvaluationRecord, ...]:
    """Fill recovery_time from actual phase-level record traces.

    Recovery time is meaningful only on the return-to-current-regime cell in the
    simple smoke sequences. This helper computes it from the observed normalized
    returns for the same algorithm/seed/eval_regime across phases.
    """

    filled: list[EvaluationRecord] = []
    for record in records:
        if record.phase >= 2 and record.eval_regime == record.train_regime:
            trace = [
                candidate.normalized_return
                for candidate in records
                if candidate.algorithm == record.algorithm
                and candidate.seed == record.seed
                and candidate.eval_regime == record.eval_regime
                and candidate.phase >= record.phase
                and candidate.normalized_return is not None
            ]
            rec_time = recovery_time(trace, threshold=0.6)
            values = {field: getattr(record, field) for field in EvaluationRecord.field_names()}
            values["recovery_time"] = None if rec_time is None else float(rec_time)
            filled.append(EvaluationRecord(**values))
        else:
            filled.append(record)
    return tuple(filled)


def run_random_change_tasks(num_tasks: int = 10, seed: int = 0, output_dir: str | Path | None = None) -> tuple[Mapping[str, object], ...]:
    """Run a random sequence of single-change toy tasks.

    Inputs: number of tasks, deterministic seed, and optional output directory.
    Outputs: tuple of task result rows.
    Side effects: optionally writes ``random_change_tasks.csv`` and
    ``random_change_tasks.png``.
    Hidden-state access: local algorithms receive only local cues; oracle uses
    explicit oracle observations.
    """

    return _run_random_single_change_tasks(
        change_types=("mode", "interaction_graph", "communication_graph"),
        num_tasks=num_tasks,
        seed=seed,
        output_dir=output_dir,
        output_stem="random_change_tasks",
    )


def run_random_graph_comm_tasks(num_tasks: int = 10, seed: int = 0, output_dir: str | Path | None = None) -> tuple[Mapping[str, object], ...]:
    """Run random interaction-graph or communication-graph changes only.

    Inputs: number of tasks, deterministic seed, and optional output directory.
    Outputs: tuple of task result rows.
    Side effects: optionally writes ``random_graph_comm_tasks.csv`` and
    ``random_graph_comm_tasks.png``.
    Hidden-state access: no hidden-mode changes are introduced; local algorithms
    receive only graph/communication local cues.
    """

    return _run_random_single_change_tasks(
        change_types=("interaction_graph", "communication_graph"),
        num_tasks=num_tasks,
        seed=seed,
        output_dir=output_dir,
        output_stem="random_graph_comm_tasks",
    )


def _run_random_single_change_tasks(
    *,
    change_types: tuple[str, ...],
    num_tasks: int,
    seed: int,
    output_dir: str | Path | None,
    output_stem: str,
) -> tuple[Mapping[str, object], ...]:
    """Shared implementation for random single-change smoke tasks."""

    if type(num_tasks) is not int or num_tasks <= 0:
        raise ValueError("num_tasks must be a positive int.")
    if type(seed) is not int:
        raise ValueError("seed must be an int.")
    rng = Random(seed)
    base = Regime(z="z_a", g_int="int_a", g_comm="comm_a")
    rows: list[Mapping[str, object]] = []
    for task_index in range(num_tasks):
        change_type = rng.choice(change_types)
        regime = _single_change_regime(base, change_type)
        for algorithm in smoke_test_algorithms():
            domain = SmokeTestDomain()
            domain.adapt_algorithm(algorithm, phase=task_index, train_regime=regime, seed=seed)
            metrics = domain.evaluate_algorithm(algorithm, phase=task_index, train_regime=regime, eval_regime=regime, seed=seed)
            rows.append(
                {
                    "task_index": task_index,
                    "change_type": change_type,
                    "regime": regime.identifier,
                    "algorithm": algorithm.name,
                    "normalized_return": metrics["normalized_return"],
                    "wrong_intervention_rate": metrics["wrong_intervention_rate"],
                    "diagnostic_accuracy": metrics["diagnostic_accuracy"],
                }
            )
    if output_dir is not None:
        _write_random_change_outputs(rows, Path(output_dir), output_stem=output_stem)
    return tuple(rows)


def _single_change_regime(base: Regime, change_type: str) -> Regime:
    """Create a regime with exactly one component changed from base."""

    if change_type == "mode":
        return Regime(z="z_b", g_int=base.g_int, g_comm=base.g_comm)
    if change_type == "interaction_graph":
        return Regime(z=base.z, g_int="int_b", g_comm=base.g_comm)
    if change_type == "communication_graph":
        return Regime(z=base.z, g_int=base.g_int, g_comm="comm_b")
    raise ValueError(f"unknown change_type: {change_type}")


def _write_random_change_outputs(rows: list[Mapping[str, object]], output_dir: Path, *, output_stem: str) -> None:
    """Write CSV and diagnostic plot for random-change tasks."""

    import csv
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{output_stem}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    algorithms = tuple(sorted({str(row["algorithm"]) for row in rows}))
    task_indices = tuple(sorted({int(row["task_index"]) for row in rows}))
    fig, ax = plt.subplots(figsize=(10, 4))
    for algorithm in algorithms:
        values = [
            float(next(row["normalized_return"] for row in rows if row["algorithm"] == algorithm and row["task_index"] == task_index))
            for task_index in task_indices
        ]
        ax.plot(task_indices, values, marker="o", label=algorithm)
    labels = [str(next(row["change_type"] for row in rows if row["task_index"] == task_index)) for task_index in task_indices]
    ax.set_xticks(task_indices, labels, rotation=25, ha="right")
    ax.set_xlabel("Random single-change task")
    ax.set_ylabel("Normalized Return")
    ax.set_title(f"smoke_test_only {output_stem}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png")
    plt.close(fig)


def _graphs_for_regime(regime: Regime) -> GraphBundle:
    """Create concrete smoke-test graphs for the active regime labels."""

    int_graphs = {
        "int_a": {"agent_0": ["agent_1"], "agent_1": ["agent_0"]},
        "int_b": {"agent_0": [], "agent_1": ["agent_0"]},
    }
    comm_graphs = {
        "comm_a": {"agent_0": ["agent_1"], "agent_1": ["agent_0"]},
        "comm_b": {"agent_0": [], "agent_1": ["agent_0"]},
    }
    if regime.g_int not in int_graphs:
        raise ValueError(f"unknown smoke-test interaction graph: {regime.g_int}")
    if regime.g_comm not in comm_graphs:
        raise ValueError(f"unknown smoke-test communication graph: {regime.g_comm}")
    return GraphBundle(g_int=int_graphs[regime.g_int], g_comm=comm_graphs[regime.g_comm])


def _raw_return_for_algorithm(algorithm: BaseAlgorithm, eval_regime: Regime) -> tuple[float, bool]:
    """Return action-derived smoke-test raw return and correctness flag.

    The toy target depends on the active regime. Local agents observe only a
    public local cue that changes for graph shifts, not the hidden mode z. Thus
    mode-only shifts are locally confounded while graph shifts are detectable by
    this toy cue.
    """

    if algorithm.is_oracle:
        observation = LocalObservation.for_oracle("agent_0", features={"z": eval_regime.identifier})
        action = algorithm.act(observation)
        correct = action.get("choice") == _target_choice_for_local(eval_regime)
        return (1.0 if correct else 0.2), correct
    observation = LocalObservation.for_agent("agent_0", features={"local_cue": _local_cue_for_regime(eval_regime)})
    action = algorithm.act(observation)
    correct = action.get("choice") == _target_choice_for_local(eval_regime)
    return (0.8 if correct else 0.2), correct


def _local_cue_for_regime(regime: Regime) -> float:
    """Return locally observable graph-shift cue without revealing hidden z."""

    if regime.g_int == "int_b" or regime.g_comm == "comm_b":
        return 1.0
    return 0.0


def _target_choice_for_local(regime: Regime) -> str:
    """Return toy action target induced by hidden mode/graph regime."""

    if regime.z == "z_b" or regime.g_int == "int_b" or regime.g_comm == "comm_b":
        return "high"
    return "low"

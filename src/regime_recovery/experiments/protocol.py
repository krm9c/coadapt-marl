"""Shared experiment protocol runner.

This module implements Step 0.11 from PROJECT_EXECUTION_PLAN.md. It runs a
domain-provided active-regime sequence over algorithms and seeds, evaluates on
regimes observed so far after every phase, and emits EvaluationRecord rows.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.regimes import Regime
from regime_recovery.core.trajectory import TrajectoryBatch

MetricMap = Mapping[str, float | None]
AdaptCallback = Callable[[BaseAlgorithm, int, Regime, int], None]
StepAdaptCallback = Callable[[BaseAlgorithm, int, int, Regime, int], None]
EvaluationCallback = Callable[[BaseAlgorithm, int, Regime, Regime, int], MetricMap]
StepEvaluationCallback = Callable[[BaseAlgorithm, int, int, Regime, Regime, int], MetricMap]
TrajectoryCallback = Callable[[BaseAlgorithm, int, int, Regime, int], TrajectoryBatch]

_REQUIRED_METRIC_KEYS = (
    "normalized_return",
    "recovery_gap",
    "recovery_time",
    "communication_cost",
    "decentralization_gap",
    "wrong_intervention_rate",
    "diagnostic_accuracy",
)


def run_regime_recovery_protocol(
    *,
    run_id: str,
    domain: str,
    schedule_type: str,
    regimes: Iterable[Regime],
    algorithms: Iterable[BaseAlgorithm],
    seeds: Iterable[int],
    adapt: AdaptCallback,
    evaluate: EvaluationCallback,
    evaluate_seen_regimes: bool = True,
    adaptation_steps: int = 1,
    adapt_step: StepAdaptCallback | None = None,
    evaluate_step: StepEvaluationCallback | None = None,
    collect_batch: TrajectoryCallback | None = None,
) -> tuple[EvaluationRecord, ...]:
    """Run a domain-owned regime sequence through the shared protocol.

    Formal object: this function implements the common adaptation/evaluation
    loop over a domain-provided sequence of active regimes.

    Phase/domain: shared runner. Domains own regime-change complexity; this
    runner owns algorithm, seed, phase, and EvaluationRecord schema loops.

    Hidden-state access: the runner passes full regimes to the evaluation
    callback for environment setup only. It does not construct non-oracle
    observations or expose regimes to algorithms directly.

    Verified dependencies: Steps 0.1-0.10 author/reviewer PASS.
    """

    _require_plain_string(run_id, "run_id")
    _require_plain_string(domain, "domain")
    _require_plain_string(schedule_type, "schedule_type")
    regime_tuple = tuple(regimes)
    _validate_regimes(regime_tuple)
    if type(adaptation_steps) is not int or adaptation_steps <= 0:
        raise ValueError("adaptation_steps must be a positive int.")
    algorithm_tuple = tuple(algorithms)
    seed_tuple = tuple(seeds)
    _validate_algorithms(algorithm_tuple)
    _validate_seeds(seed_tuple)

    records: list[EvaluationRecord] = []
    for seed in seed_tuple:
        for algorithm in algorithm_tuple:
            algorithm.reset()
            seen_eval_regimes: list[Regime] = []
            for phase, train_regime in enumerate(regime_tuple):
                if train_regime not in seen_eval_regimes:
                    seen_eval_regimes.append(train_regime)
                eval_regimes = tuple(seen_eval_regimes) if evaluate_seen_regimes else (train_regime,)
                if adapt_step is None and evaluate_step is None:
                    adapt(algorithm, phase, train_regime, seed)
                    step_indices = (0,)
                else:
                    step_indices = tuple(range(adaptation_steps))
                for step in step_indices:
                    if collect_batch is not None:
                        batch = collect_batch(algorithm, phase, step, train_regime, seed)
                        algorithm.update_batch(batch)
                    if adapt_step is not None:
                        adapt_step(algorithm, phase, step, train_regime, seed)
                    for eval_regime in eval_regimes:
                        metrics = (
                            evaluate_step(algorithm, phase, step, train_regime, eval_regime, seed)
                            if evaluate_step is not None
                            else evaluate(algorithm, phase, train_regime, eval_regime, seed)
                        )
                        _validate_metric_map(metrics)
                        records.append(
                            EvaluationRecord(
                                run_id=run_id,
                                seed=seed,
                                domain=domain,
                                algorithm=algorithm.name,
                                phase=phase,
                                event_step=step,
                                schedule_type=schedule_type,
                                train_regime=train_regime.identifier,
                                eval_regime=eval_regime.identifier,
                                normalized_return=metrics["normalized_return"],
                                recovery_gap=metrics["recovery_gap"],
                                recovery_time=metrics["recovery_time"],
                                communication_cost=metrics["communication_cost"],
                                decentralization_gap=metrics["decentralization_gap"],
                                wrong_intervention_rate=metrics["wrong_intervention_rate"],
                                diagnostic_accuracy=metrics["diagnostic_accuracy"],
                                communication_radius=metrics.get("communication_radius"),
                                adaptation_step=float(step),
                            )
                        )
    return tuple(records)


def _validate_regimes(regimes: tuple[Regime, ...]) -> None:
    """Validate domain-provided active regime sequence."""

    if not regimes:
        raise ValueError("at least one regime is required.")
    for regime in regimes:
        if not isinstance(regime, Regime):
            raise ValueError("regimes must contain Regime objects or documented Regime extensions.")


def _validate_algorithms(algorithms: tuple[BaseAlgorithm, ...]) -> None:
    """Validate algorithm list includes local and oracle baselines."""

    if not algorithms:
        raise ValueError("at least one algorithm is required.")
    for algorithm in algorithms:
        if not isinstance(algorithm, BaseAlgorithm):
            raise ValueError("algorithms must be BaseAlgorithm instances.")
    if not any(not algorithm.is_oracle for algorithm in algorithms):
        raise ValueError("at least one local/non-oracle algorithm is required.")
    if not any(algorithm.is_oracle for algorithm in algorithms):
        raise ValueError("at least one oracle algorithm is required.")


def _validate_seeds(seeds: tuple[int, ...]) -> None:
    """Validate deterministic seed list."""

    if not seeds:
        raise ValueError("at least one seed is required.")
    for seed in seeds:
        if type(seed) is not int:
            raise ValueError("seeds must be ints.")


def _validate_metric_map(metrics: MetricMap) -> None:
    """Validate evaluator returned every shared metric key."""

    missing = [key for key in _REQUIRED_METRIC_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"evaluation metrics missing required keys: {missing}")


def _require_plain_string(value: str, name: str) -> None:
    """Validate exact non-empty strings for runner identifiers."""

    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty plain string.")

"""Tests for Step 0.11 shared experiment protocol runner."""

from typing import Mapping

import pytest

from regime_recovery.algorithms.local_adaptive import LocalAdaptiveBaseline
from regime_recovery.algorithms.oracle import OracleBaseline
from regime_recovery.algorithms.static import StaticBaseline
from regime_recovery.core.regimes import Regime
from regime_recovery.experiments.protocol import run_regime_recovery_protocol


class ExtendedRegime(Regime):
    """Documented Regime extension used to verify runner extensibility."""


def make_regimes() -> tuple[Regime, Regime, Regime]:
    """Create a domain-owned coupled shift sequence for protocol tests."""

    rho_a = Regime(z="z_a", g_int="int_a", g_comm="comm_a")
    rho_b = Regime(z="z_b", g_int="int_b", g_comm="comm_b")
    return (rho_a, rho_b, rho_a)


def make_algorithms() -> tuple[StaticBaseline, OracleBaseline]:
    """Create one local and one oracle algorithm for protocol tests."""

    return (
        StaticBaseline({"action": "local"}),
        OracleBaseline({"z_a": {"action": "oracle_a"}, "z_b": {"action": "oracle_b"}}),
    )


def adapt(algorithm, phase: int, train_regime: Regime, seed: int) -> None:
    """No-op adaptation callback for protocol tests that do not inspect state."""


def evaluator(algorithm, phase: int, train_regime: Regime, eval_regime: Regime, seed: int) -> Mapping[str, float | None]:
    """Deterministic metric callback for protocol tests."""

    base = 1.0 if algorithm.is_oracle else 0.5
    return {
        "normalized_return": base,
        "recovery_gap": None if phase == 0 else 1.0 - base,
        "recovery_time": None if phase == 0 else float(phase),
        "communication_cost": 0.0,
        "decentralization_gap": None if algorithm.is_oracle else 0.5,
        "wrong_intervention_rate": 0.0,
        "diagnostic_accuracy": 1.0 if algorithm.is_oracle else 0.5,
    }


def test_protocol_emits_phase_by_seen_eval_regime_matrix() -> None:
    """Runner evaluates each phase on regimes observed so far."""

    records = run_regime_recovery_protocol(
        run_id="run",
        domain="smoke_test_only",
        schedule_type="coupled_shift",
        regimes=make_regimes(),
        algorithms=make_algorithms(),
        seeds=(0,),
        adapt=adapt,
        evaluate=evaluator,
    )

    # Phase 0 evaluates A; phase 1 evaluates A,B; phase 2 evaluates A,B.
    assert len(records) == 10
    assert [record.phase for record in records].count(0) == 2
    assert [record.phase for record in records].count(1) == 4
    assert [record.phase for record in records].count(2) == 4
    assert {record.algorithm for record in records} == {"StaticBaseline", "CentralizedOracle"}
    assert {record.schedule_type for record in records} == {"coupled_shift"}


def test_protocol_accepts_documented_regime_extensions() -> None:
    """Domain-owned processes may pass Regime extensions preserving rho semantics."""

    rho_a = ExtendedRegime(z="z_a", g_int="int_a", g_comm="comm_a")
    rho_b = ExtendedRegime(z="z_b", g_int="int_b", g_comm="comm_b")
    records = run_regime_recovery_protocol(
        run_id="run",
        domain="robotics",
        schedule_type="extended_sequence",
        regimes=(rho_a, rho_b, rho_a),
        algorithms=make_algorithms(),
        seeds=(0,),
        adapt=adapt,
        evaluate=evaluator,
    )

    assert records[0].train_regime == rho_a.identifier


def test_protocol_can_evaluate_current_regime_only_for_dynamic_processes() -> None:
    """Dynamic processes may opt out of prior-regime evaluation matrix rows."""

    records = run_regime_recovery_protocol(
        run_id="run",
        domain="consensus_toy",
        schedule_type="dynamic",
        regimes=make_regimes(),
        algorithms=make_algorithms(),
        seeds=(0,),
        adapt=adapt,
        evaluate=evaluator,
        evaluate_seen_regimes=False,
    )

    assert len(records) == 6
    assert all(record.train_regime == record.eval_regime for record in records)


def test_protocol_records_common_schema_fields() -> None:
    """Runner emits EvaluationRecord rows with common fields populated."""

    record = run_regime_recovery_protocol(
        run_id="run",
        domain="agentic_workflow",
        schedule_type="coupled_shift",
        regimes=make_regimes(),
        algorithms=make_algorithms(),
        seeds=(3,),
        adapt=adapt,
        evaluate=evaluator,
    )[0]
    row = record.to_row()

    assert row["run_id"] == "run"
    assert row["seed"] == "3"
    assert row["domain"] == "agentic_workflow"
    assert row["train_regime"].startswith("z=z_a")
    assert row["eval_regime"].startswith("z=z_a")


def test_protocol_adapts_once_per_phase_before_evaluation() -> None:
    """Runner calls adapt sequentially before evaluating seen regimes."""

    events: list[tuple[str, int, str]] = []

    def recording_adapt(algorithm, phase: int, train_regime: Regime, seed: int) -> None:
        events.append(("adapt", phase, train_regime.identifier))

    def recording_eval(algorithm, phase: int, train_regime: Regime, eval_regime: Regime, seed: int) -> Mapping[str, float | None]:
        events.append(("eval", phase, eval_regime.identifier))
        return evaluator(algorithm, phase, train_regime, eval_regime, seed)

    run_regime_recovery_protocol(
        run_id="run",
        domain="robotics",
        schedule_type="coupled_shift",
        regimes=make_regimes(),
        algorithms=make_algorithms(),
        seeds=(0,),
        adapt=recording_adapt,
        evaluate=recording_eval,
    )

    assert events[0][0] == "adapt"
    assert events[1][0] == "eval"
    assert [event for event in events if event[0] == "adapt"] == [
        ("adapt", 0, make_regimes()[0].identifier),
        ("adapt", 1, make_regimes()[1].identifier),
        ("adapt", 2, make_regimes()[2].identifier),
        ("adapt", 0, make_regimes()[0].identifier),
        ("adapt", 1, make_regimes()[1].identifier),
        ("adapt", 2, make_regimes()[2].identifier),
    ]


def test_protocol_calls_reset_before_each_algorithm_seed() -> None:
    """Runner invokes algorithm.reset for each phase/seed/algorithm cell."""

    class CountingStatic(StaticBaseline):
        """Static baseline that counts reset calls."""

        def __init__(self) -> None:
            super().__init__({"action": "local"}, name="CountingStatic")
            self.reset_count = 0

        def reset(self) -> None:
            self.reset_count += 1

    local = CountingStatic()
    oracle = OracleBaseline({"z_a": {"action": "oracle_a"}, "z_b": {"action": "oracle_b"}})

    run_regime_recovery_protocol(
        run_id="run",
        domain="robotics",
        schedule_type="coupled_shift",
        regimes=make_regimes(),
        algorithms=(local, oracle),
        seeds=(0, 1),
        adapt=adapt,
        evaluate=evaluator,
    )

    assert local.reset_count == 2


def test_protocol_requires_local_and_oracle_algorithms() -> None:
    """Runner enforces local baseline and oracle upper-bound presence."""

    local = StaticBaseline({"action": "local"})
    oracle = OracleBaseline({"z_a": {"action": "oracle"}})

    with pytest.raises(ValueError, match="oracle"):
        run_regime_recovery_protocol(
            run_id="run",
            domain="robotics",
            schedule_type="coupled_shift",
            regimes=make_regimes(),
            algorithms=(local,),
            seeds=(0,),
            adapt=adapt,
            evaluate=evaluator,
        )
    with pytest.raises(ValueError, match="local"):
        run_regime_recovery_protocol(
            run_id="run",
            domain="robotics",
            schedule_type="coupled_shift",
            regimes=make_regimes(),
            algorithms=(oracle,),
            seeds=(0,),
            adapt=adapt,
            evaluate=evaluator,
        )


def test_protocol_rejects_missing_metric_keys() -> None:
    """Evaluator must return all shared metric fields."""

    def incomplete_evaluator(*args) -> Mapping[str, float | None]:
        return {"normalized_return": 1.0}

    with pytest.raises(ValueError, match="missing"):
        run_regime_recovery_protocol(
            run_id="run",
            domain="robotics",
            schedule_type="coupled_shift",
            regimes=make_regimes(),
            algorithms=make_algorithms(),
            seeds=(0,),
            adapt=adapt,
            evaluate=incomplete_evaluator,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"run_id": ""}, "run_id"),
        ({"domain": ""}, "domain"),
        ({"regimes": (object(),)}, "regimes"),
        ({"schedule_type": ""}, "schedule_type"),
        ({"algorithms": ()}, "algorithm"),
        ({"seeds": ()}, "seed"),
        ({"seeds": (True,)}, "seeds"),
    ],
)
def test_protocol_rejects_invalid_inputs(kwargs: dict[str, object], message: str) -> None:
    """Runner validates identity, schedule, algorithms, and seeds."""

    params = {
        "run_id": "run",
        "domain": "robotics",
        "schedule_type": "coupled_shift",
        "regimes": make_regimes(),
        "algorithms": make_algorithms(),
        "seeds": (0,),
        "adapt": adapt,
        "evaluate": evaluator,
    }
    params.update(kwargs)

    with pytest.raises(ValueError, match=message):
        run_regime_recovery_protocol(**params)

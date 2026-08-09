"""Tests for Step 0.13 smoke-test-only domain."""

from pathlib import Path

from typing import Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.algorithms.oracle import OracleBaseline
from regime_recovery.core.regimes import Regime
from regime_recovery.domains.smoke_test import SMOKE_TEST_DOMAIN, SmokeTestDomain, _graphs_for_regime, run_random_change_tasks, run_smoke_test_protocol, smoke_test_schedules


def test_smoke_test_runs_all_four_required_schedules() -> None:
    """Smoke-test domain covers all required schedule types."""

    results = run_smoke_test_protocol()

    assert set(results) == {
        "mode_shift_only",
        "interaction_graph_shift_only",
        "communication_graph_shift_only",
        "coupled_shift",
    }
    assert all(records for records in results.values())


def test_smoke_test_domain_owned_graphs_change_with_regime_labels() -> None:
    """Smoke-test graph labels map to concrete G_int/G_comm changes."""

    rho_a = Regime(z="z_a", g_int="int_a", g_comm="comm_a")
    int_shift = Regime(z="z_a", g_int="int_b", g_comm="comm_a")
    comm_shift = Regime(z="z_a", g_int="int_a", g_comm="comm_b")

    base_graphs = _graphs_for_regime(rho_a)
    int_graphs = _graphs_for_regime(int_shift)
    comm_graphs = _graphs_for_regime(comm_shift)

    assert base_graphs.int_neighbors("agent_0") != int_graphs.int_neighbors("agent_0")
    assert base_graphs.comm_neighbors("agent_0") == int_graphs.comm_neighbors("agent_0")
    assert base_graphs.int_neighbors("agent_0") == comm_graphs.int_neighbors("agent_0")
    assert base_graphs.comm_neighbors("agent_0") != comm_graphs.comm_neighbors("agent_0")

    env = SmokeTestDomain()
    env.reset(comm_shift, comm_graphs)
    assert env.router is not None
    assert env.router.can_deliver("agent_0", "agent_1") is False
    assert env.router.can_deliver("agent_1", "agent_0") is True


def test_smoke_test_records_are_labeled_smoke_test_only() -> None:
    """Smoke-test outputs are explicitly excluded from final evidence."""

    results = run_smoke_test_protocol()

    for records in results.values():
        assert all(type(record) is EvaluationRecord for record in records)
        assert {record.domain for record in records} == {SMOKE_TEST_DOMAIN}


def test_smoke_test_protocol_emits_expected_matrix_shape() -> None:
    """Each schedule emits phase/eval matrix for 3 algorithms and 3 seeds."""

    records = run_smoke_test_protocol()["coupled_shift"]

    assert len(records) == 45
    assert {record.phase for record in records} == {0, 1, 2}
    assert {record.algorithm for record in records} == {"StaticBaseline", "LocalAdaptiveBaseline", "CentralizedOracle"}
    assert {record.seed for record in records} == {0, 1, 2}


def test_smoke_test_metrics_compute_and_oracle_upper_bounds_local() -> None:
    """Smoke-test metrics show oracle rows above local rows structurally."""

    records = run_smoke_test_protocol()["mode_shift_only"]
    oracle_returns = [record.normalized_return for record in records if record.algorithm == "CentralizedOracle"]
    local_returns = [record.normalized_return for record in records if record.algorithm != "CentralizedOracle"]

    assert min(oracle_returns) == 1.0
    assert max(local_returns) < min(oracle_returns)
    assert all(record.communication_cost == 0.0 for record in records)


def test_smoke_test_non_oracle_observations_do_not_expose_hidden_mode() -> None:
    """Direct smoke-test adaptation preserves local information constraints."""

    class RecordingLocal(BaseAlgorithm):
        """Local algorithm that records the observation passed during adapt."""

        def __init__(self) -> None:
            super().__init__("RecordingLocal")
            self.last_observation = None

        def _act(self, observation: LocalObservation) -> Mapping[str, str]:
            return {"choice": "record"}

        def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
            self.last_observation = observation

    domain = SmokeTestDomain()
    algorithm = RecordingLocal()
    schedule = smoke_test_schedules()[0]
    regimes = schedule["regimes"]

    domain.adapt_algorithm(algorithm, phase=1, train_regime=regimes[1], seed=0)

    assert algorithm.last_observation is not None
    assert algorithm.last_observation.is_oracle is False
    assert "z" not in algorithm.last_observation.features
    assert domain.evaluate(policy="unused", regime=regimes[0])["domain"] == SMOKE_TEST_DOMAIN


def test_smoke_test_oracle_score_depends_on_returned_action() -> None:
    """A wrong oracle action mapping cannot receive perfect reward."""

    domain = SmokeTestDomain()
    regime = Regime(z="z_a", g_int="int_a", g_comm="comm_a")
    wrong_oracle = OracleBaseline({regime.identifier: {"choice": "wrong"}})
    metrics = domain.evaluate_algorithm(wrong_oracle, phase=0, train_regime=regime, eval_regime=regime, seed=0)

    assert metrics["normalized_return"] == 0.2
    assert metrics["wrong_intervention_rate"] == 0.2


def test_random_change_tasks_generate_ten_single_change_tasks() -> None:
    """Random task generator creates one of three single-change types per task."""

    rows = run_random_change_tasks(num_tasks=10, seed=3)

    assert len(rows) == 30
    assert {row["task_index"] for row in rows} == set(range(10))
    assert {row["change_type"] for row in rows}.issubset({"mode", "interaction_graph", "communication_graph"})
    for row in rows:
        regime = str(row["regime"])
        changed = ["z=z_b" in regime, "g_int=int_b" in regime, "g_comm=comm_b" in regime]
        assert sum(changed) == 1


def test_random_change_tasks_expected_algorithm_pattern() -> None:
    """Mode changes hurt local adaptive; graph changes are locally cued."""

    rows = run_random_change_tasks(num_tasks=10, seed=3)
    for task_index in range(10):
        task_rows = [row for row in rows if row["task_index"] == task_index]
        change_type = task_rows[0]["change_type"]
        by_algorithm = {row["algorithm"]: row["normalized_return"] for row in task_rows}
        assert by_algorithm["CentralizedOracle"] == 1.0
        assert by_algorithm["StaticBaseline"] == 0.2
        if change_type == "mode":
            assert by_algorithm["LocalAdaptiveBaseline"] == 0.2
        else:
            assert by_algorithm["LocalAdaptiveBaseline"] == 0.8


def test_random_change_tasks_write_csv_and_plot(tmp_path: Path) -> None:
    """Random task outputs are written for human verification."""

    run_random_change_tasks(num_tasks=10, seed=3, output_dir=tmp_path)

    assert (tmp_path / "random_change_tasks.csv").exists()
    assert (tmp_path / "random_change_tasks.png").exists()
    assert (tmp_path / "random_change_tasks.png").stat().st_size > 0


def test_smoke_test_is_non_evidence_and_writes_no_bundle() -> None:
    """Legacy smoke_test is non-evidence (Req 14): no output dir, no evidence bundle.

    It returns in-memory records (with real recovery_time values) for plumbing
    assertions but cannot write metrics.csv/plots to the evidence layout.
    """

    import inspect

    assert "output_dir" not in inspect.signature(run_smoke_test_protocol).parameters
    results = run_smoke_test_protocol()
    # Records exist for every schedule and recovery_time is populated somewhere.
    all_records = [record for records in results.values() for record in records]
    assert all(record.domain == SMOKE_TEST_DOMAIN for record in all_records)
    assert any(record.recovery_time is not None for record in all_records)

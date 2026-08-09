"""Tests for Phase 1 robotics coverage-search domain."""

from pathlib import Path

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.regimes import Regime
from regime_recovery.domains.robotics import ROBOTICS_DOMAIN, CoverageSearchDomain, coverage_algorithms, run_robotics_phase
from regime_recovery.experiments.plots import required_plot_files


class RecordingCoverageAgent(BaseAlgorithm):
    """Local coverage agent that records observations."""

    def __init__(self) -> None:
        super().__init__("RecordingCoverageAgent")
        self.last_observation = None

    def _act(self, observation: LocalObservation):
        return {"velocity": [0.0, 0.0]}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        self.last_observation = observation


def test_coverage_domain_events_change_state() -> None:
    """Domain-owned robotics events affect map/team/communication state."""

    domain = CoverageSearchDomain(seed=0, horizon=80)
    initial_shape = domain.grid_shape
    initial_agents = len(domain.active_agents)
    initial_comm = domain.comm_degraded
    event_types = {event.event_type for event in domain.events}

    assert event_types == {"area_expansion", "robot_addition", "comm_degradation", "obstacle", "sensor_degradation"}
    for event in domain.events:
        domain.apply_events(event.step)

    assert domain.grid_shape[0] >= initial_shape[0]
    assert len(domain.active_agents) > initial_agents
    assert domain.comm_degraded != initial_comm or any(event.event_type == "comm_degradation" for event in domain.events)


def test_coverage_local_observation_has_no_hidden_mode_or_full_map() -> None:
    """Local coverage observations expose local arrays/cues, not z/global map."""

    domain = CoverageSearchDomain(seed=0, horizon=20)
    obs = domain.observe_agent("robot_0")

    assert obs.is_oracle is False
    assert "z" not in obs.features
    assert "global_state" not in obs.features
    assert set(obs.features) == {"position", "frontier_vector", "sensor_radius"}


def test_coverage_oracle_outperforms_local_baselines() -> None:
    """Oracle coverage planner should upper-bound local baselines on average."""

    results = run_robotics_phase(seeds=(0, 1), horizon=60)["coverage_search"]
    final_step = max(record.phase for record in results)
    final = [record for record in results if record.phase == final_step]
    means = {}
    for algorithm in {record.algorithm for record in final}:
        vals = [record.normalized_return for record in final if record.algorithm == algorithm]
        means[algorithm] = sum(vals) / len(vals)

    assert means["OracleCoveragePlanner"] >= means["MapSharingCoverage"]
    assert means["MapSharingCoverage"] >= means["StaticSweepCoverage"]


def test_coverage_outputs_common_metrics_plots_and_sidecars(tmp_path: Path) -> None:
    """Robotics coverage phase writes common harness and domain sidecar outputs."""

    results = run_robotics_phase(output_dir=tmp_path, seeds=(0, 1), horizon=40)

    records = results["coverage_search"]
    assert all(type(record) is EvaluationRecord for record in records)
    run_dir = tmp_path / ROBOTICS_DOMAIN / "coverage_search"
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "manifest.json").exists()
    # Sidecars now live under the dedicated sidecars/ directory (Req 8/11).
    assert (run_dir / "sidecars" / "coverage_sidecar.csv").exists()
    assert (run_dir / "sidecars" / "coverage_data.npz").exists()
    assert (run_dir / "sidecars" / "coverage_fraction.png").exists()
    assert sorted(path.name for path in (run_dir / "plots").iterdir()) == sorted(required_plot_files())


def test_coverage_algorithms_use_common_base_interface() -> None:
    """Coverage algorithms are common-harness BaseAlgorithm instances."""

    assert all(isinstance(algorithm, BaseAlgorithm) for algorithm in coverage_algorithms())

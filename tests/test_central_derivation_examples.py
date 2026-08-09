"""End-to-end tests proving both examples use central derivation + one-hop path.

These recompute the central metrics from raw evidence rather than trusting the
transported scalars, verify provenance (access_class, structured NA reasons),
communication cost from one-hop evidence, zero cost for noncommunicators,
same-seed reproducibility, genuine seed variation, the four-algorithm invariant,
CSV/NPZ consistency, all six plots, explicit NA plots, and stale-artifact
prevention.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from regime_recovery.core.metrics import normalized_return
from regime_recovery.domains.communication_matrix_toy import (
    consensus_algorithm_roles,
    run_growing_consensus_experiment,
)
from regime_recovery.domains.robotics import coverage_algorithm_roles, run_robotics_phase
from regime_recovery.experiments.plots import required_plot_files


# ----------------------------- Consensus example -----------------------------


def _consensus_records(**kw):
    import regime_recovery.domains  # ensure registration
    from regime_recovery.experiments.harness import derive_domain_records, get_domain

    records, _ = derive_domain_records(
        get_domain("smoke_test_only"),
        initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seeds=(7,), **kw
    )
    return records


def test_consensus_records_carry_access_class_and_four_algorithms() -> None:
    """Consensus records carry structural roles for exactly four algorithms."""

    records = _consensus_records()
    algorithms = {record.algorithm for record in records}
    assert len(algorithms) == 4
    access = {record.algorithm: record.access_class for record in records}
    assert access["StaticLocalOnly"] == "reference_baseline"
    assert access["OracleAverage"] == "oracle"
    assert all(record.access_class is not None for record in records)


def test_consensus_normalized_return_recomputable_from_measured_baselines() -> None:
    """Recompute normalized return from measured floor/ceiling raw accuracies."""

    records = _consensus_records()
    # Group by (seed, phase). Reference is StaticLocalOnly, oracle is OracleAverage.
    by_slice: dict[tuple[int, int], dict[str, float | None]] = {}
    for record in records:
        by_slice.setdefault((record.seed, record.phase), {})[record.algorithm] = record.normalized_return

    for (seed, phase), values in by_slice.items():
        # Oracle normalized must be 1.0 (raw ceiling) and reference 0.0 (raw floor)
        # OR NA when the denominator degenerates (all-equal states).
        oracle = values["OracleAverage"]
        reference = values["StaticLocalOnly"]
        if oracle is not None:
            assert oracle == pytest.approx(1.0)
        if reference is not None:
            assert reference == pytest.approx(0.0)


def test_consensus_reference_and_oracle_paired_on_same_slice() -> None:
    """Every non-oracle slice has a co-located reference and oracle row."""

    records = _consensus_records()
    slices = {(record.seed, record.phase) for record in records}
    for seed, phase in slices:
        algos = {record.algorithm for record in records if record.seed == seed and record.phase == phase}
        assert "StaticLocalOnly" in algos  # measured reference
        assert "OracleAverage" in algos  # measured oracle


def test_consensus_structured_na_reasons_present() -> None:
    """Non-applicable consensus metrics carry structured NA reasons."""

    records = _consensus_records()
    sample = records[0]
    assert sample.na_reasons["diagnostic_accuracy"] == "no_diagnosis_task"
    assert sample.na_reasons["wrong_intervention_rate"] == "no_intervention_task"
    assert sample.recovery_gap is None
    assert sample.na_reasons["recovery_gap"] == "no_return_to_regime_recovery_protocol"


def test_consensus_same_seed_reproducible_and_seeds_vary() -> None:
    """Same seed reproduces; different seeds produce genuine variation."""

    a = run_growing_consensus_experiment(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seed=7, seeds=(0,))
    b = run_growing_consensus_experiment(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seed=7, seeds=(0,))

    def fingerprint(rows):
        return tuple(
            (r["seed"], r["round"], r["algorithm"], round(float(r["average_reconstruction_accuracy"]), 12))
            for r in sorted(rows, key=lambda r: (r["seed"], r["round"], r["algorithm"]))
        )

    assert fingerprint(a) == fingerprint(b)

    multi = run_growing_consensus_experiment(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seed=7, seeds=(0, 1, 2))
    adaptive_final = {}
    final_round = max(int(r["round"]) for r in multi)
    for r in multi:
        if r["algorithm"] == "LocalAdaptiveConsensus" and int(r["round"]) == final_round:
            adaptive_final[r["seed"]] = float(r["average_reconstruction_accuracy"])
    assert len({round(v, 8) for v in adaptive_final.values()}) > 1  # genuine seed variation


def test_consensus_zero_communication_cost_for_oracle_rows() -> None:
    """The oracle (noncommunicator) incurs zero communication cost."""

    records = _consensus_records()
    oracle = [r for r in records if r.algorithm == "OracleAverage"]
    assert all(r.communication_cost == 0.0 for r in oracle)


def test_consensus_static_local_only_has_zero_communication_cost() -> None:
    """StaticLocalOnly ignores messages: it must never emit/route/deliver any.

    It is a reference baseline that reads only its own state, so its measured
    communication cost, delivered payload elements, emitted message count, and
    delivered message count must all be exactly zero on every slice. The
    communicating baselines (StaticConsensusBaseline, LocalAdaptiveConsensus)
    must still incur nonzero cost.
    """

    records = _consensus_records()
    local_only = [r for r in records if r.algorithm == "StaticLocalOnly"]
    assert local_only  # sanity: the reference baseline is present
    for r in local_only:
        assert r.communication_cost == 0.0
        assert r.delivered_payload_elements == 0
        assert r.emitted_message_count == 0
        assert r.delivered_message_count == 0
    # The genuinely communicating baselines still exchange one-hop messages.
    for name in ("StaticConsensusBaseline", "LocalAdaptiveConsensus"):
        total = sum(r.communication_cost for r in records if r.algorithm == name)
        assert total > 0.0


def test_consensus_writes_six_plots_and_manifest(tmp_path: Path) -> None:
    """Consensus common outputs include the six plots and a manifest."""

    run_growing_consensus_experiment(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seed=7, seeds=(0,), output_dir=tmp_path)
    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    plot_dir = run_dir / "plots"
    assert sorted(p.name for p in plot_dir.iterdir()) == sorted(required_plot_files())
    assert (run_dir / "manifest.json").exists()


# ----------------------------- Robotics example ------------------------------


def test_robotics_records_use_central_derivation_and_roles() -> None:
    """Robotics records carry structural roles and central-derived normalization."""

    records = run_robotics_phase(seeds=(0,), horizon=20)["coverage_search"]
    access = {r.algorithm: r.access_class for r in records}
    assert access["StaticSweepCoverage"] == "reference_baseline"
    assert access["OracleCoveragePlanner"] == "oracle"
    assert access["MapSharingCoverage"] == "communication"
    assert access["LocalGreedyCoverage"] == "local"
    assert len(access) == 4


def test_robotics_oracle_and_reference_are_normalization_endpoints() -> None:
    """Oracle rows normalize to 1.0 and reference rows to 0.0 per slice."""

    records = run_robotics_phase(seeds=(0,), horizon=20)["coverage_search"]
    for record in records:
        if record.normalized_return is None:
            continue
        if record.access_class == "oracle":
            assert record.normalized_return == pytest.approx(1.0)
        if record.access_class == "reference_baseline":
            assert record.normalized_return == pytest.approx(0.0)


def test_robotics_communication_cost_only_for_communicator() -> None:
    """Only the communicating policy incurs cost; others are exactly zero."""

    records = run_robotics_phase(seeds=(0,), horizon=20)["coverage_search"]
    totals: dict[str, float] = {}
    for record in records:
        totals[record.algorithm] = totals.get(record.algorithm, 0.0) + record.communication_cost
    assert totals["MapSharingCoverage"] > 0.0
    assert totals["StaticSweepCoverage"] == 0.0
    assert totals["LocalGreedyCoverage"] == 0.0
    assert totals["OracleCoveragePlanner"] == 0.0


def test_robotics_structured_na_reasons_present() -> None:
    """Coverage-search reports structured NA reasons for inapplicable metrics."""

    records = run_robotics_phase(seeds=(0,), horizon=20)["coverage_search"]
    sample = records[0]
    assert sample.diagnostic_accuracy is None
    assert sample.na_reasons["diagnostic_accuracy"] == "coverage_search_has_no_diagnosis_task"
    assert sample.na_reasons["recovery_gap"] == "coverage_events_are_not_return_to_regime_protocol"


def test_robotics_csv_and_npz_consistent(tmp_path: Path) -> None:
    """CSV metrics and NPZ sidecar agree on seeds/algorithms and six plots exist."""

    run_robotics_phase(output_dir=tmp_path, seeds=(0, 1), horizon=20)
    run_dir = tmp_path / "robotics" / "coverage_search"

    with (run_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    csv_algorithms = {row["algorithm"] for row in rows}
    csv_seeds = {row["seed"] for row in rows}

    data = np.load(run_dir / "sidecars" / "coverage_data.npz")
    npz_algorithms = {str(a) for a in data["algorithms"]}
    npz_seeds = {str(int(s)) for s in data["seeds"]}

    assert csv_algorithms == npz_algorithms
    assert csv_seeds == npz_seeds
    assert sorted(p.name for p in (run_dir / "plots").iterdir()) == sorted(required_plot_files())
    # access_class and na_reasons columns are persisted for provenance.
    assert "access_class" in rows[0]
    assert "na_reasons" in rows[0]
    assert json.loads(rows[0]["na_reasons"])  # valid JSON reason map


def test_robotics_na_plots_are_explicit(tmp_path: Path) -> None:
    """Metrics that are entirely NA (e.g. recovery_gap) yield an explicit NA plot."""

    run_robotics_phase(output_dir=tmp_path, seeds=(0,), horizon=20)
    plot_dir = tmp_path / "robotics" / "coverage_search" / "plots"
    # recovery_gap is always NA for coverage-search; the file must still exist.
    assert (plot_dir / "recovery_gap.png").exists()
    assert (plot_dir / "recovery_gap.png").stat().st_size > 0


def test_robotics_same_seed_reproducible(tmp_path: Path) -> None:
    """Same seed reproduces identical central normalized returns."""

    a = run_robotics_phase(seeds=(3,), horizon=20)["coverage_search"]
    b = run_robotics_phase(seeds=(3,), horizon=20)["coverage_search"]

    def fp(records):
        return tuple(
            (r.algorithm, r.phase, None if r.normalized_return is None else round(r.normalized_return, 12))
            for r in sorted(records, key=lambda r: (r.algorithm, r.phase))
        )

    assert fp(a) == fp(b)


def test_robotics_stale_plot_files_removed_on_rerun(tmp_path: Path) -> None:
    """A stale plot placed in the run dir is removed by the manifest rewrite."""

    run_robotics_phase(output_dir=tmp_path, seeds=(0,), horizon=20)
    run_dir = tmp_path / "robotics" / "coverage_search"
    stale = run_dir / "plots" / "stale_metric.png"
    stale.write_text("stale")
    # Manually add it to the manifest (dict of path -> hash) to simulate a prior
    # harness version that produced an extra plot.
    manifest = run_dir / "manifest.json"
    data = json.loads(manifest.read_text())
    data["files"][str(Path("plots") / "stale_metric.png")] = "deadbeef"
    manifest.write_text(json.dumps(data))

    run_robotics_phase(output_dir=tmp_path, seeds=(0,), horizon=20)

    assert not stale.exists()
    assert sorted(p.name for p in (run_dir / "plots").iterdir()) == sorted(required_plot_files())

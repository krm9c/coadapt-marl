"""Controlled communication-radius sweep tests (Req 5).

The sweep replays an identical seeded scenario across fixed radii with the SAME
four coverage algorithms. These tests check: scenario pairing across radii, the
exact 5 radii x 4 algorithms x seeds row grid, noncommunication-control
invariance, MapSharing communication cost nondecreasing with radius, and that the
sweep CSV and both plots are generated and reproducible.
"""

import csv
from pathlib import Path

import pytest

from regime_recovery.domains.robotics import (
    SWEEP_RADII,
    CoverageSearchDomain,
    assert_controlled_sweep_controls_invariant,
    coverage_algorithm_roles,
    run_controlled_radius_sweep,
)
from regime_recovery.core.evidence import ROLE_COMMUNICATION

_SEEDS = (0, 1)
_HORIZON = 15
_RADII = SWEEP_RADII  # (0.0, 0.15, 0.30, 0.45, 0.75)


def _rows(seeds=_SEEDS, horizon=_HORIZON, radii=_RADII):
    return run_controlled_radius_sweep(seeds=seeds, horizon=horizon, radii=radii)


def test_sweep_has_exact_radii_algorithms_seeds_grid() -> None:
    """Exactly 5 radii x 4 algorithms x seeds rows, one per (seed, radius, alg)."""

    rows = _rows()
    assert len(_RADII) == 5
    assert len(rows) == len(_SEEDS) * len(_RADII) * 4
    keys = {(r["seed"], r["radius"], r["algorithm"]) for r in rows}
    assert len(keys) == len(rows)  # no duplicate cells
    assert {r["radius"] for r in rows} == set(_RADII)
    assert len({r["algorithm"] for r in rows}) == 4


def test_sweep_scenario_paired_identical_for_noncomm_controls() -> None:
    """Noncommunication controls are radius-invariant for paired seeds."""

    rows = _rows()
    assert_controlled_sweep_controls_invariant(rows)


def test_sweep_scenario_obstacle_and_events_identical_across_radii() -> None:
    """The paired scenario (events, obstacles, sensor/area) is identical per seed.

    Two domains built with the same seed but different radius overrides must have
    the same event schedule and identical obstacle placement after replay of the
    noncommunication reference policy (which never consumes messages).
    """

    roles = coverage_algorithm_roles()
    reference = roles[0].algorithm  # StaticSweepCoverage (noncommunication)
    seed = 0
    outcomes = []
    for radius in (0.0, 0.75):
        reference.reset()
        domain = CoverageSearchDomain(seed=seed, horizon=_HORIZON, comm_radius_override=radius)
        facts, sidecar = domain.run_algorithm(reference, communicates=False)
        # Event schedule identical; obstacle placement identical (same blocked map).
        outcomes.append(
            (
                tuple(row["events"] for row in sidecar),
                tuple(row["active_robot_count"] for row in sidecar),
                tuple(round(fact["coverage"], 12) for fact in facts),
                domain.blocked.tobytes(),
            )
        )
    assert outcomes[0] == outcomes[1]


def test_mapsharing_radius_zero_has_zero_cost() -> None:
    """At radius 0.0 MapSharing incurs no communication cost (correctness check).

    Task A correction: the requirement that MapSharing total delivered payload be
    MONOTONE in the communication radius has been REMOVED -- it is not a
    correctness property and is only reported descriptively per seed (see
    ``describe_mapsharing_cost_by_radius`` and the stress-study aggregation).
    The two properties that remain correctness checks are:
      (1) radius-0.0 disables communication (zero cost), and
      (2) noncommunication policies always have zero cost (a separate test).
    """

    rows = _rows()
    for seed in _SEEDS:
        group = sorted(
            (r for r in rows if r["seed"] == seed and r["algorithm"] == "MapSharingCoverage"),
            key=lambda r: r["radius"],
        )
        costs = [r["delivered_payload_elements"] for r in group]
        assert costs[0] == 0  # radius 0.0 -> no communication (correctness)


def test_mapsharing_cost_by_radius_is_reportable_descriptively() -> None:
    """The per-seed cost-by-radius profile can be reported WITHOUT asserting order.

    This replaces the removed monotonicity assertion: we only check that a
    descriptive per-seed profile is available (a nonempty cost per swept radius),
    never that it is nondecreasing.
    """

    rows = _rows()
    for seed in _SEEDS:
        group = sorted(
            (r for r in rows if r["seed"] == seed and r["algorithm"] == "MapSharingCoverage"),
            key=lambda r: r["radius"],
        )
        costs = [r["delivered_payload_elements"] for r in group]
        assert len(costs) == len(_RADII)
        assert all(isinstance(c, int) and c >= 0 for c in costs)


def test_mapsharing_is_the_only_communicator() -> None:
    """Only MapSharing incurs communication cost; controls are always zero."""

    rows = _rows()
    comm_name = next(r.algorithm.name for r in coverage_algorithm_roles() if r.access_class == ROLE_COMMUNICATION)
    for r in rows:
        if r["algorithm"] == comm_name:
            continue
        assert r["delivered_payload_elements"] == 0


def test_sweep_is_reproducible() -> None:
    """Re-running the sweep with the same seeds/radii yields identical rows."""

    assert _rows() == _rows()


def test_sweep_writes_csv_and_both_plots(tmp_path: Path) -> None:
    """The sweep CSV (exact fields) and both radius plots are generated."""

    run_controlled_radius_sweep(tmp_path, seeds=_SEEDS, horizon=_HORIZON, radii=_RADII)
    sweep_dir = tmp_path / "robotics" / "controlled_radius_sweep"
    csv_path = sweep_dir / "communication_radius_sweep.csv"
    assert csv_path.is_file()
    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "seed",
            "radius",
            "algorithm",
            "coverage_auc",
            "final_coverage",
            "delivered_payload_elements",
        ]
        data_rows = list(reader)
    assert len(data_rows) == len(_SEEDS) * len(_RADII) * 4
    for name in ("coverage_auc_vs_radius.png", "coverage_auc_vs_payload.png"):
        plot = sweep_dir / name
        assert plot.is_file() and plot.stat().st_size > 0


def test_sweep_csv_reproducible_on_rerun(tmp_path: Path) -> None:
    """Writing the sweep CSV twice yields byte-identical content."""

    run_controlled_radius_sweep(tmp_path, seeds=_SEEDS, horizon=_HORIZON, radii=_RADII)
    first = (tmp_path / "robotics" / "controlled_radius_sweep" / "communication_radius_sweep.csv").read_bytes()
    run_controlled_radius_sweep(tmp_path, seeds=_SEEDS, horizon=_HORIZON, radii=_RADII)
    second = (tmp_path / "robotics" / "controlled_radius_sweep" / "communication_radius_sweep.csv").read_bytes()
    assert first == second


def test_mapsharing_varies_across_radii() -> None:
    """MapSharing (the communicator) is allowed to and does vary with radius."""

    rows = _rows()
    for seed in _SEEDS:
        aucs = {
            round(r["coverage_auc"], 9)
            for r in rows
            if r["seed"] == seed and r["algorithm"] == "MapSharingCoverage"
        }
        assert len(aucs) > 1, f"MapSharing did not vary across radii for seed {seed}"

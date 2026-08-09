"""Value-level sidecar validation tests (Req 2, Req 5 NA radius plot).

These check that the direct robotics/consensus CSV/NPZ validators pass on the
actual generated sidecars and REJECT value tampering after the manifest is
rehashed (so the value check, not the hash check, is what fires). They also
check that the random-event robotics common communication_radius.png is an
explicit NA plot with reason no_controlled_radius_sweep.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import regime_recovery.domains  # noqa: F401  (registry table)
from regime_recovery.experiments.harness import run_domain, validate_run

_ROBOTICS = dict(seeds=(0, 1), horizon=15)
_CONSENSUS = dict(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seeds=(0,))


def _rehash_manifest(run_dir: Path) -> None:
    """Recompute manifest hashes for hand-edited files (target the value check)."""

    manifest_path = run_dir / "manifest.json"
    data = json.loads(manifest_path.read_text())
    for rel in data["files"]:
        data["files"][rel] = hashlib.sha256((run_dir / rel).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True))


# ------------------------------- robotics ------------------------------------


def test_robotics_sidecars_pass_value_validation(tmp_path: Path) -> None:
    """The actual robotics sidecars pass the direct value-level validators."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    validate_run("robotics", tmp_path / "robotics" / "coverage_search")


def test_robotics_coverage_fraction_tamper_rejected(tmp_path: Path) -> None:
    """coverage_fraction != raw_return in the sidecar CSV is rejected."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    run_dir = tmp_path / "robotics" / "coverage_search"
    csv_path = run_dir / "sidecars" / "coverage_sidecar.csv"
    lines = csv_path.read_text().splitlines()
    header = lines[0].split(",")
    idx = header.index("coverage_fraction")
    parts = lines[1].split(",")
    parts[idx] = str(float(parts[idx]) + 0.5 + 1e-6)
    lines[1] = ",".join(parts)
    csv_path.write_text("\n".join(lines) + "\n")
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="coverage_fraction"):
        validate_run("robotics", run_dir)


def test_robotics_active_count_key_tamper_rejected(tmp_path: Path) -> None:
    """A sidecar row whose key no longer matches the records is rejected."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    run_dir = tmp_path / "robotics" / "coverage_search"
    csv_path = run_dir / "sidecars" / "coverage_sidecar.csv"
    lines = csv_path.read_text().splitlines()
    header = lines[0].split(",")
    step_idx = header.index("step")
    parts = lines[1].split(",")
    parts[step_idx] = "999999"  # key no longer present in the record set
    lines[1] = ",".join(parts)
    csv_path.write_text("\n".join(lines) + "\n")
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="keys do not match"):
        validate_run("robotics", run_dir)


def test_robotics_npz_coverage_tamper_rejected(tmp_path: Path) -> None:
    """A tampered NPZ coverage array no longer reproduces the sidecar rows."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    run_dir = tmp_path / "robotics" / "coverage_search"
    npz_path = run_dir / "sidecars" / "coverage_data.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["coverage"] = data["coverage"] + 0.25  # corrupt values
    np.savez(npz_path, **data)
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="coverage array"):
        validate_run("robotics", run_dir)


def test_robotics_npz_axis_tamper_rejected(tmp_path: Path) -> None:
    """A tampered NPZ seeds axis is rejected as not matching the sidecar."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    run_dir = tmp_path / "robotics" / "coverage_search"
    npz_path = run_dir / "sidecars" / "coverage_data.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["seeds"] = data["seeds"] + 77  # wrong seed axis
    np.savez(npz_path, **data)
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="seeds"):
        validate_run("robotics", run_dir)


def test_robotics_npz_active_count_tamper_rejected(tmp_path: Path) -> None:
    """A tampered NPZ active-agent array no longer matches the sidecar."""

    run_domain("robotics", tmp_path, **_ROBOTICS)
    run_dir = tmp_path / "robotics" / "coverage_search"
    npz_path = run_dir / "sidecars" / "coverage_data.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["active_robot_count"] = data["active_robot_count"] + 1
    np.savez(npz_path, **data)
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="active_robot_count"):
        validate_run("robotics", run_dir)


def test_robotics_random_event_radius_plot_is_explicit_na(tmp_path: Path) -> None:
    """Req 5: the common communication_radius.png is explicit NA for random events.

    The regime-confounded radii must NOT be plotted as a sweep. We assert the
    records carry the no_controlled_radius_sweep reason and the NA plot renders.
    """

    from regime_recovery.experiments.plots import _dominant_na_reason

    records, _ = run_domain("robotics", tmp_path, **_ROBOTICS)
    reason = _dominant_na_reason(records, "communication_radius")
    assert reason == "no_controlled_radius_sweep"
    plot = tmp_path / "robotics" / "coverage_search" / "plots" / "communication_radius.png"
    assert plot.is_file() and plot.stat().st_size > 0


# ------------------------------- consensus -----------------------------------


def test_consensus_sidecars_pass_value_validation(tmp_path: Path) -> None:
    """The actual consensus sidecars pass the direct value-level validators."""

    run_domain("smoke_test_only", tmp_path, **_CONSENSUS)
    validate_run("smoke_test_only", tmp_path / "smoke_test_only" / "growing_consensus")


def test_consensus_accuracy_tamper_rejected(tmp_path: Path) -> None:
    """average_reconstruction_accuracy != normalized_return is rejected."""

    run_domain("smoke_test_only", tmp_path, **_CONSENSUS)
    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    csv_path = run_dir / "sidecars" / "growing_consensus_tasks.csv"
    lines = csv_path.read_text().splitlines()
    header = lines[0].split(",")
    idx = header.index("average_reconstruction_accuracy")
    parts = lines[1].split(",")
    parts[idx] = str(float(parts[idx]) * 0.5 - 0.01)
    lines[1] = ",".join(parts)
    csv_path.write_text("\n".join(lines) + "\n")
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="accuracy"):
        validate_run("smoke_test_only", run_dir)


def test_consensus_npz_target_average_tamper_rejected(tmp_path: Path) -> None:
    """A tampered NPZ target_average no longer matches the CSV sidecar."""

    run_domain("smoke_test_only", tmp_path, **_CONSENSUS)
    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    npz_path = run_dir / "sidecars" / "growing_consensus_data.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["target_average"] = data["target_average"] + 0.3
    np.savez(npz_path, **data)
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="target_average"):
        validate_run("smoke_test_only", run_dir)


def test_consensus_npz_active_agents_tamper_rejected(tmp_path: Path) -> None:
    """A tampered NPZ active_agents no longer matches the CSV n_agents."""

    run_domain("smoke_test_only", tmp_path, **_CONSENSUS)
    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    npz_path = run_dir / "sidecars" / "growing_consensus_data.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["active_agents"] = data["active_agents"] + 1
    np.savez(npz_path, **data)
    _rehash_manifest(run_dir)
    with pytest.raises(ValueError, match="active_agents"):
        validate_run("smoke_test_only", run_dir)


def test_consensus_backward_compatible_clamp_is_noop_on_fingerprinted_run(tmp_path: Path) -> None:
    """The [0,1] accuracy clamp is a no-op here: accuracy == normalized_return.

    Every consensus normalized return on this run lies in [0, 1], so the
    backward-compatible clamp changes nothing and accuracy equals the raw
    normalized return exactly for every non-NA slice.
    """

    run_domain("smoke_test_only", tmp_path, **_CONSENSUS)
    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    with (run_dir / "metrics.csv").open() as handle:
        records = {(r["seed"], r["algorithm"], r["phase"]): r for r in csv.DictReader(handle)}
    with (run_dir / "sidecars" / "growing_consensus_tasks.csv").open() as handle:
        for s in csv.DictReader(handle):
            record = records[(s["seed"], s["algorithm"], s["round"])]
            if record["normalized_return"] == "NA":
                continue
            norm = float(record["normalized_return"])
            assert 0.0 <= norm <= 1.0
            assert float(s["average_reconstruction_accuracy"]) == pytest.approx(norm)

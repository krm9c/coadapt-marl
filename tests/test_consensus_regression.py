"""Backward-compatibility tests for the consensus harness experiment.

These tests lock the expected qualitative behavior of the growing consensus toy
so future refactors do not silently break the harness path or the scientific
sanity check.
"""

import hashlib
from pathlib import Path

import numpy as np

from regime_recovery.domains.communication_matrix_toy import run_growing_consensus_experiment


# Fingerprint of the full per-row consensus trajectory captured BEFORE the
# central-derivation / one-hop-router refactor. Locks that the refactor preserves
# the numerical trajectory exactly (bit-for-bit at 10 decimals).
_CONSENSUS_TRAJECTORY_SHA256 = "2e807b89cbe1c5bc6c33bcaf62055bf7c96b86e384bb6271a0ce18d90c20a601"


def test_consensus_trajectory_exact_regression_fingerprint() -> None:
    """The full consensus trajectory is unchanged by the harness correction."""

    rows = run_growing_consensus_experiment(
        initial_agents=3, final_agents=10, add_every=2, settle_rounds=2, seed=21, seeds=(0, 1, 2)
    )
    fingerprint = [
        (
            r["seed"],
            r["round"],
            r["algorithm"],
            round(float(r["average_reconstruction_accuracy"]), 10),
            round(float(r["mean_absolute_error"]), 10),
        )
        for r in sorted(rows, key=lambda r: (r["seed"], r["round"], r["algorithm"]))
    ]
    digest = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
    assert digest == _CONSENSUS_TRAJECTORY_SHA256


def test_growing_consensus_expected_fast_and_slow_results(tmp_path: Path) -> None:
    """Slow changes recover; fast changes lag; oracle stays perfect."""

    configs = {
        "slow_change": dict(initial_agents=3, final_agents=10, add_every=60, settle_rounds=60, seed=21, seeds=(0, 1, 2, 3, 4)),
        "fast_change": dict(initial_agents=3, final_agents=10, add_every=1, settle_rounds=3, seed=21, seeds=(0, 1, 2, 3, 4)),
    }
    summaries = {}
    for name, kwargs in configs.items():
        rows = run_growing_consensus_experiment(output_dir=tmp_path / name, **kwargs)
        final_round = max(int(row["round"]) for row in rows)
        summaries[name] = {
            algorithm: [
                float(row["average_reconstruction_accuracy"])
                for row in rows
                if row["algorithm"] == algorithm and int(row["round"]) == final_round
            ]
            for algorithm in {row["algorithm"] for row in rows}
        }

    assert max(summaries["slow_change"]["StaticLocalOnly"]) == 0.0
    assert max(summaries["fast_change"]["StaticLocalOnly"]) == 0.0
    assert min(summaries["slow_change"]["OracleAverage"]) == 1.0
    assert min(summaries["fast_change"]["OracleAverage"]) == 1.0
    assert np.mean(summaries["slow_change"]["LocalAdaptiveConsensus"]) > 0.99
    assert np.mean(summaries["fast_change"]["LocalAdaptiveConsensus"]) < 0.98
    assert np.mean(summaries["slow_change"]["LocalAdaptiveConsensus"]) > np.mean(summaries["slow_change"]["StaticConsensusBaseline"])
    assert np.mean(summaries["fast_change"]["LocalAdaptiveConsensus"]) > np.mean(summaries["fast_change"]["StaticConsensusBaseline"])


def test_growing_consensus_required_outputs_and_npz_schema(tmp_path: Path) -> None:
    """Consensus experiment must emit common harness outputs and NPZ sidecar arrays."""

    run_growing_consensus_experiment(
        output_dir=tmp_path / "fast_change",
        initial_agents=3,
        final_agents=10,
        add_every=1,
        settle_rounds=3,
        seed=21,
        seeds=(0, 1, 2),
    )

    run_dir = tmp_path / "fast_change" / "smoke_test_only" / "growing_consensus"
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "plots" / "performance_sequence.png").exists()
    npz_path = run_dir / "sidecars" / "growing_consensus_data.npz"
    assert npz_path.exists()

    data = np.load(npz_path)
    assert set(data.files) == {
        "seeds",
        "algorithms",
        "rounds",
        "active_agents",
        "agent_added",
        "states",
        "matrices",
        "estimates",
        "target_average",
    }
    assert data["seeds"].shape == (3,)
    assert data["matrices"].shape[-2:] == (10, 10)
    assert data["estimates"].shape[0] == 3
    assert data["target_average"].shape[0] == 3

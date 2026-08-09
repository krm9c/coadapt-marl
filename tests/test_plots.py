"""Tests for Step 0.12 shared plotting."""

from pathlib import Path

import pytest

from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.experiments.plots import (
    _metric_stats_by_phase_for_algorithm,
    generate_common_plots,
    required_plot_files,
)


def make_records() -> tuple[EvaluationRecord, ...]:
    """Create synthetic records with all required metrics for plotting."""

    records = []
    eval_regimes_by_phase = {0: ("rho_a",), 1: ("rho_a", "rho_b"), 2: ("rho_a", "rho_b")}
    for phase in range(3):
        for eval_regime in eval_regimes_by_phase[phase]:
            for algorithm, value in (("StaticBaseline", 0.4 + 0.1 * phase), ("CentralizedOracle", 1.0)):
                records.append(
                    EvaluationRecord(
                        run_id="run",
                        seed=0,
                        domain="smoke_test_only",
                        algorithm=algorithm,
                        phase=phase,
                        event_step=phase,
                        schedule_type="coupled_shift",
                        train_regime=f"rho_{phase}",
                        eval_regime=eval_regime,
                        normalized_return=value,
                        recovery_gap=None if phase == 0 else 1.0 - value,
                        recovery_time=None if phase == 0 else float(phase),
                        communication_cost=0.0 if algorithm == "StaticBaseline" else 2.0,
                        decentralization_gap=None if algorithm == "CentralizedOracle" else 1.0 - value,
                        wrong_intervention_rate=0.1 if algorithm == "StaticBaseline" else 0.0,
                        diagnostic_accuracy=0.6 if algorithm == "StaticBaseline" else 1.0,
                    )
                )
    return tuple(records)


def test_required_plot_files_match_verification_protocol() -> None:
    """Shared plotting declares the active common plot filenames."""

    assert required_plot_files() == (
        "performance_sequence.png",
        "recovery_gap.png",
        "recovery_time.png",
        "communication_radius.png",
        "diagnostic_confusion.png",
        "decentralization_gap.png",
    )


def test_generate_common_plots_creates_expected_files(tmp_path: Path) -> None:
    """Plotting functions accept synthetic metrics and create output files."""

    paths = generate_common_plots(make_records(), tmp_path)

    assert tuple(path.name for path in paths) == required_plot_files()
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 0


def test_sequence_metric_aggregates_seed_rows_by_phase() -> None:
    """Performance sequence uses phase means instead of connecting raw seed rows."""

    records = list(make_records())
    row = {field: getattr(records[0], field) for field in EvaluationRecord.field_names()}
    row["seed"] = 1
    row["normalized_return"] = 0.8
    records.append(EvaluationRecord(**row))

    means, _stds = _metric_stats_by_phase_for_algorithm(tuple(records), "StaticBaseline", "normalized_return")

    # phase 0 mean of 0.4 (seed 0) and 0.8 (seed 1) == 0.6.
    assert means[0] == pytest.approx(0.6)
    assert sorted(means) == [0, 1, 2]


def test_generate_common_plots_rejects_empty_records(tmp_path: Path) -> None:
    """Plotting requires logged EvaluationRecord evidence."""

    with pytest.raises(ValueError, match="at least one"):
        generate_common_plots((), tmp_path)


def test_generate_common_plots_rejects_non_record_rows(tmp_path: Path) -> None:
    """Plotting cannot consume arbitrary row objects."""

    with pytest.raises(ValueError, match="EvaluationRecord"):
        generate_common_plots((object(),), tmp_path)


def test_generate_common_plots_rejects_mixed_domains(tmp_path: Path) -> None:
    """One plot bundle must not silently aggregate across domains."""

    records = list(make_records())
    row = {field: getattr(records[0], field) for field in EvaluationRecord.field_names()}
    row["domain"] = "robotics"
    records[0] = EvaluationRecord(**row)

    with pytest.raises(ValueError, match="one domain"):
        generate_common_plots(tuple(records), tmp_path)


def test_generate_common_plots_rejects_mixed_schedule_types(tmp_path: Path) -> None:
    """One plot bundle must not silently aggregate across schedule types."""

    records = list(make_records())
    row = {field: getattr(records[0], field) for field in EvaluationRecord.field_names()}
    row["schedule_type"] = "mode_shift_only"
    records[0] = EvaluationRecord(**row)

    with pytest.raises(ValueError, match="one schedule_type"):
        generate_common_plots(tuple(records), tmp_path)

"""Shared plotting functions for regime recovery outputs.

This module implements Step 0.12 from PROJECT_EXECUTION_PLAN.md. It creates the
SIX common plot files required by the verification protocol directly from
centrally-derived ``EvaluationRecord`` rows. It does not consume domain scalars,
does not infer oracle/reference status from algorithm names (it reads the
``access_class`` field), and when a metric is entirely unavailable it emits an
explicit ``NA`` plot carrying the structured reason rather than a blank or stale
figure.

Hidden-state access: consumes EvaluationRecord rows only.

Verified dependencies: Step 0.7 EvaluationRecord and central derivation.
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from regime_recovery.core.logging import EvaluationRecord

# The six protocol plot filenames required by VERIFICATION_PROTOCOL.md Gate 9.
_REQUIRED_PLOT_FILES = (
    "performance_sequence.png",
    "recovery_gap.png",
    "recovery_time.png",
    "communication_radius.png",
    "diagnostic_confusion.png",
    "decentralization_gap.png",
)


def generate_common_plots(records: Iterable[EvaluationRecord], output_dir: str | Path) -> tuple[Path, ...]:
    """Generate the six common verification plots from central records.

    Formal object: visualizes the shared metrics required for the recovery
    protocol. Every metric is read from the central EvaluationRecord; when a
    metric has no non-None values, an explicit NA plot is written using the most
    common structured NA reason found on the records.

    Inputs: EvaluationRecord rows for one domain/schedule_type.
    Outputs: tuple of the six written plot paths in stable order.
    Side effects: creates output_dir and writes six PNG files.
    Hidden-state access: none.
    """

    record_tuple = tuple(records)
    if not record_tuple:
        raise ValueError("generate_common_plots requires at least one EvaluationRecord.")
    for record in record_tuple:
        if type(record) is not EvaluationRecord:
            raise ValueError("generate_common_plots requires exact EvaluationRecord rows.")
    _validate_single_protocol_slice(record_tuple)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths = (
        _plot_metric_sequence(record_tuple, output_path / "performance_sequence.png", "normalized_return", "Normalized Return"),
        _plot_metric_by_algorithm(record_tuple, output_path / "recovery_gap.png", "recovery_gap", "Recovery Gap"),
        _plot_metric_by_algorithm(record_tuple, output_path / "recovery_time.png", "recovery_time", "Recovery Time"),
        _plot_radius(record_tuple, output_path / "communication_radius.png"),
        _plot_diagnostic_confusion(record_tuple, output_path / "diagnostic_confusion.png"),
        _plot_metric_by_algorithm(record_tuple, output_path / "decentralization_gap.png", "decentralization_gap", "Decentralization Gap"),
    )
    return paths


def required_plot_files() -> tuple[str, ...]:
    """Return the six required common plot filenames.

    Inputs: none.
    Outputs: stable tuple of the six plot filenames required by verification.
    Side effects: none.
    Hidden-state access: none.
    """

    return _REQUIRED_PLOT_FILES


def _plot_metric_sequence(records: tuple[EvaluationRecord, ...], path: Path, metric_name: str, ylabel: str) -> Path:
    """Plot a clean algorithm-level metric curve over phase.

    Falls back to an explicit NA plot when the metric has no values anywhere.
    """

    if not _metric_has_values(records, metric_name):
        return _write_na_plot(path, ylabel, records, metric_name)
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    plotted = False
    for algorithm in _sorted_algorithms(records):
        phase_values, phase_std = _metric_stats_by_phase_for_algorithm(records, algorithm, metric_name)
        if not phase_values:
            continue
        xs = list(phase_values)
        ys = list(phase_values.values())
        stds = [phase_std[x] for x in xs]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=_display_algorithm(records, algorithm))
        ax.fill_between(xs, [y - s for y, s in zip(ys, stds)], [y + s for y, s in zip(ys, stds)], alpha=0.12)
        plotted = True
    ax.set_xlabel("Phase")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{_single_domain(records)} {ylabel}")
    if plotted:
        ax.legend(loc="best", frameon=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_metric_by_algorithm(records: tuple[EvaluationRecord, ...], path: Path, metric_name: str, ylabel: str) -> Path:
    """Plot final-phase mean metric by algorithm, or an explicit NA plot."""

    if not _metric_has_values(records, metric_name):
        return _write_na_plot(path, ylabel, records, metric_name)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    final_records = _final_phase_records(records)
    algorithms = _sorted_algorithms(final_records)
    labels = [_display_algorithm(records, algorithm) for algorithm in algorithms]
    values = [_mean_metric_all_slices(final_records, algorithm, metric_name) for algorithm in algorithms]
    positions = list(range(len(labels)))
    rendered = [0.0 if value is None else value for value in values]
    ax.bar(positions, rendered)
    for position, value in zip(positions, values):
        if value is None:
            ax.text(position, 0.0, "NA", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(positions, labels, rotation=20, ha="right")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{_single_domain(records)} {ylabel} (final phase)")
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_radius(records: tuple[EvaluationRecord, ...], path: Path) -> Path:
    """Plot performance versus communication radius/budget.

    Two conditions force an explicit NA plot rather than a misleading curve:

    - a domain declares the radius axis inapplicable via a structured
      ``communication_radius`` NA reason on its records (e.g. the robotics
      random-event radii are regime-confounded, reason
      ``no_controlled_radius_sweep``); the common plot must NOT infer a sweep
      from event-confounded values -- the dedicated controlled sweep output is
      the scientifically useful radius result (Req 5);
    - per F16, fewer than two distinct radius/budget settings exist.

    The raw ``communication_radius`` values remain in metrics.csv either way.
    """

    declared_reason = _dominant_na_reason(records, "communication_radius")
    if declared_reason is not None:
        return _write_na_plot(
            path,
            "Performance vs Communication Radius",
            records,
            "communication_radius",
            reason_override=declared_reason,
        )
    radii = sorted({record.communication_radius for record in records if record.communication_radius is not None})
    if len(radii) < 2:
        return _write_na_plot(
            path,
            "Performance vs Communication Radius",
            records,
            "communication_radius",
            reason_override="fewer_than_two_radius_or_budget_settings",
        )
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for algorithm in _sorted_algorithms(records):
        xs: list[float] = []
        ys: list[float] = []
        for radius in radii:
            values = [
                record.normalized_return
                for record in records
                if record.algorithm == algorithm
                and record.communication_radius == radius
                and record.normalized_return is not None
            ]
            if values:
                xs.append(radius)
                ys.append(sum(values) / len(values))
        if xs:
            ax.plot(xs, ys, marker="o", label=_display_algorithm(records, algorithm))
    ax.set_xlabel("Communication radius / budget")
    ax.set_ylabel("Normalized Return")
    ax.set_title(f"{_single_domain(records)} Performance vs Communication Radius")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_diagnostic_confusion(records: tuple[EvaluationRecord, ...], path: Path) -> Path:
    """Plot diagnostic accuracy / wrong intervention, or an explicit NA plot."""

    has_accuracy = _metric_has_values(records, "diagnostic_accuracy")
    has_wrong = _metric_has_values(records, "wrong_intervention_rate")
    if not has_accuracy and not has_wrong:
        return _write_na_plot(path, "Diagnostic / Wrong Intervention", records, "diagnostic_accuracy")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    final_records = _final_phase_records(records)
    algorithms = _sorted_algorithms(final_records)
    labels = [_display_algorithm(records, algorithm) for algorithm in algorithms]
    accuracy = [_mean_metric_all_slices(final_records, algorithm, "diagnostic_accuracy") for algorithm in algorithms]
    wrong = [_mean_metric_all_slices(final_records, algorithm, "wrong_intervention_rate") for algorithm in algorithms]
    positions = list(range(len(labels)))
    ax.bar([p - 0.2 for p in positions], [0.0 if v is None else v for v in accuracy], width=0.4, label="diagnostic_accuracy")
    ax.bar([p + 0.2 for p in positions], [0.0 if v is None else v for v in wrong], width=0.4, label="wrong_intervention_rate")
    ax.set_xticks(positions, labels, rotation=20, ha="right")
    ax.set_ylabel("Rate")
    ax.set_title(f"{_single_domain(records)} Diagnostic Summary")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)
    return path


def _write_na_plot(path: Path, ylabel: str, records: tuple[EvaluationRecord, ...], metric_name: str, *, reason_override: str | None = None) -> Path:
    """Write an explicit NA plot that states the structured reason.

    This satisfies the requirement that non-applicable metrics produce an
    explicit NA figure with a reason rather than a blank or stale plot.
    """

    reason = reason_override or _dominant_na_reason(records, metric_name) or "metric_not_available"
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    ax.axis("off")
    ax.text(0.5, 0.6, f"{ylabel}: NA", ha="center", va="center", fontsize=16, fontweight="bold")
    ax.text(0.5, 0.42, f"reason: {reason}", ha="center", va="center", fontsize=11)
    ax.text(0.5, 0.28, f"{_single_domain(records)}", ha="center", va="center", fontsize=10, color="gray")
    fig.savefig(path)
    plt.close(fig)
    return path


def _dominant_na_reason(records: tuple[EvaluationRecord, ...], metric_name: str) -> str | None:
    """Return the most common structured NA reason for a metric across records."""

    counts: dict[str, int] = {}
    for record in records:
        reason = record.na_reasons.get(metric_name)
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    if not counts:
        return None
    return max(sorted(counts), key=lambda reason: counts[reason])


def _metric_has_values(records: tuple[EvaluationRecord, ...], metric_name: str) -> bool:
    """Return whether any record has a non-None value for the metric."""

    return any(getattr(record, metric_name) is not None for record in records)


def _display_algorithm(records: tuple[EvaluationRecord, ...], algorithm: str) -> str:
    """Label an algorithm using its structural access_class, never its name.

    The oracle upper-bound / reference-baseline annotations come from the
    ``access_class`` field on the records, so plotting never infers oracle status
    from an algorithm name string.
    """

    access = _access_class_for(records, algorithm)
    if access == "oracle":
        return f"{algorithm} (oracle upper bound)"
    if access == "reference_baseline":
        return f"{algorithm} (reference baseline)"
    if access == "random":
        return f"{algorithm} (random floor)"
    return algorithm


def _access_class_for(records: tuple[EvaluationRecord, ...], algorithm: str) -> str | None:
    """Return the declared access class for one algorithm, if recorded."""

    for record in records:
        if record.algorithm == algorithm and record.access_class is not None:
            return record.access_class
    return None


def _mean_metric_all_slices(records: tuple[EvaluationRecord, ...], algorithm: str, metric_name: str) -> float | None:
    """Return mean available metric value for one algorithm across slices."""

    values = [
        getattr(record, metric_name)
        for record in records
        if record.algorithm == algorithm and getattr(record, metric_name) is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _metric_stats_by_phase_for_algorithm(records: tuple[EvaluationRecord, ...], algorithm: str, metric_name: str) -> tuple[dict[int, float], dict[int, float]]:
    """Aggregate rows into mean/std curves by phase for one algorithm."""

    grouped: dict[int, list[float]] = {}
    for record in records:
        value = getattr(record, metric_name)
        if record.algorithm == algorithm and value is not None:
            grouped.setdefault(record.phase, []).append(value)
    means: dict[int, float] = {}
    stds: dict[int, float] = {}
    for phase, values in sorted(grouped.items()):
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means[phase] = mean
        stds[phase] = sqrt(variance)
    return means, stds


def _validate_single_protocol_slice(records: tuple[EvaluationRecord, ...]) -> None:
    """Reject mixed domains or schedule types in one plot bundle."""

    if len({record.domain for record in records}) != 1:
        raise ValueError("generate_common_plots requires one domain per plot bundle.")
    if len({record.schedule_type for record in records}) != 1:
        raise ValueError("generate_common_plots requires one schedule_type per plot bundle.")


def _final_phase_records(records: tuple[EvaluationRecord, ...]) -> tuple[EvaluationRecord, ...]:
    """Return records from the final protocol phase only."""

    final_phase = max(record.phase for record in records)
    return tuple(record for record in records if record.phase == final_phase)


def _single_domain(records: tuple[EvaluationRecord, ...]) -> str:
    """Return the single validated domain label for plot titles."""

    return records[0].domain


def _sorted_algorithms(records: tuple[EvaluationRecord, ...]) -> tuple[str, ...]:
    """Return deterministic algorithm labels."""

    return tuple(sorted({record.algorithm for record in records}))

"""Shared evaluation logging schema.

This module implements Step 0.7 from PROJECT_EXECUTION_PLAN.md. Every domain
and algorithm must emit the same EvaluationRecord fields so metrics and final
reports are comparable across robotics, agentic workflow, and scheduling.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Iterable, Mapping

MetricValue = float | None


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """One common evaluation row emitted by every domain and algorithm.

    Formal object: this class is the shared logged evidence for recovery gaps,
    decentralization gaps, communication costs, diagnostic accuracy, and wrong
    intervention rates.

    Phase/domain: Phase 0 shared core; all later domains must write records with
    this schema before plots or final reports consume results.

    Hidden-state access: this record may contain regime identifiers and metrics,
    but no full Regime, full GraphBundle, global state, or hidden labels beyond
    aggregate/evaluation names. Oracle rows must be marked by algorithm name.

    Verified dependencies: Steps 0.1-0.6 author/reviewer PASS.
    """

    FIELD_NAMES: ClassVar[tuple[str, ...]] = (
        "run_id",
        "seed",
        "domain",
        "algorithm",
        "phase",
        "event_step",
        "schedule_type",
        "train_regime",
        "eval_regime",
        "normalized_return",
        "recovery_gap",
        "recovery_time",
        "communication_cost",
        "decentralization_gap",
        "wrong_intervention_rate",
        "diagnostic_accuracy",
        "communication_radius",
        "adaptation_step",
        "access_class",
        "raw_return",
        "reference_raw_return",
        "oracle_raw_return",
        # Raw communication facts serialized so validate_run can recompute the
        # communication cost simply and reject a tampered scalar cost (Req 4).
        "delivered_message_count",
        "delivered_payload_elements",
        "emitted_message_count",
        "na_reasons",
    )

    # Metric fields that must be exact numeric-or-None (validated in __post_init__).
    # The three raw_* fields are stored so validation can independently recompute
    # normalized_return and decentralization_gap from disk (Req 8).
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = (
        "normalized_return",
        "recovery_gap",
        "recovery_time",
        "communication_cost",
        "decentralization_gap",
        "wrong_intervention_rate",
        "diagnostic_accuracy",
        "communication_radius",
        "adaptation_step",
        "raw_return",
        "reference_raw_return",
        "oracle_raw_return",
    )

    # Structural algorithm roles allowed in records. Plotting relies on these
    # instead of inferring oracle/reference status from an algorithm name.
    _VALID_ACCESS_CLASSES: ClassVar[frozenset[str]] = frozenset(
        {"local", "oracle", "reference_baseline", "random", "communication"}
    )

    run_id: str
    seed: int
    domain: str
    algorithm: str
    phase: int
    schedule_type: str
    train_regime: str
    eval_regime: str
    # Serialized slice identity: the domain-owned event step for this slice.
    # It is part of the canonical join key (see derive_records_from_join) and is
    # serialized so disk validation can rebuild the SAME slice key (Req 3).
    event_step: int | None
    normalized_return: MetricValue
    recovery_gap: MetricValue
    recovery_time: MetricValue
    communication_cost: MetricValue
    decentralization_gap: MetricValue
    wrong_intervention_rate: MetricValue
    diagnostic_accuracy: MetricValue
    communication_radius: MetricValue = None
    adaptation_step: MetricValue = None
    # Structural algorithm role/access metadata. Plotting must not infer oracle
    # or reference status from the algorithm name; it reads this field instead.
    access_class: str | None = None
    # Raw (unnormalized) endpoints stored for independent recomputation: this
    # row's raw return and the joined reference/oracle raw returns on its slice.
    raw_return: MetricValue = None
    reference_raw_return: MetricValue = None
    oracle_raw_return: MetricValue = None
    # Raw communication facts (nonnegative ints or None). communication_cost must
    # equal delivered_payload_elements; validate_run recomputes this from disk.
    delivered_message_count: int | None = None
    delivered_payload_elements: int | None = None
    emitted_message_count: int | None = None
    # Structured, per-metric NA reasons produced by central derivation.
    na_reasons: Mapping[str, str] = field(default_factory=dict)

    # Count fields that must be exact nonnegative int or None.
    _COUNT_FIELDS: ClassVar[tuple[str, ...]] = (
        "event_step",
        "delivered_message_count",
        "delivered_payload_elements",
        "emitted_message_count",
    )

    def __post_init__(self) -> None:
        """Validate record identity fields and metric values.

        Inputs: dataclass fields.
        Outputs: none.
        Side effects: raises ValueError on malformed records.
        Hidden-state access: none; validates scalar/logging shape only.
        """

        for field_name in (
            "run_id",
            "domain",
            "algorithm",
            "schedule_type",
            "train_regime",
            "eval_regime",
        ):
            value = getattr(self, field_name)
            if type(value) is not str or not value:
                raise ValueError(f"EvaluationRecord {field_name} must be a non-empty plain string.")
        if type(self.seed) is not int:
            raise ValueError("EvaluationRecord seed must be an int.")
        if type(self.phase) is not int or self.phase < 0:
            raise ValueError("EvaluationRecord phase must be a nonnegative int.")
        for field_name in self._METRIC_FIELDS:
            value = getattr(self, field_name)
            if value is not None and (type(value) not in (int, float) or not isfinite(value)):
                raise ValueError(f"EvaluationRecord {field_name} must be finite numeric or None.")
        for field_name in self._COUNT_FIELDS:
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"EvaluationRecord {field_name} must be a nonnegative int or None.")
        if self.access_class is not None and self.access_class not in self._VALID_ACCESS_CLASSES:
            raise ValueError(f"EvaluationRecord access_class must be one of {sorted(self._VALID_ACCESS_CLASSES)} or None.")
        if not isinstance(self.na_reasons, Mapping):
            raise ValueError("EvaluationRecord na_reasons must be a mapping.")
        for key, reason in self.na_reasons.items():
            if type(key) is not str or type(reason) is not str:
                raise ValueError("EvaluationRecord na_reasons must map string metric names to string reasons.")
        # Freeze the reasons mapping so records stay immutable/auditable.
        object.__setattr__(self, "na_reasons", MappingProxyType(dict(self.na_reasons)))

    def to_row(self) -> Mapping[str, str]:
        """Serialize the record to a CSV-safe row.

        Inputs: none.
        Outputs: mapping from every schema field to a string value; missing
        metric values are encoded as ``NA``.
        Side effects: none.
        Hidden-state access: none; serializes only stored scalar fields.
        """

        row: dict[str, str] = {}
        for field_name in self.FIELD_NAMES:
            value = getattr(self, field_name)
            if field_name == "na_reasons":
                # Serialize structured NA reasons as deterministic JSON so the
                # audit trail survives the CSV round trip.
                row[field_name] = json.dumps(dict(sorted(value.items())), sort_keys=True)
            else:
                row[field_name] = _format_value(value)
        return row

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """Return the stable common schema order.

        Inputs: none.
        Outputs: tuple of field names in CSV/report order.
        Side effects: none.
        Hidden-state access: none.
        """

        return cls.FIELD_NAMES


def write_metrics_csv(records: Iterable[EvaluationRecord], path: str | Path) -> Path:
    """Write EvaluationRecord rows to the required metrics.csv schema.

    Inputs: EvaluationRecord iterable and output path.
    Outputs: resolved Path written.
    Side effects: creates parent directory and writes CSV rows.
    Hidden-state access: none; serializes common logging rows only.
    """

    record_tuple = tuple(records)
    for record in record_tuple:
        if type(record) is not EvaluationRecord:
            raise ValueError("write_metrics_csv requires exact EvaluationRecord rows.")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EvaluationRecord.field_names())
        writer.writeheader()
        for record in record_tuple:
            writer.writerow(record.to_row())
    return output_path


def _format_value(value: object) -> str:
    """Format one record value for CSV-style logs."""

    if value is None:
        return "NA"
    return str(value)

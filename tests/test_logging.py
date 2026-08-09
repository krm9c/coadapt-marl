"""Tests for Step 0.7 EvaluationRecord logging schema.

These tests target common protocol/logging gates for a stable domain-agnostic
metrics row.
"""

import math

import pytest

from regime_recovery.core.logging import EvaluationRecord


def make_record(domain: str = "robotics", algorithm: str = "local") -> EvaluationRecord:
    """Construct a complete valid record for logging tests."""

    return EvaluationRecord(
        run_id="run_001",
        seed=7,
        domain=domain,
        algorithm=algorithm,
        phase=2,
        event_step=2,
        schedule_type="coupled_shift",
        train_regime="rho_b",
        eval_regime="rho_a",
        normalized_return=0.62,
        recovery_gap=0.21,
        recovery_time=5.0,
        communication_cost=12.0,
        decentralization_gap=0.33,
        wrong_intervention_rate=0.2,
        diagnostic_accuracy=0.7,
        delivered_message_count=3,
        delivered_payload_elements=12,
        emitted_message_count=4,
    )


def test_evaluation_record_field_names_match_required_schema() -> None:
    """Every required logging column is present in stable order."""

    assert EvaluationRecord.field_names() == (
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
        "delivered_message_count",
        "delivered_payload_elements",
        "emitted_message_count",
        "na_reasons",
    )


def test_evaluation_record_to_row_serializes_all_fields() -> None:
    """CSV rows contain exactly the common schema fields."""

    row = make_record().to_row()

    assert tuple(row) == EvaluationRecord.field_names()
    assert row["run_id"] == "run_001"
    assert row["seed"] == "7"
    assert row["normalized_return"] == "0.62"
    assert row["diagnostic_accuracy"] == "0.7"


def test_evaluation_record_encodes_missing_metrics_as_na() -> None:
    """Non-applicable metrics are explicit NA values, not omitted columns."""

    record = EvaluationRecord(
        run_id="run_002",
        seed=0,
        domain="agentic_workflow",
        algorithm="static",
        phase=0,
        event_step=0,
        schedule_type="mode_shift_only",
        train_regime="rho_a",
        eval_regime="rho_a",
        normalized_return=0.5,
        recovery_gap=None,
        recovery_time=None,
        communication_cost=0.0,
        decentralization_gap=None,
        wrong_intervention_rate=None,
        diagnostic_accuracy=None,
    )

    row = record.to_row()

    assert row["recovery_gap"] == "NA"
    assert row["recovery_time"] == "NA"
    assert row["diagnostic_accuracy"] == "NA"
    assert set(row) == set(EvaluationRecord.field_names())


def test_same_schema_accepts_all_required_domains() -> None:
    """Robotics, agentic workflow, and scheduling use the same record schema."""

    domains = ("robotics", "agentic_workflow", "scientific_scheduling")
    rows = [make_record(domain=domain).to_row() for domain in domains]

    assert all(tuple(row) == EvaluationRecord.field_names() for row in rows)
    assert [row["domain"] for row in rows] == list(domains)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("run_id", "", "run_id"),
        ("domain", "", "domain"),
        ("algorithm", "", "algorithm"),
        ("schedule_type", "", "schedule_type"),
        ("train_regime", "", "train_regime"),
        ("eval_regime", "", "eval_regime"),
        ("seed", True, "seed"),
        ("phase", -1, "phase"),
        ("normalized_return", math.nan, "normalized_return"),
        ("normalized_return", True, "normalized_return"),
    ],
)
def test_evaluation_record_rejects_invalid_fields(field: str, value: object, message: str) -> None:
    """Malformed logging fields fail before records reach plots/reports."""

    record = make_record()
    kwargs = {name: getattr(record, name) for name in EvaluationRecord.field_names()}
    kwargs[field] = value

    with pytest.raises(ValueError, match=message):
        EvaluationRecord(**kwargs)


def test_algorithm_name_can_mark_oracle_separately() -> None:
    """Oracle rows are represented by algorithm labels, not mixed with locals."""

    row = make_record(algorithm="CentralizedOracle").to_row()

    assert row["algorithm"] == "CentralizedOracle"
    assert row["normalized_return"] == "0.62"


def test_event_step_and_delivery_counts_serialize() -> None:
    """event_step and the raw communication counts survive the CSV row (Req 3/4)."""

    row = make_record().to_row()

    assert row["event_step"] == "2"
    assert row["delivered_message_count"] == "3"
    assert row["delivered_payload_elements"] == "12"
    assert row["emitted_message_count"] == "4"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("event_step", -1),
        ("event_step", 1.5),
        ("delivered_message_count", -1),
        ("delivered_payload_elements", True),
        ("emitted_message_count", 2.0),
    ],
)
def test_count_fields_reject_nonint_or_negative(field: str, value: object) -> None:
    """Count/step fields must be nonnegative ints (or None)."""

    record = make_record()
    kwargs = {name: getattr(record, name) for name in EvaluationRecord.field_names()}
    kwargs[field] = value

    with pytest.raises(ValueError, match=field):
        EvaluationRecord(**kwargs)

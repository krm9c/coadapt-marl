"""Tests for central metric derivation from raw evaluation evidence.

These tests independently recompute the expected central metrics from raw facts
and verify provenance: derivation must NOT trust domain scalars, must derive
normalization from MEASURED reference/oracle raw endpoints supplied by the join
(never by the domain), must mark zero-denominator NA with a structured reason,
and must derive communication cost from immutable one-hop delivery events.
"""

import math

import pytest

from regime_recovery.core.communication import one_hop_exchange
from regime_recovery.core.env_base import Message
from regime_recovery.core.evidence import (
    ROLE_LOCAL,
    ROLE_ORACLE,
    ROLE_REFERENCE,
    DeliveryEvent,
    DeliveryEvents,
    EvaluationEvidence,
    derive_record,
    derive_records_from_join,
)
from regime_recovery.core.graphs import GraphBundle


def make_evidence(**overrides) -> EvaluationEvidence:
    """Build a baseline raw-evidence object for one local evaluation slice."""

    base = dict(
        algorithm="A",
        seed=0,
        phase=1,
        train_regime="z=z|g_int=i|g_comm=c",
        eval_regime="z=z|g_int=i|g_comm=c",
        access_class=ROLE_LOCAL,
        raw_return=3.0,
    )
    base.update(overrides)
    return EvaluationEvidence(**base)


def _genuine_delivery() -> DeliveryEvents:
    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    _, delivery = one_hop_exchange([Message("a", "b", {"x": 1.0, "y": 2.0})], graphs)
    return delivery


# --------------------------- single-row derivation ---------------------------


def test_normalized_return_recomputed_from_measured_endpoints() -> None:
    """Central normalization uses measured reference/oracle raw endpoints."""

    record = derive_record(make_evidence(raw_return=3.0), reference_raw=1.0, oracle_raw=5.0, run_id="r", domain="d", schedule_type="s")
    # Independently recompute: (3 - 1) / (5 - 1) = 0.5.
    assert record.normalized_return == pytest.approx(0.5)
    assert record.access_class == ROLE_LOCAL


def test_zero_denominator_marks_normalized_return_na_with_reason() -> None:
    """A zero normalization denominator is NA, not a divide-by-zero crash."""

    record = derive_record(make_evidence(), reference_raw=2.0, oracle_raw=2.0, run_id="r", domain="d", schedule_type="s")
    assert record.normalized_return is None
    assert record.na_reasons["normalized_return"] == "zero_normalization_denominator"


def test_reference_above_oracle_marks_invalid_pairing() -> None:
    """Reference above oracle is flagged as an invalid pairing, not inverted."""

    record = derive_record(make_evidence(), reference_raw=6.0, oracle_raw=5.0, run_id="r", domain="d", schedule_type="s")
    assert record.normalized_return is None
    assert record.na_reasons["normalized_return"] == "reference_above_oracle_invalid_pairing"


def test_decentralization_gap_na_for_oracle_row() -> None:
    """Oracle rows report a structured NA decentralization gap."""

    evidence = make_evidence(algorithm="O", access_class=ROLE_ORACLE, raw_return=5.0)
    record = derive_record(evidence, reference_raw=1.0, oracle_raw=5.0, run_id="r", domain="d", schedule_type="s")
    assert record.decentralization_gap is None
    assert record.na_reasons["decentralization_gap"] == "decentralization_gap_undefined_for_oracle_row"


def test_decentralization_gap_recomputed_for_local_row() -> None:
    """Decentralization gap is 1 - local_normalized, derived centrally."""

    record = derive_record(make_evidence(raw_return=3.0), reference_raw=1.0, oracle_raw=5.0, run_id="r", domain="d", schedule_type="s")
    assert record.decentralization_gap == pytest.approx(0.5)


def test_communication_cost_derived_from_delivery_events() -> None:
    """Communication cost comes from measured delivered payload elements."""

    record = derive_record(make_evidence(delivery=_genuine_delivery()), reference_raw=0.0, oracle_raw=1.0, run_id="r", domain="d", schedule_type="s")
    # payload {"x","y"} = 2 delivered scalar elements.
    assert record.communication_cost == 2.0


def test_zero_delivery_yields_zero_cost() -> None:
    """A noncommunicating policy (empty delivery) incurs exactly zero cost."""

    record = derive_record(make_evidence(delivery=DeliveryEvents()), reference_raw=0.0, oracle_raw=1.0, run_id="r", domain="d", schedule_type="s")
    assert record.communication_cost == 0.0


def test_recovery_metrics_derived_from_genuine_trace() -> None:
    """When a genuine return-to-regime trace exists, recovery is derived."""

    evidence = make_evidence(
        raw_return=0.5,
        recovery_return_trace=(0.2, 0.6, 0.95),
        recovery_reference_raw=1.0,
        recovery_epsilon=0.05,
    )
    record = derive_record(evidence, reference_raw=0.0, oracle_raw=1.0, run_id="r", domain="d", schedule_type="s")
    assert record.recovery_time == 2.0
    assert record.recovery_gap == pytest.approx(0.05)


# ------------------------------ delivery events ------------------------------


def test_delivery_events_cost_from_events() -> None:
    """DeliveryEvents payload-element total drives central communication cost."""

    events = (DeliveryEvent("a", "b", 2), DeliveryEvent("a", "c", 3))
    delivery = DeliveryEvents(events=events, emitted_message_count=2)
    assert delivery.delivered_message_count == 2
    assert delivery.delivered_payload_elements == 5


def test_delivery_event_rejects_negative_elements() -> None:
    """A delivery event rejects negative payload element counts."""

    with pytest.raises(ValueError):
        DeliveryEvent(sender_id="a", receiver_id="b", payload_elements=-1)


# ------------------------------ evidence guards ------------------------------


def test_evidence_rejects_bool_returns() -> None:
    """Evidence rejects bool masquerading as a measured return."""

    with pytest.raises(ValueError, match="non-bool"):
        make_evidence(raw_return=True)


def test_evidence_rejects_invalid_access_class() -> None:
    """Access class must be a known structural role."""

    with pytest.raises(ValueError, match="access_class"):
        make_evidence(access_class="wizard")


def test_evidence_rejects_nonfinite_return() -> None:
    """Evidence rejects a nonfinite raw return."""

    with pytest.raises(ValueError):
        make_evidence(raw_return=math.inf)


# ------------------------------ central join ---------------------------------


def _four_rows(seed=0, phase=0, raws=(0.0, 0.5, 0.7, 1.0)) -> tuple[EvaluationEvidence, ...]:
    classes = (ROLE_REFERENCE, ROLE_LOCAL, "communication", ROLE_ORACLE)
    names = ("Ref", "Local", "Comm", "Oracle")
    out = []
    for name, cls, raw in zip(names, classes, raws):
        out.append(
            EvaluationEvidence(
                algorithm=name, seed=seed, phase=phase,
                train_regime="t", eval_regime="e", access_class=cls, raw_return=raw,
            )
        )
    return tuple(out)


_DECLARED = {"Ref": ROLE_REFERENCE, "Local": ROLE_LOCAL, "Comm": "communication", "Oracle": ROLE_ORACLE}


def test_join_derives_endpoints_from_declared_rows() -> None:
    """The join uses the declared reference/oracle raw returns per slice."""

    records = derive_records_from_join(
        _four_rows(raws=(0.0, 0.5, 0.7, 1.0)), run_id="r", domain="d", schedule_type="s",
        declared_algorithms=_DECLARED, reference_name="Ref", oracle_name="Oracle",
    )
    norm = {r.algorithm: r.normalized_return for r in records}
    assert norm["Ref"] == pytest.approx(0.0)
    assert norm["Oracle"] == pytest.approx(1.0)
    assert norm["Local"] == pytest.approx(0.5)
    assert norm["Comm"] == pytest.approx(0.7)


def test_join_rejects_missing_algorithm_per_slice() -> None:
    """A slice missing one of the four declared algorithms is rejected."""

    rows = _four_rows()[:3]  # drop the oracle row
    with pytest.raises(ValueError, match="exactly the four declared algorithms"):
        derive_records_from_join(
            rows, run_id="r", domain="d", schedule_type="s",
            declared_algorithms=_DECLARED, reference_name="Ref", oracle_name="Oracle",
        )


def test_join_rejects_duplicate_algorithm_per_slice() -> None:
    """A duplicated algorithm on one slice is rejected."""

    rows = _four_rows() + (_four_rows()[1],)  # duplicate Local
    with pytest.raises(ValueError, match="duplicate algorithm"):
        derive_records_from_join(
            rows, run_id="r", domain="d", schedule_type="s",
            declared_algorithms=_DECLARED, reference_name="Ref", oracle_name="Oracle",
        )


def test_join_rejects_undeclared_algorithm() -> None:
    """An undeclared algorithm in the evidence is rejected."""

    extra = EvaluationEvidence(algorithm="Ghost", seed=0, phase=0, train_regime="t", eval_regime="e", access_class=ROLE_LOCAL, raw_return=0.3)
    rows = _four_rows() + (extra,)
    with pytest.raises(ValueError, match="undeclared algorithm"):
        derive_records_from_join(
            rows, run_id="r", domain="d", schedule_type="s",
            declared_algorithms=_DECLARED, reference_name="Ref", oracle_name="Oracle",
        )


def test_join_rejects_cross_slice_endpoint_pairing() -> None:
    """Endpoints never pair across different slices (complete slice key)."""

    # Two slices differing only in seed; each must be complete on its own.
    rows = _four_rows(seed=0) + _four_rows(seed=1)[:3]  # seed=1 missing oracle
    with pytest.raises(ValueError, match="exactly the four declared algorithms"):
        derive_records_from_join(
            rows, run_id="r", domain="d", schedule_type="s",
            declared_algorithms=_DECLARED, reference_name="Ref", oracle_name="Oracle",
        )

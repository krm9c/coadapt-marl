"""Central metric derivation from raw evaluation evidence.

This module is the single authoritative place where the common metric scalars
are computed. Domains do NOT compute normalized return, decentralization gap,
recovery values, or communication cost themselves, and they do NOT supply the
reference/oracle normalization endpoints. Instead each domain emits one
``EvaluationEvidence`` object per (algorithm, slice) carrying only the RAW
per-algorithm return plus the measured one-hop delivery events, and the central
``derive_records_from_join``:

  1. joins the declared reference/oracle algorithm rows on a complete canonical
     slice key, and
  2. derives every metric from that join.

The raw return, the joined reference raw, and the joined oracle raw are stored on
each derived record so an independent validator can recompute normalized return
and decentralization gap straight from the serialized CSV -- no opaque receipts.

Hidden-state access: evidence carries only measured scalar facts and regime
identifier strings; never a full Regime, full graph, or hidden mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.metrics import (
    communication_cost,
    decentralization_gap,
    normalized_return,
    recovery_gap,
    recovery_time,
)

# Structural algorithm access classes. Central code and plotting use these so an
# oracle/reference row is never inferred from an algorithm name string.
ROLE_LOCAL = "local"
ROLE_ORACLE = "oracle"
ROLE_REFERENCE = "reference_baseline"
ROLE_RANDOM = "random"
ROLE_COMMUNICATION = "communication"
_VALID_ROLES = frozenset({ROLE_LOCAL, ROLE_ORACLE, ROLE_REFERENCE, ROLE_RANDOM, ROLE_COMMUNICATION})

# The unit for measured communication cost: the total number of scalar payload
# elements actually delivered along direct G_comm edges.
COMM_COST_UNIT = "payload_scalar_elements"


@dataclass(frozen=True, slots=True)
class DeliveryEvent:
    """One immutable record of a payload delivered across a direct G_comm edge.

    Communication cost is derived centrally by summing ``payload_elements`` over
    the delivery events; a domain never supplies a scalar cost directly.
    """

    sender_id: str
    receiver_id: str
    payload_elements: int

    def __post_init__(self) -> None:
        for name in ("sender_id", "receiver_id"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(f"DeliveryEvent {name} must be a non-empty string.")
        if type(self.payload_elements) is not int or self.payload_elements < 0:
            raise ValueError("DeliveryEvent payload_elements must be a nonnegative int.")


@dataclass(frozen=True, slots=True)
class DeliveryEvents:
    """The measured one-hop delivery events for one evaluation slice.

    Produced by ``communication.one_hop_exchange`` (which routes messages through
    direct G_comm edges) or constructed empty for a noncommunicating policy.
    ``events`` is an immutable tuple of ``DeliveryEvent`` and communication cost
    is the sum of their payload elements. Correctness comes from the examples
    routing through ``one_hop_exchange`` and from end-to-end tests, not from a
    provenance sentinel.
    """

    events: tuple[DeliveryEvent, ...] = ()
    emitted_message_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.events, tuple) or not all(isinstance(e, DeliveryEvent) for e in self.events):
            raise ValueError("DeliveryEvents.events must be a tuple of DeliveryEvent.")
        if type(self.emitted_message_count) is not int or self.emitted_message_count < 0:
            raise ValueError("DeliveryEvents.emitted_message_count must be a nonnegative int.")

    @property
    def delivered_message_count(self) -> int:
        """Number of delivered messages (one per delivery event)."""

        return len(self.events)

    @property
    def delivered_payload_elements(self) -> int:
        """Total delivered scalar payload elements across all events."""

        return sum(event.payload_elements for event in self.events)


@dataclass(frozen=True, slots=True)
class EvaluationEvidence:
    """Raw per-algorithm evaluation facts for one canonical slice.

    Carries ONLY the raw measured return for THIS algorithm plus its measured
    communication delivery events. The reference/oracle endpoints are NOT here --
    ``derive_records_from_join`` joins the declared reference and oracle rows on
    the slice key and derives normalization from those measured raw returns.

    - ``raw_return``: measured raw domain return for this policy on this slice.
      It must be an UNNORMALIZED quantity (e.g. coverage fraction, negative MAE).
    - ``access_class``: structural algorithm role (local/oracle/reference/...).
    - ``delivery``: measured one-hop DeliveryEvents (empty for noncommunicators).
    - ``recovery_return_trace`` / ``recovery_reference_raw``: present only when a
      genuine return-to-regime recovery protocol ran; the current examples leave
      these ``None`` so recovery is explicit NA.
    - ``na_reasons``: enumerated reasons for metrics the domain declares
      inapplicable (validated against the closed set at the harness).
    - ``sidecar``: opaque per-slice facts retained on the single producer result
      so a domain sidecar writer can emit sidecars/ files without re-running the
      producer. Central derivation IGNORES these.
    """

    algorithm: str
    seed: int
    phase: int
    train_regime: str
    eval_regime: str
    access_class: str
    raw_return: float
    delivery: DeliveryEvents = field(default_factory=DeliveryEvents)
    event_step: int | None = None
    adaptation_step: int | None = None
    communication_radius: float | None = None
    recovery_return_trace: tuple[float, ...] | None = None
    recovery_reference_raw: float | None = None
    recovery_epsilon: float = 0.05
    na_reasons: Mapping[str, str] = field(default_factory=dict)
    sidecar: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.access_class not in _VALID_ROLES:
            raise ValueError(f"EvaluationEvidence access_class must be one of {sorted(_VALID_ROLES)}.")
        for name in ("algorithm", "train_regime", "eval_regime"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(f"EvaluationEvidence {name} must be a non-empty string.")
        if type(self.seed) is not int:
            raise ValueError("EvaluationEvidence seed must be an int.")
        if type(self.phase) is not int or self.phase < 0:
            raise ValueError("EvaluationEvidence phase must be a nonnegative int.")
        _require_finite(self.raw_return, "raw_return")
        if self.recovery_reference_raw is not None:
            _require_finite(self.recovery_reference_raw, "recovery_reference_raw")
        if not isinstance(self.delivery, DeliveryEvents):
            raise ValueError("EvaluationEvidence delivery must be DeliveryEvents.")
        if not isinstance(self.na_reasons, Mapping):
            raise ValueError("EvaluationEvidence na_reasons must be a mapping.")
        if not isinstance(self.sidecar, Mapping):
            raise ValueError("EvaluationEvidence sidecar must be a mapping.")

    def slice_key(self) -> tuple:
        """Return the complete canonical slice key used for reference/oracle join.

        Two rows join iff their entire slice key matches, so endpoints can never
        be paired across a different regime or communication radius.
        """

        return (
            self.seed,
            self.phase,
            self.event_step,
            self.adaptation_step,
            self.train_regime,
            self.eval_regime,
            self.communication_radius,
        )


def derive_records_from_join(
    evidence: tuple[EvaluationEvidence, ...],
    *,
    run_id: str,
    domain: str,
    schedule_type: str,
    declared_algorithms: Mapping[str, str],
    reference_name: str,
    oracle_name: str,
) -> tuple[EvaluationRecord, ...]:
    """Central derivation: join reference/oracle per slice and derive metrics.

    Requirements enforced:
    - every slice must contain exactly one row per each of the declared
      algorithms (no duplicates, no undeclared, no missing);
    - each row's ``access_class`` must match its declared role;
    - normalization endpoints come from the joined reference/oracle raw returns
      on the SAME slice key.

    Returns one centrally-derived EvaluationRecord per input evidence row.
    """

    declared = dict(declared_algorithms)
    expected_names = set(declared)
    if reference_name not in expected_names or oracle_name not in expected_names:
        raise ValueError("reference/oracle names must be among the declared algorithms.")

    by_slice: dict[tuple, dict[str, EvaluationEvidence]] = {}
    for item in evidence:
        if item.algorithm not in expected_names:
            raise ValueError(
                f"undeclared algorithm {item.algorithm!r} in evidence (declared: {sorted(expected_names)})."
            )
        if item.access_class != declared[item.algorithm]:
            raise ValueError(
                f"algorithm {item.algorithm!r} evidence access_class {item.access_class!r} "
                f"does not match declared role {declared[item.algorithm]!r}."
            )
        key = item.slice_key()
        slice_map = by_slice.setdefault(key, {})
        if item.algorithm in slice_map:
            raise ValueError(f"duplicate algorithm {item.algorithm!r} on slice {key!r}.")
        slice_map[item.algorithm] = item

    if not by_slice:
        raise ValueError("no evidence rows to derive.")

    records: list[EvaluationRecord] = []
    for key, slice_map in by_slice.items():
        present = set(slice_map)
        if present != expected_names:
            missing = sorted(expected_names - present)
            extra = sorted(present - expected_names)
            raise ValueError(
                f"slice {key!r} must contain exactly the four declared algorithms; "
                f"missing={missing}, unexpected={extra}."
            )
        reference_raw = slice_map[reference_name].raw_return
        oracle_raw = slice_map[oracle_name].raw_return
        for item in slice_map.values():
            records.append(
                _derive_one(
                    item,
                    reference_raw=reference_raw,
                    oracle_raw=oracle_raw,
                    run_id=run_id,
                    domain=domain,
                    schedule_type=schedule_type,
                )
            )
    return tuple(records)


def derive_record(
    evidence: EvaluationEvidence,
    *,
    reference_raw: float,
    oracle_raw: float,
    run_id: str,
    domain: str,
    schedule_type: str,
) -> EvaluationRecord:
    """Derive one EvaluationRecord from raw evidence + measured endpoints.

    Single-row primitive used by the join and by tests. The reference/oracle raw
    endpoints are the MEASURED raw returns of the reference/oracle algorithms on
    the same slice -- never supplied by a domain.
    """

    return _derive_one(
        evidence,
        reference_raw=reference_raw,
        oracle_raw=oracle_raw,
        run_id=run_id,
        domain=domain,
        schedule_type=schedule_type,
    )


def _derive_one(
    evidence: EvaluationEvidence,
    *,
    reference_raw: float,
    oracle_raw: float,
    run_id: str,
    domain: str,
    schedule_type: str,
) -> EvaluationRecord:
    """Derive one record from raw evidence and measured reference/oracle raws."""

    norm, norm_reason = _derive_normalized_return(evidence.raw_return, reference_raw, oracle_raw)
    dec_gap, dec_reason = _derive_decentralization_gap(evidence, norm)
    rec_gap, rec_gap_reason = _derive_recovery_gap(evidence, reference_raw, oracle_raw)
    rec_time, rec_time_reason = _derive_recovery_time(evidence, reference_raw, oracle_raw)
    # Communication cost is the sum of delivered payload elements. It MUST equal
    # delivered_payload_elements, so we also serialize the raw delivery facts on
    # the record for independent disk recomputation (Req 4).
    delivered_payload_elements = evidence.delivery.delivered_payload_elements
    comm_cost = communication_cost([float(delivered_payload_elements)])

    reasons: dict[str, str] = dict(evidence.na_reasons)
    for key, reason in (
        ("normalized_return", norm_reason),
        ("decentralization_gap", dec_reason),
        ("recovery_gap", rec_gap_reason),
        ("recovery_time", rec_time_reason),
    ):
        if reason is not None:
            reasons.setdefault(key, reason)

    return EvaluationRecord(
        run_id=run_id,
        seed=evidence.seed,
        domain=domain,
        algorithm=evidence.algorithm,
        phase=evidence.phase,
        event_step=evidence.event_step,
        schedule_type=schedule_type,
        train_regime=evidence.train_regime,
        eval_regime=evidence.eval_regime,
        normalized_return=norm,
        recovery_gap=rec_gap,
        recovery_time=rec_time,
        communication_cost=comm_cost,
        decentralization_gap=dec_gap,
        wrong_intervention_rate=None,
        diagnostic_accuracy=None,
        communication_radius=evidence.communication_radius,
        adaptation_step=None if evidence.adaptation_step is None else float(evidence.adaptation_step),
        access_class=evidence.access_class,
        raw_return=float(evidence.raw_return),
        reference_raw_return=float(reference_raw),
        oracle_raw_return=float(oracle_raw),
        delivered_message_count=evidence.delivery.delivered_message_count,
        delivered_payload_elements=delivered_payload_elements,
        emitted_message_count=evidence.delivery.emitted_message_count,
        na_reasons=reasons,
    )


def _derive_normalized_return(raw: float, reference: float, oracle: float) -> tuple[float | None, str | None]:
    """Derive normalized return from measured reference/oracle raw endpoints."""

    denominator = oracle - reference
    if denominator == 0.0:
        return None, "zero_normalization_denominator"
    if denominator < 0.0:
        return None, "reference_above_oracle_invalid_pairing"
    return normalized_return(raw, reference, oracle), None


def _derive_decentralization_gap(evidence: EvaluationEvidence, norm: float | None) -> tuple[float | None, str | None]:
    """Derive decentralization gap for non-oracle rows only."""

    if evidence.access_class == ROLE_ORACLE:
        return None, "decentralization_gap_undefined_for_oracle_row"
    if norm is None:
        return None, "normalized_return_unavailable"
    return decentralization_gap(1.0, norm), None


def _derive_recovery_gap(evidence: EvaluationEvidence, reference_raw: float, oracle_raw: float) -> tuple[float | None, str | None]:
    """Derive recovery gap only when genuine recovery evidence exists."""

    if evidence.recovery_return_trace is None or evidence.recovery_reference_raw is None:
        return None, "no_return_to_regime_recovery_protocol"
    denominator = oracle_raw - reference_raw
    if denominator <= 0.0:
        return None, "zero_normalization_denominator"
    reference_norm = normalized_return(evidence.recovery_reference_raw, reference_raw, oracle_raw)
    recovered_norm = normalized_return(evidence.recovery_return_trace[-1], reference_raw, oracle_raw)
    return recovery_gap(reference_norm, recovered_norm), None


def _derive_recovery_time(evidence: EvaluationEvidence, reference_raw: float, oracle_raw: float) -> tuple[float | None, str | None]:
    """Derive recovery time only from a genuine post-return adaptation trace."""

    if evidence.recovery_return_trace is None or evidence.recovery_reference_raw is None:
        return None, "no_return_to_regime_recovery_protocol"
    denominator = oracle_raw - reference_raw
    if denominator <= 0.0:
        return None, "zero_normalization_denominator"
    reference_norm = normalized_return(evidence.recovery_reference_raw, reference_raw, oracle_raw)
    threshold = (1.0 - evidence.recovery_epsilon) * reference_norm
    normalized_trace = [normalized_return(value, reference_raw, oracle_raw) for value in evidence.recovery_return_trace]
    index = recovery_time(normalized_trace, threshold)
    if index is None:
        return None, "recovery_threshold_not_reached"
    return float(index), None


def _require_finite(value: float, name: str) -> None:
    """Validate finite non-bool numeric evidence input."""

    if type(value) not in (int, float) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"EvaluationEvidence {name} must be a finite non-bool number.")

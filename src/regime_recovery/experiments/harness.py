"""Common evidence harness: registry, runner, and disk validator.

One small, readable path turns a domain's raw per-algorithm evidence into the
standard evidence bundle. A researcher can follow it in three functions:

    run_domain(adapter)          -> call producer once, derive records, write bundle
    _build_bundle(...)           -> metrics.csv + six plots + sidecars in a staging dir
    validate_run(domain_id, dir) -> re-read the bundle and re-check the science

Flow:

    registered DomainAdapter
      -> one producer() call returning raw EvaluationEvidence (+ sidecar facts)
      -> central derive_records_from_join (reference/oracle join, four algorithms)
      -> metrics.csv (raw fields included) + six standard plots + sidecars
      -> hashed manifest.json (via output_manifest)

Registration is a plain dict mapping domain id -> DomainAdapter. New scientific
domains are added to the table in ``domains/__init__`` and implement the same
adapter interface. There is no capability/receipt/authority machinery: the
runner owns the output and ``validate_run`` independently re-derives the metrics
from the serialized raw fields.

Hidden-state access: none; this module orchestrates records and files only.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from regime_recovery.algorithms.roles import (
    AlgorithmRole,
    oracle_algorithm,
    reference_algorithm,
    validate_four_algorithm_invariant,
)
from regime_recovery.core.evidence import (
    ROLE_COMMUNICATION,
    ROLE_ORACLE,
    ROLE_REFERENCE,
    EvaluationEvidence,
    normalized_return,
)
from regime_recovery.core.logging import EvaluationRecord, write_metrics_csv
from regime_recovery.core.evidence import derive_records_from_join
from regime_recovery.experiments.output_manifest import (
    read_manifest,
    resolve_run_dir,
    verify_manifest_on_disk,
    write_run_directory,
)
from regime_recovery.experiments.plots import generate_common_plots, required_plot_files

# Closed set of NA reason codes accepted on records: domain-declared plus the
# reasons central derivation itself produces (degenerate normalization, etc.).
_CLOSED_NA_REASONS = frozenset(
    {
        # domain-declared
        "no_intervention_task",
        "no_diagnosis_task",
        "coverage_search_has_no_intervention_task",
        "coverage_search_has_no_diagnosis_task",
        "no_return_to_regime_recovery_protocol",
        "coverage_events_are_not_return_to_regime_protocol",
        # radius-sweep applicability: the random-event radii are regime-confounded,
        # so the common communication_radius plot is explicit NA (Req 5).
        "no_controlled_radius_sweep",
        "fewer_than_two_radius_or_budget_settings",
        # central-derived
        "zero_normalization_denominator",
        "reference_above_oracle_invalid_pairing",
        "normalized_return_unavailable",
        "decentralization_gap_undefined_for_oracle_row",
        "recovery_threshold_not_reached",
    }
)


# Producer returns raw evidence; sidecar writer gets ONLY the sidecars directory
# plus the derived records and retained raw evidence to write sidecar files from.
EvidenceProducer = Callable[..., Sequence[EvaluationEvidence]]
SidecarWriter = Callable[[Path, tuple[EvaluationRecord, ...], tuple[EvaluationEvidence, ...]], None]
SidecarValidator = Callable[[Path, tuple[EvaluationRecord, ...]], None]


@dataclass(frozen=True, slots=True)
class DomainAdapter:
    """Registration record for one evidence domain.

    - ``domain_id`` / ``run_id`` / ``schedule_type``: identity stamped on records
      and used to build the run directory ``<output>/<domain_id>/<run_id>``.
    - ``roles``: the four AlgorithmRole entries (invariant enforced here).
    - ``producer``: callable returning ONLY raw EvaluationEvidence, called once.
    - ``sidecar_writer``: optional writer given the sidecars/ directory.
    - ``sidecar_validators``: optional value-level checks run by ``validate_run``.
    """

    domain_id: str
    run_id: str
    schedule_type: str
    roles: tuple[AlgorithmRole, ...]
    producer: EvidenceProducer
    sidecar_writer: SidecarWriter | None = None
    sidecar_validators: tuple[SidecarValidator, ...] = ()

    def __post_init__(self) -> None:
        for name in ("domain_id", "run_id", "schedule_type"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(f"DomainAdapter {name} must be a non-empty string.")
        if not callable(self.producer):
            raise ValueError("DomainAdapter producer must be callable.")
        validate_four_algorithm_invariant(self.roles)

    def declared_algorithms(self) -> dict[str, str]:
        """Return mapping algorithm_name -> declared access_class."""

        return {role.algorithm.name: role.access_class for role in self.roles}


# ------------------------------- registry ------------------------------------

_REGISTRY: dict[str, DomainAdapter] = {}

# Bare by-id bootstrap table (Req 1). Maps each known domain id to the module
# that registers it. On a miss, ``get_domain`` imports exactly that module, whose
# import registers the adapter. This lets a fresh process do
#
#     from regime_recovery.experiments import run_domain
#     run_domain('robotics', out)
#
# without the caller importing ``regime_recovery.domains``. It is an explicit
# lazy table, NOT plugin discovery: adding a domain means adding one line here.
_BOOTSTRAP: dict[str, str] = {
    "robotics": "regime_recovery.domains.robotics",
    "smoke_test_only": "regime_recovery.domains.communication_matrix_toy",
}


def register_domain(adapter: DomainAdapter) -> DomainAdapter:
    """Register an adapter under its domain id (idempotent for the same object)."""

    if type(adapter) is not DomainAdapter:
        raise ValueError("register_domain requires a DomainAdapter.")
    existing = _REGISTRY.get(adapter.domain_id)
    if existing is not None and existing is not adapter:
        raise ValueError(f"duplicate domain id {adapter.domain_id!r} registered with a different adapter.")
    _REGISTRY[adapter.domain_id] = adapter
    return adapter


def _bootstrap_domain(domain_id: str) -> None:
    """Import the module that registers ``domain_id`` (explicit lazy table)."""

    module_name = _BOOTSTRAP.get(domain_id)
    if module_name is None:
        return
    import importlib

    module = importlib.import_module(module_name)
    # Each bootstrap module exposes a ``<domain>_domain_adapter`` factory; build
    # the adapter whose id matches and register it exactly once. We look up the
    # factory for THIS domain id rather than registering every factory, so a
    # second bootstrap call cannot register a fresh (unequal) duplicate adapter.
    factory_name = {
        "robotics": "robotics_domain_adapter",
        "smoke_test_only": "consensus_domain_adapter",
    }.get(domain_id)
    factory = getattr(module, factory_name, None) if factory_name else None
    if factory is not None and domain_id not in _REGISTRY:
        register_domain(factory())


def get_domain(domain_id: str) -> DomainAdapter:
    """Return the registered adapter for a domain id (lazily bootstrapping it)."""

    if domain_id not in _REGISTRY:
        _bootstrap_domain(domain_id)
    if domain_id not in _REGISTRY:
        raise KeyError(f"no domain registered under id: {domain_id}")
    return _REGISTRY[domain_id]


def registered_domain_ids() -> tuple[str, ...]:
    """Return sorted registered domain ids (bootstrapping all known domains)."""

    for domain_id in _BOOTSTRAP:
        if domain_id not in _REGISTRY:
            _bootstrap_domain(domain_id)
    return tuple(sorted(_REGISTRY))


# ------------------------------- runner --------------------------------------


def derive_domain_records(
    adapter: DomainAdapter, **producer_kwargs
) -> tuple[tuple[EvaluationRecord, ...], tuple[EvaluationEvidence, ...]]:
    """Call the producer once and centrally derive records (no disk writes).

    Returns ``(records, raw_evidence)`` so the raw producer result is reused for
    sidecars without a second invocation.
    """

    raw = tuple(adapter.producer(**producer_kwargs))
    return _derive(adapter, raw), raw


def run_domain(
    domain_id: str,
    output_dir: str | Path,
    **producer_kwargs,
) -> tuple[tuple[EvaluationRecord, ...], tuple[EvaluationEvidence, ...]]:
    """Run a registered domain by id: producer once -> derive -> write bundle.

    Returns ``(records, raw_evidence)``. The producer is invoked EXACTLY ONCE;
    its immutable raw result is reused for derivation and (via the adapter's
    sidecar writer) for sidecars.
    """

    adapter = get_domain(domain_id)
    records, raw = derive_domain_records(adapter, **producer_kwargs)
    write_domain_bundle(adapter, records, raw, output_dir)
    return records, raw


def write_domain_bundle(
    adapter: DomainAdapter,
    records: tuple[EvaluationRecord, ...],
    raw: tuple[EvaluationEvidence, ...],
    output_dir: str | Path,
) -> Path:
    """Write metrics.csv + six plots + sidecars + manifest for derived records.

    The runner owns the run directory. The sidecar writer is handed ONLY the
    sidecars/ directory (plus records and retained raw evidence).
    """

    run_dir = resolve_run_dir(output_dir, adapter.domain_id, adapter.run_id)

    def build(staging: Path) -> None:
        write_metrics_csv(records, staging / "metrics.csv")
        generate_common_plots(records, staging / "plots")
        if adapter.sidecar_writer is not None:
            sidecar_dir = staging / "sidecars"
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            adapter.sidecar_writer(sidecar_dir, records, raw)

    write_run_directory(run_dir, build)
    return run_dir


def _derive(adapter: DomainAdapter, raw: tuple[EvaluationEvidence, ...]) -> tuple[EvaluationRecord, ...]:
    """Validate the raw producer output and centrally derive records."""

    for item in raw:
        if type(item) is not EvaluationEvidence:
            raise ValueError(
                "producers must yield only raw EvaluationEvidence; "
                f"got {type(item).__name__} for domain {adapter.domain_id}."
            )
    if not raw:
        raise ValueError(f"producer for {adapter.domain_id} yielded no evidence.")

    records = derive_records_from_join(
        raw,
        run_id=adapter.run_id,
        domain=adapter.domain_id,
        schedule_type=adapter.schedule_type,
        declared_algorithms=adapter.declared_algorithms(),
        reference_name=reference_algorithm(adapter.roles).name,
        oracle_name=oracle_algorithm(adapter.roles).name,
    )
    _check_closed_na_reasons(records)
    return records


def _check_closed_na_reasons(records: tuple[EvaluationRecord, ...]) -> None:
    """Reject any NA reason that is not a closed enumerated code."""

    for record in records:
        for metric, reason in record.na_reasons.items():
            if reason not in _CLOSED_NA_REASONS:
                raise ValueError(f"record carries a non-closed NA reason for {metric!r}: {reason!r}.")


# ------------------------------- validator -----------------------------------


def validate_run(domain_id: str, run_dir: str | Path) -> None:
    """Re-read a run directory and re-check its science against the manifest.

    Reruns NO stochastic producer. It:
    - verifies every file against the hashed manifest (existence + hash + no
      unexpected artifact);
    - parses metrics.csv and checks identity, the four declared algorithms per
      slice with correct roles, and metric arithmetic recomputed from the
      serialized raw fields;
    - confirms the six plots are present and nonempty;
    - runs the adapter's sidecar validators.
    """

    adapter = get_domain(domain_id)
    directory = Path(run_dir)

    manifest = read_manifest(directory)
    if not manifest:
        raise ValueError("run has no manifest.json.")
    verify_manifest_on_disk(directory, manifest)

    # Six plots present, current, nonempty.
    plot_files = {Path(name).name for name in manifest if Path(name).parent.name == "plots"}
    missing = set(required_plot_files()) - plot_files
    if missing:
        raise ValueError(f"run is missing required common plots: {sorted(missing)}.")
    for name in manifest:
        if Path(name).parent.name == "plots":
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"common plot missing or empty: {name!r}.")

    if "metrics.csv" not in manifest:
        raise ValueError("metrics.csv is not manifest-tracked.")
    rows = _parse_metrics_csv(directory / "metrics.csv")
    _validate_rows(adapter, rows)

    for validator in adapter.sidecar_validators:
        validator(directory, rows)


def _parse_metrics_csv(path: Path) -> tuple[Mapping[str, str], ...]:
    """Parse metrics.csv into raw string rows."""

    with path.open(newline="") as handle:
        return tuple(dict(row) for row in csv.DictReader(handle))


def _validate_rows(adapter: DomainAdapter, rows: tuple[Mapping[str, str], ...]) -> None:
    """Check identity, four-algorithm slices, roles, and metric arithmetic."""

    if not rows:
        raise ValueError("metrics.csv has no data rows.")

    declared = adapter.declared_algorithms()
    reference_name = reference_algorithm(adapter.roles).name
    oracle_name = oracle_algorithm(adapter.roles).name

    for row in rows:
        if row["domain"] != adapter.domain_id or row["run_id"] != adapter.run_id or row["schedule_type"] != adapter.schedule_type:
            raise ValueError("a CSV row's identity does not match the registered adapter.")
        algorithm = row["algorithm"]
        if algorithm not in declared:
            raise ValueError(f"CSV row has undeclared algorithm {algorithm!r}.")
        if row["access_class"] != declared[algorithm]:
            raise ValueError(f"CSV access_class for {algorithm!r} does not match its declared role.")

    # Complete-slice: exactly one row per declared algorithm per canonical slice.
    # event_step is part of the serialized canonical slice key (Req 3), matching
    # EvaluationEvidence.slice_key() used by derive_records_from_join.
    by_slice: dict[tuple, dict[str, Mapping[str, str]]] = {}
    for row in rows:
        key = (
            row["seed"],
            row["phase"],
            row["event_step"],
            row["train_regime"],
            row["eval_regime"],
            row["communication_radius"],
            row["adaptation_step"],
        )
        slice_map = by_slice.setdefault(key, {})
        if row["algorithm"] in slice_map:
            raise ValueError(f"duplicate algorithm {row['algorithm']!r} on slice {key!r}.")
        slice_map[row["algorithm"]] = row

    expected = set(declared)
    for key, slice_map in by_slice.items():
        if set(slice_map) != expected:
            raise ValueError(f"slice {key!r} must contain exactly the four declared algorithms; got {sorted(slice_map)}.")
        _check_slice_arithmetic(slice_map, reference_name, oracle_name)


def _check_slice_arithmetic(slice_map: Mapping[str, Mapping[str, str]], reference_name: str, oracle_name: str) -> None:
    """Recompute normalized return / decentralization gap / communication cost.

    Everything is recomputed from the serialized raw CSV fields so a tampered
    metric is rejected: communication_cost must equal delivered_payload_elements
    (Req 4), and normalized_return/decentralization_gap must match the raw join.
    """

    reference_raw = _num(slice_map[reference_name]["raw_return"])
    oracle_raw = _num(slice_map[oracle_name]["raw_return"])
    for algorithm, row in slice_map.items():
        # Communication cost is recomputed straight from the serialized raw
        # delivery facts: it must equal the delivered payload elements exactly.
        delivered = int(row["delivered_payload_elements"])
        stored_cost = _num(row["communication_cost"])
        if stored_cost != float(delivered):
            raise ValueError(
                f"row {algorithm!r} communication_cost {stored_cost} does not equal "
                f"delivered_payload_elements {delivered} (payload scalar elements)."
            )
        # The stored reference/oracle raw endpoints must match the joined rows.
        if _num(row["reference_raw_return"]) != reference_raw or _num(row["oracle_raw_return"]) != oracle_raw:
            raise ValueError(f"row {algorithm!r} raw endpoints disagree with the joined reference/oracle raws.")
        raw = _num(row["raw_return"])
        stored_norm = _opt_num(row["normalized_return"])
        denominator = oracle_raw - reference_raw
        if denominator <= 0.0:
            if stored_norm is not None:
                raise ValueError(f"row {algorithm!r} has a normalized return despite a degenerate denominator.")
            continue
        expected_norm = normalized_return(raw, reference_raw, oracle_raw)
        if stored_norm is None or abs(stored_norm - expected_norm) > 1e-9:
            raise ValueError(f"row {algorithm!r} normalized_return does not match raw recomputation.")
        # Decentralization gap: 1 - normalized for non-oracle rows, NA for oracle.
        stored_gap = _opt_num(row["decentralization_gap"])
        if row["access_class"] == ROLE_ORACLE:
            if stored_gap is not None:
                raise ValueError("oracle row must have NA decentralization_gap.")
        else:
            expected_gap = 1.0 - expected_norm
            if stored_gap is None or abs(stored_gap - expected_gap) > 1e-9:
                raise ValueError(f"row {algorithm!r} decentralization_gap does not match recomputation.")


def _num(text: str) -> float:
    """Parse a required numeric CSV cell."""

    return float(text)


def _opt_num(text: str) -> float | None:
    """Parse an optional numeric CSV cell (``NA`` -> None)."""

    return None if text == "NA" else float(text)

"""Scientific-correctness tests for the common evidence harness.

These verify the load-bearing behavior: both registered examples run through the
same runner by id, the producer is invoked exactly once, the complete-slice
reference/oracle pairing and metric arithmetic can be recomputed independently
from the serialized raw fields, the consensus raw return is unnormalized negative
MAE, and the six plots / sidecars / manifest are written and re-validated. There
are no adversarial in-process security tests -- correctness comes from the
examples using the harness and from disk-bound validation.
"""

import csv
from pathlib import Path

import pytest

import regime_recovery.domains  # noqa: F401  (populate the registry)
from regime_recovery.core.evidence import ROLE_ORACLE, ROLE_REFERENCE
from regime_recovery.core.metrics import normalized_return
from regime_recovery.domains.communication_matrix_toy import consensus_evidence
from regime_recovery.experiments.harness import (
    DomainAdapter,
    derive_domain_records,
    get_domain,
    registered_domain_ids,
    run_domain,
    validate_run,
)
from regime_recovery.experiments.plots import required_plot_files

_EXAMPLES = {
    "robotics": dict(seeds=(0,), horizon=20),
    "smoke_test_only": dict(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seeds=(0,)),
}


def test_both_examples_registered() -> None:
    """Both current examples are registered under stable ids."""

    assert {"robotics", "smoke_test_only"} <= set(registered_domain_ids())


@pytest.mark.parametrize("domain_id,kwargs", list(_EXAMPLES.items()))
def test_example_uses_runner_and_four_algorithms(domain_id, kwargs) -> None:
    """Each example derives records for exactly its four declared algorithms."""

    adapter = get_domain(domain_id)
    records, _ = derive_domain_records(adapter, **kwargs)
    declared = adapter.declared_algorithms()
    assert len(declared) == 4
    assert {r.algorithm for r in records} == set(declared)
    for record in records:
        assert record.access_class == declared[record.algorithm]


@pytest.mark.parametrize("domain_id,kwargs", list(_EXAMPLES.items()))
def test_producer_invoked_exactly_once(domain_id, kwargs) -> None:
    """The runner invokes the producer exactly once per run."""

    adapter = get_domain(domain_id)
    calls = {"n": 0}
    original = adapter.producer

    def counting(**producer_kwargs):
        calls["n"] += 1
        return original(**producer_kwargs)

    counted = DomainAdapter(
        domain_id=adapter.domain_id,
        run_id=adapter.run_id,
        schedule_type=adapter.schedule_type,
        roles=adapter.roles,
        producer=counting,
        sidecar_writer=adapter.sidecar_writer,
        sidecar_validators=adapter.sidecar_validators,
    )
    derive_domain_records(counted, **kwargs)
    assert calls["n"] == 1


@pytest.mark.parametrize("domain_id,kwargs", list(_EXAMPLES.items()))
def test_complete_slice_pairing_and_arithmetic_recomputed(domain_id, kwargs) -> None:
    """Recompute normalized return from the joined reference/oracle raw per slice."""

    adapter = get_domain(domain_id)
    records, _ = derive_domain_records(adapter, **kwargs)
    reference_name = next(r.algorithm.name for r in adapter.roles if r.access_class == ROLE_REFERENCE)
    oracle_name = next(r.algorithm.name for r in adapter.roles if r.access_class == ROLE_ORACLE)

    by_slice: dict[tuple, dict[str, object]] = {}
    for record in records:
        key = (record.seed, record.phase)
        by_slice.setdefault(key, {})[record.algorithm] = record

    for key, slice_map in by_slice.items():
        assert set(slice_map) == set(adapter.declared_algorithms())
        reference_raw = slice_map[reference_name].raw_return
        oracle_raw = slice_map[oracle_name].raw_return
        for record in slice_map.values():
            # Stored endpoints must equal the joined reference/oracle raws.
            assert record.reference_raw_return == reference_raw
            assert record.oracle_raw_return == oracle_raw
            if oracle_raw - reference_raw > 0:
                expected = normalized_return(record.raw_return, reference_raw, oracle_raw)
                assert record.normalized_return == pytest.approx(expected)
            else:
                assert record.normalized_return is None  # degenerate denominator -> NA


def test_consensus_raw_return_is_unnormalized_negative_mae() -> None:
    """Consensus raw returns are negative MAE: oracle == 0, reference < 0 somewhere."""

    evidence = consensus_evidence(initial_agents=3, final_agents=6, add_every=2, settle_rounds=2, seed=7)
    oracle = [e.raw_return for e in evidence if e.algorithm == "OracleAverage"]
    reference = [e.raw_return for e in evidence if e.algorithm == "StaticLocalOnly"]
    assert all(abs(v) < 1e-12 for v in oracle)
    assert any(v < -1e-9 for v in reference)


@pytest.mark.parametrize("domain_id,kwargs", list(_EXAMPLES.items()))
def test_bare_by_id_runner_writes_and_validates(domain_id, kwargs, tmp_path: Path) -> None:
    """The bare by-id runner writes the bundle and validate_run re-checks it."""

    records, _ = run_domain(domain_id, tmp_path, **kwargs)
    adapter = get_domain(domain_id)
    run_dir = tmp_path / adapter.domain_id / adapter.run_id

    # Six plots present and nonempty.
    assert sorted(p.name for p in (run_dir / "plots").iterdir()) == sorted(required_plot_files())
    for plot in (run_dir / "plots").iterdir():
        assert plot.stat().st_size > 0
    assert (run_dir / "manifest.json").exists()

    validate_run(domain_id, run_dir)


@pytest.mark.parametrize("domain_id,kwargs", list(_EXAMPLES.items()))
def test_csv_round_trip_recomputes_metrics(domain_id, kwargs, tmp_path: Path) -> None:
    """metrics.csv includes raw fields and re-derives normalized_return from them."""

    records, _ = run_domain(domain_id, tmp_path, **kwargs)
    adapter = get_domain(domain_id)
    run_dir = tmp_path / adapter.domain_id / adapter.run_id
    with (run_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == len(records)
    for row in rows:
        assert row["raw_return"] != "NA"
        assert row["reference_raw_return"] != "NA"
        assert row["oracle_raw_return"] != "NA"
        raw = float(row["raw_return"])
        reference = float(row["reference_raw_return"])
        oracle = float(row["oracle_raw_return"])
        if oracle - reference > 0:
            expected = normalized_return(raw, reference, oracle)
            assert float(row["normalized_return"]) == pytest.approx(expected)
        else:
            assert row["normalized_return"] == "NA"


def test_validate_run_detects_csv_tamper(tmp_path: Path) -> None:
    """Editing metrics.csv after writing is caught by validate_run (hash mismatch)."""

    run_domain("robotics", tmp_path, seeds=(0,), horizon=20)
    run_dir = tmp_path / "robotics" / "coverage_search"
    metrics = run_dir / "metrics.csv"
    metrics.write_text(metrics.read_text() + "\n# tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_run("robotics", run_dir)


def test_stale_generated_files_removed_on_rerun(tmp_path: Path) -> None:
    """A stale plot in a prior manifest is removed on the next run."""

    import json

    run_domain("robotics", tmp_path, seeds=(0,), horizon=20)
    run_dir = tmp_path / "robotics" / "coverage_search"
    stale = run_dir / "plots" / "stale_metric.png"
    stale.write_text("stale")
    manifest = run_dir / "manifest.json"
    data = json.loads(manifest.read_text())
    data["files"]["plots/stale_metric.png"] = "deadbeef"
    manifest.write_text(json.dumps(data))

    run_domain("robotics", tmp_path, seeds=(0,), horizon=20)
    assert not stale.exists()
    assert sorted(p.name for p in (run_dir / "plots").iterdir()) == sorted(required_plot_files())


def test_unregistered_domain_id_cannot_be_run(tmp_path: Path) -> None:
    """Running an unregistered id fails (must be in the registry table)."""

    with pytest.raises(KeyError, match="no domain registered"):
        run_domain("not_a_real_domain", tmp_path)


def test_producer_returning_non_evidence_rejected(tmp_path: Path) -> None:
    """A producer that yields non-EvaluationEvidence is rejected by the runner."""

    adapter = get_domain("robotics")
    bad = DomainAdapter(
        domain_id="fake_dom",
        run_id="fake_run",
        schedule_type="fake_sched",
        roles=adapter.roles,
        producer=lambda **_: ({"normalized_return": 0.5},),
    )
    from regime_recovery.experiments.harness import register_domain

    register_domain(bad)
    with pytest.raises(ValueError, match="only raw EvaluationEvidence"):
        run_domain("fake_dom", tmp_path)


def test_bare_by_id_registration_in_fresh_subprocess(tmp_path: Path) -> None:
    """Req 1: run_domain works in a fresh process with PYTHONPATH=src only.

    The child imports ONLY ``regime_recovery.experiments`` (not
    ``regime_recovery.domains``) and runs both examples by id, so the lazy
    by-id bootstrap must register the adapters without the caller importing the
    domains package.
    """

    import os
    import subprocess
    import sys
    import textwrap

    src_dir = Path(__file__).resolve().parents[1] / "src"
    code = textwrap.dedent(
        f"""
        from regime_recovery.experiments import run_domain, validate_run
        from pathlib import Path
        out = {str(tmp_path)!r}
        r, _ = run_domain('robotics', out, seeds=(0,), horizon=12)
        validate_run('robotics', Path(out) / 'robotics' / 'coverage_search')
        c, _ = run_domain('smoke_test_only', out,
                          initial_agents=3, final_agents=5, add_every=2, settle_rounds=1, seeds=(0,))
        validate_run('smoke_test_only', Path(out) / 'smoke_test_only' / 'growing_consensus')
        print('OK', len(r), len(c))
        """
    )
    env = dict(os.environ, PYTHONPATH=str(src_dir), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith("OK")


def test_event_step_round_trip_and_slice_validation(tmp_path: Path) -> None:
    """Req 3: event_step is serialized and part of the disk slice key.

    A tampered event_step splits a canonical slice into incomplete groups, so
    validate_run rejects it (the four-algorithm slice check fails).
    """

    run_domain("robotics", tmp_path, seeds=(0,), horizon=12)
    run_dir = tmp_path / "robotics" / "coverage_search"
    metrics = run_dir / "metrics.csv"

    with metrics.open() as handle:
        rows = list(csv.DictReader(handle))
    # event_step is present and equals phase for robotics.
    assert all(row["event_step"] == row["phase"] for row in rows)

    # Tamper ONE row's event_step; this breaks its slice completeness. Rehash the
    # manifest so the hash check passes and the slice check is what fires.
    lines = metrics.read_text().splitlines()
    header = lines[0].split(",")
    idx = header.index("event_step")
    parts = lines[1].split(",")
    parts[idx] = str(int(parts[idx]) + 10_000)
    lines[1] = ",".join(parts)
    metrics.write_text("\n".join(lines) + "\n")
    _rehash_manifest(run_dir)

    with pytest.raises(ValueError, match="exactly the four declared algorithms"):
        validate_run("robotics", run_dir)


def test_communication_cost_disk_tamper_rejected(tmp_path: Path) -> None:
    """Req 4: communication_cost must equal delivered_payload_elements on disk.

    Editing communication_cost away from delivered_payload_elements (and
    rehashing the manifest) is rejected by validate_run's recomputation.
    """

    run_domain("robotics", tmp_path, seeds=(0,), horizon=12)
    run_dir = tmp_path / "robotics" / "coverage_search"
    metrics = run_dir / "metrics.csv"

    lines = metrics.read_text().splitlines()
    header = lines[0].split(",")
    cost_idx = header.index("communication_cost")
    # Find a communicating row whose delivered payload elements are nonzero.
    payload_idx = header.index("delivered_payload_elements")
    target = None
    for i in range(1, len(lines)):
        parts = lines[i].split(",")
        if int(parts[payload_idx]) > 0:
            target = i
            parts[cost_idx] = str(float(parts[cost_idx]) + 1.0)
            lines[i] = ",".join(parts)
            break
    assert target is not None, "expected at least one communicating row"
    metrics.write_text("\n".join(lines) + "\n")
    _rehash_manifest(run_dir)

    with pytest.raises(ValueError, match="communication_cost"):
        validate_run("robotics", run_dir)


def _rehash_manifest(run_dir: Path) -> None:
    """Recompute the manifest hash for a hand-edited file so hash checks pass.

    This lets a test target a SPECIFIC downstream check (slice / arithmetic)
    rather than tripping the manifest hash guard first.
    """

    import hashlib
    import json

    manifest_path = run_dir / "manifest.json"
    data = json.loads(manifest_path.read_text())
    for rel in data["files"]:
        target = run_dir / rel
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        data["files"][rel] = digest
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True))

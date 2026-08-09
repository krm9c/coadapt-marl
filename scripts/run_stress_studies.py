"""Chunkable, deterministic, resumable runner for the regime-recovery stress round.

Subcommands (each chunk writes ONLY raw deterministic CSV/JSON into its own
output directory, so disjoint Sonnet agents never race on a shared file):

    consensus-chunk       --seeds A,B --add-every 1,5,20 --output-dir DIR
    robotics-random-chunk --seeds A,B --output-dir DIR
    robotics-radius-chunk --seeds A,B --output-dir DIR
    aggregate             --input-root DIR --output-dir DIR
    report                --results-dir DIR --output FILE

Raw rows are produced by the FROZEN common harness: the domain producers are
called and records are derived centrally (``derive_records_from_join``) so the
serialized normalized_return / raw endpoints / communication cost come from the
same audited path as the main experiments. Aggregation rejects missing/duplicate
cells and recomputes every summary from the raw rows.

Determinism: every producer is seeded; the same (seed, config) always yields
identical raw rows, so chunks are resumable (re-running a chunk overwrites its own
directory with byte-identical content). Chunks never depend on each other.

Hidden-state access: none; the runner orchestrates producers, records, and files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make src/ and this scripts/ dir importable when run directly.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))

import stress_lib as sl  # noqa: E402
import stress_report as sr  # noqa: E402

from regime_recovery.core.evidence import ROLE_COMMUNICATION, derive_records_from_join  # noqa: E402
from regime_recovery.algorithms.roles import oracle_algorithm, reference_algorithm  # noqa: E402


def _parse_int_list(text: str) -> tuple[int, ...]:
    """Parse a comma-separated int list (e.g. '0,1,2')."""

    return tuple(int(part) for part in text.split(",") if part.strip() != "")


# ---------------------------------------------------------------------------
# Raw-row field schemas (documented output for Sonnet agents).
# ---------------------------------------------------------------------------

CONSENSUS_FIELDS = (
    "seed", "add_every", "change_rate", "algorithm", "round", "n_agents", "agent_added",
    "access_class", "train_regime", "raw_return", "reference_raw_return", "oracle_raw_return",
    "normalized_return", "mean_absolute_error", "target_average", "communication_cost",
    "delivered_payload_elements",
)

ROBOTICS_FIELDS = (
    "seed", "step", "algorithm", "access_class", "train_regime", "events", "coverage",
    "raw_return", "reference_raw_return", "oracle_raw_return", "normalized_return",
    "communication_cost", "delivered_payload_elements",
)

RADIUS_FIELDS = (
    "seed", "radius", "algorithm", "coverage_auc", "final_coverage", "delivered_payload_elements",
)


# ---------------------------------------------------------------------------
# Consensus chunk (Study A).
# ---------------------------------------------------------------------------


def run_consensus_chunk(seeds: tuple[int, ...], add_everys: tuple[int, ...], output_dir: Path) -> None:
    """Produce raw consensus rows for the given (seed x add_every) cells."""

    from regime_recovery.domains.communication_matrix_toy import (
        consensus_algorithm_roles,
        consensus_evidence,
        SMOKE_TEST_DOMAIN,
        CONSENSUS_RUN_ID,
        CONSENSUS_SCHEDULE_TYPE,
    )

    roles = consensus_algorithm_roles()
    declared = {r.algorithm.name: r.access_class for r in roles}
    ref_name = reference_algorithm(roles).name
    orc_name = oracle_algorithm(roles).name

    rows: list[dict] = []
    for add_every in add_everys:
        for seed in seeds:
            raw = consensus_evidence(
                initial_agents=sl.CONSENSUS_INITIAL_AGENTS,
                final_agents=sl.CONSENSUS_FINAL_AGENTS,
                add_every=add_every,
                settle_rounds=sl.CONSENSUS_SETTLE_ROUNDS,
                seeds=(seed,),
            )
            records = derive_records_from_join(
                raw, run_id=CONSENSUS_RUN_ID, domain=SMOKE_TEST_DOMAIN,
                schedule_type=CONSENSUS_SCHEDULE_TYPE, declared_algorithms=declared,
                reference_name=ref_name, oracle_name=orc_name,
            )
            sidecar_by_key = {(e.algorithm, e.seed, e.phase): e.sidecar for e in raw}
            for rec in records:
                sc = sidecar_by_key[(rec.algorithm, rec.seed, rec.phase)]
                rows.append({
                    "seed": rec.seed, "add_every": add_every, "change_rate": 1.0 / add_every,
                    "algorithm": rec.algorithm, "round": rec.phase, "n_agents": sc["n_agents"],
                    "agent_added": sc["agent_added"], "access_class": rec.access_class,
                    "train_regime": rec.train_regime, "raw_return": rec.raw_return,
                    "reference_raw_return": rec.reference_raw_return,
                    "oracle_raw_return": rec.oracle_raw_return,
                    "normalized_return": "NA" if rec.normalized_return is None else rec.normalized_return,
                    "mean_absolute_error": sc["mean_absolute_error"], "target_average": sc["target_average"],
                    "communication_cost": rec.communication_cost,
                    "delivered_payload_elements": rec.delivered_payload_elements,
                })
    tag = f"seeds_{'_'.join(map(str, seeds))}__add_{'_'.join(map(str, add_everys))}"
    sl.write_csv_rows(rows, output_dir / f"consensus_{tag}.csv", CONSENSUS_FIELDS)
    sl.write_json(sl.study_metadata(), output_dir / "study_metadata.json")


# ---------------------------------------------------------------------------
# Robotics random-event chunk (Study B1).
# ---------------------------------------------------------------------------


def run_robotics_random_chunk(seeds: tuple[int, ...], output_dir: Path) -> None:
    """Produce raw robotics random-event coverage rows for the given seeds."""

    from regime_recovery.domains.robotics import (
        coverage_algorithm_roles, coverage_evidence, ROBOTICS_DOMAIN, RUN_ID, SCHEDULE_TYPE,
    )

    roles = coverage_algorithm_roles()
    declared = {r.algorithm.name: r.access_class for r in roles}
    ref_name = reference_algorithm(roles).name
    orc_name = oracle_algorithm(roles).name

    raw = coverage_evidence(seeds=seeds, horizon=sl.ROBOTICS_HORIZON)
    records = derive_records_from_join(
        raw, run_id=RUN_ID, domain=ROBOTICS_DOMAIN, schedule_type=SCHEDULE_TYPE,
        declared_algorithms=declared, reference_name=ref_name, oracle_name=orc_name,
    )
    sidecar_by_key = {(e.algorithm, e.seed, e.phase): e.sidecar for e in raw}
    rows: list[dict] = []
    for rec in records:
        sc = sidecar_by_key[(rec.algorithm, rec.seed, rec.phase)]
        rows.append({
            "seed": rec.seed, "step": rec.phase, "algorithm": rec.algorithm,
            "access_class": rec.access_class, "train_regime": rec.train_regime,
            "events": sc["events"], "coverage": sc["coverage_fraction"],
            "raw_return": rec.raw_return, "reference_raw_return": rec.reference_raw_return,
            "oracle_raw_return": rec.oracle_raw_return,
            "normalized_return": "NA" if rec.normalized_return is None else rec.normalized_return,
            "communication_cost": rec.communication_cost,
            "delivered_payload_elements": rec.delivered_payload_elements,
        })
    tag = f"seeds_{'_'.join(map(str, seeds))}"
    sl.write_csv_rows(rows, output_dir / f"robotics_random_{tag}.csv", ROBOTICS_FIELDS)
    sl.write_json(sl.study_metadata(), output_dir / "study_metadata.json")


# ---------------------------------------------------------------------------
# Robotics controlled-radius chunk (Study B2).
# ---------------------------------------------------------------------------


def run_robotics_radius_chunk(seeds: tuple[int, ...], output_dir: Path) -> None:
    """Produce raw controlled-radius sweep rows for the given seeds."""

    from regime_recovery.domains.robotics import (
        run_controlled_radius_sweep, assert_controlled_sweep_controls_invariant,
    )

    sweep_rows = run_controlled_radius_sweep(
        output_dir=None, seeds=seeds, horizon=sl.ROBOTICS_HORIZON, radii=sl.ROBOTICS_RADII,
    )
    # Correctness checks that remain (Task A): control invariance + zero cost.
    assert_controlled_sweep_controls_invariant(sweep_rows)
    rows = [
        {"seed": r["seed"], "radius": r["radius"], "algorithm": r["algorithm"],
         "coverage_auc": r["coverage_auc"], "final_coverage": r["final_coverage"],
         "delivered_payload_elements": r["delivered_payload_elements"]}
        for r in sweep_rows
    ]
    tag = f"seeds_{'_'.join(map(str, seeds))}"
    sl.write_csv_rows(rows, output_dir / f"robotics_radius_{tag}.csv", RADIUS_FIELDS)
    sl.write_json(sl.study_metadata(), output_dir / "study_metadata.json")


# ---------------------------------------------------------------------------
# Aggregation.
# ---------------------------------------------------------------------------


def run_aggregate(input_root: Path, output_dir: Path) -> None:
    """Collect all chunk raw rows, reject incompleteness, and recompute summaries."""

    consensus_raw = _collect_glob(input_root, "consensus_")
    robotics_raw = _collect_glob(input_root, "robotics_random_")
    radius_raw = _collect_glob(input_root, "robotics_radius_")

    if not consensus_raw or not robotics_raw or not radius_raw:
        raise ValueError(
            f"aggregate needs all three studies; found consensus={len(consensus_raw)} "
            f"robotics_random={len(robotics_raw)} robotics_radius={len(radius_raw)} rows."
        )

    _reject_consensus(consensus_raw)
    _reject_robotics(robotics_raw)
    _reject_radius(radius_raw)

    consensus_agg = sl.aggregate_consensus(consensus_raw)
    robotics_agg = sl.aggregate_robotics_random(robotics_raw)
    radius_agg = sl.aggregate_radius(radius_raw)
    validation = sr.build_formalism_validation(consensus_raw, robotics_raw, radius_raw)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist the concatenated raw rows so `report` reads from one canonical place.
    sl.write_csv_rows(consensus_raw, output_dir / "consensus_raw.csv", CONSENSUS_FIELDS)
    sl.write_csv_rows(robotics_raw, output_dir / "robotics_random_raw.csv", ROBOTICS_FIELDS)
    sl.write_csv_rows(radius_raw, output_dir / "robotics_radius_raw.csv", RADIUS_FIELDS)
    sl.write_json(consensus_agg, output_dir / "consensus_summary.json")
    sl.write_json(robotics_agg, output_dir / "robotics_random_summary.json")
    sl.write_json(radius_agg, output_dir / "robotics_radius_summary.json")
    sl.write_json(validation, output_dir / "formalism_validation.json")
    sl.write_json(sl.study_metadata(), output_dir / "study_metadata.json")
    # Human-readable per-cell summary CSVs.
    _write_consensus_summary_csv(consensus_agg, output_dir / "consensus_summary.csv")
    _write_robotics_summary_csv(robotics_agg, output_dir / "robotics_random_summary.csv")
    _write_radius_summary_csv(radius_agg, output_dir / "robotics_radius_summary.csv")


def _collect_glob(input_root: Path, prefix: str) -> list[dict]:
    """Collect raw rows across all chunk files whose name starts with prefix."""

    rows: list[dict] = []
    for path in sorted(Path(input_root).rglob(f"{prefix}*.csv")):
        # Skip aggregate outputs re-globbed by mistake.
        if path.name.endswith("_summary.csv") or path.name.endswith("_raw.csv"):
            continue
        rows.extend(sl.read_csv_rows(path))
    return rows


def _reject_consensus(rows: list[dict]) -> None:
    """Reject duplicate/missing consensus (seed, add_every, algorithm, round) cells."""

    add_everys = sorted({int(r["add_every"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    algorithms = sorted({r["algorithm"] for r in rows})
    required: set[tuple] = set()
    for add_every in add_everys:
        total_rounds = (sl.CONSENSUS_FINAL_AGENTS - sl.CONSENSUS_INITIAL_AGENTS) * add_every + sl.CONSENSUS_SETTLE_ROUNDS
        for seed in seeds:
            for algorithm in algorithms:
                for rnd in range(total_rounds + 1):
                    required.add((str(seed), str(add_every), algorithm, str(rnd)))
    sl.reject_missing_or_duplicate(rows, ("seed", "add_every", "algorithm", "round"), required, "consensus")


def _reject_robotics(rows: list[dict]) -> None:
    """Reject duplicate/missing robotics (seed, algorithm, step) cells."""

    seeds = sorted({int(r["seed"]) for r in rows})
    algorithms = sorted({r["algorithm"] for r in rows})
    steps = range(sl.ROBOTICS_HORIZON + 1)
    required = {(str(s), a, str(t)) for s in seeds for a in algorithms for t in steps}
    sl.reject_missing_or_duplicate(rows, ("seed", "algorithm", "step"), required, "robotics_random")


def _reject_radius(rows: list[dict]) -> None:
    """Reject duplicate/missing radius (seed, radius, algorithm) cells."""

    seeds = sorted({int(r["seed"]) for r in rows})
    algorithms = sorted({r["algorithm"] for r in rows})
    required = {(str(s), _rfmt(rad), a) for s in seeds for rad in sl.ROBOTICS_RADII for a in algorithms}
    present = {(r["seed"], _rfmt(float(r["radius"])), r["algorithm"]) for r in rows}
    if len(present) != len(rows):
        raise ValueError("robotics_radius: duplicate (seed, radius, algorithm) cell.")
    missing = required - present
    if missing:
        raise ValueError(f"robotics_radius: missing required cells: {sorted(missing)[:10]}...")


def _rfmt(radius: float) -> str:
    """Canonical radius string key for completeness checks."""

    return f"{radius:.2f}"


def _write_consensus_summary_csv(agg: dict, path: Path) -> None:
    fields = ["add_every", "change_rate", "algorithm", "n", "mean_final_normalized_return",
              "std_final_normalized_return", "worst_final_normalized_return", "mean_final_mae",
              "std_final_mae", "worst_final_mae", "mean_post_addition_mae",
              "communication_cost_mean", "communication_cost_std"]
    sl.write_csv_rows([{k: ("NA" if c[k] is None else c[k]) for k in fields} for c in agg["summary"]], path, fields)


def _write_robotics_summary_csv(agg: dict, path: Path) -> None:
    fields = ["algorithm", "n", "mean_final_coverage", "std_final_coverage", "worst_final_coverage",
              "mean_coverage_auc", "std_coverage_auc", "worst_coverage_auc",
              "mean_final_normalized_return", "communication_cost_mean", "worst_seed"]
    sl.write_csv_rows([{k: ("NA" if s[k] is None else s[k]) for k in fields} for s in agg["summary"]], path, fields)


def _write_radius_summary_csv(agg: dict, path: Path) -> None:
    fields = ["radius", "algorithm", "n", "mean_coverage_auc", "std_coverage_auc",
              "worst_coverage_auc", "mean_final_coverage", "delivered_payload_elements_mean"]
    sl.write_csv_rows([{k: ("NA" if c[k] is None else c[k]) for k in fields} for c in agg["summary"]], path, fields)


# ---------------------------------------------------------------------------
# Report.
# ---------------------------------------------------------------------------


def run_report(results_dir: Path, output: Path) -> None:
    """Generate the final HTML report + plots from aggregated CSV/JSON only."""

    import json as _json

    metadata = _json.loads((results_dir / "study_metadata.json").read_text())
    consensus_agg = _json.loads((results_dir / "consensus_summary.json").read_text())
    robotics_agg = _json.loads((results_dir / "robotics_random_summary.json").read_text())
    radius_agg = _json.loads((results_dir / "robotics_radius_summary.json").read_text())
    validation = _json.loads((results_dir / "formalism_validation.json").read_text())

    robotics_raw = sl.read_csv_rows(results_dir / "robotics_random_raw.csv")
    radius_raw = sl.read_csv_rows(results_dir / "robotics_radius_raw.csv")

    output.parent.mkdir(parents=True, exist_ok=True)
    plots_dir = output.parent / "plots"
    plot_names = {
        "consensus": sr.plot_consensus(consensus_agg, consensus_agg["per_seed"], plots_dir),
        "robotics": sr.plot_robotics_random(robotics_agg, robotics_agg["per_seed"], robotics_raw, plots_dir),
        "radius": sr.plot_radius(radius_agg, radius_raw, plots_dir),
    }
    html_text = sr.build_html(metadata, consensus_agg, robotics_agg, radius_agg, validation, plot_names)
    output.write_text(html_text)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the subcommand CLI parser."""

    parser = argparse.ArgumentParser(description="Regime-recovery stress-study chunk runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("consensus-chunk")
    p.add_argument("--seeds", required=True)
    p.add_argument("--add-every", required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("robotics-random-chunk")
    p.add_argument("--seeds", required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("robotics-radius-chunk")
    p.add_argument("--seeds", required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("aggregate")
    p.add_argument("--input-root", required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("report")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch a stress-study subcommand."""

    args = build_parser().parse_args(argv)
    if args.command == "consensus-chunk":
        run_consensus_chunk(_parse_int_list(args.seeds), _parse_int_list(args.add_every), Path(args.output_dir))
    elif args.command == "robotics-random-chunk":
        run_robotics_random_chunk(_parse_int_list(args.seeds), Path(args.output_dir))
    elif args.command == "robotics-radius-chunk":
        run_robotics_radius_chunk(_parse_int_list(args.seeds), Path(args.output_dir))
    elif args.command == "aggregate":
        run_aggregate(Path(args.input_root), Path(args.output_dir))
    elif args.command == "report":
        run_report(Path(args.results_dir), Path(args.output))


if __name__ == "__main__":
    main()

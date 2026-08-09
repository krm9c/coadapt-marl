"""Helper library for the regime-recovery stress-study round.

This is the single small helper module for ``run_stress_studies.py``. It holds:

- predeclared, descriptive simulation thresholds + study metadata (Study A / B1);
- deterministic aggregation from raw chunk rows (rejecting missing/duplicate
  seed/config cells and recomputing every summary from the raw rows);
- the fixed event-window coverage-increment metric for the robotics random-event
  study;
- the formalism/scientific validation JSON builder;
- matplotlib plot helpers and the final HTML report generator.

Nothing here computes normalized return itself: the chunk runners derive records
through the frozen common harness (``derive_records_from_join``) and serialize
raw + derived fields; this module only reads those raw rows and re-checks/re-summarizes.

Hidden-state access: none; this module reads only serialized raw rows and regime
identifier strings, never a full Regime, full graph, or hidden mode.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Predeclared descriptive simulation thresholds and study metadata.
# These are DESCRIPTIVE simulation thresholds, NOT theory. They are written to a
# metadata JSON BEFORE any results are interpreted (the chunk runners write them),
# and the aggregator/report only read them back. Do not tune after results.
# ---------------------------------------------------------------------------

# Study A (consensus): works well / break bands on final normalized return + MAE.
CONSENSUS_THRESHOLDS = {
    "works_well": {"final_normalized_return_min": 0.90, "final_mae_max": 0.05},
    "break": {"final_normalized_return_max": 0.70, "final_mae_min_exclusive": 0.15},
    "note": "descriptive simulation thresholds, not theory",
}

# Study B1 (robotics random-event): works well / break bands on coverage + AUC.
ROBOTICS_THRESHOLDS = {
    "works_well": {"final_coverage_min": 0.80, "coverage_auc_min": 0.55},
    "break": {"final_coverage_max": 0.55, "coverage_auc_max": 0.35},
    "note": "descriptive simulation thresholds, not theory; based on raw task metrics",
}

# Study A predeclared grid + fixed scientific constants.
CONSENSUS_INITIAL_AGENTS = 3
CONSENSUS_FINAL_AGENTS = 10
CONSENSUS_ADD_EVERY_GRID = (1, 2, 5, 10, 20, 40, 60)
# settle_rounds is fixed at 20 for every add_every cell (predeclared; not tuned).
CONSENSUS_SETTLE_ROUNDS = 20
CONSENSUS_SEEDS = tuple(range(10))
# Post-addition MAE window: fixed number of rounds counted immediately AFTER each
# agent-addition round (a change event). Predeclared once, applied to every cell.
CONSENSUS_POST_ADDITION_WINDOW = 3

# Study B1/B2 fixed constants.
ROBOTICS_HORIZON = 150
ROBOTICS_SEEDS = tuple(range(10))
ROBOTICS_EVENT_WINDOW = 5  # 5-step pre/post windows for event-window increments.
ROBOTICS_RADII = (0.0, 0.15, 0.30, 0.45, 0.75)


def study_metadata() -> dict:
    """Return the full predeclared study metadata (thresholds + fixed constants).

    Written to ``study_metadata.json`` by the chunk runners BEFORE results are
    interpreted so the thresholds are frozen up front.
    """

    return {
        "description": "Regime-recovery stress-study round: predeclared descriptive thresholds.",
        "thresholds_are_theory": False,
        "consensus_study_A": {
            "initial_agents": CONSENSUS_INITIAL_AGENTS,
            "final_agents": CONSENSUS_FINAL_AGENTS,
            "add_every_grid": list(CONSENSUS_ADD_EVERY_GRID),
            "settle_rounds": CONSENSUS_SETTLE_ROUNDS,
            "seeds": list(CONSENSUS_SEEDS),
            "post_addition_window_rounds": CONSENSUS_POST_ADDITION_WINDOW,
            "thresholds": CONSENSUS_THRESHOLDS,
        },
        "robotics_random_study_B1": {
            "horizon": ROBOTICS_HORIZON,
            "seeds": list(ROBOTICS_SEEDS),
            "event_window_steps": ROBOTICS_EVENT_WINDOW,
            "thresholds": ROBOTICS_THRESHOLDS,
        },
        "robotics_radius_study_B2": {
            "horizon": ROBOTICS_HORIZON,
            "seeds": list(ROBOTICS_SEEDS),
            "radii": list(ROBOTICS_RADII),
        },
    }


# ---------------------------------------------------------------------------
# Small deterministic statistics (no numpy dependence for pure summaries).
# ---------------------------------------------------------------------------


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean (0.0 for an empty sequence)."""

    return sum(values) / len(values) if values else 0.0


def std(values: Sequence[float]) -> float:
    """Return the population standard deviation (0.0 for <2 values)."""

    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def classify_consensus(final_norm: float | None, final_mae: float) -> str:
    """Classify a consensus cell as works_well / break / transitional.

    works_well: final normalized >= 0.90 AND final MAE <= 0.05.
    break:      final normalized <  0.70 OR  final MAE >  0.15.
    otherwise:  transitional. A missing (NA) normalized return counts as break
    only if MAE also crosses the break band; otherwise transitional.
    """

    wn = CONSENSUS_THRESHOLDS["works_well"]
    bn = CONSENSUS_THRESHOLDS["break"]
    if final_norm is not None and final_norm >= wn["final_normalized_return_min"] and final_mae <= wn["final_mae_max"]:
        return "works_well"
    norm_breaks = final_norm is not None and final_norm < bn["final_normalized_return_max"]
    mae_breaks = final_mae > bn["final_mae_min_exclusive"]
    if norm_breaks or mae_breaks:
        return "break"
    return "transitional"


def classify_robotics(final_coverage: float, coverage_auc: float) -> str:
    """Classify a robotics cell as works_well / break / transitional (raw metrics)."""

    wn = ROBOTICS_THRESHOLDS["works_well"]
    bn = ROBOTICS_THRESHOLDS["break"]
    if final_coverage >= wn["final_coverage_min"] and coverage_auc >= wn["coverage_auc_min"]:
        return "works_well"
    if final_coverage < bn["final_coverage_max"] or coverage_auc < bn["coverage_auc_max"]:
        return "break"
    return "transitional"


# ---------------------------------------------------------------------------
# Raw-row I/O and completeness / duplicate rejection.
# ---------------------------------------------------------------------------


def _rfmt_str(radius: object) -> str:
    """Canonical two-decimal radius string key (matches the runner's completeness check)."""

    return f"{float(radius):.2f}"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a raw CSV into a list of string dict rows."""

    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(rows: Sequence[Mapping[str, object]], path: Path, fieldnames: Sequence[str]) -> None:
    """Write raw rows to CSV deterministically (fixed field order)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def collect_raw_rows(input_root: Path, filename: str) -> list[dict[str, str]]:
    """Collect all raw rows of a given filename under an input root (recursively).

    Each chunk writes its own directory, so we glob for the named file across all
    chunk directories and concatenate. Missing/duplicate cells are rejected by the
    per-study aggregators, not here.
    """

    rows: list[dict[str, str]] = []
    for path in sorted(Path(input_root).rglob(filename)):
        rows.extend(read_csv_rows(path))
    return rows


def reject_missing_or_duplicate(
    rows: Sequence[Mapping[str, str]],
    key_fields: Sequence[str],
    required_cells: set[tuple],
    what: str,
) -> None:
    """Reject duplicate cells and missing required cells (completeness check).

    ``key_fields`` name the columns forming a unique cell key; ``required_cells``
    is the full expected set of cell keys. Raises ValueError on any duplicate or
    any missing required cell.
    """

    seen: set[tuple] = set()
    for row in rows:
        key = tuple(row[f] for f in key_fields)
        if key in seen:
            raise ValueError(f"{what}: duplicate cell {dict(zip(key_fields, key))!r}.")
        seen.add(key)
    present = {tuple(str(v) for v in cell) for cell in required_cells}
    missing = present - {tuple(row[f] for f in key_fields) for row in rows}
    if missing:
        raise ValueError(f"{what}: missing required cells: {sorted(missing)[:10]}... ({len(missing)} total).")


def check_no_nan_inf(rows: Sequence[Mapping[str, str]], numeric_fields: Sequence[str]) -> None:
    """Reject any NaN/inf in the named numeric fields ('NA' text is allowed)."""

    for row in rows:
        for field in numeric_fields:
            text = row.get(field, "NA")
            if text == "NA":
                continue
            value = float(text)
            if not math.isfinite(value):
                raise ValueError(f"non-finite value {value!r} in field {field!r}.")


# ---------------------------------------------------------------------------
# Study A aggregation (consensus).
# ---------------------------------------------------------------------------


def consensus_post_addition_mae(seed_rows: Sequence[Mapping[str, str]], window: int) -> float:
    """Mean MAE over the fixed post-addition window across all addition events.

    For each round r where agent_added is True, average the MAE over rounds
    (r+1 .. r+window) that exist in the trace; then average across events. Returns
    0.0 if there are no addition events in the trace.
    """

    by_round = {int(r["round"]): float(r["mean_absolute_error"]) for r in seed_rows}
    addition_rounds = sorted(int(r["round"]) for r in seed_rows if r["agent_added"] == "True")
    window_maes: list[float] = []
    for add_round in addition_rounds:
        vals = [by_round[rr] for rr in range(add_round + 1, add_round + 1 + window) if rr in by_round]
        if vals:
            window_maes.append(mean(vals))
    return mean(window_maes)


def aggregate_consensus(rows: Sequence[Mapping[str, str]]) -> dict:
    """Aggregate Study A raw rows into per-(add_every, algorithm) summaries.

    Recomputes EVERY summary from the raw rows. Returns a dict with per-cell rows
    and per-seed classification. Assumes rows carry: seed, add_every, change_rate,
    algorithm, round, agent_added, mean_absolute_error, normalized_return,
    delivered_payload_elements, and a final-round marker computed here.
    """

    add_everys = sorted({int(r["add_every"]) for r in rows})
    algorithms = sorted({r["algorithm"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})

    summary_rows: list[dict] = []
    per_seed_rows: list[dict] = []
    for add_every in add_everys:
        for algorithm in algorithms:
            cell = [r for r in rows if int(r["add_every"]) == add_every and r["algorithm"] == algorithm]
            final_norms: list[float] = []
            final_maes: list[float] = []
            mean_maes: list[float] = []
            post_maes: list[float] = []
            comm_costs: list[float] = []
            for seed in seeds:
                seed_rows = [r for r in cell if int(r["seed"]) == seed]
                if not seed_rows:
                    continue
                final_round = max(int(r["round"]) for r in seed_rows)
                final = next(r for r in seed_rows if int(r["round"]) == final_round)
                final_mae = float(final["mean_absolute_error"])
                final_norm = None if final["normalized_return"] == "NA" else float(final["normalized_return"])
                run_maes = [float(r["mean_absolute_error"]) for r in seed_rows]
                post_mae = consensus_post_addition_mae(seed_rows, CONSENSUS_POST_ADDITION_WINDOW)
                comm_cost = sum(int(r["delivered_payload_elements"]) for r in seed_rows)
                if final_norm is not None:
                    final_norms.append(final_norm)
                final_maes.append(final_mae)
                mean_maes.append(mean(run_maes))
                post_maes.append(post_mae)
                comm_costs.append(comm_cost)
                per_seed_rows.append(
                    {
                        "add_every": add_every,
                        "change_rate": 1.0 / add_every,
                        "algorithm": algorithm,
                        "seed": seed,
                        "final_normalized_return": final_norm,
                        "final_mae": final_mae,
                        "mean_mae": mean(run_maes),
                        "post_addition_mae": post_mae,
                        "communication_cost": comm_cost,
                        "classification": classify_consensus(final_norm, final_mae),
                    }
                )
            summary_rows.append(
                {
                    "add_every": add_every,
                    "change_rate": 1.0 / add_every,
                    "algorithm": algorithm,
                    "n": len(final_maes),
                    "mean_final_normalized_return": mean(final_norms) if final_norms else None,
                    "std_final_normalized_return": std(final_norms) if final_norms else None,
                    "worst_final_normalized_return": min(final_norms) if final_norms else None,
                    "mean_final_mae": mean(final_maes),
                    "std_final_mae": std(final_maes),
                    "worst_final_mae": max(final_maes) if final_maes else None,
                    "mean_post_addition_mae": mean(post_maes),
                    "communication_cost_mean": mean(comm_costs),
                    "communication_cost_std": std(comm_costs),
                }
            )
    return {"summary": summary_rows, "per_seed": per_seed_rows, "add_everys": add_everys, "algorithms": algorithms, "seeds": seeds}


# ---------------------------------------------------------------------------
# Study B1 aggregation (robotics random-event) + event-window metric.
# ---------------------------------------------------------------------------


def event_window_increment(coverage_by_step: Mapping[int, float], event_step: int, window: int) -> float | None:
    """Fixed post-event coverage increment over a ``window``-update window.

    With ``window`` updates counted from the event step ``t`` (inclusive of the
    updates at t, t+1, ..., t+window-1), the post-event endpoint is coverage at
    ``t + window - 1`` and the pre-event reference is coverage at ``t - 1``, so
    the increment is ``coverage[t + window - 1] - coverage[t - 1]``. For the
    predeclared ``window = 5`` this is exactly ``coverage[t+4] - coverage[t-1]``.
    Returns None when either index is out of range.
    """

    pre = event_step - 1
    post = event_step + window - 1
    if pre not in coverage_by_step or post not in coverage_by_step:
        return None
    return coverage_by_step[post] - coverage_by_step[pre]


def baseline_pre_event_increment(coverage_by_step: Mapping[int, float], event_step: int, window: int) -> float | None:
    """Baseline pre-event increment: coverage[t-1] - coverage[t-1-window].

    Recorded for comparison against the post-event increment; None if out of range.
    """

    pre = event_step - 1
    earlier = event_step - 1 - window
    if pre not in coverage_by_step or earlier not in coverage_by_step:
        return None
    return coverage_by_step[pre] - coverage_by_step[earlier]


def aggregate_robotics_random(rows: Sequence[Mapping[str, str]]) -> dict:
    """Aggregate Study B1 raw rows into per-algorithm and event-window summaries."""

    algorithms = sorted({r["algorithm"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})

    summary_rows: list[dict] = []
    per_seed_rows: list[dict] = []
    for algorithm in algorithms:
        aucs: list[float] = []
        finals: list[float] = []
        norms: list[float] = []
        comm_costs: list[float] = []
        for seed in seeds:
            seed_rows = sorted(
                (r for r in rows if r["algorithm"] == algorithm and int(r["seed"]) == seed),
                key=lambda r: int(r["step"]),
            )
            if not seed_rows:
                continue
            coverages = [float(r["coverage"]) for r in seed_rows]
            final_cov = coverages[-1]
            auc = mean(coverages)  # mean coverage over all steps
            final_norm_text = seed_rows[-1]["normalized_return"]
            final_norm = None if final_norm_text == "NA" else float(final_norm_text)
            comm_cost = sum(int(r["delivered_payload_elements"]) for r in seed_rows)
            aucs.append(auc)
            finals.append(final_cov)
            if final_norm is not None:
                norms.append(final_norm)
            comm_costs.append(comm_cost)
            per_seed_rows.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "final_coverage": final_cov,
                    "coverage_auc": auc,
                    "final_normalized_return": final_norm,
                    "communication_cost": comm_cost,
                    "classification": classify_robotics(final_cov, auc),
                }
            )
        worst_seed = None
        if per_seed_rows:
            alg_seed = [r for r in per_seed_rows if r["algorithm"] == algorithm]
            if alg_seed:
                worst = min(alg_seed, key=lambda r: r["final_coverage"])
                worst_seed = worst["seed"]
        summary_rows.append(
            {
                "algorithm": algorithm,
                "n": len(finals),
                "mean_final_coverage": mean(finals),
                "std_final_coverage": std(finals),
                "worst_final_coverage": min(finals) if finals else None,
                "mean_coverage_auc": mean(aucs),
                "std_coverage_auc": std(aucs),
                "worst_coverage_auc": min(aucs) if aucs else None,
                "mean_final_normalized_return": mean(norms) if norms else None,
                "communication_cost_mean": mean(comm_costs),
                "worst_seed": worst_seed,
            }
        )

    event_rows = aggregate_event_windows(rows)
    return {
        "summary": summary_rows,
        "per_seed": per_seed_rows,
        "event_windows": event_rows,
        "algorithms": algorithms,
        "seeds": seeds,
    }


def aggregate_event_windows(rows: Sequence[Mapping[str, str]]) -> dict:
    """Compute per-(event_type, algorithm) mean event-window coverage increments."""

    algorithms = sorted({r["algorithm"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    # Gather (event_type, step) occurrences per seed from the 'events' column.
    per_event: dict[tuple[str, str], list[float]] = {}
    baseline_per_event: dict[tuple[str, str], list[float]] = {}
    for algorithm in algorithms:
        for seed in seeds:
            seed_rows = sorted(
                (r for r in rows if r["algorithm"] == algorithm and int(r["seed"]) == seed),
                key=lambda r: int(r["step"]),
            )
            coverage_by_step = {int(r["step"]): float(r["coverage"]) for r in seed_rows}
            for r in seed_rows:
                event_field = r.get("events", "none")
                if event_field in ("none", ""):
                    continue
                for event_type in event_field.split("+"):
                    step = int(r["step"])
                    inc = event_window_increment(coverage_by_step, step, ROBOTICS_EVENT_WINDOW)
                    base = baseline_pre_event_increment(coverage_by_step, step, ROBOTICS_EVENT_WINDOW)
                    if inc is not None:
                        per_event.setdefault((event_type, algorithm), []).append(inc)
                    if base is not None:
                        baseline_per_event.setdefault((event_type, algorithm), []).append(base)
    out_rows: list[dict] = []
    for (event_type, algorithm), incs in sorted(per_event.items()):
        base = baseline_per_event.get((event_type, algorithm), [])
        out_rows.append(
            {
                "event_type": event_type,
                "algorithm": algorithm,
                "n_occurrences": len(incs),
                "mean_post_event_increment": mean(incs),
                "std_post_event_increment": std(incs),
                "mean_baseline_pre_event_increment": mean(base) if base else None,
            }
        )
    return {"rows": out_rows}


# ---------------------------------------------------------------------------
# Study B2 aggregation (controlled radius sweep).
# ---------------------------------------------------------------------------


def aggregate_radius(rows: Sequence[Mapping[str, str]]) -> dict:
    """Aggregate Study B2 raw rows into per-(radius, algorithm) summaries.

    Reports the observed fraction of seeds with monotone MapSharing cost ONLY
    descriptively (Task A: never asserted).
    """

    radii = sorted({float(r["radius"]) for r in rows})
    algorithms = sorted({r["algorithm"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})

    summary_rows: list[dict] = []
    for radius in radii:
        for algorithm in algorithms:
            cell = [r for r in rows if float(r["radius"]) == radius and r["algorithm"] == algorithm]
            aucs = [float(r["coverage_auc"]) for r in cell]
            finals = [float(r["final_coverage"]) for r in cell]
            payloads = [int(r["delivered_payload_elements"]) for r in cell]
            summary_rows.append(
                {
                    "radius": radius,
                    "algorithm": algorithm,
                    "n": len(cell),
                    "mean_coverage_auc": mean(aucs),
                    "std_coverage_auc": std(aucs),
                    "worst_coverage_auc": min(aucs) if aucs else None,
                    "mean_final_coverage": mean(finals),
                    "delivered_payload_elements_mean": mean(payloads),
                }
            )
    # Descriptive-only monotonicity observation for MapSharing cost.
    monotone_seeds = 0
    map_seeds = 0
    for seed in seeds:
        profile = sorted(
            ((float(r["radius"]), int(r["delivered_payload_elements"])) for r in rows if int(r["seed"]) == seed and r["algorithm"] == "MapSharingCoverage"),
            key=lambda pair: pair[0],
        )
        if not profile:
            continue
        map_seeds += 1
        costs = [c for _, c in profile]
        if costs == sorted(costs):
            monotone_seeds += 1
    monotone_fraction = (monotone_seeds / map_seeds) if map_seeds else None
    return {
        "summary": summary_rows,
        "radii": radii,
        "algorithms": algorithms,
        "seeds": seeds,
        "descriptive_mapsharing_monotone_fraction": monotone_fraction,
        "descriptive_note": "monotonicity of MapSharing cost in radius is reported descriptively only; never asserted (Task A).",
    }


def write_json(obj: object, path: Path) -> None:
    """Write a JSON file deterministically (sorted keys, 2-space indent)."""

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))


def _json_default(value: object) -> object:
    """Best-effort JSON encoding for numpy scalars if they appear."""

    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)!r}")

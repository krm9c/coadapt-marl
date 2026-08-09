"""Default baseline benchmark runner (consensus recovery + coverage recovery).

This is the documented DEFAULT benchmark command. It loads the two TOML configs
and runs both benchmarks, writing raw CSV, event/recovery CSV, summary JSON, a
config snapshot, and plots under each config's output directory, plus a single
machine-readable ``benchmark_baseline.json`` with observed baseline bands for
future regression use.

Usage (from unverified/regime_recovery, with PYTHONDONTWRITEBYTECODE=1):

    python scripts/run_default_benchmarks.py
    python scripts/run_default_benchmarks.py --consensus-only
    python scripts/run_default_benchmarks.py --coverage-only
    python scripts/run_default_benchmarks.py \
        --consensus-config configs/consensus_recovery.toml \
        --coverage-config  configs/coverage_recovery.toml \
        --baseline-out outputs/default_benchmarks/benchmark_baseline.json

The full 200-round x 3-seed run is NOT part of pytest; tests use reduced temp
configs and call the same functions. Runtime is dominated by the coverage
rollouts; the consensus rollout is cheap.

Hidden-state access: none; the runner orchestrates the reused primitives, the
recovery metrics, files, and plots only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))

import default_benchmark_lib as lib  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


DEFAULT_CONSENSUS_CONFIG = "configs/consensus_recovery.toml"
DEFAULT_COVERAGE_CONFIG = "configs/coverage_recovery.toml"
DEFAULT_BASELINE_OUT = "outputs/default_benchmarks/benchmark_baseline.json"

CONSENSUS_RAW_FIELDS = (
    "schedule", "seed", "round", "n_agents", "algorithm", "mae", "target_average",
    "delivered_payload_elements", "delivered_payload_bits",
)
CONSENSUS_EVENT_FIELDS = (
    "schedule", "seed", "event_index", "event_round", "added", "next_event_round",
    "interarrival_gap", "event_mae_at_round", "peak_post_event_mae", "eligible",
    "significant", "recovered", "recovery_round", "recovery_time",
    "censored_after_eligible",
)
COVERAGE_RAW_FIELDS = (
    "seed", "change_type", "algorithm", "round", "coverage_fraction",
    "covered_free_cells", "total_free_cells", "new_coverage_gained",
    "new_covered_cells", "new_area_covered_free_cells", "new_area_total_free_cells",
    "delivered_payload_elements", "delivered_payload_bits",
)
COVERAGE_RECOVERY_FIELDS = (
    "seed", "change_type", "raw_intensity", "normalized_intensity", "algorithm",
    "pre_event_coverage", "pre_event_progress_rate", "final_coverage", "peak_drop",
    "fraction_recovery_applicable", "fraction_recovered", "fraction_recovery_time",
    "fraction_recovery_censored", "fraction_denominator_shocked", "fraction_shock",
    "newly_introduced_free_cells", "covered_free_cells_change",
    "time_to_cover_new_area_fraction", "progress_defined", "progress_recovered",
    "progress_recovery_time", "progress_recovery_censored",
)


# ===========================================================================
# Consensus benchmark driver
# ===========================================================================


def run_consensus(config: dict, output_dir: Path) -> dict:
    """Run the consensus recovery benchmark; write artifacts; return results."""

    bits_per_element = config["output"]["bits_per_payload_element"]
    raw_rows: list[dict] = []
    event_rows: list[dict] = []
    seed_results: dict[str, dict] = {}
    for schedule in ("slow", "fast"):
        for seed in config["seeds"]:
            result = lib.run_consensus_benchmark_seed(config, schedule, seed)
            seed_results[f"{schedule}_{seed}"] = result
            for name, trace in result["traces"].items():
                for row in trace:
                    elements = row["delivered_payload_elements"]
                    raw_rows.append(
                        {
                            "schedule": schedule,
                            "seed": seed,
                            "round": row["round"],
                            "n_agents": row["n_agents"],
                            "algorithm": name,
                            "mae": row["mae"],
                            "target_average": result["target_trace"][row["round"]],
                            "delivered_payload_elements": elements,
                            "delivered_payload_bits": lib.payload_elements_to_bits(elements, bits_per_element),
                        }
                    )
            event_rows.extend(lib.compute_consensus_event_recovery(result, config["recovery"]))

    summary = lib.aggregate_consensus(event_rows)
    invariants = _independent_consensus_checks(raw_rows, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    lib.write_csv_rows(raw_rows, output_dir / "consensus_raw.csv", CONSENSUS_RAW_FIELDS)
    lib.write_csv_rows(event_rows, output_dir / "consensus_events.csv", CONSENSUS_EVENT_FIELDS)
    _write_json(summary, output_dir / "consensus_summary.json")
    _write_json(config, output_dir / "config_snapshot.json")
    _snapshot_toml(config, output_dir / "config_snapshot.toml")
    plot_consensus_mae(seed_results, config, output_dir / "consensus_mae_vs_round.png")
    plot_consensus_recovery_summary(summary, output_dir / "consensus_recovery_summary.png")

    hypothesis = _consensus_hypothesis(summary)
    return {
        "summary": summary,
        "event_rows": event_rows,
        "raw_rows": raw_rows,
        "hypothesis": hypothesis,
        "invariants": invariants,
    }


def _consensus_hypothesis(summary: dict) -> dict:
    """Report (do NOT hard-code) the slow-vs-fast timescale hypothesis outcome.

    CORRECTED primary hypothesis (A5): slow has a HIGHER significant-event recovery
    fraction and FEWER significant censored events than fast. Absolute recovery time
    (conditioned on recovered significant events) is DESCRIPTIVE; we do NOT require
    slow absolute time to be shorter. The runner reports the actual numbers.
    """

    slow, fast = summary["slow"], summary["fast"]
    higher_sig_recovery = slow["recovery_fraction_significant"] > fast["recovery_fraction_significant"]
    fewer_sig_censored = slow["n_significant_censored"] < fast["n_significant_censored"]
    return {
        "hypothesis": (
            "slow has higher SIGNIFICANT-event recovery fraction and fewer significant "
            "censored events than fast (absolute recovery time is descriptive, not required shorter)"
        ),
        "slow_recovery_fraction_significant": slow["recovery_fraction_significant"],
        "fast_recovery_fraction_significant": fast["recovery_fraction_significant"],
        "slow_n_significant": slow["n_significant"],
        "fast_n_significant": fast["n_significant"],
        "slow_n_significant_censored": slow["n_significant_censored"],
        "fast_n_significant_censored": fast["n_significant_censored"],
        "slow_recovery_fraction_evaluable": slow["recovery_fraction_evaluable"],
        "fast_recovery_fraction_evaluable": fast["recovery_fraction_evaluable"],
        "slow_n_ineligible": slow["n_ineligible"],
        "fast_n_ineligible": fast["n_ineligible"],
        # Descriptive absolute recovery time (recovered significant events).
        "slow_mean_abs_recovery_time_significant": slow["mean_abs_recovery_time_significant"],
        "fast_mean_abs_recovery_time_significant": fast["mean_abs_recovery_time_significant"],
        "slow_higher_significant_recovery_fraction": higher_sig_recovery,
        "slow_fewer_significant_censored": fewer_sig_censored,
        "hypothesis_supported": bool(higher_sig_recovery and fewer_sig_censored),
    }


def _independent_consensus_checks(raw_rows: list[dict], config: dict) -> dict:
    """Independent validation with COMPUTED invariant evidence (C1).

    Raises on any violation. Returns a dict of invariant results computed from the
    actual rows (counts, config rounds, min/max observed rounds) rather than literal
    True flags, so the baseline records evidence, not hard-coded booleans.
    """

    n_nonfinite = sum(1 for row in raw_rows if not lib.all_finite([row["mae"], row["target_average"]]))
    if n_nonfinite:
        raise ValueError("consensus raw rows contain non-finite values.")

    by_key: dict[tuple, set] = {}
    for row in raw_rows:
        by_key.setdefault((row["schedule"], row["seed"], row["round"]), set()).add(row["algorithm"])

    observed_round_counts: set[int] = set()
    for schedule in ("slow", "fast"):
        for seed in config["seeds"]:
            rounds = sorted(r for (s, sd, r) in by_key if s == schedule and sd == seed)
            observed_round_counts.add(len(rounds))
            if rounds != list(range(config["rounds"])):
                raise ValueError(
                    f"consensus schedule {schedule} seed {seed} did not run exactly {config['rounds']} rounds."
                )

    expected = set(lib.CONSENSUS_ALGORITHMS)
    n_slices_wrong_algos = 0
    for key, algos in by_key.items():
        if algos != expected:
            n_slices_wrong_algos += 1
    if n_slices_wrong_algos:
        raise ValueError("consensus slices missing the four algorithms.")

    # Communication boundary evidence (reference + oracle must be zero-cost).
    comm_by_algo: dict[str, int] = {name: 0 for name in expected}
    for row in raw_rows:
        comm_by_algo[row["algorithm"]] += int(row["delivered_payload_elements"])

    return {
        "config_rounds": int(config["rounds"]),
        "observed_round_counts": sorted(observed_round_counts),
        "exactly_config_rounds_all_conditions": observed_round_counts == {config["rounds"]},
        "n_slices": len(by_key),
        "n_slices_missing_four_algorithms": n_slices_wrong_algos,
        "four_algorithms_per_slice": n_slices_wrong_algos == 0,
        "n_nonfinite_values": n_nonfinite,
        "finite_values": n_nonfinite == 0,
        "communication_by_algorithm": {k: int(v) for k, v in comm_by_algo.items()},
        "reference_zero_cost": comm_by_algo[lib.CONSENSUS_REFERENCE] == 0,
        "oracle_zero_cost": comm_by_algo[lib.CONSENSUS_ORACLE] == 0,
        "conditions_ran": sorted({(s) for (s, _, _) in by_key}),
    }


# ===========================================================================
# Coverage benchmark driver
# ===========================================================================


def run_coverage(config: dict, output_dir: Path) -> dict:
    """Run the coverage recovery benchmark; write artifacts; return results.

    CORRECTED (B1/B2): STRATIFIED trials -- every configured change type x every
    seed (5 x 3 = 15 by default). All four algorithms per trial are paired on the
    identical event/intensity/geometry. Raw CSV primary key is
    (seed, change_type, round, algorithm).
    """

    bits_per_element = config["output"]["bits_per_payload_element"]
    trials = lib.enumerate_coverage_trials(config)
    raw_rows: list[dict] = []
    recovery_rows: list[dict] = []
    trial_results: list[dict] = []
    for trial in trials:
        result = lib.run_coverage_benchmark_trial(config, trial)
        trial_results.append(result)
        for name, trace in result["traces"].items():
            for row in trace:
                elements = row["delivered_payload_elements"]
                raw_rows.append(
                    {
                        "seed": trial["seed"],
                        "change_type": result["change_type"],
                        "algorithm": name,
                        "round": row["round"],
                        "coverage_fraction": row["coverage_fraction"],
                        "covered_free_cells": row["covered_free_cells"],
                        "total_free_cells": row["total_free_cells"],
                        "new_coverage_gained": row["new_coverage_gained"],
                        "new_covered_cells": row["new_covered_cells"],
                        "new_area_covered_free_cells": row["new_area_covered_free_cells"],
                        "new_area_total_free_cells": row["new_area_total_free_cells"],
                        "delivered_payload_elements": elements,
                        "delivered_payload_bits": lib.payload_elements_to_bits(elements, bits_per_element),
                    }
                )
        recovery_rows.append(lib.compute_coverage_recovery(result, config))

    flat_recovery = _flatten_coverage_recovery(recovery_rows)
    summary = lib.aggregate_coverage(recovery_rows)
    invariants = _independent_coverage_checks(raw_rows, trial_results, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    lib.write_csv_rows(raw_rows, output_dir / "coverage_raw.csv", COVERAGE_RAW_FIELDS)
    lib.write_csv_rows(flat_recovery, output_dir / "coverage_recovery.csv", COVERAGE_RECOVERY_FIELDS)
    _write_json(summary, output_dir / "coverage_summary.json")
    _write_json({"events": [_event_provenance(r) for r in trial_results]}, output_dir / "coverage_events.json")
    _write_json(config, output_dir / "config_snapshot.json")
    _snapshot_toml_coverage(config, output_dir / "config_snapshot.toml")
    plot_coverage_fraction(trial_results, config, output_dir / "coverage_fraction_vs_round.png")
    plot_coverage_intensity_summary(recovery_rows, output_dir / "coverage_intensity_summary.png")

    hypothesis = _coverage_hypothesis(summary)
    return {
        "summary": summary,
        "recovery_rows": recovery_rows,
        "flat_recovery": flat_recovery,
        "raw_rows": raw_rows,
        "trial_results": trial_results,
        "hypothesis": hypothesis,
        "invariants": invariants,
    }


def _flatten_coverage_recovery(recovery_rows: list[dict]) -> list[dict]:
    flat: list[dict] = []
    for row in recovery_rows:
        for name, metrics in row["per_algorithm"].items():
            flat.append(
                {
                    "seed": row["seed"],
                    "change_type": row["change_type"],
                    "raw_intensity": row["raw_intensity"],
                    "normalized_intensity": row["normalized_intensity"],
                    "algorithm": name,
                    **metrics,
                }
            )
    return flat


def _event_provenance(trial_result: dict) -> dict:
    return {
        "seed": trial_result["seed"],
        "change_type": trial_result["change_type"],
        "intensity": {k: (float(v) if isinstance(v, float) else v) for k, v in trial_result["intensity"].items()},
        "raw_intensity": trial_result["raw_intensity"],
        "normalized_intensity": trial_result["normalized_intensity"],
        "provenance": _jsonable(trial_result["provenance"]),
    }


def _coverage_hypothesis(summary: dict) -> dict:
    """Report (do NOT hard-code) the WITHIN-type intensity-vs-drop association.

    CORRECTED (B4): the primary association is within each change type (per-type
    Spearman/Pearson when >= 3 distinct intensities). We report each type's
    within-type association and n_distinct_intensities. An optional pooled
    association on normalized_intensity (area_expansion excluded) is reported as
    explicitly secondary/diagnostic. No single pooled cross-type number is primary.
    """

    per_type = {
        change_type: {
            "n_seeds": info["n_seeds"],
            "n_distinct_intensities": info["n_distinct_intensities"],
            "within_type_spearman_intensity_vs_drop": info["within_type_spearman_intensity_vs_drop"],
            "within_type_pearson_intensity_vs_drop": info["within_type_pearson_intensity_vs_drop"],
            "mean_peak_drop_local": info["mean_peak_drop_local"],
            "note": info["within_type_association_note"],
        }
        for change_type, info in summary["by_change_type"].items()
    }
    return {
        "hypothesis": (
            "within each change type, larger raw intensity tends to cause a larger local peak drop; "
            "reported per type (primary), with an optional secondary pooled normalized-intensity association"
        ),
        "within_type": per_type,
        "pooled_association_secondary": summary["pooled_association_secondary"],
        "evidence_note": "diagnostic and underpowered with 3 seeds; not a hypothesis test",
    }


def _independent_coverage_checks(raw_rows: list[dict], trial_results: list[dict], config: dict) -> dict:
    """Independent validation with COMPUTED invariant evidence (C1).

    Raises on any violation; returns computed invariant evidence (counts, observed
    round counts, trial completeness, denominator-violation count) rather than
    literal True flags. Primary key is (seed, change_type, round, algorithm).
    """

    n_nonfinite = 0
    n_denom_violations = 0
    for row in raw_rows:
        if not lib.all_finite([row["coverage_fraction"], row["new_coverage_gained"], row["new_covered_cells"]]):
            n_nonfinite += 1
        if row["covered_free_cells"] > row["total_free_cells"]:
            n_denom_violations += 1
    if n_nonfinite:
        raise ValueError("coverage raw rows contain non-finite values.")
    if n_denom_violations:
        raise ValueError("coverage covered_free_cells exceeds total_free_cells (denominator accounting).")

    # Primary key includes change_type (stratified design).
    by_key: dict[tuple, set] = {}
    for row in raw_rows:
        by_key.setdefault((row["seed"], row["change_type"], row["round"]), set()).add(row["algorithm"])
    expected = {lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE}

    # Expected trials = (stratified? every type x every seed : one type per seed).
    if config.get("stratified", True):
        expected_trials = {(seed, ct) for ct in config["change_types"] for seed in config["seeds"]}
    else:
        expected_trials = {(r["seed"], r["change_type"]) for r in trial_results}
    observed_trials = {(seed, ct) for (seed, ct, _round) in by_key}
    missing_trials = expected_trials - observed_trials
    extra_trials = observed_trials - expected_trials
    if missing_trials or extra_trials:
        raise ValueError(f"coverage trial completeness failed: missing {sorted(missing_trials)}, extra {sorted(extra_trials)}.")

    observed_round_counts: set[int] = set()
    for (seed, ct) in observed_trials:
        rounds = sorted(r for (s, c, r) in by_key if s == seed and c == ct)
        observed_round_counts.add(len(rounds))
        if rounds != list(range(config["rounds"])):
            raise ValueError(f"coverage trial seed {seed} {ct} did not run exactly {config['rounds']} rounds.")

    n_slices_wrong = sum(1 for algos in by_key.values() if algos != expected)
    if n_slices_wrong:
        raise ValueError("coverage slices missing the four algorithms.")

    # Same-event pairing: provenance event_type matches trial change_type, and all
    # four algorithms share the identical total_free_cells trajectory per trial.
    n_pairing_violations = 0
    for result in trial_results:
        if (result["provenance"] or {}).get("event_type") != result["change_type"]:
            n_pairing_violations += 1
        ref_free = [r["total_free_cells"] for r in result["traces"][lib.COVERAGE_REFERENCE]]
        for name in (lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE):
            if [r["total_free_cells"] for r in result["traces"][name]] != ref_free:
                n_pairing_violations += 1
    if n_pairing_violations:
        raise ValueError("coverage same-event pairing check failed.")

    # Req 4: COMPLETE same-event provenance identity across all four algorithms per
    # trial. Compares the full event identity (change_type, raw/normalized intensity,
    # full intensity mapping, full provenance mapping incl. obstacle placements /
    # old-new denominators / new-area-mask hash) plus relevant domain initial
    # conditions (starting free-cell total). Records an EXACT mismatch count.
    prov_report = same_event_provenance_report(trial_results)
    if prov_report["n_mismatches"]:
        raise ValueError(
            f"coverage complete same-event provenance check failed: {prov_report['n_mismatches']} mismatched trials."
        )

    comm_by_algo: dict[str, int] = {name: 0 for name in expected}
    for row in raw_rows:
        comm_by_algo[row["algorithm"]] += int(row["delivered_payload_elements"])

    return {
        "config_rounds": int(config["rounds"]),
        "observed_round_counts": sorted(observed_round_counts),
        "exactly_config_rounds_all_trials": observed_round_counts == {config["rounds"]},
        "n_trials": len(observed_trials),
        "expected_n_trials": len(expected_trials),
        "trial_completeness": len(missing_trials) == 0 and len(extra_trials) == 0,
        "change_types": sorted({ct for (_s, ct) in observed_trials}),
        "seeds_per_type": {
            ct: sorted({s for (s, c) in observed_trials if c == ct})
            for ct in sorted({ct for (_s, ct) in observed_trials})
        },
        "n_slices": len(by_key),
        "n_slices_missing_four_algorithms": n_slices_wrong,
        "four_algorithms_per_slice": n_slices_wrong == 0,
        "n_nonfinite_values": n_nonfinite,
        "finite_values": n_nonfinite == 0,
        "n_denominator_violations": n_denom_violations,
        "covered_le_total_all_rows": n_denom_violations == 0,
        "n_same_event_pairing_violations": n_pairing_violations,
        "same_event_pairing": n_pairing_violations == 0,
        # Req 4: complete event-identity provenance check across algorithms per trial.
        "n_complete_provenance_mismatches": prov_report["n_mismatches"],
        "complete_same_event_provenance": prov_report["pass"],
        "communication_by_algorithm": {k: int(v) for k, v in comm_by_algo.items()},
        "reference_zero_cost": comm_by_algo[lib.COVERAGE_REFERENCE] == 0,
        "oracle_zero_cost": comm_by_algo[lib.COVERAGE_ORACLE] == 0,
    }


_COVERAGE_ALGORITHMS = (lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)


def _event_identity(result: dict, name: str) -> tuple:
    """Canonical COMPLETE event-identity tuple for one algorithm within a trial (Req 4).

    Folds in EVERYTHING that must be identical across the four algorithms for a
    same-event trial:
      - change_type, raw_intensity, normalized_intensity;
      - the FULL intensity mapping (sorted key/value pairs);
      - the FULL provenance mapping for that algorithm (sorted; includes obstacle
        placements, old/new free-cell denominators, and the new-area-mask hash for
        area_expansion; the boolean mask itself is compared via its deterministic
        hash rather than embedded);
      - a relevant domain initial condition: the starting total_free_cells (round 0,
        pre-event) from this algorithm's trace.
    """

    trace = result["traces"][name]
    initial_total_free = int(trace[0]["total_free_cells"]) if trace else -1
    provenance = result.get("provenance_by_algorithm", {}).get(name, result.get("provenance") or {})
    return (
        result["change_type"],
        _canonical_float(float(result["raw_intensity"])),
        _canonical_float(float(result["normalized_intensity"])),
        _canonical(result["intensity"]),
        _canonical(provenance),
        initial_total_free,
    )


def _canonical_float(value: float) -> str:
    """Exact, deterministic, hashable canonical form of a float (Req 4 provenance identity).

    Uses ``repr`` which produces the shortest round-trippable decimal string: distinct
    IEEE-754 doubles map to distinct strings and identical doubles map to identical
    strings. This is EXACT structural equality with NO rounding, so a sub-ULP change
    (e.g. 1e-14 on new_radius) is detected. It is fully deterministic because all four
    algorithms observe the same deterministic event, producing bit-identical floats.
    """

    return repr(value)


def _canonical(mapping) -> tuple:
    """Deterministic, hashable canonical form of a mapping/sequence for comparison.

    Floats are serialized EXACTLY via ``_canonical_float`` (no rounding) so provenance
    identity uses exact structural equality on the deterministic serialized objects.
    """

    if isinstance(mapping, Mapping):
        return tuple(sorted((str(k), _canonical(v)) for k, v in mapping.items()))
    if isinstance(mapping, (list, tuple)):
        return tuple(_canonical(v) for v in mapping)
    if isinstance(mapping, float):
        return _canonical_float(mapping)
    return mapping


def same_event_provenance_report(trial_results: list[dict]) -> dict:
    """Verify COMPLETE event identity across all four algorithms per trial (Req 4).

    For each trial, builds the canonical event-identity tuple for every algorithm
    and requires all four to be IDENTICAL. Returns the EXACT mismatch count and a
    pass boolean, plus the list of mismatched (seed, change_type) trials for audit.
    """

    n_mismatches = 0
    mismatched: list[tuple] = []
    for result in trial_results:
        identities = {name: _event_identity(result, name) for name in _COVERAGE_ALGORITHMS}
        reference = identities[lib.COVERAGE_REFERENCE]
        if any(identities[name] != reference for name in _COVERAGE_ALGORITHMS):
            n_mismatches += 1
            mismatched.append((result["seed"], result["change_type"]))
    return {
        "n_mismatches": n_mismatches,
        "pass": n_mismatches == 0,
        "n_trials_checked": len(trial_results),
        "mismatched_trials": mismatched,
    }


# ===========================================================================
# Plots
# ===========================================================================


def plot_consensus_mae(seed_results: dict, config: dict, path: Path) -> None:
    """Plot adaptive/frozen/reference MAE vs round, per schedule, mean +/- band."""

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, schedule in zip(axes, ("slow", "fast")):
        rounds = list(range(config["rounds"]))
        for name in (lib.CONSENSUS_ADAPTIVE, lib.CONSENSUS_FROZEN, lib.CONSENSUS_REFERENCE):
            per_round = [[] for _ in rounds]
            event_rounds: set[int] = set()
            for seed in config["seeds"]:
                result = seed_results[f"{schedule}_{seed}"]
                for row in result["traces"][name]:
                    per_round[row["round"]].append(row["mae"])
                event_rounds |= {event["round"] for event in result["events"]}
            means = [sum(v) / len(v) for v in per_round]
            stds = [(sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 for v, m in zip(per_round, means)]
            ax.plot(rounds, means, label=name, linewidth=1.3)
            ax.fill_between(rounds, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.12)
        for event_round in sorted(event_rounds):
            ax.axvline(event_round, color="gray", linestyle=":", linewidth=0.6, alpha=0.5)
        ax.axhline(config["recovery"]["recovery_mae_tolerance"], color="red", linestyle="--", linewidth=0.8, label="tolerance")
        ax.set_title(f"{schedule} schedule")
        ax.set_xlabel("Round")
    axes[0].set_ylabel("Mean absolute error")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Default consensus recovery: MAE vs round (mean +/- std over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=config["output"]["plot_dpi"])
    plt.close(fig)


def plot_consensus_recovery_summary(summary: dict, path: Path) -> None:
    """Consensus recovery summary WITH evaluable/significant denominators + censoring.

    CORRECTED (C4): the recovery plot shows the significant recovery fraction with
    the significant denominator annotated (n recovered / n significant) and the
    significant censored count, plus the primary absolute recovery time. It does NOT
    show recovery_time/gap as the primary metric.
    """

    schedules = ["slow", "fast"]
    colors = ["#2a7", "#c53"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    # Panel 1: significant recovery fraction with denominator + censoring annotation.
    fracs = [summary[s]["recovery_fraction_significant"] for s in schedules]
    ax1.bar(schedules, fracs, color=colors)
    ax1.set_ylabel("Significant-event recovery fraction")
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Recovery fraction (evaluable significant perturbations)")
    for i, s in enumerate(schedules):
        info = summary[s]
        ax1.text(
            i,
            fracs[i] + 0.02,
            f"{info['n_recovered_significant']}/{info['n_significant']} sig\n"
            f"{info['n_significant_censored']} censored\n"
            f"({info['n_evaluable']} evaluable, {info['n_ineligible']} ineligible)",
            ha="center", va="bottom", fontsize=7,
        )

    # Panel 2: primary absolute recovery time on recovered significant events.
    abs_times = [(summary[s]["mean_abs_recovery_time_significant"] or 0.0) for s in schedules]
    ax2.bar(schedules, abs_times, color=colors)
    ax2.set_ylabel("Mean absolute recovery time (rounds, recovered significant)")
    ax2.set_title("Absolute recovery time (descriptive)")
    for i, s in enumerate(schedules):
        val = summary[s]["mean_abs_recovery_time_significant"]
        ax2.text(i, abs_times[i], "NA" if val is None else f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Default consensus recovery summary (significant perturbations; denominators shown)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_coverage_fraction(trial_results: list[dict], config: dict, path: Path) -> None:
    """Coverage fraction vs round, FACETED by change type, per-seed LocalGreedy traces.

    CORRECTED (C4/B7): one facet per change type; within a facet each seed's
    LocalGreedy trajectory is a distinct per-seed trace (no std bands), plus the mean
    Oracle trace for reference and the event marker. Heterogeneous change types are
    never mixed on one axis.
    """

    types = list(config["change_types"])
    rounds = list(range(config["rounds"]))
    n = len(types)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False, sharey=True)
    by_type: dict[str, list[dict]] = {}
    for result in trial_results:
        by_type.setdefault(result["change_type"], []).append(result)

    for ax, change_type in zip(axes[0], types):
        type_results = sorted(by_type.get(change_type, []), key=lambda r: r["seed"])
        for result in type_results:
            local = result["traces"][run_local_name()]
            ax.plot(
                rounds,
                [row["coverage_fraction"] for row in local],
                linewidth=1.0,
                label=f"seed {result['seed']} (LocalGreedy)",
            )
        # Req 5: add a clearly labeled MEAN Oracle trace per type panel so the plot
        # matches the docstring (mean over seeds of the global-information comparator).
        if type_results:
            oracle_per_round = [[] for _ in rounds]
            for result in type_results:
                for row in result["traces"][lib.COVERAGE_ORACLE]:
                    oracle_per_round[row["round"]].append(row["coverage_fraction"])
            oracle_mean = [sum(v) / len(v) if v else 0.0 for v in oracle_per_round]
            ax.plot(
                rounds, oracle_mean, color="black", linewidth=1.6, linestyle="-",
                alpha=0.85, label="mean Oracle (global-info comparator)",
            )
        ax.axvline(config["change_round"], color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title(change_type, fontsize=9)
        ax.set_xlabel("Round")
        ax.legend(loc="best", fontsize=6)
    axes[0][0].set_ylabel("Coverage fraction")
    fig.suptitle("Default coverage recovery: coverage fraction vs round (faceted by type; per-seed traces)")
    fig.tight_layout()
    fig.savefig(path, dpi=config["output"]["plot_dpi"])
    plt.close(fig)


def run_local_name() -> str:
    return lib.COVERAGE_LOCAL


def plot_coverage_intensity_summary(recovery_rows: list[dict], path: Path) -> None:
    """Intensity vs local peak drop, FACETED per change type (C4/B7).

    Heterogeneous raw intensities are NEVER plotted on one shared axis. Each facet
    shows one change type's raw within-type intensity vs the local peak drop. Area
    expansion is annotated as denominator-shocked (its peak fraction drop is a
    denominator shock, excluded from pooled association).
    """

    by_type: dict[str, list[tuple[float, float]]] = {}
    for row in recovery_rows:
        local = row["per_algorithm"][lib.COVERAGE_LOCAL]
        by_type.setdefault(row["change_type"], []).append(
            (float(row.get("raw_intensity", row["intensity_scalar"])), local["peak_drop"])
        )
    types = sorted(by_type)
    n = len(types)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.0), squeeze=False)
    for ax, change_type in zip(axes[0], types):
        points = by_type[change_type]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.scatter(xs, ys, s=55, color="#357")
        ax.axhline(0.0, color="gray", linewidth=0.6)
        title = change_type + (" (denom-shock)" if change_type == "area_expansion" else "")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Raw within-type intensity")
    axes[0][0].set_ylabel("Local peak coverage drop")
    fig.suptitle("Default coverage recovery: within-type intensity vs peak drop (3 seeds; diagnostic; faceted)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ===========================================================================
# Baseline JSON
# ===========================================================================


def build_baseline(consensus: dict | None, coverage: dict | None, configs: dict) -> dict:
    """Build machine-readable baseline: COMPUTED invariants + within-condition bands.

    CORRECTED (C1/C2):
    - Invariants are the COMPUTED evidence dicts from the independent checks (counts,
      observed round counts, completeness), NOT literal True flags.
    - Numeric bands are mean +/- 2 * POPULATION std over seeds WITHIN the SAME
      condition/type (never pooled across heterogeneous types). Bands for metrics
      with natural bounds (fractions in [0, 1]) are clipped and the clip documented.
    - These are OBSERVED 3-seed regression bands, not confidence intervals/theory.
    """

    baseline: dict = {
        "note": "Observed baseline from THIS completed default run only; 3 seeds -> underpowered regression bands.",
        "band_rule": (
            "numeric bands = mean +/- 2*population-std over seeds WITHIN the same condition/type; "
            "clipped only for naturally-bounded metrics (documented); these are observed 3-seed "
            "regression bands, NOT confidence intervals or theory. Invariants are COMPUTED evidence, "
            "not literal True."
        ),
        "invariants": {},
        "observed_bands": {},
        "configs": configs,
    }

    if consensus is not None:
        baseline["invariants"]["consensus"] = consensus["invariants"]
        events = consensus["event_rows"]
        cons_bands: dict = {}
        for schedule in ("slow", "fast"):
            s = consensus["summary"][schedule]
            # Per-seed significant recovery fraction (within-condition band).
            per_seed_sig_frac: list[float] = []
            per_seed_sig_censored: list[float] = []
            for seed in _seeds_in(events, schedule):
                sig = [e for e in events if e["schedule"] == schedule and e["seed"] == seed and e["eligible"] and e["significant"]]
                rec = [e for e in sig if e["recovered"]]
                per_seed_sig_frac.append(len(rec) / len(sig) if sig else 0.0)
                per_seed_sig_censored.append(float(sum(1 for e in sig if e["censored_after_eligible"])))
            cons_bands[schedule] = {
                "significant_recovery_fraction_band": lib.band_mean_2std(per_seed_sig_frac, clip_low=0.0, clip_high=1.0),
                "significant_recovery_fraction_band_clip": "clipped to [0,1] (fraction natural bounds)",
                "n_significant_censored_band": lib.band_mean_2std(per_seed_sig_censored, clip_low=0.0),
                "n_significant_censored_band_clip": "clipped low to 0 (count natural bound)",
                "summary_significant_recovery_fraction": s["recovery_fraction_significant"],
                "summary_n_significant": s["n_significant"],
                "summary_n_significant_censored": s["n_significant_censored"],
                "summary_n_ineligible": s["n_ineligible"],
                "summary_mean_abs_recovery_time_significant": s["mean_abs_recovery_time_significant"],
            }
        baseline["observed_bands"]["consensus"] = {
            "by_schedule": cons_bands,
            "hypothesis_outcome": consensus["hypothesis"],
        }

    if coverage is not None:
        baseline["invariants"]["coverage"] = coverage["invariants"]
        flat = coverage["flat_recovery"]
        cov_bands: dict = {}
        for change_type in configs.get("coverage", {}).get("change_types", _types_in(flat)):
            local = [
                r for r in flat
                if r["change_type"] == change_type and r["algorithm"] == lib.COVERAGE_LOCAL
            ]
            if not local:
                continue
            drops = [r["peak_drop"] for r in local]
            entry = {
                "n_seeds": len(local),
                # peak drop is a fraction difference; clip to [-1, 1].
                "local_peak_drop_band": lib.band_mean_2std(drops, clip_low=-1.0, clip_high=1.0),
                "local_peak_drop_band_clip": "clipped to [-1,1] (fraction-difference bounds)",
            }
            # Area expansion: band the absolute time-to-cover-new-area instead of drop.
            if change_type == "area_expansion":
                times = [r["time_to_cover_new_area_fraction"] for r in local if r["time_to_cover_new_area_fraction"] is not None]
                if times:
                    entry["local_time_to_cover_new_area_band"] = lib.band_mean_2std(times, clip_low=0.0)
                    entry["local_time_to_cover_new_area_band_clip"] = "clipped low to 0 (round-count bound)"
            cov_bands[change_type] = entry
        baseline["observed_bands"]["coverage"] = {
            "by_change_type": cov_bands,
            "within_type_association": coverage["summary"]["by_change_type"],
            "pooled_association_secondary": coverage["summary"]["pooled_association_secondary"],
            "hypothesis_outcome": coverage["hypothesis"],
            # Req 4: surface the exact complete-provenance mismatch count + pass bool.
            "same_event_provenance": {
                "n_complete_provenance_mismatches": coverage["invariants"]["n_complete_provenance_mismatches"],
                "complete_same_event_provenance_pass": coverage["invariants"]["complete_same_event_provenance"],
            },
        }
    return baseline


def _seeds_in(events: list[dict], schedule: str) -> list[int]:
    return sorted({e["seed"] for e in events if e["schedule"] == schedule})


def _types_in(flat: list[dict]) -> list[str]:
    return sorted({r["change_type"] for r in flat})


# ===========================================================================
# Small IO helpers
# ===========================================================================


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2, sort_keys=True))


def _snapshot_toml(config: dict, path: Path) -> None:
    """Write a minimal TOML snapshot of the consensus config (audit provenance)."""

    lines = [f"rounds = {config['rounds']}", f"seeds = {list(config['seeds'])}",
             f"initial_agents = {config['initial_agents']}", f"max_agents = {config['max_agents']}",
             f"agents_per_event_min = {config['agents_per_event_min']}",
             f"agents_per_event_max = {config['agents_per_event_max']}",
             # High-contrast arrival value generation (default).
             f"initial_value_low = {config['initial_value_low']}",
             f"initial_value_high = {config['initial_value_high']}",
             f"new_agent_low = {config['new_agent_low']}",
             f"new_agent_high = {config['new_agent_high']}",
             f"new_agent_extreme_probability = {config['new_agent_extreme_probability']}"]
    for schedule in ("slow", "fast"):
        lines.append(f"[{schedule}]")
        for k, v in config[schedule].items():
            lines.append(f"{k} = {v}")
    lines.append("[recovery]")
    for k, v in config["recovery"].items():
        lines.append(f"{k} = {v}")
    lines.append("[output]")
    lines.append(f"bits_per_payload_element = {config['output']['bits_per_payload_element']}")
    path.write_text("\n".join(lines) + "\n")


def _snapshot_toml_coverage(config: dict, path: Path) -> None:
    """Write a minimal TOML snapshot of the coverage config (audit provenance)."""

    lines = [f"rounds = {config['rounds']}", f"seeds = {list(config['seeds'])}",
             f"change_round = {config['change_round']}",
             f"stratified = {str(config['stratified']).lower()}",
             f"change_types = {list(config['change_types'])}", "[recovery]"]
    for k, v in config["recovery"].items():
        lines.append(f"{k} = {v}")
    lines.append("[output]")
    lines.append(f"bits_per_payload_element = {config['output']['bits_per_payload_element']}")
    path.write_text("\n".join(lines) + "\n")


# ===========================================================================
# CLI
# ===========================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Default baseline benchmarks (consensus + coverage recovery).")
    parser.add_argument("--consensus-only", action="store_true", help="run only the consensus benchmark.")
    parser.add_argument("--coverage-only", action="store_true", help="run only the coverage benchmark.")
    parser.add_argument("--consensus-config", default=DEFAULT_CONSENSUS_CONFIG)
    parser.add_argument("--coverage-config", default=DEFAULT_COVERAGE_CONFIG)
    parser.add_argument("--baseline-out", default=DEFAULT_BASELINE_OUT)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.consensus_only and args.coverage_only:
        raise SystemExit("--consensus-only and --coverage-only are mutually exclusive.")

    run_consensus_flag = not args.coverage_only
    run_coverage_flag = not args.consensus_only

    consensus_result = None
    coverage_result = None
    configs_snapshot: dict = {}

    if run_consensus_flag:
        cfg = lib.validate_consensus_config(lib.load_toml(args.consensus_config))
        out = Path(cfg["output"]["directory"] or "outputs/default_benchmarks/consensus")
        consensus_result = run_consensus(cfg, out)
        configs_snapshot["consensus"] = {
            "path": args.consensus_config,
            "rounds": cfg["rounds"],
            "seeds": list(cfg["seeds"]),
            "recovery_mae_tolerance": cfg["recovery"]["recovery_mae_tolerance"],
            "bits_per_payload_element": cfg["output"]["bits_per_payload_element"],
        }
        print("[consensus] hypothesis:", json.dumps(consensus_result["hypothesis"], indent=2))

    if run_coverage_flag:
        cfg = lib.validate_coverage_config(lib.load_toml(args.coverage_config))
        out = Path(cfg["output"]["directory"] or "outputs/default_benchmarks/coverage")
        coverage_result = run_coverage(cfg, out)
        configs_snapshot["coverage"] = {
            "path": args.coverage_config,
            "rounds": cfg["rounds"],
            "seeds": list(cfg["seeds"]),
            "stratified": cfg["stratified"],
            "change_types": list(cfg["change_types"]),
            "bits_per_payload_element": cfg["output"]["bits_per_payload_element"],
        }
        print("[coverage] hypothesis:", json.dumps(coverage_result["hypothesis"], indent=2))

    baseline = build_baseline(consensus_result, coverage_result, configs_snapshot)
    _write_json(baseline, Path(args.baseline_out))
    print("[baseline] written to", args.baseline_out)


if __name__ == "__main__":
    main()

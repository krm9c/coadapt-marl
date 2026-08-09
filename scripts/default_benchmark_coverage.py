"""Coverage recovery benchmark helpers for the DEFAULT baseline benchmark pair.

Split out of ``default_benchmark_lib.py`` (correction pass) to keep each helper
file under the ~800-line guideline. Holds: stratified trial enumeration, per-type
intensity sampling + within-type normalized severity, the single-event coverage
rollout, the corrected recovery metrics (fraction recovery, denominator-shocked
area-expansion new-cell metrics, POST-EVENT-only absolute-new-cell progress
recovery), and the WITHIN-type coverage aggregation.

It REUSES the frozen ``CoverageSearchDomain`` and its four policies through the
dedicated single-event helper ``run_benchmark_rollout`` / ``apply_benchmark_event``.
Generic statistics helpers and the coverage algorithm-name constants are imported
from ``default_benchmark_lib`` (single source of truth); ``default_benchmark_lib``
re-exports the public names below so ``lib.<name>`` keeps working for callers.

Hidden-state access: none.
"""

from __future__ import annotations

from random import Random
from typing import Any, Mapping, Sequence

from regime_recovery.core.evidence import ROLE_COMMUNICATION
from regime_recovery.domains.robotics import CoverageSearchDomain, coverage_algorithm_roles

# Shared statistics + coverage constants (single source of truth in the lib).
from default_benchmark_lib import (
    COVERAGE_COMM,
    COVERAGE_LOCAL,
    COVERAGE_ORACLE,
    COVERAGE_REFERENCE,
    _mean_optional,
    _pearson,
    _spearman,
    mean,
)



def enumerate_coverage_trials(config: Mapping[str, Any]) -> tuple[dict, ...]:
    """Return the (change_type, seed) trial list for the configured design.

    Stratified (default, B1): the full cross product of every configured change
    type with every seed (5 types x 3 seeds = 15 trials by default), each with a
    reproducibly sampled intensity for that type. Non-stratified: one sampled
    change type per seed (legacy). Each trial dict has change_type, seed, intensity,
    raw_intensity, normalized_intensity, intensity_scalar (legacy alias).
    """

    trials: list[dict] = []
    if config.get("stratified", True):
        for change_type in config["change_types"]:
            for seed in config["seeds"]:
                trials.append(_build_trial(config, change_type, seed))
    else:
        for seed in config["seeds"]:
            change_type = _legacy_sampled_type(config, seed)
            trials.append(_build_trial(config, change_type, seed))
    return tuple(trials)


def _legacy_sampled_type(config: Mapping[str, Any], seed: int) -> str:
    rng = Random((seed * 40503) ^ 0xABCDEF)
    return rng.choice(list(config["change_types"]))


def _build_trial(config: Mapping[str, Any], change_type: str, seed: int) -> dict:
    """Sample the intensity for one (change_type, seed) trial (reproducible)."""

    # Intensity RNG is keyed on BOTH change type and seed so a stratified trial for
    # the same seed but a different type is independently and reproducibly sampled.
    # Use a STABLE per-type integer key (not Python's process-randomized str hash)
    # so reruns in fresh processes are byte-identical.
    rng = Random((seed * 40503) ^ (_CHANGE_TYPE_KEY[change_type] * 2654435761) ^ 0xABCDEF)
    intensity = _sample_intensity(change_type, config["intensity"][change_type], rng)
    return {
        "change_type": change_type,
        "seed": seed,
        "intensity": intensity,
        "raw_intensity": _intensity_scalar(change_type, intensity),
        "normalized_intensity": _normalized_intensity(change_type, intensity, config["intensity"][change_type]),
        # Legacy alias kept for backward-compatible callers; equals raw_intensity.
        "intensity_scalar": _intensity_scalar(change_type, intensity),
    }


def sample_coverage_event(config: Mapping[str, Any], seed: int) -> dict:
    """Legacy single-type-per-seed sampler (kept for compatibility)."""

    change_type = _legacy_sampled_type(config, seed)
    return _build_trial(config, change_type, seed)


def _sample_intensity(change_type: str, table: Mapping[str, Any], rng: Random) -> dict:
    """Sample the explicit intensity kwargs for the applier from the config range."""

    if change_type == "area_expansion":
        return {"cells_per_side": rng.randint(table["cells_per_side_min"], table["cells_per_side_max"])}
    if change_type == "robot_addition":
        return {"robots_added": rng.randint(table["robots_added_min"], table["robots_added_max"])}
    if change_type == "comm_degradation":
        return {"new_radius": rng.uniform(table["new_radius_min"], table["new_radius_max"])}
    if change_type == "obstacle":
        return {
            "block_count": rng.randint(table["block_count_min"], table["block_count_max"]),
            "block_size": rng.randint(table["block_size_min"], table["block_size_max"]),
        }
    if change_type == "sensor_degradation":
        return {"new_sensor_radius": rng.uniform(table["new_sensor_radius_min"], table["new_sensor_radius_max"])}
    raise ValueError(f"unknown change type: {change_type!r}")


# Stable per-type integer key for reproducible intensity RNG seeding (independent
# of Python's process-randomized str hashing).
_CHANGE_TYPE_KEY = {
    "area_expansion": 1,
    "robot_addition": 2,
    "comm_degradation": 3,
    "obstacle": 4,
    "sensor_degradation": 5,
}


def _intensity_scalar(change_type: str, intensity: Mapping[str, Any]) -> float:
    """Return a single monotone RAW intensity scalar for ordering within a type.

    Larger = "more disruptive": more cells, more robots, more/bigger obstacles,
    SMALLER comm/sensor radius (so we negate radius). This is the RAW severity used
    ONLY within a single change type. It must NOT be pooled across heterogeneous
    types (see normalized_intensity for the only cross-type-comparable severity).
    """

    if change_type == "area_expansion":
        return float(intensity["cells_per_side"])
    if change_type == "robot_addition":
        return float(intensity["robots_added"])
    if change_type == "comm_degradation":
        return -float(intensity["new_radius"])
    if change_type == "obstacle":
        return float(intensity["block_count"]) * float(intensity["block_size"]) ** 2
    if change_type == "sensor_degradation":
        return -float(intensity["new_sensor_radius"])
    raise ValueError(f"unknown change type: {change_type!r}")


def _normalized_intensity(change_type: str, intensity: Mapping[str, Any], table: Mapping[str, Any]) -> float:
    """Within-type severity normalized to [0, 1]; LARGER always = more disruptive.

    - area_expansion: cells_per_side normalized min->max (more cells => 1).
    - robot_addition: robots_added normalized min->max (more robots => 1).
    - comm_degradation: INVERT radius (smaller radius => larger severity => 1 at min).
    - obstacle: combine patch count and size transparently as blocked area
      (block_count * block_size^2), normalized between the minimum and maximum
      achievable blocked area (more/bigger => 1).
    - sensor_degradation: INVERT radius (smaller radius => larger severity).

    If a type's configured range is degenerate (min == max) the normalized value is
    0.0 (no within-type variation to order).
    """

    def _norm(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))

    if change_type == "area_expansion":
        return _norm(float(intensity["cells_per_side"]), float(table["cells_per_side_min"]), float(table["cells_per_side_max"]))
    if change_type == "robot_addition":
        return _norm(float(intensity["robots_added"]), float(table["robots_added_min"]), float(table["robots_added_max"]))
    if change_type == "comm_degradation":
        # Smaller radius => more severe: invert about the configured range.
        lo, hi = float(table["new_radius_min"]), float(table["new_radius_max"])
        return _norm(hi - float(intensity["new_radius"]), 0.0, hi - lo)
    if change_type == "obstacle":
        area = float(intensity["block_count"]) * float(intensity["block_size"]) ** 2
        lo = float(table["block_count_min"]) * float(table["block_size_min"]) ** 2
        hi = float(table["block_count_max"]) * float(table["block_size_max"]) ** 2
        return _norm(area, lo, hi)
    if change_type == "sensor_degradation":
        lo, hi = float(table["new_sensor_radius_min"]), float(table["new_sensor_radius_max"])
        return _norm(hi - float(intensity["new_sensor_radius"]), 0.0, hi - lo)
    raise ValueError(f"unknown change type: {change_type!r}")


def run_coverage_benchmark_trial(config: Mapping[str, Any], trial: Mapping[str, Any]) -> dict:
    """Run one coverage benchmark TRIAL: all four algorithms, one explicit event.

    A trial fixes a (change_type, seed) pair with a reproducibly sampled intensity
    (see enumerate_coverage_trials). All four algorithms replay the SAME domain seed
    and the SAME event, so they receive identical geometry / obstacle placement /
    initial conditions (same-event pairing). Returns per-round traces per algorithm
    + event provenance + intensity provenance (raw + normalized).
    """

    seed = trial["seed"]
    roles = coverage_algorithm_roles()
    traces: dict[str, list[dict]] = {}
    provenance: Mapping[str, object] | None = None
    # Req 4: capture the per-algorithm event provenance so the independent checks can
    # verify COMPLETE event identity across all four algorithms per trial (not just
    # a single shared copy). They must all be identical for same-event pairing.
    provenance_by_algorithm: dict[str, Mapping[str, object]] = {}
    for role in roles:
        algorithm = role.algorithm
        algorithm.reset()
        domain = CoverageSearchDomain(seed=seed, horizon=config["rounds"] - 1)
        per_round, prov = domain.run_benchmark_rollout(
            algorithm,
            communicates=role.access_class == ROLE_COMMUNICATION,
            change_round=config["change_round"],
            event_type=trial["change_type"],
            intensity=trial["intensity"],
        )
        traces[algorithm.name] = per_round
        provenance = prov  # identical across algorithms for the same trial
        provenance_by_algorithm[algorithm.name] = prov
    return {
        "seed": seed,
        "change_type": trial["change_type"],
        "intensity": trial["intensity"],
        "raw_intensity": trial["raw_intensity"],
        "normalized_intensity": trial["normalized_intensity"],
        "intensity_scalar": trial["intensity_scalar"],  # legacy alias == raw_intensity
        "provenance": provenance,
        "provenance_by_algorithm": provenance_by_algorithm,
        "traces": traces,
    }


def run_coverage_benchmark_seed(config: Mapping[str, Any], seed: int) -> dict:
    """Legacy helper: run a single sampled-type trial for a seed (compatibility)."""

    trial = _build_trial(config, _legacy_sampled_type(config, seed), seed)
    return run_coverage_benchmark_trial(config, trial)


def compute_coverage_recovery(seed_result: Mapping[str, Any], config: Mapping[str, Any]) -> dict:
    """Compute fraction + progress recovery per algorithm for one coverage trial.

    CORRECTED (B5/B6/B7):
    - PROGRESS recovery is based on ABSOLUTE new-covered-cell counts per round
      (``new_covered_cells`` integer), NOT coverage-fraction differences. The
      pre-event rate is the rolling mean of new_covered_cells/round just before the
      event; the post-event rolling window uses POST-EVENT rows only (no pre-event
      leakage), so the earliest possible progress recovery is after enough
      post-event rows fill the window. Undefined when pre-rate <= progress_epsilon.
    - AREA_EXPANSION: the free-cell denominator jumps at the event, so the generic
      fraction "drop" is a mechanical denominator shock, NOT a coverage regression.
      We record separately: fraction_shock (mechanical, pre_level - immediate
      post-event fraction), newly_introduced_free_cells, absolute covered_free_cells
      change across the event, and time to cover a configured fraction of the newly
      introduced cells. The fraction-recovery record stays FLAGGED denominator_shocked
      and its fraction_drop is excluded from pooled intensity/drop association.
    - For NON-expansion types the peak fraction drop remains a meaningful coverage
      regression and is used for within-type association.
    """

    rec = config["recovery"]
    change_round = config["change_round"]
    change_type = seed_result["change_type"]
    denom_shock = change_type == "area_expansion"

    # Newly introduced free cells (area expansion) from the shared provenance.
    provenance = seed_result.get("provenance") or {}
    newly_introduced = int(provenance.get("newly_introduced_free_cells", 0)) if denom_shock else 0

    per_algorithm: dict[str, dict] = {}
    for name, trace in seed_result["traces"].items():
        fractions = [row["coverage_fraction"] for row in trace]
        abs_gains = [int(row["new_covered_cells"]) for row in trace]
        covered = [int(row["covered_free_cells"]) for row in trace]
        # Req 1/Req 2: exact per-round new-area accounting from the rollout (0 on
        # non-expansion trials and pre-event rounds). Never inferred from total
        # covered-cell growth.
        new_area_covered = [int(row.get("new_area_covered_free_cells", 0)) for row in trace]
        new_area_total_trace = [int(row.get("new_area_total_free_cells", 0)) for row in trace]

        pre_level = fractions[change_round - 1]
        pre_covered = covered[change_round - 1]

        # Pre-event ABSOLUTE progress rate: mean new_covered_cells over the pre-event
        # window (rows strictly before the event; no leakage).
        w = rec["progress_window"]
        pre_window = abs_gains[max(0, change_round - w):change_round]
        pre_rate = sum(pre_window) / len(pre_window) if pre_window else 0.0

        # Peak fraction drop within the post-event window (post-event rows only).
        post_end = min(change_round + rec["post_event_window"], len(fractions))
        post_slice = fractions[change_round:post_end]
        min_post = min(post_slice) if post_slice else pre_level
        peak_drop = pre_level - min_post

        # Req 3: fraction recovery is APPLICABLE only if the peak post-event fraction
        # drop EXCEEDS the qualifying epsilon. Strict post-event search start.
        fraction = _fraction_recovery(fractions, change_round, pre_level, peak_drop, rec)
        # POST-EVENT-ONLY absolute progress recovery.
        progress = _progress_recovery(abs_gains, change_round, pre_rate, rec)

        metrics = {
            "pre_event_coverage": pre_level,
            "pre_event_progress_rate": pre_rate,
            "final_coverage": fractions[-1],
            "peak_drop": peak_drop,
            # Req 3: applicable flag. When not applicable, recovered/time/censored are
            # neutral (false / NA / false) -- a non-disruption is not a failed recovery.
            "fraction_recovery_applicable": fraction["applicable"],
            "fraction_recovered": fraction["recovered"],
            "fraction_recovery_time": fraction["recovery_time"],
            "fraction_recovery_censored": fraction["censored"],
            "fraction_denominator_shocked": denom_shock,
            "progress_defined": progress["defined"],
            "progress_recovered": progress["recovered"],
            "progress_recovery_time": progress["recovery_time"],
            "progress_recovery_censored": progress["defined"] and not progress["recovered"],
        }

        # Area-expansion-only absolute new-area metrics (B5 + Req 2).
        if denom_shock:
            immediate_post = fractions[change_round] if change_round < len(fractions) else pre_level
            metrics["fraction_shock"] = pre_level - immediate_post
            metrics["newly_introduced_free_cells"] = newly_introduced
            metrics["covered_free_cells_change"] = int(covered[-1] - pre_covered)
            # Req 2: DIRECTLY use the per-round new-area coverage trace; the target is
            # new_area_target_fraction * new_area_total (from the exact mask). Strictly
            # post-event. Never inferred from total covered-cell growth.
            metrics["time_to_cover_new_area_fraction"] = _time_to_cover_new_area(
                new_area_covered, new_area_total_trace, change_round, rec["new_area_target_fraction"]
            )
        per_algorithm[name] = metrics

    return {
        "seed": seed_result["seed"],
        "change_type": change_type,
        "raw_intensity": seed_result.get("raw_intensity", seed_result.get("intensity_scalar")),
        "normalized_intensity": seed_result.get("normalized_intensity", 0.0),
        "intensity_scalar": seed_result["intensity_scalar"],  # legacy alias
        "newly_introduced_free_cells": newly_introduced,
        "provenance": seed_result["provenance"],
        "per_algorithm": per_algorithm,
    }


def _time_to_cover_new_area(
    new_area_covered: Sequence[int],
    new_area_total: Sequence[int],
    change_round: int,
    target_fraction: float,
) -> int | None:
    """Rounds STRICTLY after the event to cover ``target_fraction`` of the NEW area.

    Req 2: uses the EXACT per-round new-area coverage trace directly:
    ``new_area_covered[t] >= target_fraction * new_area_total`` where new_area_total
    is the (constant, post-event) newly-introduced free-cell count from the stored
    mask. Search starts STRICTLY after the event round (t >= change_round + 1), so
    the returned offset is >= 1. Returns None when no new cells were introduced
    (total == 0) or the target is never reached. This does NOT infer coverage from
    total covered-cell growth.
    """

    # Post-event new-area total (constant after the event; take the value at/after
    # change_round). Zero => no new area introduced => undefined.
    total = 0
    for t in range(change_round, len(new_area_total)):
        total = int(new_area_total[t])
        if total > 0:
            break
    if total <= 0:
        return None
    target = target_fraction * total
    # Strictly post-event: start at change_round + 1 so recovery_time >= 1.
    for t in range(change_round + 1, len(new_area_covered)):
        if new_area_covered[t] >= target:
            return t - change_round
    return None


def _fraction_recovery(
    fractions: Sequence[float],
    change_round: int,
    pre_level: float,
    peak_drop: float,
    rec: Mapping[str, Any],
) -> dict:
    """Fraction recovery with a QUALIFYING-DISRUPTION gate (Req 3).

    - APPLICABILITY: the perturbation qualifies as a fraction disruption only if the
      peak post-event fraction drop EXCEEDS ``fraction_disruption_epsilon``. If it
      does not, fraction recovery is NOT APPLICABLE: applicable=False, recovered=
      False, recovery_time=None, censored=False (a non-disruption is not a failed
      recovery, so it must not inflate the censored count).
    - When applicable, the recovery search starts STRICTLY after the event round
      (t >= change_round + 1) and requires a ``hold_rounds``-long run at or above
      ``fraction_recovery_ratio`` * pre_level, so recovery_time >= 1. Eligible but
      never-recovered => censored=True.
    """

    epsilon = rec["fraction_disruption_epsilon"]
    if peak_drop <= epsilon:
        return {"applicable": False, "recovered": False, "recovery_time": None, "censored": False}

    threshold = rec["fraction_recovery_ratio"] * pre_level
    hold = rec["hold_rounds"]
    n = len(fractions)
    # Strict post-event start: search from change_round + 1 onward.
    for t in range(change_round + 1, n):
        if t + hold > n:
            break
        if all(fractions[u] >= threshold for u in range(t, t + hold)):
            return {"applicable": True, "recovered": True, "recovery_time": t - change_round, "censored": False}
    return {"applicable": True, "recovered": False, "recovery_time": None, "censored": True}


def _progress_recovery(gains: Sequence[float], change_round: int, pre_rate: float, rec: Mapping[str, Any]) -> dict:
    """Rolling ABSOLUTE new-covered-cells-per-round rate returns to ratio*pre_rate.

    CORRECTED (B6): the rolling window uses POST-EVENT rows only (no pre-event
    leakage). A candidate recovery round ``t`` requires that, for ``hold_rounds``
    consecutive rounds starting at ``t``, the rolling mean over the PRECEDING
    ``progress_window`` POST-EVENT rows (from change_round onward) is >= threshold.
    The earliest evaluable round is therefore change_round + progress_window - 1
    (once the window is fully filled with post-event rows).

    Only defined when pre_rate > progress_epsilon (measured in cells/round); else
    undefined (evaluable=False).
    """

    if pre_rate <= rec["progress_epsilon"]:
        return {"defined": False, "recovered": False, "recovery_time": None}
    threshold = rec["progress_recovery_ratio"] * pre_rate
    hold = rec["hold_rounds"]
    w = rec["progress_window"]
    n = len(gains)
    # Earliest round whose preceding window is fully inside the post-event region.
    first_evaluable = change_round + w - 1
    for t in range(first_evaluable, n):
        if t + hold > n:
            break
        ok = True
        for u in range(t, t + hold):
            lo = max(change_round, u - w + 1)  # never reach before the event round
            window = gains[lo:u + 1]
            rate = sum(window) / len(window) if window else 0.0
            if rate < threshold:
                ok = False
                break
        if ok:
            return {"defined": True, "recovered": True, "recovery_time": t - change_round}
    return {"defined": True, "recovered": False, "recovery_time": None}



def aggregate_coverage(recovery_rows: Sequence[Mapping[str, Any]]) -> dict:
    """Summarize coverage recovery by change type + WITHIN-type association (B4).

    CORRECTED (B4/B5/B7):
    - The PRIMARY association is WITHIN each change type: per-type Spearman/Pearson
      of raw within-type intensity vs the local peak drop, computed ONLY when the
      type has >= 3 DISTINCT intensity values. With 3 seeds this is an explicitly
      diagnostic per-type number (n small).
    - NO pooled Pearson/Spearman across heterogeneous change types is computed as
      primary. An OPTIONAL pooled association is reported using normalized_intensity
      ONLY and is explicitly labelled secondary/diagnostic; area_expansion rows are
      EXCLUDED from the pooled drop because their fraction drop is a denominator
      shock, not a coverage regression.
    - n_seeds per type is reported (3 each under the stratified default).
    """

    by_type: dict[str, dict] = {}
    for change_type in sorted({row["change_type"] for row in recovery_rows}):
        rows = [row for row in recovery_rows if row["change_type"] == change_type]
        local = [row["per_algorithm"][COVERAGE_LOCAL] for row in rows]
        raw_intensities = [float(row.get("raw_intensity", row["intensity_scalar"])) for row in rows]
        drops = [a["peak_drop"] for a in local]
        distinct = len(set(raw_intensities))
        # Req 3: fraction recovery fraction is computed only over APPLICABLE
        # (qualifying) fraction disruptions; non-disruptions (peak drop <= epsilon)
        # are NOT APPLICABLE and are excluded from the denominator, not counted as
        # failures. Default True for older rows without the applicable flag.
        applicable_local = [a for a in local if a.get("fraction_recovery_applicable", True)]
        summary = {
            "n_seeds": len(rows),
            "n_distinct_intensities": distinct,
            "mean_peak_drop_local": mean(drops),
            "n_fraction_applicable_local": len(applicable_local),
            "mean_fraction_recovery_time_local": _mean_optional([a["fraction_recovery_time"] for a in applicable_local]),
            "fraction_recovered_local": (
                mean([1.0 if a["fraction_recovered"] else 0.0 for a in applicable_local])
                if applicable_local else None
            ),
            "mean_raw_intensity": mean(raw_intensities),
            "mean_normalized_intensity": mean([float(row.get("normalized_intensity", 0.0)) for row in rows]),
            # Within-type association ONLY when >= 3 distinct intensities.
            "within_type_spearman_intensity_vs_drop": (
                _spearman(raw_intensities, drops) if distinct >= 3 else None
            ),
            "within_type_pearson_intensity_vs_drop": (
                _pearson(raw_intensities, drops) if distinct >= 3 else None
            ),
            "within_type_association_note": (
                "diagnostic per-type association (n small)" if distinct >= 3
                else "insufficient distinct intensities (<3) for within-type association"
            ),
        }
        # Area-expansion new-area diagnostics (B5), reported separately.
        if change_type == "area_expansion":
            summary["mean_fraction_shock_local"] = _mean_optional([a.get("fraction_shock") for a in local])
            summary["mean_newly_introduced_free_cells"] = mean(
                [float(row.get("newly_introduced_free_cells", 0)) for row in rows]
            )
            summary["mean_time_to_cover_new_area_local"] = _mean_optional(
                [a.get("time_to_cover_new_area_fraction") for a in local]
            )
        by_type[change_type] = summary

    # OPTIONAL pooled association (secondary/diagnostic) on normalized_intensity,
    # EXCLUDING denominator-shocked area_expansion rows from the drop.
    pooled_rows = [row for row in recovery_rows if row["change_type"] != "area_expansion"]
    xs = [float(row.get("normalized_intensity", 0.0)) for row in pooled_rows]
    ys = [row["per_algorithm"][COVERAGE_LOCAL]["peak_drop"] for row in pooled_rows]
    pooled = {
        "n": len(pooled_rows),
        "basis": "normalized_intensity only; area_expansion excluded (denominator shock)",
        "spearman_normalized_intensity_vs_peak_drop_local": _spearman(xs, ys),
        "pearson_normalized_intensity_vs_peak_drop_local": _pearson(xs, ys),
        "status": "SECONDARY/diagnostic only; NOT a primary cross-type association",
    }
    return {"by_change_type": by_type, "pooled_association_secondary": pooled}


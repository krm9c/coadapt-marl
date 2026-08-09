"""Helper library for the DEFAULT baseline benchmark pair.

This is the single helper module for ``run_default_benchmarks.py``. It holds:

- TOML loading + explicit per-field validation for both default configs
  (stdlib ``tomllib``);
- the stochastic consensus arrival-schedule generator (slow / fast);
- the consensus recovery benchmark rollout + per-event recovery/censoring;
- the coverage recovery benchmark rollout (one sampled explicit-intensity event)
  + fraction-recovery and progress-recovery definitions;
- deterministic aggregation to machine-readable summaries.

It REUSES the existing algorithms and domain primitives:
- consensus: ``StaticLocalOnlyAverage``, ``StaticConsensusBaseline``,
  ``LocalAdaptiveConsensus``, ``OracleAverage`` and the doubly-stochastic matrix /
  one-hop observation builders from ``communication_matrix_toy``;
- coverage: ``CoverageSearchDomain`` with the four coverage policies and the new
  ``run_benchmark_rollout`` single-event mode (explicit intensity).

Nothing here re-implements the algorithms or the coverage geometry; it only
schedules events, drives the reused primitives, and defines the recovery metrics.

Hidden-state access: none. Non-oracle agents only ever see local observations
built by the reused primitives; the oracle path is the reused explicit oracle.
"""

from __future__ import annotations

import csv
import math
import tomllib
from pathlib import Path
from random import Random
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Reused domain / algorithm primitives (no re-implementation).
# ---------------------------------------------------------------------------

from regime_recovery.algorithms.consensus import (
    LocalAdaptiveConsensus,
    OracleAverage,
    StaticConsensusBaseline,
    StaticLocalOnlyAverage,
)
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.evidence import DeliveryEvents
from regime_recovery.domains.communication_matrix_toy import (
    _local_consensus_observations,
    _local_only_observations,
    _random_doubly_stochastic_matrix,
    _static_embedded_matrix,
)

# Canonical consensus algorithm names / roles (four-algorithm set preserved).
CONSENSUS_REFERENCE = "StaticLocalOnly"
CONSENSUS_FROZEN = "StaticConsensusBaseline"
CONSENSUS_ADAPTIVE = "LocalAdaptiveConsensus"
CONSENSUS_ORACLE = "OracleAverage"
CONSENSUS_ALGORITHMS = (CONSENSUS_REFERENCE, CONSENSUS_FROZEN, CONSENSUS_ADAPTIVE, CONSENSUS_ORACLE)

COVERAGE_REFERENCE = "StaticSweepCoverage"
COVERAGE_LOCAL = "LocalGreedyCoverage"
COVERAGE_COMM = "MapSharingCoverage"
COVERAGE_ORACLE = "OracleCoveragePlanner"


# ===========================================================================
# Config loading + validation
# ===========================================================================


def load_toml(path: str | Path) -> dict:
    """Load a TOML file into a plain dict (stdlib tomllib)."""

    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def _req(config: Mapping[str, Any], key: str, types: tuple[type, ...], where: str) -> Any:
    """Require ``key`` present in ``config`` with an allowed type."""

    if key not in config:
        raise ValueError(f"{where}: missing required field {key!r}.")
    value = config[key]
    # bool is a subclass of int; reject bool where a number is required.
    if bool in types and isinstance(value, bool):
        return value
    if int in types and float not in types and isinstance(value, bool):
        raise ValueError(f"{where}: field {key!r} must be int, not bool.")
    if not isinstance(value, types):
        raise ValueError(f"{where}: field {key!r} must be one of {[t.__name__ for t in types]}, got {type(value).__name__}.")
    return value


def _req_pos_int(config: Mapping[str, Any], key: str, where: str, *, minimum: int = 1) -> int:
    value = _req(config, key, (int,), where)
    if isinstance(value, bool) or value < minimum:
        raise ValueError(f"{where}: field {key!r} must be an int >= {minimum}.")
    return int(value)


def _req_seed_list(config: Mapping[str, Any], where: str) -> tuple[int, ...]:
    value = _req(config, "seeds", (list,), where)
    if not value:
        raise ValueError(f"{where}: seeds must be a non-empty list of ints.")
    seeds = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(f"{where}: seeds must all be ints.")
        seeds.append(int(item))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{where}: seeds must be unique.")
    return tuple(seeds)


def validate_consensus_config(config: Mapping[str, Any]) -> dict:
    """Validate every field of the consensus_recovery config and return it typed."""

    where = "consensus_recovery"
    rounds = _req_pos_int(config, "rounds", where, minimum=2)
    seeds = _req_seed_list(config, where)
    initial_agents = _req_pos_int(config, "initial_agents", where, minimum=2)
    max_agents = _req_pos_int(config, "max_agents", where, minimum=initial_agents)
    per_min = _req_pos_int(config, "agents_per_event_min", where, minimum=1)
    per_max = _req_pos_int(config, "agents_per_event_max", where, minimum=per_min)

    # High-contrast arrival value generation (default): initial agents near the
    # middle range, new agents at the extremes. Each range is validated strictly:
    # the high endpoint must be > the low endpoint, and the extreme probability
    # must be a probability in [0, 1].
    initial_value_low = float(_req(config, "initial_value_low", (int, float), where))
    initial_value_high = float(_req(config, "initial_value_high", (int, float), where))
    if initial_value_high <= initial_value_low:
        raise ValueError(f"{where}: initial_value_high must be > initial_value_low.")
    new_agent_low = float(_req(config, "new_agent_low", (int, float), where))
    new_agent_high = float(_req(config, "new_agent_high", (int, float), where))
    if new_agent_high <= new_agent_low:
        raise ValueError(f"{where}: new_agent_high must be > new_agent_low.")
    extreme_prob = float(_req(config, "new_agent_extreme_probability", (int, float), where))
    if not (0.0 <= extreme_prob <= 1.0):
        raise ValueError(f"{where}: new_agent_extreme_probability must be in [0, 1].")

    schedules = {}
    for name in ("slow", "fast"):
        if name not in config:
            raise ValueError(f"{where}: missing [{name}] schedule table.")
        schedules[name] = _validate_schedule_table(config[name], f"{where}.{name}", rounds)

    if "recovery" not in config:
        raise ValueError(f"{where}: missing [recovery] table.")
    rec = config["recovery"]
    recovery = {
        "recovery_mae_tolerance": float(_req(rec, "recovery_mae_tolerance", (int, float), f"{where}.recovery")),
        "recovery_hold_rounds": _req_pos_int(rec, "recovery_hold_rounds", f"{where}.recovery", minimum=1),
        "post_event_window": _req_pos_int(rec, "post_event_window", f"{where}.recovery", minimum=1),
    }
    if recovery["recovery_mae_tolerance"] <= 0.0:
        raise ValueError(f"{where}.recovery: recovery_mae_tolerance must be > 0.")

    output = _validate_output_table(config.get("output", {}), f"{where}.output")

    return {
        "rounds": rounds,
        "seeds": seeds,
        "initial_agents": initial_agents,
        "max_agents": max_agents,
        "agents_per_event_min": per_min,
        "agents_per_event_max": per_max,
        "initial_value_low": initial_value_low,
        "initial_value_high": initial_value_high,
        "new_agent_low": new_agent_low,
        "new_agent_high": new_agent_high,
        "new_agent_extreme_probability": extreme_prob,
        "slow": schedules["slow"],
        "fast": schedules["fast"],
        "recovery": recovery,
        "output": output,
    }


def _validate_schedule_table(table: Mapping[str, Any], where: str, rounds: int) -> dict:
    inter_min = _req_pos_int(table, "interarrival_min", where, minimum=1)
    inter_max = _req_pos_int(table, "interarrival_max", where, minimum=inter_min)
    first_min = _req_pos_int(table, "first_event_min", where, minimum=1)
    first_max = _req_pos_int(table, "first_event_max", where, minimum=first_min)
    if first_min >= rounds:
        raise ValueError(f"{where}: first_event_min must be < rounds.")
    return {
        "interarrival_min": inter_min,
        "interarrival_max": inter_max,
        "first_event_min": first_min,
        "first_event_max": first_max,
    }


def validate_coverage_config(config: Mapping[str, Any]) -> dict:
    """Validate every field of the coverage_recovery config and return it typed."""

    where = "coverage_recovery"
    rounds = _req_pos_int(config, "rounds", where, minimum=2)
    seeds = _req_seed_list(config, where)
    change_round = _req_pos_int(config, "change_round", where, minimum=1)
    if change_round >= rounds:
        raise ValueError(f"{where}: change_round must be < rounds.")
    change_types = _req(config, "change_types", (list,), where)
    if not change_types:
        raise ValueError(f"{where}: change_types must be non-empty.")
    known = set(_COVERAGE_INTENSITY_KEYS)
    for change_type in change_types:
        if change_type not in known:
            raise ValueError(f"{where}: unknown change_type {change_type!r}; allowed {sorted(known)}.")
    # Stratified design (B1): default True => every change type runs every seed.
    stratified = config.get("stratified", True)
    if not isinstance(stratified, bool):
        raise ValueError(f"{where}: stratified must be a bool.")

    if "intensity" not in config:
        raise ValueError(f"{where}: missing [intensity] table.")
    intensity = _validate_intensity_tables(config["intensity"], change_types, f"{where}.intensity")

    if "recovery" not in config:
        raise ValueError(f"{where}: missing [recovery] table.")
    rec = config["recovery"]
    recovery = {
        "fraction_recovery_ratio": float(_req(rec, "fraction_recovery_ratio", (int, float), f"{where}.recovery")),
        # Req 3: qualifying-disruption epsilon for fraction recovery (coverage-fraction units).
        "fraction_disruption_epsilon": float(_req(rec, "fraction_disruption_epsilon", (int, float), f"{where}.recovery")),
        # Req 2: target fraction of newly introduced free-cell area (area_expansion).
        "new_area_target_fraction": float(_req(rec, "new_area_target_fraction", (int, float), f"{where}.recovery")),
        "progress_recovery_ratio": float(_req(rec, "progress_recovery_ratio", (int, float), f"{where}.recovery")),
        "hold_rounds": _req_pos_int(rec, "hold_rounds", f"{where}.recovery", minimum=1),
        "progress_window": _req_pos_int(rec, "progress_window", f"{where}.recovery", minimum=1),
        "progress_epsilon": float(_req(rec, "progress_epsilon", (int, float), f"{where}.recovery")),
        "post_event_window": _req_pos_int(rec, "post_event_window", f"{where}.recovery", minimum=1),
    }
    for ratio_key in ("fraction_recovery_ratio", "progress_recovery_ratio", "new_area_target_fraction"):
        if not (0.0 < recovery[ratio_key] <= 1.0):
            raise ValueError(f"{where}.recovery: {ratio_key} must be in (0, 1].")
    if recovery["fraction_disruption_epsilon"] < 0.0:
        raise ValueError(f"{where}.recovery: fraction_disruption_epsilon must be >= 0.")

    output = _validate_output_table(config.get("output", {}), f"{where}.output")

    return {
        "rounds": rounds,
        "seeds": seeds,
        "change_round": change_round,
        "stratified": bool(stratified),
        "change_types": tuple(change_types),
        "intensity": intensity,
        "recovery": recovery,
        "output": output,
    }


# Intensity keys required per change type (min/max pairs sampled to an int/float).
_COVERAGE_INTENSITY_KEYS = {
    "area_expansion": (("cells_per_side_min", "cells_per_side_max", int),),
    "robot_addition": (("robots_added_min", "robots_added_max", int),),
    "comm_degradation": (("new_radius_min", "new_radius_max", float),),
    "obstacle": (
        ("block_count_min", "block_count_max", int),
        ("block_size_min", "block_size_max", int),
    ),
    "sensor_degradation": (("new_sensor_radius_min", "new_sensor_radius_max", float),),
}


def _validate_intensity_tables(intensity: Mapping[str, Any], change_types: Sequence[str], where: str) -> dict:
    result: dict[str, dict] = {}
    for change_type in change_types:
        if change_type not in intensity:
            raise ValueError(f"{where}: missing intensity table for {change_type!r}.")
        table = intensity[change_type]
        spec = _COVERAGE_INTENSITY_KEYS[change_type]
        typed: dict[str, Any] = {}
        for lo_key, hi_key, kind in spec:
            lo = _req(table, lo_key, (int, float), f"{where}.{change_type}")
            hi = _req(table, hi_key, (int, float), f"{where}.{change_type}")
            if kind is int:
                if isinstance(lo, bool) or isinstance(hi, bool) or not float(lo).is_integer() or not float(hi).is_integer():
                    raise ValueError(f"{where}.{change_type}: {lo_key}/{hi_key} must be ints.")
                lo, hi = int(lo), int(hi)
            else:
                lo, hi = float(lo), float(hi)
            if hi < lo:
                raise ValueError(f"{where}.{change_type}: {hi_key} must be >= {lo_key}.")
            typed[lo_key] = lo
            typed[hi_key] = hi
        result[change_type] = typed
    return result


def _validate_output_table(table: Mapping[str, Any], where: str) -> dict:
    directory = table.get("directory")
    if directory is not None and not isinstance(directory, str):
        raise ValueError(f"{where}: directory must be a string.")
    dpi = table.get("plot_dpi", 110)
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError(f"{where}: plot_dpi must be a positive int.")
    # Communication-cost unit conversion (C3): payload scalar elements are the
    # primary cost unit; bits_per_payload_element documents a bit-count conversion
    # so both elements and bits can be reported for Gate-5 compatibility.
    bits = table.get("bits_per_payload_element", 32)
    if isinstance(bits, bool) or not isinstance(bits, int) or bits <= 0:
        raise ValueError(f"{where}: bits_per_payload_element must be a positive int.")
    return {"directory": directory, "plot_dpi": int(dpi), "bits_per_payload_element": int(bits)}


# ===========================================================================
# Consensus arrival schedule
# ===========================================================================


def generate_arrival_schedule(config: Mapping[str, Any], schedule_name: str, seed: int) -> tuple[dict, ...]:
    """Generate the stochastic agent-arrival schedule for one seed / schedule.

    Returns a tuple of events ``{"round": r, "added": k}`` with round in
    [1, rounds-1], each adding ``k`` in [agents_per_event_min, max], stopping when
    ``max_agents`` is reached. The interarrival gaps come from ``schedule_name``'s
    ([slow] / [fast]) distribution, so slow and fast differ ONLY in event timing
    (the per-event count distribution is shared).

    When ``agents_per_event_min == agents_per_event_max`` (the default: a FIXED,
    comparable perturbation size) the per-event count is taken WITHOUT consuming an
    RNG draw, so the schedule depends only on the interarrival distribution. Only
    when min != max is a per-event count sampled from the RNG.
    """

    sched = config[schedule_name]
    rng = Random((seed * 1000003) ^ (0 if schedule_name == "slow" else 0x9E3779B9))
    rounds = config["rounds"]
    n_agents = config["initial_agents"]
    per_min = config["agents_per_event_min"]
    per_max = config["agents_per_event_max"]
    events: list[dict] = []
    round_index = rng.randint(sched["first_event_min"], sched["first_event_max"])
    while round_index < rounds and n_agents < config["max_agents"]:
        # Fixed count => no RNG draw (keeps the schedule interarrival-only).
        added = per_min if per_min == per_max else rng.randint(per_min, per_max)
        added = min(added, config["max_agents"] - n_agents)
        if added <= 0:
            break
        n_agents += added
        events.append({"round": int(round_index), "added": int(added)})
        round_index += rng.randint(sched["interarrival_min"], sched["interarrival_max"])
    return tuple(events)


# ===========================================================================
# Consensus new-agent value pool (HIGH-CONTRAST ARRIVALS)
# ===========================================================================


def _consensus_value_pool(config: Mapping[str, Any], seed: int) -> tuple[float, ...]:
    """Deterministic per-seed scalar-state pool for the consensus benchmark.

    High-contrast arrival semantics (default, see consensus_recovery.toml):
      - the first ``initial_agents`` entries are drawn Uniform[initial_value_low,
        initial_value_high] (the MIDDLE range);
      - every later entry (a NEW agent) is an EXTREME endpoint (new_agent_low OR
        new_agent_high by a fair coin) with probability
        ``new_agent_extreme_probability``; otherwise it is Uniform[new_agent_low,
        new_agent_high].

    The pool has ``max_agents`` entries but only the first ``n_active`` are ever
    read per round, so ``max_agents`` never changes any used value. The RNG stream
    is fixed by ``seed`` alone (constant 0xC0FFEE), so the pool is reproducible and
    independent of the slow/fast schedule.
    """

    rng = Random((seed * 2654435761) ^ 0xC0FFEE)
    initial_agents = config["initial_agents"]
    ilo, ihi = config["initial_value_low"], config["initial_value_high"]
    nlo, nhi = config["new_agent_low"], config["new_agent_high"]
    extreme_prob = config["new_agent_extreme_probability"]

    values: list[float] = []
    for index in range(config["max_agents"]):
        if index < initial_agents:
            values.append(ilo + (ihi - ilo) * rng.random())
        elif rng.random() < extreme_prob:
            # Fair coin between the two extreme endpoints (maximum contrast).
            values.append(nlo if rng.random() < 0.5 else nhi)
        else:
            values.append(nlo + (nhi - nlo) * rng.random())
    return tuple(values)


# ===========================================================================
# Consensus recovery benchmark rollout
# ===========================================================================


def run_consensus_benchmark_seed(config: Mapping[str, Any], schedule_name: str, seed: int) -> dict:
    """Run one consensus benchmark seed for one schedule.

    Reuses the four consensus algorithms + doubly-stochastic matrix / one-hop
    observation builders. Agents join at the sampled schedule rounds with random
    reproducible scalar states. Returns per-round traces per algorithm plus the
    event schedule and target-average trace.
    """

    schedule = generate_arrival_schedule(config, schedule_name, seed)
    rounds = config["rounds"]

    # Reproducible per-agent scalar states (fixed pool; agents reveal over time).
    all_states = _consensus_value_pool(config, seed)

    added_by_round = {event["round"]: event["added"] for event in schedule}
    # Number of active agents at each round (piecewise-constant, agents added at
    # the START of the event round).
    n_active_by_round: list[int] = []
    n_agents = config["initial_agents"]
    for round_index in range(rounds):
        if round_index in added_by_round:
            n_agents = min(n_agents + added_by_round[round_index], config["max_agents"])
        n_active_by_round.append(n_agents)

    # Per-round communication matrix (reused doubly-stochastic builder). The
    # matrix is regenerated whenever the active count changes (a new topology).
    matrices: list[tuple] = []
    initial_matrix = None
    for round_index in range(rounds):
        n = n_active_by_round[round_index]
        if round_index == 0 or n != n_active_by_round[round_index - 1]:
            matrix = _random_doubly_stochastic_matrix(n, Random((seed + 1) * 97 + 100 * round_index + n))
        matrices.append(matrix)
        if round_index == 0:
            initial_matrix = matrix

    algorithms = {
        CONSENSUS_REFERENCE: StaticLocalOnlyAverage(),
        CONSENSUS_FROZEN: StaticConsensusBaseline(),
        CONSENSUS_ADAPTIVE: LocalAdaptiveConsensus(),
        CONSENSUS_ORACLE: OracleAverage(),
    }
    for algorithm in algorithms.values():
        algorithm.reset()

    traces: dict[str, list[dict]] = {name: [] for name in algorithms}
    target_trace: list[float] = []
    for round_index in range(rounds):
        n = n_active_by_round[round_index]
        states = all_states[:n]
        target = sum(states) / len(states)
        target_trace.append(target)
        matrix = matrices[round_index]
        for name, algorithm in algorithms.items():
            estimates, delivered = _consensus_round(name, algorithm, states, matrix, initial_matrix)
            errors = [abs(estimate - target) for estimate in estimates]
            traces[name].append(
                {
                    "round": round_index,
                    "n_agents": n,
                    "mae": sum(errors) / len(errors),
                    "delivered_payload_elements": int(delivered.delivered_payload_elements),
                }
            )

    return {
        "seed": seed,
        "schedule": schedule_name,
        "events": schedule,
        "target_trace": target_trace,
        "traces": traces,
        "n_active_by_round": n_active_by_round,
    }


def _consensus_round(name: str, algorithm, states: tuple[float, ...], matrix, initial_matrix) -> tuple[tuple[float, ...], DeliveryEvents]:
    """Run one consensus algorithm for one round; return estimates + delivery.

    Preserves the reused per-algorithm semantics: local-only reads only own state
    (no messages), frozen uses the embedded initial topology, adaptive uses the
    current matrix, oracle sees the exact average.
    """

    n = len(matrix)
    if algorithm.is_oracle:
        observation = LocalObservation.for_oracle(
            "agent_0", features={"average": sum(states) / len(states), "n_agents": n}
        )
        algorithm.update(observation, reward=0.0, regime=None)
        estimates = tuple(float(v) for v in algorithm.act(observation)["estimates"])
        return estimates, DeliveryEvents()
    if name == CONSENSUS_REFERENCE:
        observations = _local_only_observations(states)
        for observation in observations:
            algorithm.update(observation, reward=0.0)
        estimates = tuple(float(v) for v in algorithm.act(observations[0])["estimates"])
        return estimates, DeliveryEvents()
    # Frozen baseline acts under the embedded initial topology; adaptive under the
    # current matrix. Both exchange one-hop messages (measured delivery).
    if name == CONSENSUS_FROZEN:
        acting_matrix = _static_embedded_matrix(initial_matrix, n)
    else:
        acting_matrix = matrix
    observations, delivered = _local_consensus_observations(algorithm, states, acting_matrix)
    for observation in observations:
        algorithm.update(observation, reward=0.0)
    estimates = tuple(float(v) for v in algorithm.act(observations[0])["estimates"])
    return estimates, delivered


def compute_consensus_event_recovery(seed_result: Mapping[str, Any], recovery: Mapping[str, Any]) -> list[dict]:
    """Compute per-event adaptive-MAE recovery + censoring for one seed result.

    CORRECTED consensus semantics (see consensus_recovery.toml header):

    - STRICT POST-EVENT START. The recovery search runs over rounds STRICTLY AFTER
      the event: ``range(r + 1, next_event)``. Any recovered event therefore has
      ``recovery_time = recovery_round - r >= 1`` (no time-zero recovery). The peak
      post-event MAE is measured over ``event_mae_at_round`` is recorded separately
      and peak over rounds ``r+1 .. min(r+1+window, next_event)`` (post-event only).

    - ELIGIBILITY. An event is eligible only if the next-event/end gap permits
      ``recovery_hold_rounds`` after ``r`` with a strict start, i.e.
      ``next_event - r >= hold + 1`` (so the earliest candidate run r+1..r+hold ends
      before next_event). Ineligible events get ``eligible=False`` and are EXCLUDED
      from the recovery-fraction denominator, but are KEPT in the CSV (not silently
      censored as failures). Events eligible but not recovered are
      ``censored_after_eligible=True``.

    - SIGNIFICANCE. ``significant = peak_post_event_mae > recovery_mae_tolerance``.
      Recovery fraction is reported both among all evaluable events and among
      evaluable significant perturbations (aggregation).

    Each event record carries: event_mae_at_round, peak_post_event_mae, eligible,
    significant, recovered (only meaningful when eligible), censored_after_eligible,
    recovery_round, recovery_time (absolute, >= 1), interarrival_gap.
    """

    adaptive_mae = [row["mae"] for row in seed_result["traces"][CONSENSUS_ADAPTIVE]]
    rounds = len(adaptive_mae)
    events = list(seed_result["events"])
    tol = recovery["recovery_mae_tolerance"]
    hold = recovery["recovery_hold_rounds"]
    window = recovery["post_event_window"]

    results: list[dict] = []
    for index, event in enumerate(events):
        r = event["round"]
        next_round = events[index + 1]["round"] if index + 1 < len(events) else rounds
        gap = next_round - r

        # MAE at the event round itself (perturbation-significance context).
        event_mae_at_round = adaptive_mae[r] if 0 <= r < rounds else float("nan")

        # Peak post-event MAE over rounds (r, min(r+1+window, next_round)) -> r+1
        # onward, post-event only (NOT the event round r).
        peak_start = r + 1
        peak_end = min(r + 1 + window, next_round)
        window_slice = adaptive_mae[peak_start:peak_end]
        peak_post_event_mae = max(window_slice) if window_slice else float("nan")

        significant = (not math.isnan(peak_post_event_mae)) and peak_post_event_mae > tol

        # Eligibility: gap must permit a hold-long run starting strictly after r.
        eligible = gap >= hold + 1

        # First index t in (r, next_round) starting a `hold`-long run <= tol.
        recovered_round = None
        if eligible:
            for t in range(r + 1, next_round):
                if t + hold > next_round:
                    break
                if all(adaptive_mae[u] <= tol for u in range(t, t + hold)):
                    recovered_round = t
                    break

        recovered = eligible and recovered_round is not None
        results.append(
            {
                "seed": seed_result["seed"],
                "schedule": seed_result["schedule"],
                "event_index": index,
                "event_round": r,
                "added": event["added"],
                "next_event_round": next_round,
                "interarrival_gap": gap,
                "event_mae_at_round": event_mae_at_round,
                "peak_post_event_mae": peak_post_event_mae,
                "eligible": eligible,
                "significant": bool(significant),
                "recovered": recovered,
                "recovery_round": recovered_round,
                # Absolute recovery time (rounds after the event); >= 1 by strict start.
                "recovery_time": None if recovered_round is None else recovered_round - r,
                # Censoring only counts once an event was eligible to recover.
                "censored_after_eligible": eligible and not recovered,
            }
        )
    return results



# ===========================================================================
# Aggregation
# ===========================================================================


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def aggregate_consensus(event_recovery_rows: Sequence[Mapping[str, Any]]) -> dict:
    """Summarize consensus per-event recovery by schedule (slow / fast).

    CORRECTED reporting (see consensus_recovery.toml header):
    - EVALUABLE events = eligible events (gap permits a hold-long run after r).
      Recovery fraction is computed over EVALUABLE events, not all events.
    - SIGNIFICANT events = evaluable AND peak_post_event_mae > tolerance. A separate
      significant recovery fraction and significant censored count are reported.
    - The PRIMARY timescale quantity is ABSOLUTE recovery time (rounds after event),
      conditioned on RECOVERED SIGNIFICANT events. recovery_time / interarrival_gap
      is retained as an explicitly SECONDARY, gap-confounded descriptive number.
    - Ineligible events are counted and excluded from the recovery denominator.
    """

    summary: dict[str, dict] = {}
    for schedule in ("slow", "fast"):
        rows = [row for row in event_recovery_rows if row["schedule"] == schedule]
        eligible = [row for row in rows if row["eligible"]]
        ineligible = [row for row in rows if not row["eligible"]]
        significant = [row for row in eligible if row["significant"]]

        recovered_eval = [row for row in eligible if row["recovered"]]
        recovered_sig = [row for row in significant if row["recovered"]]

        # Absolute recovery time (primary), conditioned on recovered significant.
        abs_time_sig = [row["recovery_time"] for row in recovered_sig]
        abs_time_eval = [row["recovery_time"] for row in recovered_eval]
        # Secondary / gap-confounded descriptive relative time (recovered significant).
        rel_times_sig = [
            row["recovery_time"] / row["interarrival_gap"]
            for row in recovered_sig
            if row["interarrival_gap"] > 0
        ]

        peaks = [row["peak_post_event_mae"] for row in rows if not math.isnan(row["peak_post_event_mae"])]
        summary[schedule] = {
            "n_events": len(rows),
            "n_ineligible": len(ineligible),
            "n_evaluable": len(eligible),
            "n_significant": len(significant),
            # (a) recovery fraction among all evaluable events.
            "n_recovered_evaluable": len(recovered_eval),
            "recovery_fraction_evaluable": len(recovered_eval) / len(eligible) if eligible else 0.0,
            "n_censored_after_eligible": sum(1 for row in eligible if row["censored_after_eligible"]),
            # (b) recovery fraction among evaluable SIGNIFICANT perturbations (primary).
            "n_recovered_significant": len(recovered_sig),
            "recovery_fraction_significant": len(recovered_sig) / len(significant) if significant else 0.0,
            "n_significant_censored": sum(1 for row in significant if row["censored_after_eligible"]),
            # Primary timescale: absolute recovery time on recovered significant events.
            "mean_abs_recovery_time_significant": _mean_optional(abs_time_sig),
            "mean_abs_recovery_time_evaluable": _mean_optional(abs_time_eval),
            # Secondary, gap-confounded (kept descriptive; NOT the primary metric).
            "mean_recovery_time_rel_gap_significant": _mean_optional(rel_times_sig),
            "mean_interarrival_gap": mean([row["interarrival_gap"] for row in rows]),
            "mean_peak_post_event_mae": mean(peaks),
        }
    return summary


def _mean_optional(values: Sequence[Any]) -> float | None:
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_rank(xs), _rank(ys))


def _rank(values: Sequence[float]) -> list[float]:
    """Return average ranks (ties share the mean rank)."""

    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


# ===========================================================================
# CSV helpers
# ===========================================================================


def write_csv_rows(rows: Sequence[Mapping[str, Any]], path: Path, fieldnames: Sequence[str]) -> None:
    """Write rows to CSV with an explicit field order (NA for missing/None)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("NA" if row.get(k) is None else row.get(k)) for k in fieldnames})


def all_finite(values: Sequence[float]) -> bool:
    """Return True if all values are finite (no NaN/inf)."""

    return all(math.isfinite(float(v)) for v in values)


def payload_elements_to_bits(elements: int, bits_per_element: int) -> int:
    """Convert payload scalar elements to bits under the documented convention (C3).

    The default benchmark's primary cost unit is payload scalar ELEMENTS; this
    reports the same quantity in bits using ``bits_per_payload_element`` (an explicit
    encoding-agnostic convention, not a measured encoding), so both units are output
    for Gate-5 compatibility.
    """

    return int(elements) * int(bits_per_element)


def band_mean_2std(values: Sequence[float], *, clip_low: float | None = None, clip_high: float | None = None) -> dict:
    """Observed 3-seed regression band = mean +/- 2 * POPULATION std (C2).

    These are observed regression bands over seeds WITHIN the same condition/type,
    NOT confidence intervals or a theory. ``clip_low`` / ``clip_high`` clip the band
    endpoints ONLY for metrics with natural bounds (e.g. fractions in [0, 1]); the
    caller documents any clip.
    """

    m = mean(values)
    s = std(values)
    lo = m - 2.0 * s
    hi = m + 2.0 * s
    if clip_low is not None:
        lo = max(clip_low, lo)
    if clip_high is not None:
        hi = min(clip_high, hi)
    return {"mean": m, "pop_std": s, "n": len(values), "lower": lo, "upper": hi}


# ===========================================================================
# Coverage helpers (split into default_benchmark_coverage.py to keep files small)
# ---------------------------------------------------------------------------
# Re-exported here at import time so existing callers can keep using
# ``lib.<coverage_helper>``. Imported at the BOTTOM (after all lib definitions the
# coverage module depends on) to avoid a circular import at module top.
# ===========================================================================

from default_benchmark_coverage import (  # noqa: E402
    aggregate_coverage,
    compute_coverage_recovery,
    enumerate_coverage_trials,
    run_coverage_benchmark_seed,
    run_coverage_benchmark_trial,
    sample_coverage_event,
    _normalized_intensity,
    _intensity_scalar,
)

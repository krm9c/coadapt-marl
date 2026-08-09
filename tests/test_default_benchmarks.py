"""Tests for the DEFAULT baseline benchmark pair (consensus + coverage recovery).

CORRECTED coverage (see verification.log correction pass):
- consensus strict post-event recovery start (no time-zero recovery), gap
  eligibility, significant-perturbation denominator, absolute recovery time;
- stratified 5x3 coverage design completeness, normalized-severity orientation for
  every change type, area-expansion absolute new-cell metrics, post-event-only
  rolling progress recovery;
- computed (not hard-coded) invariants; reduced-round test expects the CONFIGURED
  rounds (not always 200); within-type/within-condition bands; bits conversion;
  plot/artifact schema; deterministic rerun.

Full 200-round x 3-seed runs are NOT part of pytest.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

# scripts/ is not on the default pythonpath (pyproject sets only src/).
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

import default_benchmark_lib as lib  # noqa: E402
import run_default_benchmarks as run  # noqa: E402

from regime_recovery.domains.robotics import CoverageSearchDomain  # noqa: E402

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


# ---------------------------------------------------------------------------
# Config parsing / validation
# ---------------------------------------------------------------------------


def test_consensus_config_loads_and_validates():
    cfg = lib.validate_consensus_config(lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml"))
    assert cfg["rounds"] == 200
    assert cfg["seeds"] == (0, 1, 2)
    assert cfg["max_agents"] >= cfg["initial_agents"]
    # A4: fast interarrival is >= hold + 1 and widened (6-12); slow 25-45.
    assert cfg["fast"]["interarrival_min"] >= cfg["recovery"]["recovery_hold_rounds"] + 1
    assert cfg["fast"]["interarrival_min"] == 6 and cfg["fast"]["interarrival_max"] == 12
    assert cfg["slow"]["interarrival_min"] == 25 and cfg["slow"]["interarrival_max"] == 45
    # Promoted high-contrast default: fixed comparable perturbation size of 5.
    assert cfg["agents_per_event_min"] == cfg["agents_per_event_max"] == 5
    # High-contrast arrival values: initial agents in the middle range, new agents
    # at the extremes with probability 1.0.
    assert cfg["initial_value_low"] == 0.45 and cfg["initial_value_high"] == 0.55
    assert cfg["new_agent_low"] == 0.0 and cfg["new_agent_high"] == 1.0
    assert cfg["new_agent_extreme_probability"] == 1.0
    # A4: tolerance chosen/documented before rerun.
    assert cfg["recovery"]["recovery_mae_tolerance"] == 0.01
    assert cfg["recovery"]["recovery_hold_rounds"] == 3
    assert cfg["output"]["bits_per_payload_element"] == 32


def test_coverage_config_loads_and_validates():
    cfg = lib.validate_coverage_config(lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml"))
    assert cfg["rounds"] == 200
    assert cfg["seeds"] == (0, 1, 2)
    assert cfg["stratified"] is True
    assert 0 < cfg["change_round"] < cfg["rounds"]
    assert set(cfg["change_types"]) == {
        "area_expansion", "robot_addition", "comm_degradation", "obstacle", "sensor_degradation",
    }
    for change_type in cfg["change_types"]:
        assert change_type in cfg["intensity"]
    assert cfg["output"]["bits_per_payload_element"] == 32


def test_consensus_config_rejects_missing_field():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    del raw["initial_agents"]
    with pytest.raises(ValueError, match="initial_agents"):
        lib.validate_consensus_config(raw)


def test_consensus_config_rejects_bad_schedule_range():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["slow"]["interarrival_max"] = raw["slow"]["interarrival_min"] - 1
    with pytest.raises(ValueError, match="interarrival_max"):
        lib.validate_consensus_config(raw)


def test_coverage_config_rejects_unknown_change_type():
    raw = lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml")
    raw["change_types"].append("teleport")
    with pytest.raises(ValueError, match="unknown change_type"):
        lib.validate_coverage_config(raw)


def test_coverage_config_rejects_change_round_past_end():
    raw = lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml")
    raw["change_round"] = raw["rounds"]
    with pytest.raises(ValueError, match="change_round"):
        lib.validate_coverage_config(raw)


def test_consensus_config_rejects_bool_for_int():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["rounds"] = True
    with pytest.raises(ValueError):
        lib.validate_consensus_config(raw)


def test_config_rejects_bad_bits_per_payload_element():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["output"]["bits_per_payload_element"] = 0
    with pytest.raises(ValueError, match="bits_per_payload_element"):
        lib.validate_consensus_config(raw)


# ---------------------------------------------------------------------------
# High-contrast arrival value config: strict range/probability validation
# ---------------------------------------------------------------------------


def test_consensus_config_rejects_missing_high_contrast_field():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    del raw["new_agent_extreme_probability"]
    with pytest.raises(ValueError, match="new_agent_extreme_probability"):
        lib.validate_consensus_config(raw)


def test_consensus_config_rejects_bad_initial_value_range():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["initial_value_high"] = raw["initial_value_low"]  # not strictly greater
    with pytest.raises(ValueError, match="initial_value_high"):
        lib.validate_consensus_config(raw)


def test_consensus_config_rejects_bad_new_agent_range():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["new_agent_low"] = 1.0
    raw["new_agent_high"] = 0.0  # inverted
    with pytest.raises(ValueError, match="new_agent_high"):
        lib.validate_consensus_config(raw)


def test_consensus_config_rejects_probability_above_one():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["new_agent_extreme_probability"] = 1.5
    with pytest.raises(ValueError, match="new_agent_extreme_probability"):
        lib.validate_consensus_config(raw)


def test_consensus_config_rejects_probability_below_zero():
    raw = lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml")
    raw["new_agent_extreme_probability"] = -0.1
    with pytest.raises(ValueError, match="new_agent_extreme_probability"):
        lib.validate_consensus_config(raw)


# ---------------------------------------------------------------------------
# Deterministic high-contrast value pool
# ---------------------------------------------------------------------------


def test_consensus_value_pool_deterministic_and_high_contrast():
    cfg = lib.validate_consensus_config(lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml"))
    a = lib._consensus_value_pool(cfg, 0)
    b = lib._consensus_value_pool(cfg, 0)
    assert a == b  # reproducible for the same seed
    assert len(a) == cfg["max_agents"]
    # Initial agents come from the middle range [0.45, 0.55].
    for v in a[: cfg["initial_agents"]]:
        assert cfg["initial_value_low"] <= v <= cfg["initial_value_high"]
    # With extreme probability 1.0, every NEW agent is exactly an extreme endpoint.
    for v in a[cfg["initial_agents"]:]:
        assert v in (cfg["new_agent_low"], cfg["new_agent_high"])
    # max_agents only extends the pool; the used prefix is unchanged (never-read tail).
    cfg_big = dict(cfg)
    cfg_big["max_agents"] = cfg["max_agents"] + 200
    big = lib._consensus_value_pool(cfg_big, 0)
    assert big[: cfg["max_agents"]] == a


def test_consensus_value_pool_extreme_probability_zero_is_uniform():
    cfg = lib.validate_consensus_config(lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml"))
    cfg["new_agent_extreme_probability"] = 0.0
    pool = lib._consensus_value_pool(cfg, 1)
    # With probability 0 of an extreme, new agents are uniform in [low, high]; almost
    # surely at least one is strictly interior (not exactly an endpoint).
    new_agents = pool[cfg["initial_agents"]:]
    assert any(cfg["new_agent_low"] < v < cfg["new_agent_high"] for v in new_agents)


def test_fixed_count_schedule_does_not_consume_count_draw():
    # When min == max the per-event count is taken without an RNG draw, so a
    # different EQUAL min==max value yields the SAME event ROUNDS (only the count
    # per event differs); this is the property that makes the schedule
    # interarrival-only and reproduces the high-contrast experiment exactly.
    cfg = _consensus_cfg(rounds=200, seeds=(0,))
    cfg_a = dict(cfg); cfg_a["agents_per_event_min"] = cfg_a["agents_per_event_max"] = 5
    cfg_b = dict(cfg); cfg_b["agents_per_event_min"] = cfg_b["agents_per_event_max"] = 7
    for sched in ("slow", "fast"):
        rounds_a = [e["round"] for e in lib.generate_arrival_schedule(cfg_a, sched, 0)]
        rounds_b = [e["round"] for e in lib.generate_arrival_schedule(cfg_b, sched, 0)]
        assert rounds_a == rounds_b


# ---------------------------------------------------------------------------
# Key default outcome (high-contrast arrivals promoted to default): the full
# 200-round x 3-seed consensus rollout reproduces the high-contrast experiment
# summary EXACTLY and supports the slow-vs-fast timescale hypothesis.
# ---------------------------------------------------------------------------


def test_default_consensus_matches_high_contrast_and_supports_hypothesis():
    cfg = lib.validate_consensus_config(lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml"))
    event_rows = []
    for schedule in ("slow", "fast"):
        for seed in cfg["seeds"]:
            result = lib.run_consensus_benchmark_seed(cfg, schedule, seed)
            event_rows.extend(lib.compute_consensus_event_recovery(result, cfg["recovery"]))
    agg = lib.aggregate_consensus(event_rows)

    # Exact match to the promoted high-contrast experiment summary.
    assert agg["slow"]["n_events"] == 15
    assert agg["slow"]["n_significant"] == 15
    assert agg["slow"]["n_recovered_significant"] == 13
    assert agg["slow"]["n_significant_censored"] == 2
    assert agg["slow"]["recovery_fraction_significant"] == pytest.approx(13 / 15)
    assert agg["fast"]["n_events"] == 65
    assert agg["fast"]["n_significant"] == 62
    assert agg["fast"]["n_recovered_significant"] == 37
    assert agg["fast"]["n_significant_censored"] == 25
    assert agg["fast"]["recovery_fraction_significant"] == pytest.approx(37 / 62)

    # Primary timescale hypothesis (A5): slow recovers a HIGHER significant fraction
    # and has FEWER significant censored events than fast.
    assert agg["slow"]["recovery_fraction_significant"] > agg["fast"]["recovery_fraction_significant"]
    assert agg["fast"]["n_significant_censored"] > agg["slow"]["n_significant_censored"]
    # High-contrast arrivals keep events significant even as the network grows.
    assert agg["slow"]["n_significant"] >= 15 and agg["fast"]["n_significant"] >= 60


# ---------------------------------------------------------------------------
# Schedule reproducibility and slow/fast frequency
# ---------------------------------------------------------------------------


def _consensus_cfg(rounds=60, seeds=(0, 1, 2)):
    cfg = lib.validate_consensus_config(lib.load_toml(_CONFIG_DIR / "consensus_recovery.toml"))
    cfg["rounds"] = rounds
    cfg["seeds"] = seeds
    return cfg


def test_schedule_reproducible():
    cfg = _consensus_cfg()
    a = lib.generate_arrival_schedule(cfg, "fast", 0)
    b = lib.generate_arrival_schedule(cfg, "fast", 0)
    assert a == b


def test_slow_has_fewer_events_than_fast():
    cfg = _consensus_cfg(rounds=120)
    for seed in cfg["seeds"]:
        slow = lib.generate_arrival_schedule(cfg, "slow", seed)
        fast = lib.generate_arrival_schedule(cfg, "fast", seed)
        assert len(fast) > len(slow)


def test_schedule_respects_rounds_and_max_agents():
    cfg = _consensus_cfg(rounds=100)
    cfg["max_agents"] = cfg["initial_agents"] + 2  # cap binds quickly
    sched = lib.generate_arrival_schedule(cfg, "fast", 0)
    total_added = sum(e["added"] for e in sched)
    assert total_added <= 2
    assert all(0 <= e["round"] < cfg["rounds"] for e in sched)


# ---------------------------------------------------------------------------
# Consensus rollout: exact CONFIGURED rounds, four algos, recovery semantics
# ---------------------------------------------------------------------------


def test_consensus_exact_configured_rounds_and_four_algorithms():
    # C1: reduced-round run must produce exactly the CONFIGURED rounds (not 200).
    cfg = _consensus_cfg(rounds=50, seeds=(0,))
    result = lib.run_consensus_benchmark_seed(cfg, "slow", 0)
    for name in lib.CONSENSUS_ALGORITHMS:
        assert len(result["traces"][name]) == 50
    assert set(result["traces"]) == set(lib.CONSENSUS_ALGORITHMS)


def test_consensus_strict_post_event_no_time_zero_recovery():
    # A1: any recovered event must have recovery_time >= 1 (strict post-event start).
    cfg = _consensus_cfg(rounds=120, seeds=(0, 1, 2))
    for seed in cfg["seeds"]:
        result = lib.run_consensus_benchmark_seed(cfg, "fast", seed)
        for ev in lib.compute_consensus_event_recovery(result, cfg["recovery"]):
            if ev["recovered"]:
                assert ev["recovery_round"] > ev["event_round"]
                assert ev["recovery_time"] >= 1
                assert ev["recovery_round"] < ev["next_event_round"]


def test_consensus_recovery_search_starts_after_event_round():
    # A hand-built trace: MAE is at/below tol AT the event round r but the strict
    # start means recovery is only counted from r+1 onward.
    recovery = {"recovery_mae_tolerance": 0.05, "recovery_hold_rounds": 2, "post_event_window": 5}
    mae = [0.0] * 20  # everywhere <= tol
    seed_result = {
        "seed": 0, "schedule": "slow",
        "events": [{"round": 5, "added": 3}],
        "traces": {lib.CONSENSUS_ADAPTIVE: [{"mae": v} for v in mae]},
    }
    ev = lib.compute_consensus_event_recovery(seed_result, recovery)[0]
    assert ev["recovered"] is True
    assert ev["recovery_round"] == 6  # r+1, NOT r
    assert ev["recovery_time"] == 1


def test_consensus_gap_ineligible_event_excluded():
    # A2: gap < hold + 1 -> ineligible, excluded from the recovery denominator.
    recovery = {"recovery_mae_tolerance": 0.05, "recovery_hold_rounds": 3, "post_event_window": 5}
    mae = [0.0] * 20
    # Two events 2 rounds apart => first event gap = 2 < hold+1 = 4 => ineligible.
    seed_result = {
        "seed": 0, "schedule": "fast",
        "events": [{"round": 5, "added": 3}, {"round": 7, "added": 3}],
        "traces": {lib.CONSENSUS_ADAPTIVE: [{"mae": v} for v in mae]},
    }
    events = lib.compute_consensus_event_recovery(seed_result, recovery)
    assert events[0]["eligible"] is False
    assert events[0]["censored_after_eligible"] is False  # not censored: never eligible
    agg = lib.aggregate_consensus(events)
    # The ineligible event is excluded from the evaluable denominator.
    assert agg["fast"]["n_ineligible"] >= 1
    assert agg["fast"]["n_evaluable"] == sum(1 for e in events if e["eligible"])


def test_consensus_censored_after_eligible():
    # Eligible event that never recovers before the next event -> censored_after_eligible.
    recovery = {"recovery_mae_tolerance": 0.05, "recovery_hold_rounds": 2, "post_event_window": 5}
    mae = [0.0] * 20
    for r in range(5, 20):
        mae[r] = 0.2  # never recovers
    seed_result = {
        "seed": 0, "schedule": "fast",
        "events": [{"round": 5, "added": 3}, {"round": 12, "added": 3}],
        "traces": {lib.CONSENSUS_ADAPTIVE: [{"mae": v} for v in mae]},
    }
    ev = lib.compute_consensus_event_recovery(seed_result, recovery)[0]
    assert ev["eligible"] is True
    assert ev["recovered"] is False
    assert ev["censored_after_eligible"] is True


def test_consensus_significance_and_peak_post_event():
    # A3: significance uses peak POST-event MAE (r+1 onward), not the event round.
    recovery = {"recovery_mae_tolerance": 0.05, "recovery_hold_rounds": 2, "post_event_window": 5}
    mae = [0.0] * 20
    mae[5] = 0.9   # spike AT the event round r=5 only
    seed_result = {
        "seed": 0, "schedule": "slow",
        "events": [{"round": 5, "added": 3}],
        "traces": {lib.CONSENSUS_ADAPTIVE: [{"mae": v} for v in mae]},
    }
    ev = lib.compute_consensus_event_recovery(seed_result, recovery)[0]
    # event-round MAE recorded separately; peak post-event excludes r itself.
    assert ev["event_mae_at_round"] == pytest.approx(0.9)
    assert ev["peak_post_event_mae"] == pytest.approx(0.0)
    assert ev["significant"] is False  # post-event MAE never exceeds tolerance


def test_consensus_significant_denominator_in_aggregate():
    recovery = {"recovery_mae_tolerance": 0.05, "recovery_hold_rounds": 2, "post_event_window": 5}
    # Event 0 significant (post-event spike then recovers); event 1 insignificant.
    mae = [0.0] * 40
    mae[6] = 0.3  # post-event of event at r=5 -> significant
    seed_result = {
        "seed": 0, "schedule": "slow",
        "events": [{"round": 5, "added": 3}, {"round": 25, "added": 3}],
        "traces": {lib.CONSENSUS_ADAPTIVE: [{"mae": v} for v in mae]},
    }
    events = lib.compute_consensus_event_recovery(seed_result, recovery)
    agg = lib.aggregate_consensus(events)
    assert agg["slow"]["n_significant"] == 1
    assert agg["slow"]["recovery_fraction_significant"] == pytest.approx(1.0)
    assert agg["slow"]["mean_abs_recovery_time_significant"] is not None


# ---------------------------------------------------------------------------
# Coverage: intensity application per change type + denominator accounting
# ---------------------------------------------------------------------------


def test_coverage_area_expansion_denominator_accounting():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    before = dom.free_cell_count()
    prov = dom.apply_benchmark_event("area_expansion", {"cells_per_side": 8})
    after = dom.free_cell_count()
    assert prov["old_free_cells"] == before
    assert prov["new_free_cells"] == after
    assert prov["newly_introduced_free_cells"] == after - before > 0


def test_coverage_robot_addition_intensity():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    before = len(dom.active_agents)
    prov = dom.apply_benchmark_event("robot_addition", {"robots_added": 3})
    assert len(dom.active_agents) == before + prov["robots_added"]


def test_coverage_comm_degradation_sets_radius_unambiguously():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    dom.apply_benchmark_event("comm_degradation", {"new_radius": 0.12})
    assert dom.effective_comm_radius() == pytest.approx(0.12)


def test_coverage_obstacle_intensity_reproducible():
    a = CoverageSearchDomain(seed=3, horizon=50)
    b = CoverageSearchDomain(seed=3, horizon=50)
    pa = a.apply_benchmark_event("obstacle", {"block_count": 3, "block_size": 4})
    pb = b.apply_benchmark_event("obstacle", {"block_count": 3, "block_size": 4})
    assert pa["placements"] == pb["placements"]
    assert a.free_cell_count() == b.free_cell_count() < 400


def test_coverage_sensor_degradation_sets_radius():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    dom.apply_benchmark_event("sensor_degradation", {"new_sensor_radius": 0.05})
    assert dom.sensor_radius == pytest.approx(0.05)


def test_coverage_unknown_event_rejected():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    with pytest.raises(ValueError, match="unknown benchmark event"):
        dom.apply_benchmark_event("teleport", {})


def test_coverage_missing_intensity_key_rejected():
    dom = CoverageSearchDomain(seed=0, horizon=50)
    with pytest.raises(ValueError, match="missing intensity key"):
        dom.apply_benchmark_event("obstacle", {"block_count": 2})


# ---------------------------------------------------------------------------
# Normalized severity orientation for ALL change types (B3)
# ---------------------------------------------------------------------------


def _cov_cfg_full():
    return lib.validate_coverage_config(lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml"))


def test_normalized_intensity_orientation_all_types():
    cfg = _cov_cfg_full()
    # For every type, a MORE disruptive raw setting must give a LARGER normalized value.
    checks = {
        "area_expansion": ({"cells_per_side": 4}, {"cells_per_side": 12}),
        "robot_addition": ({"robots_added": 1}, {"robots_added": 4}),
        # smaller radius = more severe => higher normalized
        "comm_degradation": ({"new_radius": 0.30}, {"new_radius": 0.05}),
        "obstacle": ({"block_count": 1, "block_size": 2}, {"block_count": 4, "block_size": 5}),
        "sensor_degradation": ({"new_sensor_radius": 0.09}, {"new_sensor_radius": 0.04}),
    }
    for change_type, (low, high) in checks.items():
        table = cfg["intensity"][change_type]
        n_low = lib._normalized_intensity(change_type, low, table)
        n_high = lib._normalized_intensity(change_type, high, table)
        assert 0.0 <= n_low <= 1.0 and 0.0 <= n_high <= 1.0
        assert n_high > n_low, f"{change_type}: normalized severity not oriented"
        assert n_low == pytest.approx(0.0) and n_high == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Stratified trial enumeration + completeness (B1/B2)
# ---------------------------------------------------------------------------


def _coverage_cfg(rounds=60, change_round=20, seeds=(0, 1, 2)):
    cfg = lib.validate_coverage_config(lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml"))
    cfg["rounds"] = rounds
    cfg["change_round"] = change_round
    cfg["seeds"] = seeds
    return cfg


def test_stratified_enumeration_is_5x3():
    cfg = _coverage_cfg()
    trials = lib.enumerate_coverage_trials(cfg)
    assert len(trials) == 15
    pairs = {(t["change_type"], t["seed"]) for t in trials}
    assert pairs == {(ct, s) for ct in cfg["change_types"] for s in cfg["seeds"]}


def test_stratified_trial_reproducible_intensity():
    cfg = _coverage_cfg()
    a = lib.enumerate_coverage_trials(cfg)
    b = lib.enumerate_coverage_trials(cfg)
    assert [t["intensity"] for t in a] == [t["intensity"] for t in b]


def test_subset_of_types_selectable():
    cfg = _coverage_cfg()
    cfg["change_types"] = ("obstacle", "robot_addition")
    trials = lib.enumerate_coverage_trials(cfg)
    assert {t["change_type"] for t in trials} == {"obstacle", "robot_addition"}
    assert len(trials) == 6


def test_coverage_rollout_exact_configured_rounds_and_four_algorithms():
    cfg = _coverage_cfg(rounds=40, seeds=(0,))
    trial = lib.enumerate_coverage_trials(cfg)[0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    assert set(result["traces"]) == {
        lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE,
    }
    for trace in result["traces"].values():
        assert len(trace) == 40


def test_coverage_same_event_pairing_across_algorithms():
    cfg = _coverage_cfg(rounds=40, change_round=10, seeds=(5,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "obstacle"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    assert result["provenance"]["event_type"] == result["change_type"]
    ref = [row["total_free_cells"] for row in result["traces"][lib.COVERAGE_REFERENCE]]
    for name in (lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE):
        assert [row["total_free_cells"] for row in result["traces"][name]] == ref


def test_coverage_event_applied_exactly_once():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "area_expansion"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    free = [row["total_free_cells"] for row in result["traces"][lib.COVERAGE_REFERENCE]]
    changes = sum(1 for i in range(1, len(free)) if free[i] != free[i - 1])
    assert changes <= 1


# ---------------------------------------------------------------------------
# Coverage recovery definitions (B5/B6)
# ---------------------------------------------------------------------------


def test_coverage_recovery_definitions():
    cfg = _coverage_cfg(rounds=60, change_round=20, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "obstacle"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    recovery = lib.compute_coverage_recovery(result, cfg)
    for metrics in recovery["per_algorithm"].values():
        assert metrics["fraction_recovered"] == (metrics["fraction_recovery_time"] is not None)
        if not metrics["progress_defined"]:
            assert metrics["progress_recovery_time"] is None
        assert metrics["fraction_denominator_shocked"] is False  # obstacle is not shocked


def test_coverage_area_expansion_absolute_new_cell_metrics():
    # B5: area expansion records new-cell metrics separately from generic drop.
    cfg = _coverage_cfg(rounds=60, change_round=20, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "area_expansion"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    recovery = lib.compute_coverage_recovery(result, cfg)
    assert recovery["newly_introduced_free_cells"] > 0
    for metrics in recovery["per_algorithm"].values():
        assert metrics["fraction_denominator_shocked"] is True
        assert "fraction_shock" in metrics
        assert metrics["newly_introduced_free_cells"] > 0
        assert "covered_free_cells_change" in metrics
        # time_to_cover_new_area_fraction is an int-or-None post-event offset.
        # It is measured strictly after the change event, so the smallest valid
        # offset is 1 (the event round itself is excluded).
        t = metrics["time_to_cover_new_area_fraction"]
        assert t is None or (isinstance(t, int) and t >= 1)


def test_progress_recovery_post_event_only_no_leakage():
    # B6: pre-event high absolute progress, post-event zero -> never recovers, and
    # the rolling window must NOT leak pre-event high rates.
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    # Absolute new_covered_cells: high before event, zero after.
    per_round = []
    for r in range(40):
        covered = min(r, 15) * 10  # grows 10/round until event, then flat
        gained = 10 if r <= 15 else 0
        per_round.append({
            "coverage_fraction": covered / 400.0,
            "new_coverage_gained": 0.0,
            "new_covered_cells": gained if r > 0 else 0,
            # Match the production coverage_raw schema: these are 0 on non-
            # expansion trials (empty new-area mask).
            "new_area_covered_free_cells": 0,
            "new_area_total_free_cells": 0,
            "covered_free_cells": covered,
            "total_free_cells": 400,
        })
    result = {
        "seed": 0, "change_type": "obstacle", "raw_intensity": 1.0,
        "normalized_intensity": 0.5, "intensity_scalar": 1.0, "provenance": {},
        "traces": {name: per_round for name in (
            lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)},
    }
    recovery = lib.compute_coverage_recovery(result, cfg)
    m = recovery["per_algorithm"][lib.COVERAGE_LOCAL]
    assert m["progress_defined"] is True         # pre-rate was high (10 cells/round)
    assert m["progress_recovered"] is False       # post-event rate is 0 -> never recovers
    assert m["progress_recovery_censored"] is True


def test_coverage_progress_recovery_undefined_when_flat():
    cfg = _coverage_cfg(rounds=30, change_round=10, seeds=(0,))
    per_round = [{"coverage_fraction": 0.5, "new_coverage_gained": 0.0,
                  "new_covered_cells": 0,
                  # Match the production coverage_raw schema (0 on non-expansion trials).
                  "new_area_covered_free_cells": 0, "new_area_total_free_cells": 0,
                  "covered_free_cells": 200, "total_free_cells": 400}
                 for _ in range(30)]
    result = {
        "seed": 0, "change_type": "obstacle", "raw_intensity": 1.0,
        "normalized_intensity": 0.5, "intensity_scalar": 1.0, "provenance": {},
        "traces": {name: per_round for name in (
            lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)},
    }
    recovery = lib.compute_coverage_recovery(result, cfg)
    assert recovery["per_algorithm"][lib.COVERAGE_LOCAL]["progress_defined"] is False


# ---------------------------------------------------------------------------
# Aggregation + within-type association (B4)
# ---------------------------------------------------------------------------


def test_spearman_monotone_is_one():
    assert lib._spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert lib._spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_aggregate_consensus_schedule_keys():
    rows = [
        {"schedule": "slow", "eligible": True, "significant": True, "recovered": True,
         "recovery_time": 3, "interarrival_gap": 30, "peak_post_event_mae": 0.1,
         "censored_after_eligible": False},
        {"schedule": "fast", "eligible": True, "significant": True, "recovered": False,
         "recovery_time": None, "interarrival_gap": 8, "peak_post_event_mae": 0.2,
         "censored_after_eligible": True},
    ]
    agg = lib.aggregate_consensus(rows)
    assert set(agg) == {"slow", "fast"}
    assert agg["slow"]["recovery_fraction_significant"] == 1.0
    assert agg["fast"]["recovery_fraction_significant"] == 0.0
    assert agg["fast"]["n_significant_censored"] == 1


def test_aggregate_coverage_within_type_only():
    # Build recovery rows for one type with 3 distinct intensities -> within-type
    # association computed; pooled is secondary and excludes area_expansion.
    def _row(change_type, seed, raw, norm, drop):
        return {
            "seed": seed, "change_type": change_type, "raw_intensity": raw,
            "normalized_intensity": norm, "intensity_scalar": raw,
            "newly_introduced_free_cells": 0, "provenance": {},
            "per_algorithm": {lib.COVERAGE_LOCAL: {
                "peak_drop": drop, "fraction_recovery_time": None, "fraction_recovered": False,
            }},
        }
    rows = [
        _row("obstacle", 0, 1.0, 0.0, 0.1),
        _row("obstacle", 1, 2.0, 0.5, 0.2),
        _row("obstacle", 2, 3.0, 1.0, 0.3),
    ]
    agg = lib.aggregate_coverage(rows)
    ob = agg["by_change_type"]["obstacle"]
    assert ob["n_distinct_intensities"] == 3
    assert ob["within_type_spearman_intensity_vs_drop"] == pytest.approx(1.0)
    assert "pooled_association_secondary" in agg
    assert agg["pooled_association_secondary"]["status"].startswith("SECONDARY")


def test_aggregate_coverage_excludes_area_expansion_from_pooled():
    def _row(change_type, raw, norm, drop):
        return {
            "seed": 0, "change_type": change_type, "raw_intensity": raw,
            "normalized_intensity": norm, "intensity_scalar": raw,
            "newly_introduced_free_cells": 5, "provenance": {},
            "per_algorithm": {lib.COVERAGE_LOCAL: {
                "peak_drop": drop, "fraction_recovery_time": None, "fraction_recovered": False,
                "fraction_shock": 0.4, "time_to_cover_new_area_fraction": 3,
            }},
        }
    rows = [_row("area_expansion", 8.0, 0.5, 0.4), _row("obstacle", 2.0, 0.3, 0.1)]
    agg = lib.aggregate_coverage(rows)
    # Pooled excludes the area_expansion row (denominator shock).
    assert agg["pooled_association_secondary"]["n"] == 1


# ---------------------------------------------------------------------------
# Bits conversion (C3)
# ---------------------------------------------------------------------------


def test_payload_elements_to_bits():
    assert lib.payload_elements_to_bits(10, 32) == 320
    assert lib.payload_elements_to_bits(0, 32) == 0


def test_band_mean_2std_clip():
    band = lib.band_mean_2std([0.9, 0.95, 1.0], clip_low=0.0, clip_high=1.0)
    assert band["upper"] <= 1.0
    assert band["lower"] >= 0.0
    assert band["n"] == 3


# ---------------------------------------------------------------------------
# Default runner smoke (reduced temp configs) + artifact schema + bits columns
# ---------------------------------------------------------------------------


def test_runner_consensus_smoke_and_artifacts(tmp_path):
    cfg = _consensus_cfg(rounds=40, seeds=(0, 1, 2))
    out = tmp_path / "consensus"
    result = run.run_consensus(cfg, out)
    for name in ("consensus_raw.csv", "consensus_events.csv", "consensus_summary.json",
                 "config_snapshot.json", "config_snapshot.toml",
                 "consensus_mae_vs_round.png", "consensus_recovery_summary.png"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0
    with (out / "consensus_raw.csv").open() as handle:
        header = next(csv.reader(handle))
    assert header == list(run.CONSENSUS_RAW_FIELDS)
    assert "delivered_payload_bits" in header
    with (out / "consensus_events.csv").open() as handle:
        ev_header = next(csv.reader(handle))
    assert ev_header == list(run.CONSENSUS_EVENT_FIELDS)
    assert set(result["summary"]) == {"slow", "fast"}
    # Computed invariants recorded exactly the configured rounds (not 200).
    assert result["invariants"]["config_rounds"] == 40
    assert result["invariants"]["observed_round_counts"] == [40]
    assert result["invariants"]["exactly_config_rounds_all_conditions"] is True


def test_runner_coverage_smoke_and_artifacts(tmp_path):
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    out = tmp_path / "coverage"
    result = run.run_coverage(cfg, out)
    for name in ("coverage_raw.csv", "coverage_recovery.csv", "coverage_summary.json",
                 "coverage_events.json", "config_snapshot.json", "config_snapshot.toml",
                 "coverage_fraction_vs_round.png", "coverage_intensity_summary.png"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0
    with (out / "coverage_recovery.csv").open() as handle:
        header = next(csv.reader(handle))
    assert header == list(run.COVERAGE_RECOVERY_FIELDS)
    with (out / "coverage_raw.csv").open() as handle:
        raw_header = next(csv.reader(handle))
    assert "new_covered_cells" in raw_header and "delivered_payload_bits" in raw_header
    # C1: 15 trials, all 5 types x 3 seeds, computed completeness.
    assert result["invariants"]["n_trials"] == 15
    assert result["invariants"]["trial_completeness"] is True
    for ct, seeds in result["invariants"]["seeds_per_type"].items():
        assert seeds == [0, 1, 2]
    # events JSON has 15 records.
    events = json.loads((out / "coverage_events.json").read_text())["events"]
    assert len(events) == 15


def test_runner_independent_checks_catch_short_run(tmp_path):
    cfg = _consensus_cfg(rounds=40, seeds=(0,))
    result = lib.run_consensus_benchmark_seed(cfg, "slow", 0)
    raw = []
    for name, trace in result["traces"].items():
        for row in trace[:-1]:  # drop last round
            raw.append({"schedule": "slow", "seed": 0, "round": row["round"], "n_agents": row["n_agents"],
                        "algorithm": name, "mae": row["mae"], "target_average": 0.5,
                        "delivered_payload_elements": 0})
    with pytest.raises(ValueError, match="exactly"):
        run._independent_consensus_checks(raw, cfg)


def test_runner_deterministic_rerun(tmp_path):
    # Deterministic rerun: two runs into different dirs produce identical CSVs.
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    run.run_coverage(cfg, tmp_path / "a")
    run.run_coverage(cfg, tmp_path / "b")
    for name in ("coverage_raw.csv", "coverage_recovery.csv"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()


# ---------------------------------------------------------------------------
# Baseline JSON schema (C1/C2) - computed invariants, within-condition bands
# ---------------------------------------------------------------------------


def test_baseline_json_schema(tmp_path):
    cc = _consensus_cfg(rounds=40, seeds=(0, 1, 2))
    cv = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    consensus = run.run_consensus(cc, tmp_path / "c")
    coverage = run.run_coverage(cv, tmp_path / "v")
    baseline = run.build_baseline(
        consensus, coverage,
        {"consensus": {"rounds": 40}, "coverage": {"rounds": 40, "change_types": list(cv["change_types"])}},
    )
    assert "invariants" in baseline and "observed_bands" in baseline
    # Invariants are COMPUTED evidence, not literal True.
    cons_inv = baseline["invariants"]["consensus"]
    assert cons_inv["config_rounds"] == 40
    assert cons_inv["exactly_config_rounds_all_conditions"] is True
    assert "communication_by_algorithm" in cons_inv
    cov_inv = baseline["invariants"]["coverage"]
    assert cov_inv["n_trials"] == 15
    assert cov_inv["same_event_pairing"] is True
    # Bands within condition/type.
    assert set(baseline["observed_bands"]["consensus"]["by_schedule"]) == {"slow", "fast"}
    cov_bands = baseline["observed_bands"]["coverage"]["by_change_type"]
    assert set(cov_bands) == set(cv["change_types"])
    for ct, entry in cov_bands.items():
        band = entry["local_peak_drop_band"]
        assert band["lower"] <= band["mean"] <= band["upper"]
    text = json.dumps(baseline, sort_keys=True)
    assert json.loads(text)["band_rule"]


def test_baseline_consensus_only(tmp_path):
    cc = _consensus_cfg(rounds=40, seeds=(0,))
    consensus = run.run_consensus(cc, tmp_path / "c")
    baseline = run.build_baseline(consensus, None, {"consensus": {"rounds": 40}})
    assert "consensus" in baseline["invariants"]
    assert "coverage" not in baseline["invariants"]


# ---------------------------------------------------------------------------
# Req 1: EXACT new-area boolean mask + count accounting
# ---------------------------------------------------------------------------


def test_new_area_mask_exact_count_and_hash():
    import numpy as np

    dom = CoverageSearchDomain(seed=0, horizon=50)
    old_rows, old_cols = dom.grid_shape
    old_free = dom.free_cell_count()
    prov = dom.apply_benchmark_event("area_expansion", {"cells_per_side": 8})
    new_rows, new_cols = dom.grid_shape

    # Reconstruct the exact expected mask: inside new window, outside old window,
    # not blocked.
    active_after = np.zeros(dom.max_grid_shape, dtype=bool)
    active_after[:new_rows, :new_cols] = True
    active_before = np.zeros(dom.max_grid_shape, dtype=bool)
    active_before[:old_rows, :old_cols] = True
    expected = active_after & (~active_before) & (~dom.blocked)

    assert np.array_equal(dom.new_area_mask, expected)
    # mask sum == newly introduced free cells == new_area_total in provenance.
    assert int(dom.new_area_mask.sum()) == prov["newly_introduced_free_cells"]
    assert prov["new_area_total_free_cells"] == int(expected.sum())
    assert prov["newly_introduced_free_cells"] == dom.free_cell_count() - old_free
    # Hash is deterministic and matches the stored hash.
    assert dom.new_area_mask_hash == prov["new_area_mask_hash"]
    assert len(dom.new_area_mask_hash) == 64  # sha256 hexdigest


def test_new_area_mask_hash_changes_with_content():
    a = CoverageSearchDomain(seed=0, horizon=50)
    b = CoverageSearchDomain(seed=0, horizon=50)
    pa = a.apply_benchmark_event("area_expansion", {"cells_per_side": 6})
    pb = b.apply_benchmark_event("area_expansion", {"cells_per_side": 10})
    # Different expansions => different masks => different hashes.
    assert pa["new_area_mask_hash"] != pb["new_area_mask_hash"]


def test_new_area_counts_zero_for_non_expansion_and_pre_event():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "obstacle"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    for trace in result["traces"].values():
        # Non-expansion trial => new-area accounting is zero on every round.
        assert all(row["new_area_total_free_cells"] == 0 for row in trace)
        assert all(row["new_area_covered_free_cells"] == 0 for row in trace)


def test_new_area_pre_event_zero_then_positive_total():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "area_expansion"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    trace = result["traces"][lib.COVERAGE_LOCAL]
    # Pre-event rounds: no new-area total; post-event rounds: constant positive total.
    assert all(row["new_area_total_free_cells"] == 0 for row in trace[:15])
    post_totals = {row["new_area_total_free_cells"] for row in trace[15:]}
    assert len(post_totals) == 1 and next(iter(post_totals)) > 0
    # new-area covered is monotonic non-decreasing and bounded by the total.
    total = next(iter(post_totals))
    covered = [row["new_area_covered_free_cells"] for row in trace[15:]]
    assert all(0 <= c <= total for c in covered)
    assert all(covered[i] <= covered[i + 1] for i in range(len(covered) - 1))


def test_new_area_counts_identical_across_algorithms():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "area_expansion"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    ref_total = [r["new_area_total_free_cells"] for r in result["traces"][lib.COVERAGE_REFERENCE]]
    for name in (lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE):
        assert [r["new_area_total_free_cells"] for r in result["traces"][name]] == ref_total
    # Provenance new-area mask hash identical across all four algorithms.
    hashes = {name: prov.get("new_area_mask_hash") for name, prov in result["provenance_by_algorithm"].items()}
    assert len(set(hashes.values())) == 1 and next(iter(hashes.values())) is not None


# ---------------------------------------------------------------------------
# Req 2: direct new-area coverage time (strictly post-event, from mask trace)
# ---------------------------------------------------------------------------


def test_time_to_cover_new_area_direct_from_new_area_trace():
    from default_benchmark_coverage import _time_to_cover_new_area

    change_round = 5
    # 20 total new-area cells; new-area covered grows only AFTER the event. At the
    # event round total appears; covered reaches 95% (19) at offset 4.
    new_area_total = [0] * change_round + [20] * 15
    new_area_covered = [0] * change_round + [0, 5, 10, 15, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20]
    t = _time_to_cover_new_area(new_area_covered, new_area_total, change_round, 0.95)
    assert t == 4  # first strictly-post-event offset where covered >= 19
    assert t >= 1


def test_time_to_cover_new_area_none_when_no_new_area():
    from default_benchmark_coverage import _time_to_cover_new_area

    t = _time_to_cover_new_area([0] * 20, [0] * 20, 5, 0.95)
    assert t is None


def test_time_to_cover_new_area_ignores_total_covered_growth():
    # Even if generic covered cells grow, the metric must be driven ONLY by the
    # new-area covered trace: here new-area covered never reaches target -> None.
    from default_benchmark_coverage import _time_to_cover_new_area

    change_round = 5
    new_area_total = [0] * change_round + [100] * 15
    new_area_covered = [0] * change_round + [1] * 15  # never reaches 95
    assert _time_to_cover_new_area(new_area_covered, new_area_total, change_round, 0.95) is None


# ---------------------------------------------------------------------------
# Req 3: strict post-event fraction recovery + applicability (non-disruption)
# ---------------------------------------------------------------------------


def _cov_trace_from_fractions(fractions):
    return [
        {
            "coverage_fraction": f,
            "new_coverage_gained": 0.0,
            "new_covered_cells": 0,
            "covered_free_cells": int(f * 400),
            "total_free_cells": 400,
            "new_area_covered_free_cells": 0,
            "new_area_total_free_cells": 0,
        }
        for f in fractions
    ]


def test_fraction_recovery_strict_post_event_offset_ge_1():
    cfg = _coverage_cfg(rounds=30, change_round=10, seeds=(0,))
    # Big drop at the event, recovers to >=0.95*pre by a few rounds later.
    fractions = [0.8] * 10 + [0.4, 0.5, 0.7, 0.78, 0.79, 0.79, 0.79] + [0.79] * 13
    trace = _cov_trace_from_fractions(fractions)
    result = {
        "seed": 0, "change_type": "obstacle", "raw_intensity": 1.0,
        "normalized_intensity": 0.5, "intensity_scalar": 1.0, "provenance": {},
        "traces": {name: trace for name in (
            lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)},
    }
    m = lib.compute_coverage_recovery(result, cfg)["per_algorithm"][lib.COVERAGE_LOCAL]
    assert m["fraction_recovery_applicable"] is True
    if m["fraction_recovered"]:
        assert m["fraction_recovery_time"] >= 1  # strictly post-event


def test_fraction_recovery_not_applicable_when_no_disruption():
    cfg = _coverage_cfg(rounds=30, change_round=10, seeds=(0,))
    # Flat coverage: peak drop ~ 0 <= epsilon -> NOT APPLICABLE.
    fractions = [0.6] * 30
    trace = _cov_trace_from_fractions(fractions)
    result = {
        "seed": 0, "change_type": "obstacle", "raw_intensity": 1.0,
        "normalized_intensity": 0.5, "intensity_scalar": 1.0, "provenance": {},
        "traces": {name: trace for name in (
            lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)},
    }
    m = lib.compute_coverage_recovery(result, cfg)["per_algorithm"][lib.COVERAGE_LOCAL]
    assert m["fraction_recovery_applicable"] is False
    assert m["fraction_recovered"] is False
    assert m["fraction_recovery_time"] is None
    assert m["fraction_recovery_censored"] is False  # not a failed recovery


def test_fraction_recovery_censored_when_applicable_but_unrecovered():
    cfg = _coverage_cfg(rounds=30, change_round=10, seeds=(0,))
    # Big drop that never recovers.
    fractions = [0.8] * 10 + [0.3] * 20
    trace = _cov_trace_from_fractions(fractions)
    result = {
        "seed": 0, "change_type": "obstacle", "raw_intensity": 1.0,
        "normalized_intensity": 0.5, "intensity_scalar": 1.0, "provenance": {},
        "traces": {name: trace for name in (
            lib.COVERAGE_REFERENCE, lib.COVERAGE_LOCAL, lib.COVERAGE_COMM, lib.COVERAGE_ORACLE)},
    }
    m = lib.compute_coverage_recovery(result, cfg)["per_algorithm"][lib.COVERAGE_LOCAL]
    assert m["fraction_recovery_applicable"] is True
    assert m["fraction_recovered"] is False
    assert m["fraction_recovery_censored"] is True


def test_config_has_new_recovery_fields():
    cfg = _cov_cfg_full()
    assert cfg["recovery"]["fraction_disruption_epsilon"] == pytest.approx(0.01)
    assert cfg["recovery"]["new_area_target_fraction"] == pytest.approx(0.95)


def test_config_rejects_bad_new_area_target_fraction():
    raw = lib.load_toml(_CONFIG_DIR / "coverage_recovery.toml")
    raw["recovery"]["new_area_target_fraction"] = 1.5
    with pytest.raises(ValueError, match="new_area_target_fraction"):
        lib.validate_coverage_config(raw)


# ---------------------------------------------------------------------------
# Req 4: complete same-event provenance identity + mismatch detection
# ---------------------------------------------------------------------------


def test_complete_provenance_check_passes_on_real_trials():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    trials = lib.enumerate_coverage_trials(cfg)
    results = [lib.run_coverage_benchmark_trial(cfg, t) for t in trials]
    report = run.same_event_provenance_report(results)
    assert report["pass"] is True
    assert report["n_mismatches"] == 0
    assert report["n_trials_checked"] == 15


def test_complete_provenance_check_catches_mutated_intensity():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "obstacle"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    # Mutate ONE algorithm's provenance intensity so identity diverges.
    bad = dict(result)
    bad_prov = dict(result["provenance_by_algorithm"])
    tampered = dict(bad_prov[lib.COVERAGE_LOCAL])
    tampered["block_count"] = 999
    bad_prov[lib.COVERAGE_LOCAL] = tampered
    bad["provenance_by_algorithm"] = bad_prov
    report = run.same_event_provenance_report([bad])
    assert report["pass"] is False
    assert report["n_mismatches"] == 1


def test_complete_provenance_check_catches_mutated_mask_hash():
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "area_expansion"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    bad = dict(result)
    bad_prov = dict(result["provenance_by_algorithm"])
    tampered = dict(bad_prov[lib.COVERAGE_ORACLE])
    tampered["new_area_mask_hash"] = "0" * 64  # wrong mask identity
    bad_prov[lib.COVERAGE_ORACLE] = tampered
    bad["provenance_by_algorithm"] = bad_prov
    report = run.same_event_provenance_report([bad])
    assert report["pass"] is False
    assert report["n_mismatches"] == 1


def test_complete_provenance_check_catches_1e14_float_mutation():
    """A sub-ULP (1e-14) float change in provenance MUST be detected (exact identity).

    Guards against the earlier defect where provenance floats were canonicalized by
    rounding to 12 decimals, so a 1e-14 change to new_radius slipped through. Identity
    now uses exact structural equality (repr, no rounding).
    """

    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    trial = [t for t in lib.enumerate_coverage_trials(cfg) if t["change_type"] == "comm_degradation"][0]
    result = lib.run_coverage_benchmark_trial(cfg, trial)
    # Sanity: the clean trial passes exactly.
    assert run.same_event_provenance_report([result])["pass"] is True

    bad = dict(result)
    bad_prov = dict(result["provenance_by_algorithm"])
    tampered = dict(bad_prov[lib.COVERAGE_LOCAL])
    original = float(tampered["new_radius"])
    perturbed = original + 1e-14
    # The perturbation is genuinely sub-12-decimal (old rounding would have missed it)
    # yet a distinct IEEE-754 double (exact identity must catch it).
    assert perturbed != original
    assert round(perturbed, 12) == round(original, 12)
    tampered["new_radius"] = perturbed
    bad_prov[lib.COVERAGE_LOCAL] = tampered
    bad["provenance_by_algorithm"] = bad_prov

    report = run.same_event_provenance_report([bad])
    assert report["pass"] is False
    assert report["n_mismatches"] == 1


def test_runner_records_provenance_mismatch_count(tmp_path):
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    result = run.run_coverage(cfg, tmp_path / "coverage")
    inv = result["invariants"]
    assert inv["n_complete_provenance_mismatches"] == 0
    assert inv["complete_same_event_provenance"] is True


def test_baseline_records_provenance_pass(tmp_path):
    cv = _coverage_cfg(rounds=40, change_round=15, seeds=(0, 1, 2))
    coverage = run.run_coverage(cv, tmp_path / "v")
    baseline = run.build_baseline(
        None, coverage, {"coverage": {"rounds": 40, "change_types": list(cv["change_types"])}},
    )
    prov = baseline["observed_bands"]["coverage"]["same_event_provenance"]
    assert prov["complete_same_event_provenance_pass"] is True
    assert prov["n_complete_provenance_mismatches"] == 0


# ---------------------------------------------------------------------------
# Req 1: new raw-CSV columns present in artifacts
# ---------------------------------------------------------------------------


def test_coverage_raw_csv_has_new_area_columns(tmp_path):
    cfg = _coverage_cfg(rounds=40, change_round=15, seeds=(0,))
    out = tmp_path / "coverage"
    run.run_coverage(cfg, out)
    with (out / "coverage_raw.csv").open() as handle:
        header = next(csv.reader(handle))
    assert "new_area_covered_free_cells" in header
    assert "new_area_total_free_cells" in header
    with (out / "coverage_recovery.csv").open() as handle:
        rec_header = next(csv.reader(handle))
    assert "fraction_recovery_applicable" in rec_header

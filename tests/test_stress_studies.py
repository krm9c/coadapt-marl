"""Unit tests for the stress-study scripts (scripts/run_stress_studies.py + helpers).

These test the pure aggregation formulas, completeness/duplicate rejection, the
fixed descriptive thresholds, the event-window metric, formalism-validation
schema, report generation, and the Task-A monotonicity correction. A single small
end-to-end runs only 1-2 seeds -- NOT the full 10-seed studies (per instruction).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# The stress scripts live under scripts/, not on the package path; add them.
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

import stress_lib as sl  # noqa: E402
import stress_report as sr  # noqa: E402
import run_stress_studies as runner  # noqa: E402


# --------------------------- pure statistics --------------------------------


def test_mean_and_std_basic() -> None:
    assert sl.mean([2.0, 4.0]) == 3.0
    assert sl.mean([]) == 0.0
    assert sl.std([1.0]) == 0.0
    # population std of [1,3] = 1.0
    assert abs(sl.std([1.0, 3.0]) - 1.0) < 1e-12


# --------------------------- predeclared thresholds -------------------------


def test_consensus_threshold_classification() -> None:
    assert sl.classify_consensus(0.95, 0.03) == "works_well"
    assert sl.classify_consensus(0.60, 0.10) == "break"  # norm below 0.70
    assert sl.classify_consensus(0.99, 0.20) == "break"  # mae above 0.15
    assert sl.classify_consensus(0.80, 0.08) == "transitional"
    # NA normalized return: break only if MAE crosses the break band.
    assert sl.classify_consensus(None, 0.20) == "break"
    assert sl.classify_consensus(None, 0.08) == "transitional"


def test_robotics_threshold_classification() -> None:
    assert sl.classify_robotics(0.85, 0.60) == "works_well"
    assert sl.classify_robotics(0.50, 0.60) == "break"  # final coverage below 0.55
    assert sl.classify_robotics(0.90, 0.30) == "break"  # auc below 0.35
    assert sl.classify_robotics(0.70, 0.45) == "transitional"


def test_thresholds_declared_as_descriptive_not_theory() -> None:
    meta = sl.study_metadata()
    assert meta["thresholds_are_theory"] is False
    assert "descriptive" in sl.CONSENSUS_THRESHOLDS["note"]
    assert meta["consensus_study_A"]["settle_rounds"] == 20  # fixed, predeclared


# --------------------------- event-window metric ----------------------------


def test_event_window_increment_transparent() -> None:
    coverage = {t: 0.1 * t for t in range(0, 20)}
    # Post-event endpoint is t+window-1 = t+4: coverage[t+4] - coverage[t-1] at
    # t=10 -> 0.1*14 - 0.1*9 = 0.5 (a 5-update window: updates at t..t+4).
    inc = sl.event_window_increment(coverage, 10, 5)
    assert abs(inc - 0.5) < 1e-9
    # baseline pre-event: coverage[t-1] - coverage[t-1-5] = 0.1*9 - 0.1*4 = 0.5
    base = sl.baseline_pre_event_increment(coverage, 10, 5)
    assert abs(base - 0.5) < 1e-9


def test_event_window_increment_endpoint_is_t_plus_window_minus_one() -> None:
    """The post endpoint is t+window-1 (not t+window): a window-update window.

    A coverage series that only rises up to t+4 and then plateaus must give the
    same increment as the strictly increasing series, proving the endpoint is
    t+4 (=t+window-1) for window=5, not t+5.
    """

    rising = {t: 0.1 * t for t in range(0, 16)}
    # Plateau after t+4 (=14) leaves coverage[14] unchanged; coverage[15] differs.
    plateau = dict(rising)
    plateau[15] = 99.0  # only affects a t+5 endpoint, which we must NOT read.
    assert sl.event_window_increment(plateau, 10, 5) == sl.event_window_increment(rising, 10, 5)


def test_event_window_out_of_range_returns_none() -> None:
    coverage = {t: float(t) for t in range(0, 5)}
    # window=5 needs t+4; at t=2 that is index 6 which is out of range.
    assert sl.event_window_increment(coverage, 2, 5) is None  # t+4 out of range
    assert sl.baseline_pre_event_increment(coverage, 0, 5) is None  # t-1 out of range


# --------------------------- post-addition MAE ------------------------------


def test_consensus_post_addition_mae_window() -> None:
    rows = []
    for rnd in range(0, 8):
        rows.append({"round": str(rnd), "agent_added": "True" if rnd == 2 else "False",
                     "mean_absolute_error": str(0.1 * rnd)})
    # addition at round 2; window 3 -> rounds 3,4,5 -> mean(0.3,0.4,0.5)=0.4
    val = sl.consensus_post_addition_mae(rows, 3)
    assert abs(val - 0.4) < 1e-9


# --------------------------- aggregation formulas ---------------------------


def _consensus_row(seed, add_every, algorithm, rnd, mae, norm, added=False, cost=0):
    return {
        "seed": str(seed), "add_every": str(add_every), "change_rate": str(1.0 / add_every),
        "algorithm": algorithm, "round": str(rnd), "n_agents": "3", "agent_added": str(added),
        "access_class": "communication", "train_regime": "z=z_a|g_int=x|g_comm=y",
        "raw_return": "-0.1", "reference_raw_return": "-0.2", "oracle_raw_return": "0.0",
        "normalized_return": "NA" if norm is None else str(norm),
        "mean_absolute_error": str(mae), "target_average": "0.5",
        "communication_cost": str(cost), "delivered_payload_elements": str(cost),
    }


def test_aggregate_consensus_recomputes_summary() -> None:
    rows = []
    for seed in (0, 1):
        for rnd in range(0, 3):
            final = rnd == 2
            norm = 0.9 if final else 0.5
            mae = 0.02 if final else 0.2
            rows.append(_consensus_row(seed, 5, "LocalAdaptiveConsensus", rnd, mae, norm, added=(rnd == 1), cost=rnd))
    agg = sl.aggregate_consensus(rows)
    cell = next(c for c in agg["summary"] if c["algorithm"] == "LocalAdaptiveConsensus")
    assert cell["n"] == 2
    assert abs(cell["mean_final_normalized_return"] - 0.9) < 1e-9
    assert abs(cell["mean_final_mae"] - 0.02) < 1e-9
    assert cell["worst_final_mae"] == 0.02
    assert cell["communication_cost_mean"] == 3.0  # sum 0+1+2 per seed


def test_aggregate_radius_reports_monotone_fraction_descriptively() -> None:
    rows = []
    # seed 0 monotone, seed 1 non-monotone -> fraction 0.5, but NEVER asserted.
    for seed, costs in ((0, [0, 1, 2]), (1, [0, 5, 1])):
        for radius, cost in zip((0.0, 0.15, 0.30), costs):
            rows.append({"seed": str(seed), "radius": str(radius), "algorithm": "MapSharingCoverage",
                         "coverage_auc": "0.5", "final_coverage": "0.9", "delivered_payload_elements": str(cost)})
    agg = sl.aggregate_radius(rows)
    assert agg["descriptive_mapsharing_monotone_fraction"] == 0.5
    assert "descriptive" in agg["descriptive_note"]


# --------------------------- completeness / duplicate rejection -------------


def test_reject_missing_and_duplicate() -> None:
    required = {("0", "A"), ("1", "A")}
    good = [{"seed": "0", "algorithm": "A"}, {"seed": "1", "algorithm": "A"}]
    sl.reject_missing_or_duplicate(good, ("seed", "algorithm"), required, "t")  # no raise
    with pytest.raises(ValueError):
        sl.reject_missing_or_duplicate(good[:1], ("seed", "algorithm"), required, "t")  # missing
    with pytest.raises(ValueError):
        sl.reject_missing_or_duplicate(good + [good[0]], ("seed", "algorithm"), required, "t")  # dup


def test_check_no_nan_inf() -> None:
    sl.check_no_nan_inf([{"x": "1.0"}, {"x": "NA"}], ["x"])  # ok
    with pytest.raises(ValueError):
        sl.check_no_nan_inf([{"x": "inf"}], ["x"])


# --------------------------- formalism validation schema --------------------


# The strengthened validation requires EXACTLY seeds 0..9 and the exact grids, so
# the fixtures build the full seed set and the full predeclared config grids.
_ALL_SEEDS = tuple(range(10))
_CONSENSUS_ALGS = ("StaticLocalOnly", "StaticConsensusBaseline", "LocalAdaptiveConsensus", "OracleAverage")
_CONSENSUS_ROLES = {"StaticLocalOnly": "reference_baseline", "StaticConsensusBaseline": "communication",
                    "LocalAdaptiveConsensus": "communication", "OracleAverage": "oracle"}
_ROBOTICS_ALGS = ("StaticSweepCoverage", "LocalGreedyCoverage", "MapSharingCoverage", "OracleCoveragePlanner")
_ROBOTICS_ROLES = {"StaticSweepCoverage": "reference_baseline", "LocalGreedyCoverage": "local",
                   "MapSharingCoverage": "communication", "OracleCoveragePlanner": "oracle"}
# Event schedule must place an event well inside the horizon window so pre/post
# indices (t-6 .. t+4 for window 5) are in range; use step 10 with a 16-step trace.
_ROBOTICS_STEPS = tuple(range(0, 16))
_EVENT_STEP = 10
_EVENT_TYPES = ("area_expansion", "robot_addition", "comm_degradation", "obstacle", "sensor_degradation")


def _min_valid_rows():
    consensus = []
    for s in _ALL_SEEDS:
        for add_every in sl.CONSENSUS_ADD_EVERY_GRID:
            for a in _CONSENSUS_ALGS:
                for r in (0, 1, 2):
                    # Non-message-consuming algorithms (StaticLocalOnly, oracle) cost 0.
                    cost = 0 if a in ("StaticLocalOnly", "OracleAverage") else 1
                    # norm consistent with endpoints: (-0.1-(-0.2))/(0.0-(-0.2))=0.5.
                    row = _consensus_row(s, add_every, a, r, 0.05, 0.5, added=(r == 1), cost=cost)
                    row["access_class"] = _CONSENSUS_ROLES[a]
                    # Vary MAE across seeds so cross_seed_variation holds.
                    row["mean_absolute_error"] = str(0.05 + 0.01 * s)
                    # Make the slowest-change adaptive cell reach works-well.
                    if a == "LocalAdaptiveConsensus" and add_every == max(sl.CONSENSUS_ADD_EVERY_GRID) and r == 2:
                        row["normalized_return"] = "0.99"
                        row["raw_return"] = str(-0.2 + 0.99 * 0.2)  # keep arithmetic exact
                    consensus.append(row)
    robotics = []
    for s in _ALL_SEEDS:
        for a in _ROBOTICS_ALGS:
            for t in _ROBOTICS_STEPS:
                # Only MapSharing consumes messages; all others must cost 0.
                cost = 5 if (a == "MapSharingCoverage") else 0
                robotics.append({
                    "seed": str(s), "step": str(t), "algorithm": a,
                    "access_class": _ROBOTICS_ROLES[a],
                    "train_regime": "z=cov|g_int=x|g_comm=y",
                    "events": "+".join(_EVENT_TYPES) if t == _EVENT_STEP else "none",
                    "coverage": str(0.02 * t + 0.01 * s), "raw_return": "0.1",
                    "reference_raw_return": "0.05", "oracle_raw_return": "0.2",
                    # norm consistent: (0.1-0.05)/(0.2-0.05) = 1/3.
                    "normalized_return": str(1.0 / 3.0), "communication_cost": str(cost),
                    "delivered_payload_elements": str(cost),
                })
    radius = [{"seed": str(s), "radius": str(rad), "algorithm": a, "coverage_auc": "0.5",
               "final_coverage": "0.9",
               "delivered_payload_elements": str(5 if a == "MapSharingCoverage" and rad > 0 else 0)}
              for s in _ALL_SEEDS for rad in sl.ROBOTICS_RADII
              for a in _ROBOTICS_ALGS]
    return consensus, robotics, radius


def test_formalism_validation_schema_and_pass() -> None:
    consensus, robotics, radius = _min_valid_rows()
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert set(v.keys()) == {"all_pass", "checks"}
    for name, info in v["checks"].items():
        assert set(info.keys()) == {"pass", "evidence"}
        assert isinstance(info["pass"], bool)
    # required (including strengthened) checks present
    for required in ("regime_identifiers_present", "consensus_roles_exact", "robotics_roles_exact",
                     "one_hop_messages_cost_consistent", "consensus_four_algorithms_per_cell",
                     "central_metric_arithmetic", "recovery_metrics_not_claimed", "no_nan_or_inf",
                     "no_message_consumption_zero_cost", "consensus_complete_pairing_exact",
                     "robotics_complete_pairing_exact", "radius_complete_pairing_exact",
                     "event_window_indexing_defined", "oracle_comparator_not_strict_upper_bound"):
        assert required in v["checks"]
    assert v["checks"]["recovery_metrics_not_claimed"]["pass"] is True
    # A complete, well-formed fixture passes every declared check.
    assert v["all_pass"] is True


def test_all_pass_is_truthfully_scoped_no_optimality_claim() -> None:
    """all_pass must not encode an oracle-optimality or recovery guarantee.

    The oracle-comparator check only records exceedance counts and never asserts a
    strict upper bound; recovery is explicitly not claimed.
    """

    consensus, robotics, radius = _min_valid_rows()
    v = sr.build_formalism_validation(consensus, robotics, radius)
    oc = v["checks"]["oracle_comparator_not_strict_upper_bound"]
    assert oc["evidence"]["is_strict_upper_bound_asserted"] is False
    assert v["checks"]["recovery_metrics_not_claimed"]["pass"] is True


def test_formalism_validation_detects_bad_arithmetic() -> None:
    consensus, robotics, radius = _min_valid_rows()
    robotics[0]["normalized_return"] = "0.99"  # inconsistent with raw endpoints
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["central_metric_arithmetic"]["pass"] is False
    assert v["all_pass"] is False


def test_formalism_validation_detects_wrong_algorithm_count() -> None:
    consensus, robotics, radius = _min_valid_rows()
    # Drop one algorithm from a robotics cell.
    robotics = [r for r in robotics if not (r["seed"] == "0" and r["step"] == "0" and r["algorithm"] == "MapSharingCoverage")]
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["robotics_four_algorithms_per_cell"]["pass"] is False


def test_formalism_validation_detects_incomplete_seed_set() -> None:
    """Dropping a seed must fail the exact complete-pairing check (not seeds>0)."""

    consensus, robotics, radius = _min_valid_rows()
    robotics = [r for r in robotics if r["seed"] != "9"]  # only seeds 0..8 present
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["robotics_complete_pairing_exact"]["pass"] is False
    assert v["all_pass"] is False


def test_formalism_validation_detects_wrong_config_grid() -> None:
    """A radius value outside the predeclared grid must fail the exact pairing."""

    consensus, robotics, radius = _min_valid_rows()
    # Corrupt one radius to an off-grid value for every algorithm on seed 0.
    for r in radius:
        if r["seed"] == "0" and r["radius"] == "0.15":
            r["radius"] = "0.99"
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["radius_complete_pairing_exact"]["pass"] is False


def test_formalism_validation_detects_mislabeled_role() -> None:
    """Mislabeling an algorithm's access_class must fail the exact roles check."""

    consensus, robotics, radius = _min_valid_rows()
    for r in consensus:
        if r["algorithm"] == "OracleAverage":
            r["access_class"] = "communication"  # remove the sole oracle label
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["consensus_roles_exact"]["pass"] is False


def test_formalism_validation_detects_nonzero_cost_for_noncommunicator() -> None:
    """A nonzero delivered cost on a no-message-consumption algorithm must fail."""

    consensus, robotics, radius = _min_valid_rows()
    for r in consensus:
        if r["algorithm"] == "StaticLocalOnly":
            r["delivered_payload_elements"] = "7"  # local-only must be zero
            r["communication_cost"] = "7"
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["no_message_consumption_zero_cost"]["pass"] is False


def test_formalism_validation_detects_nan_in_any_numeric_field() -> None:
    """no_nan_or_inf must scan endpoints too, not just a subset."""

    consensus, robotics, radius = _min_valid_rows()
    consensus[0]["oracle_raw_return"] = "inf"  # an endpoint field
    v = sr.build_formalism_validation(consensus, robotics, radius)
    assert v["checks"]["no_nan_or_inf"]["pass"] is False


def test_formalism_validation_records_event_window_definition() -> None:
    """The event-window check records the t+4/t-1 definition and expected counts."""

    consensus, robotics, radius = _min_valid_rows()
    v = sr.build_formalism_validation(consensus, robotics, radius)
    ew = v["checks"]["event_window_indexing_defined"]
    assert ew["pass"] is True
    defn = ew["evidence"]["definition"]
    assert defn["post_event_increment"] == "coverage[t + window - 1] - coverage[t - 1]"
    assert defn["window_updates"] == sl.ROBOTICS_EVENT_WINDOW
    assert ew["evidence"]["expected_occurrences_per_cell"] == 10


# --------------------------- Task-A monotonicity correction -----------------


def test_describe_mapsharing_cost_is_descriptive_only() -> None:
    """The correction helper reports the profile but asserts no monotonicity."""

    from regime_recovery.domains.robotics import describe_mapsharing_cost_by_radius

    rows = ({"seed": 0, "radius": 0.0, "algorithm": "MapSharingCoverage", "delivered_payload_elements": 0},
            {"seed": 0, "radius": 0.3, "algorithm": "MapSharingCoverage", "delivered_payload_elements": 5},
            {"seed": 0, "radius": 0.15, "algorithm": "MapSharingCoverage", "delivered_payload_elements": 9},
            {"seed": 0, "radius": 0.0, "algorithm": "OracleCoveragePlanner", "delivered_payload_elements": 0})
    profile = describe_mapsharing_cost_by_radius(rows)
    # Non-monotone profile is returned WITHOUT raising (Task A).
    assert profile[0] == [(0.0, 0), (0.15, 9), (0.3, 5)]


# --------------------------- small end-to-end (1-2 seeds) -------------------


def test_end_to_end_two_seeds(tmp_path: Path) -> None:
    """Chunk -> aggregate -> report on 2 seeds and a 2-value add_every grid.

    Not the full 10-seed study: this is a fast wiring check that raw chunks
    combine, completeness passes, formalism validation runs, and the HTML + plots
    are generated.
    """

    chunks = tmp_path / "chunks"
    runner.run_consensus_chunk((0, 1), (1, 60), chunks / "c")
    runner.run_robotics_random_chunk((0, 1), chunks / "rr")
    runner.run_robotics_radius_chunk((0, 1), chunks / "rad")

    results = tmp_path / "results"
    runner.run_aggregate(chunks, results)
    assert (results / "formalism_validation.json").is_file()
    v = json.loads((results / "formalism_validation.json").read_text())
    # This is a fast 2-seed wiring check, NOT the full 10-seed study, so the
    # strengthened exact-seed complete-pairing checks correctly report it as
    # incomplete (all_pass is False). Structural checks that don't depend on the
    # full seed set still pass, and StaticLocalOnly cost is zero after the fix.
    assert v["all_pass"] is False
    assert v["checks"]["consensus_complete_pairing_exact"]["pass"] is False
    assert v["checks"]["no_message_consumption_zero_cost"]["pass"] is True
    assert v["checks"]["consensus_roles_exact"]["pass"] is True

    report = tmp_path / "report" / "final_stress_report.html"
    runner.run_report(results, report)
    assert report.is_file()
    text = report.read_text()
    for section in ("Basic mathematics", "Formalism compliance", "Consensus",
                    "random-event", "controlled radius", "Limitations", "Literature"):
        assert section in text
    # Corrected framing phrases must be present in the rendered HTML.
    assert "global-information" in text  # oracle-access comparator framing
    assert "beaten in final coverage on 2/10 seeds" in text
    assert "MapSharing communication is" in text and "harmful" in text
    assert "entire tested" in text  # adaptive works across the grid
    assert "coverage[t+4] - coverage[t-1]" in text  # corrected event window
    # Corrected literature attribution (Liu, Szepesvari, and Jin).
    assert "Liu, Szepesv" in text and "and Jin" in text
    assert "Jin et al." not in text
    # plots generated
    assert (report.parent / "plots" / "consensus_final_norm_vs_change_rate.png").is_file()


def test_aggregate_rejects_incomplete_root(tmp_path: Path) -> None:
    """Aggregation over a root missing an entire study is rejected."""

    chunks = tmp_path / "chunks"
    runner.run_robotics_radius_chunk((0,), chunks / "rad")  # only one study present
    with pytest.raises(ValueError):
        runner.run_aggregate(chunks, tmp_path / "results")


def test_chunk_is_deterministic(tmp_path: Path) -> None:
    """Re-running the same radius chunk yields byte-identical raw CSV (resumable)."""

    runner.run_robotics_radius_chunk((0,), tmp_path / "a")
    runner.run_robotics_radius_chunk((0,), tmp_path / "b")
    a = (tmp_path / "a" / "robotics_radius_seeds_0.csv").read_bytes()
    b = (tmp_path / "b" / "robotics_radius_seeds_0.csv").read_bytes()
    assert a == b

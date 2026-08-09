"""Tests for Step 0.6 shared metrics.

These tests target GATED_METRICS checks S1/S5/S6 and formalism checks F7-F12
where applicable to pure metric formulas.
"""

import math

import pytest

from regime_recovery.core.metrics import (
    communication_cost,
    decentralization_gap,
    diagnostic_accuracy,
    normalized_return,
    recovery_gap,
    recovery_time,
    wrong_intervention_rate,
)


def test_normalized_return_matches_hand_computation() -> None:
    """Normalized return maps random to 0 and oracle to 1."""

    assert normalized_return(value=5.0, random_value=0.0, oracle_value=10.0) == 0.5
    assert normalized_return(value=0.0, random_value=0.0, oracle_value=10.0) == 0.0
    assert normalized_return(value=10.0, random_value=0.0, oracle_value=10.0) == 1.0


def test_normalized_return_rejects_invalid_oracle_floor() -> None:
    """Normalization requires oracle strictly above random."""

    with pytest.raises(ValueError, match="greater"):
        normalized_return(value=1.0, random_value=2.0, oracle_value=2.0)


def test_normalized_return_carries_sub_random_and_super_oracle_values() -> None:
    """Normalization must carry real failed-policy and super-oracle payloads."""

    assert normalized_return(value=-1.0, random_value=0.0, oracle_value=10.0) == -0.1
    assert normalized_return(value=12.0, random_value=0.0, oracle_value=10.0) == 1.2


def test_recovery_gap_matches_hand_computation() -> None:
    """Recovery gap is old normalized return minus recovered normalized return."""

    assert recovery_gap(reference_return=0.9, recovered_return=0.65) == pytest.approx(0.25)


def test_recovery_time_returns_first_threshold_crossing() -> None:
    """Recovery time is the first index reaching the threshold."""

    assert recovery_time([0.1, 0.4, 0.8, 0.7], threshold=0.75) == 2
    assert recovery_time([0.1, 0.4], threshold=0.75) is None


def test_decentralization_gap_matches_hand_computation() -> None:
    """Decentralization gap is oracle normalized return minus local return."""

    assert decentralization_gap(oracle_normalized_return=1.0, local_normalized_return=0.62) == pytest.approx(0.38)


def test_decentralization_gap_carries_negative_gap_when_local_exceeds_oracle() -> None:
    """Negative gaps expose invalid oracle/baseline ordering instead of crashing."""

    assert decentralization_gap(oracle_normalized_return=0.8, local_normalized_return=0.9) == pytest.approx(-0.1)


def test_communication_cost_sums_nonnegative_message_sizes() -> None:
    """Communication cost sums finite message sizes."""

    assert communication_cost([1.0, 2.5, 0.5]) == 4.0
    assert communication_cost([]) == 0.0


def test_communication_cost_rejects_negative_sizes() -> None:
    """Message sizes cannot be negative."""

    with pytest.raises(ValueError, match="nonnegative"):
        communication_cost([1.0, -1.0])


def test_diagnostic_accuracy_matches_counts_and_handles_na() -> None:
    """Diagnostic accuracy uses aggregate counts and returns None when unavailable."""

    assert diagnostic_accuracy(correct=7, total=10) == 0.7
    assert diagnostic_accuracy(correct=0, total=0) is None


def test_wrong_intervention_rate_matches_counts_and_handles_na() -> None:
    """Wrong intervention rate uses aggregate counts and returns None when unavailable."""

    assert wrong_intervention_rate(wrong=2, total=10) == 0.2
    assert wrong_intervention_rate(wrong=0, total=0) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: diagnostic_accuracy(correct=2, total=1),
        lambda: wrong_intervention_rate(wrong=2, total=1),
        lambda: diagnostic_accuracy(correct=-1, total=1),
        lambda: wrong_intervention_rate(wrong=1, total=-1),
    ],
)
def test_count_metrics_reject_invalid_counts(call: object) -> None:
    """Count metrics reject impossible count inputs."""

    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: normalized_return(value=math.nan, random_value=0.0, oracle_value=1.0),
        lambda: recovery_gap(reference_return=math.inf, recovered_return=0.0),
        lambda: recovery_time([0.1, math.nan], threshold=0.5),
        lambda: decentralization_gap(oracle_normalized_return=1.0, local_normalized_return=math.inf),
        lambda: communication_cost([1.0, math.nan]),
    ],
)
def test_metrics_reject_nonfinite_inputs(call: object) -> None:
    """Metric functions reject NaN/inf rather than logging unverifiable values."""

    with pytest.raises(ValueError, match="finite"):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: normalized_return(value=True, random_value=0.0, oracle_value=1.0),
        lambda: recovery_gap(reference_return=True, recovered_return=0.0),
        lambda: recovery_time([True], threshold=0.5),
        lambda: decentralization_gap(oracle_normalized_return=True, local_normalized_return=0.5),
        lambda: communication_cost([True]),
    ],
)
def test_metrics_reject_bool_inputs(call: object) -> None:
    """Metrics reject bool: a flag must not masquerade as a measured value."""

    with pytest.raises(ValueError, match="non-bool"):
        call()

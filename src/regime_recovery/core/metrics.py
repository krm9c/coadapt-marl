"""Shared metrics for decentralized regime recovery.

This module implements Step 0.6 from PROJECT_EXECUTION_PLAN.md. The functions
are pure, domain-agnostic formulas for the common metrics that every later
robotics, agentic workflow, and scientific scheduling run must report.
"""

from __future__ import annotations

from math import isfinite
from typing import Iterable, Sequence


def normalized_return(value: float, random_value: float, oracle_value: float) -> float:
    """Normalize return between random baseline and oracle upper bound.

    Formal object: implements \u0304J_rho(pi)=(J-random)/(oracle-random) from
    GATED_METRICS.md Gate 5.

    Phase/domain: shared metric for all later domains.

    Hidden-state access: none; callers provide already-computed evaluation
    returns. Oracle is used only as an upper-bound scalar, not a deployable
    policy.

    Verified dependencies: Steps 0.1-0.5 author/reviewer PASS; this pure metric
    function depends only on scalar evaluation outputs.
    """

    _require_finite(value, "value")
    _require_finite(random_value, "random_value")
    _require_finite(oracle_value, "oracle_value")
    denominator = oracle_value - random_value
    if denominator <= 0:
        raise ValueError("oracle_value must be greater than random_value for normalization.")
    return (value - random_value) / denominator


def recovery_gap(reference_return: float, recovered_return: float) -> float:
    """Compute regime recovery gap.

    Formal object: implements Delta_rec = Jbar_rhoA(pi_A) -
    Jbar_rhoA(pi_B_to_A).

    Phase/domain: shared metric for rho_A -> rho_B -> rho_A evaluations.
    Hidden-state access: none; operates on normalized evaluation returns.
    """

    _require_finite(reference_return, "reference_return")
    _require_finite(recovered_return, "recovered_return")
    return reference_return - recovered_return


def recovery_time(returns: Sequence[float], threshold: float) -> int | None:
    """Return first index where recovery reaches threshold.

    Formal object: implements T_rec=min{t: Jbar_t >= threshold}; callers should
    set threshold=(1-epsilon)Jbar_rhoA(pi_A).

    Phase/domain: shared metric for recovery curves.
    Hidden-state access: none; operates on normalized evaluation traces.
    """

    _require_finite(threshold, "threshold")
    for index, value in enumerate(returns):
        _require_finite(value, "returns item")
        if value >= threshold:
            return index
    return None


def decentralization_gap(oracle_normalized_return: float, local_normalized_return: float) -> float:
    """Compute oracle-vs-local decentralization gap.

    Formal object: implements Delta_dec = Jbar_oracle - Jbar_local.
    Phase/domain: shared metric for demonstrating information constraints.
    Hidden-state access: none; oracle value is a logged upper-bound scalar.
    """

    _require_finite(oracle_normalized_return, "oracle_normalized_return")
    _require_finite(local_normalized_return, "local_normalized_return")
    return oracle_normalized_return - local_normalized_return


def communication_cost(message_sizes: Iterable[float]) -> float:
    """Compute total communication cost.

    Formal object: implements C_comm=sum_t sum_edges bits(m_t^{i->j}) in the
    finite logged-message case.

    Phase/domain: shared metric for communication baselines and budgets.
    Hidden-state access: none; message sizes are logged non-hidden scalars.
    """

    total = 0.0
    for size in message_sizes:
        _require_finite(size, "message size")
        if size < 0:
            raise ValueError("message sizes must be nonnegative.")
        total += size
    return total


def diagnostic_accuracy(correct: int, total: int) -> float | None:
    """Compute local diagnostic accuracy when applicable.

    Formal object: implements Acc_cause=P[hat z_i=z_k] from finite counts.
    Phase/domain: shared metric; returns None when no diagnostic labels exist.
    Hidden-state access: consumes aggregate counts, not hidden labels directly.
    """

    _require_count(correct, "correct")
    _require_count(total, "total")
    if correct > total:
        raise ValueError("correct cannot exceed total.")
    if total == 0:
        return None
    return correct / total


def wrong_intervention_rate(wrong: int, total: int) -> float | None:
    """Compute wrong-intervention rate when interventions are defined.

    Formal object: implements P_wrong=P[action chosen for wrong hidden cause]
    from finite counts.

    Phase/domain: shared metric for diagnostic-confounding demonstrations.
    Hidden-state access: consumes aggregate counts, not hidden labels directly.
    """

    _require_count(wrong, "wrong")
    _require_count(total, "total")
    if wrong > total:
        raise ValueError("wrong cannot exceed total.")
    if total == 0:
        return None
    return wrong / total


def _require_finite(value: float, name: str) -> None:
    """Validate finite numeric metric input.

    ``bool`` is rejected explicitly: although ``True``/``False`` are ``int``
    subclasses, accepting them here would let a boolean flag masquerade as a
    real measured return or message size in a metric formula.
    """

    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite non-bool number.")


def _require_count(value: int, name: str) -> None:
    """Validate nonnegative integer count input."""

    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative int.")

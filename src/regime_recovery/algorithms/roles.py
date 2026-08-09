"""Structural algorithm role/access metadata and the four-algorithm invariant.

Plotting and central derivation must never infer oracle/reference status from an
algorithm name string. Instead each example declares an explicit
``AlgorithmRole`` for each of its four algorithms. This module also enforces the
common four-algorithm invariant: exactly one oracle, exactly one reference
baseline (the measured normalization floor), and at least one local role.

Formal object: this maps the F6/F7/F10/F12 access classes (local, oracle,
reference/floor) to concrete algorithm instances. The reference baseline is the
existing floor algorithm chosen as the measured normalization reference; it is
kept distinct from a true ``random`` policy in the role metadata.

Hidden-state access: none; roles are labels only.
"""

from __future__ import annotations

from dataclasses import dataclass

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.evidence import (
    ROLE_COMMUNICATION,
    ROLE_LOCAL,
    ROLE_ORACLE,
    ROLE_RANDOM,
    ROLE_REFERENCE,
)

_VALID = frozenset({ROLE_LOCAL, ROLE_ORACLE, ROLE_REFERENCE, ROLE_RANDOM, ROLE_COMMUNICATION})


@dataclass(frozen=True, slots=True)
class AlgorithmRole:
    """One algorithm paired with its structural access class.

    ``access_class`` is the role stored on every record for that algorithm.
    ``is_reference`` marks the single measured reference/floor baseline used as
    the normalization denominator's lower endpoint. ``is_reference`` is
    independent of ``access_class == "random"`` so a reference floor that is not a
    true random policy is clearly distinguished from random in metadata.
    """

    algorithm: BaseAlgorithm
    access_class: str
    is_reference: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, BaseAlgorithm):
            raise ValueError("AlgorithmRole.algorithm must be a BaseAlgorithm.")
        if self.access_class not in _VALID:
            raise ValueError(f"AlgorithmRole.access_class must be one of {sorted(_VALID)}.")
        if self.access_class == ROLE_ORACLE and not self.algorithm.is_oracle:
            raise ValueError("Oracle role requires is_oracle=True algorithm.")
        if self.access_class != ROLE_ORACLE and self.algorithm.is_oracle:
            raise ValueError("Non-oracle role cannot wrap an is_oracle=True algorithm.")
        if type(self.is_reference) is not bool:
            raise ValueError("AlgorithmRole.is_reference must be a bool.")


def validate_four_algorithm_invariant(roles: tuple[AlgorithmRole, ...]) -> None:
    """Enforce the common four-algorithm role invariant for an example.

    Requires exactly four algorithms, exactly one oracle, exactly one reference
    baseline, at least one local/communication role, and unique algorithm names.

    Inputs: tuple of AlgorithmRole for one example.
    Outputs: none.
    Side effects: raises ValueError when the invariant is violated.
    Hidden-state access: none.
    """

    if len(roles) != 4:
        raise ValueError(f"each example must declare exactly four algorithms, got {len(roles)}.")
    names = [role.algorithm.name for role in roles]
    if len(set(names)) != 4:
        raise ValueError(f"the four algorithms must have unique names, got {names}.")
    oracle_count = sum(1 for role in roles if role.access_class == ROLE_ORACLE)
    if oracle_count != 1:
        raise ValueError(f"exactly one oracle role is required, got {oracle_count}.")
    reference_count = sum(1 for role in roles if role.is_reference)
    if reference_count != 1:
        raise ValueError(f"exactly one measured reference baseline is required, got {reference_count}.")
    reference_role = next(role for role in roles if role.is_reference)
    if reference_role.access_class == ROLE_ORACLE:
        raise ValueError("the reference baseline must not be the oracle.")
    if not any(role.access_class in (ROLE_LOCAL, ROLE_COMMUNICATION, ROLE_REFERENCE) for role in roles):
        raise ValueError("at least one local/communication baseline is required.")


def reference_algorithm(roles: tuple[AlgorithmRole, ...]) -> BaseAlgorithm:
    """Return the single measured reference/floor algorithm for normalization."""

    return next(role.algorithm for role in roles if role.is_reference)


def oracle_algorithm(roles: tuple[AlgorithmRole, ...]) -> BaseAlgorithm:
    """Return the single oracle algorithm for the normalization ceiling."""

    return next(role.algorithm for role in roles if role.access_class == ROLE_ORACLE)


def access_class_for(roles: tuple[AlgorithmRole, ...], algorithm_name: str) -> str:
    """Return the declared access class for one algorithm name."""

    for role in roles:
        if role.algorithm.name == algorithm_name:
            return role.access_class
    raise ValueError(f"unknown algorithm name for role lookup: {algorithm_name}")

"""Tests for structural algorithm role/access metadata and the four-algorithm invariant."""

import pytest

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.algorithms.roles import (
    AlgorithmRole,
    oracle_algorithm,
    reference_algorithm,
    validate_four_algorithm_invariant,
)
from regime_recovery.core.evidence import ROLE_COMMUNICATION, ROLE_LOCAL, ROLE_ORACLE, ROLE_REFERENCE


class _Dummy(BaseAlgorithm):
    def __init__(self, name: str, *, is_oracle: bool = False) -> None:
        super().__init__(name, is_oracle=is_oracle)

    def _act(self, observation):
        return {}

    def _update(self, observation, reward, *, regime=None):
        pass


def four_roles() -> tuple[AlgorithmRole, ...]:
    return (
        AlgorithmRole(_Dummy("ref"), ROLE_REFERENCE, is_reference=True),
        AlgorithmRole(_Dummy("loc"), ROLE_LOCAL),
        AlgorithmRole(_Dummy("comm"), ROLE_COMMUNICATION),
        AlgorithmRole(_Dummy("orc", is_oracle=True), ROLE_ORACLE),
    )


def test_valid_four_algorithm_invariant_passes() -> None:
    """A well-formed four-role set passes and exposes reference/oracle."""

    roles = four_roles()
    validate_four_algorithm_invariant(roles)
    assert reference_algorithm(roles).name == "ref"
    assert oracle_algorithm(roles).name == "orc"


def test_oracle_role_requires_oracle_algorithm() -> None:
    """The oracle role must wrap an is_oracle algorithm and vice versa."""

    with pytest.raises(ValueError, match="Oracle role"):
        AlgorithmRole(_Dummy("x"), ROLE_ORACLE)
    with pytest.raises(ValueError, match="Non-oracle role"):
        AlgorithmRole(_Dummy("x", is_oracle=True), ROLE_LOCAL)


def test_invariant_requires_exactly_four_algorithms() -> None:
    """Fewer or more than four algorithms is rejected."""

    roles = four_roles()
    with pytest.raises(ValueError, match="exactly four"):
        validate_four_algorithm_invariant(roles[:3])


def test_invariant_requires_exactly_one_oracle_and_reference() -> None:
    """Exactly one oracle and one reference baseline are required."""

    two_ref = (
        AlgorithmRole(_Dummy("ref"), ROLE_REFERENCE, is_reference=True),
        AlgorithmRole(_Dummy("ref2"), ROLE_REFERENCE, is_reference=True),
        AlgorithmRole(_Dummy("comm"), ROLE_COMMUNICATION),
        AlgorithmRole(_Dummy("orc", is_oracle=True), ROLE_ORACLE),
    )
    with pytest.raises(ValueError, match="reference baseline"):
        validate_four_algorithm_invariant(two_ref)


def test_examples_declare_valid_four_algorithm_roles() -> None:
    """Both examples declare a valid four-algorithm role set with distinct roles."""

    from regime_recovery.domains.communication_matrix_toy import consensus_algorithm_roles
    from regime_recovery.domains.robotics import coverage_algorithm_roles

    for roles in (consensus_algorithm_roles(), coverage_algorithm_roles()):
        validate_four_algorithm_invariant(roles)
        # Reference baseline is distinguished from a true random role.
        assert reference_algorithm(roles).name != oracle_algorithm(roles).name
        assert all(role.access_class != "random" or not role.is_reference for role in roles)

"""Tests for Step 0.1 Regime.

These tests target GATED_METRICS checks S1, S2, S5 and formalism checks F1/F2
as far as Step 0.1 can verify them without observations or schedules.
"""

import pytest

from regime_recovery.core.regimes import Regime


def test_regime_equality_and_identifier_are_deterministic() -> None:
    """Regime equality and full identifiers are deterministic for logging."""

    rho_1 = Regime(z="tool_reliable", g_int="workflow_a", g_comm="comm_a")
    rho_2 = Regime(z="tool_reliable", g_int="workflow_a", g_comm="comm_a")

    assert rho_1 == rho_2
    assert rho_1.identifier == "z=tool_reliable|g_int=workflow_a|g_comm=comm_a"
    assert rho_1.identifier == rho_2.identifier


def test_safe_metadata_does_not_expose_hidden_mode() -> None:
    """Non-oracle metadata must not reveal z."""

    rho = Regime(z="relay_down", g_int="robot_roles", g_comm="line_comm")

    safe = rho.safe_metadata()

    assert "z" not in safe
    assert "name" not in safe
    assert safe == {
        "g_int": "robot_roles",
        "g_comm": "line_comm",
    }


def test_oracle_metadata_explicitly_contains_hidden_mode() -> None:
    """Oracle/logging metadata has hidden fields and is separate from safe metadata."""

    rho = Regime(z="slow_site_1", g_int="workflow_dag", g_comm="scheduler_comm")

    oracle = rho.oracle_metadata()

    assert oracle["z"] == "slow_site_1"
    assert oracle != rho.safe_metadata()


@pytest.mark.parametrize("field", ["z", "g_int", "g_comm"])
def test_regime_rejects_empty_identifiers(field: str) -> None:
    """Empty regime components are invalid because they break traceable logs."""

    values = {
        "z": "mode_a",
        "g_int": "int_a",
        "g_comm": "comm_a",
    }
    values[field] = ""

    with pytest.raises(ValueError, match=field):
        Regime(**values)

"""Tests for Step 0.10 static, local adaptive, and oracle baselines."""

import pytest

from regime_recovery.algorithms.local_adaptive import LocalAdaptiveBaseline
from regime_recovery.algorithms.oracle import OracleBaseline
from regime_recovery.algorithms.static import StaticBaseline
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime


def local_obs(value: float = 0.0) -> LocalObservation:
    """Create local observation with one scalar feature."""

    return LocalObservation.for_agent(agent_id="a", features={"load": value})


def oracle_obs(mode: str = "mode_a") -> LocalObservation:
    """Create oracle observation with hidden mode z."""

    return LocalObservation.for_oracle(agent_id="a", features={"z": mode})


def test_static_baseline_is_deterministic_and_local() -> None:
    """Static baseline returns a fixed action and rejects oracle observations."""

    baseline = StaticBaseline(action={"route": "fixed"})

    assert baseline.act(local_obs()) == {"route": "fixed"}
    assert baseline.act(local_obs()) == {"route": "fixed"}
    with pytest.raises(ValueError, match="oracle observations"):
        baseline.act(oracle_obs())


def test_static_baseline_snapshots_nested_action() -> None:
    """Nested action inputs/outputs cannot mutate future static actions."""

    action = {"route": {"choice": "fixed"}}
    baseline = StaticBaseline(action=action)
    action["route"]["choice"] = "mutated_input"
    returned = baseline.act(local_obs())
    returned["route"]["choice"] = "mutated_return"

    assert baseline.act(local_obs()) == {"route": {"choice": "fixed"}}


def test_static_baseline_rejects_hidden_regime_update() -> None:
    """Static local baseline cannot update from hidden Regime objects."""

    baseline = StaticBaseline(action={"route": "fixed"})

    with pytest.raises(ValueError, match="hidden Regime"):
        baseline.update(local_obs(), reward=1.0, regime=Regime(z="z", g_int="i", g_comm="c"))


def test_local_adaptive_uses_only_local_feature_threshold() -> None:
    """Local adaptive baseline switches action from local observation only."""

    baseline = LocalAdaptiveBaseline(
        feature_key="load",
        threshold=0.5,
        low_action={"intervention": "wait"},
        high_action={"intervention": "reroute"},
    )

    assert baseline.act(local_obs(0.2)) == {"intervention": "wait"}
    assert baseline.act(local_obs(0.7)) == {"intervention": "reroute"}


def test_local_adaptive_snapshots_nested_actions() -> None:
    """Nested low/high action inputs and outputs cannot mutate future actions."""

    low = {"intervention": {"kind": "wait"}}
    high = {"intervention": {"kind": "reroute"}}
    baseline = LocalAdaptiveBaseline("load", 0.5, low, high)
    low["intervention"]["kind"] = "mutated_low"
    high["intervention"]["kind"] = "mutated_high"
    returned = baseline.act(local_obs(0.7))
    returned["intervention"]["kind"] = "mutated_return"

    assert baseline.act(local_obs(0.2)) == {"intervention": {"kind": "wait"}}
    assert baseline.act(local_obs(0.7)) == {"intervention": {"kind": "reroute"}}


def test_local_adaptive_updates_and_resets_local_reward_memory() -> None:
    """Local adaptive baseline can store local reward summaries."""

    baseline = LocalAdaptiveBaseline("load", 0.5, {"a": 0}, {"a": 1})

    baseline.update(local_obs(0.3), reward=2.0)
    assert baseline.last_reward == 2.0
    baseline.reset()
    assert baseline.last_reward is None


def test_local_adaptive_rejects_missing_or_non_numeric_feature() -> None:
    """Local adaptive action requires configured local scalar feature."""

    baseline = LocalAdaptiveBaseline("load", 0.5, {"a": 0}, {"a": 1})

    with pytest.raises(ValueError, match="Missing numeric"):
        baseline.act(LocalObservation.for_agent(agent_id="a", features={"other": 1}))
    with pytest.raises(ValueError, match="Missing numeric"):
        baseline.act(LocalObservation.for_agent(agent_id="a", features={"load": "high"}))


def test_oracle_baseline_requires_oracle_observation_and_uses_hidden_mode() -> None:
    """Oracle baseline maps hidden z to actions through explicit oracle path."""

    oracle = OracleBaseline(mode_actions={"mode_a": {"route": "safe"}}, default_action={"route": "default"})

    assert oracle.is_oracle is True
    assert oracle.act(oracle_obs("mode_a")) == {"route": "safe"}
    assert oracle.act(oracle_obs("unknown")) == {"route": "default"}
    with pytest.raises(ValueError, match="require"):
        oracle.act(local_obs())


def test_oracle_baseline_snapshots_nested_actions() -> None:
    """Nested oracle action maps cannot mutate future oracle outputs."""

    mode_actions = {"mode_a": {"route": {"choice": "safe"}}}
    default_action = {"route": {"choice": "default"}}
    oracle = OracleBaseline(mode_actions=mode_actions, default_action=default_action)
    mode_actions["mode_a"]["route"]["choice"] = "mutated_input"
    default_action["route"]["choice"] = "mutated_default"
    returned = oracle.act(oracle_obs("mode_a"))
    returned["route"]["choice"] = "mutated_return"

    assert oracle.act(oracle_obs("mode_a")) == {"route": {"choice": "safe"}}
    assert oracle.act(oracle_obs("unknown")) == {"route": {"choice": "default"}}


def test_oracle_baseline_rejects_invalid_mode_keys() -> None:
    """Oracle hidden-mode keys must be plain non-empty strings."""

    with pytest.raises(ValueError, match="mode keys"):
        OracleBaseline(mode_actions={"": {"a": 1}})
    with pytest.raises(ValueError, match="mode keys"):
        OracleBaseline(mode_actions={1: {"a": 1}})


def test_oracle_baseline_update_requires_regime() -> None:
    """Oracle updates must receive explicit full Regime objects."""

    oracle = OracleBaseline(mode_actions={"mode_a": {"route": "safe"}})
    regime = Regime(z="mode_a", g_int="i", g_comm="c")

    oracle.update(oracle_obs("mode_a"), reward=1.0, regime=regime)
    assert oracle.seen_regime == regime.identifier
    with pytest.raises(ValueError, match="requires a Regime"):
        oracle.update(oracle_obs("mode_a"), reward=1.0)


def test_baseline_constructors_validate_inputs() -> None:
    """Baseline constructors reject malformed configuration."""

    with pytest.raises(ValueError, match="feature_key"):
        LocalAdaptiveBaseline("", 0.5, {"a": 0}, {"a": 1})
    with pytest.raises(ValueError, match="threshold"):
        LocalAdaptiveBaseline("load", True, {"a": 0}, {"a": 1})

"""Tests for Step 0.9 BaseAlgorithm interface.

These tests target hidden-state access rules for local and oracle baselines.
"""

from typing import Any, Mapping

import pytest

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime
from regime_recovery.core.trajectory import TrajectoryBatch, Transition


class LeakyObservation(LocalObservation):
    """Observation subclass used to test exact-type rejection."""


class DummyAlgorithm(BaseAlgorithm):
    """Small concrete algorithm used to test the base access contract."""

    def __init__(self, name: str, *, is_oracle: bool = False) -> None:
        super().__init__(name=name, is_oracle=is_oracle)
        self.last_update = None

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Return a deterministic action after base validation."""

        return {"agent_id": observation.agent_id, "oracle": observation.is_oracle}

    def reset(self) -> None:
        """Clear dummy state using ordinary subclass assignment."""

        self.last_update = None

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        """Store a deterministic update tuple after base validation."""

        self.last_update = (observation.agent_id, reward, regime.identifier if regime else None)


def local_observation() -> LocalObservation:
    """Create a non-oracle observation for interface tests."""

    return LocalObservation.for_agent(agent_id="a", features={"local": 1})


def oracle_observation() -> LocalObservation:
    """Create an oracle observation for interface tests."""

    return LocalObservation.for_oracle(agent_id="a", features={"z": "hidden"})


def test_local_algorithm_acts_on_local_observation() -> None:
    """Local algorithms can consume only non-oracle observations."""

    algorithm = DummyAlgorithm(name="local")

    assert algorithm.act(local_observation()) == {"agent_id": "a", "oracle": False}


def test_local_algorithm_rejects_oracle_observation() -> None:
    """Local algorithms must not consume oracle observations."""

    algorithm = DummyAlgorithm(name="local")

    with pytest.raises(ValueError, match="oracle observations"):
        algorithm.act(oracle_observation())


def test_oracle_algorithm_requires_oracle_observation() -> None:
    """Oracle algorithms cannot accidentally consume local observations."""

    algorithm = DummyAlgorithm(name="CentralizedOracle", is_oracle=True)

    assert algorithm.act(oracle_observation()) == {"agent_id": "a", "oracle": True}
    with pytest.raises(ValueError, match="require"):
        algorithm.act(local_observation())


def test_local_algorithm_rejects_hidden_regime_update() -> None:
    """Local updates cannot receive full Regime objects."""

    algorithm = DummyAlgorithm(name="local")

    with pytest.raises(ValueError, match="hidden Regime"):
        algorithm.update(local_observation(), reward=1.0, regime=Regime(z="z", g_int="i", g_comm="c"))


def test_oracle_algorithm_accepts_regime_update_with_oracle_observation() -> None:
    """Oracle updates may receive hidden Regime objects explicitly."""

    algorithm = DummyAlgorithm(name="CentralizedOracle", is_oracle=True)
    regime = Regime(z="z", g_int="i", g_comm="c")

    algorithm.update(oracle_observation(), reward=1.0, regime=regime)

    assert algorithm.last_update == ("a", 1.0, regime.identifier)


def test_algorithm_rejects_non_observation_inputs() -> None:
    """Action/update inputs must be exact LocalObservation objects."""

    algorithm = DummyAlgorithm(name="local")

    with pytest.raises(ValueError, match="LocalObservation"):
        algorithm.act(object())


def test_algorithm_rejects_local_observation_subclass() -> None:
    """Subclassed observations can carry hidden attributes and must be rejected."""

    observation = LeakyObservation.for_agent(agent_id="a", features={"local": 1})
    object.__setattr__(observation, "hidden_regime", Regime(z="z", g_int="i", g_comm="c"))
    algorithm = DummyAlgorithm(name="local")

    with pytest.raises(ValueError, match="exact LocalObservation"):
        algorithm.act(observation)


def test_algorithm_rejects_invalid_identity_inputs() -> None:
    """Algorithm identity and oracle flag are explicit immutable values."""

    with pytest.raises(ValueError, match="name"):
        DummyAlgorithm(name="")
    with pytest.raises(ValueError, match="is_oracle"):
        DummyAlgorithm(name="x", is_oracle="yes")


def test_algorithm_identity_is_immutable() -> None:
    """Algorithm name and oracle flag cannot be changed after construction."""

    algorithm = DummyAlgorithm(name="local")

    with pytest.raises(AttributeError, match="immutable"):
        algorithm.is_oracle = True
    with pytest.raises(AttributeError, match="immutable"):
        algorithm.name = "changed"


def test_subclass_can_update_and_reset_internal_state_normally() -> None:
    """The base interface allows adaptive algorithms to maintain local memory."""

    algorithm = DummyAlgorithm(name="local")
    algorithm.update(local_observation(), reward=2.0)

    assert algorithm.last_update == ("a", 2.0, None)
    algorithm.reset()
    assert algorithm.last_update is None


def test_algorithm_update_batch_uses_validated_trajectory_batch() -> None:
    """Batch updates support future Torch/JAX learners without changing metrics."""

    algorithm = DummyAlgorithm(name="local")
    transition = Transition(local_observation(), {"a": 1}, 3.0, local_observation(), False, {})

    algorithm.update_batch(TrajectoryBatch([transition]))

    assert algorithm.last_update == ("a", 3.0, None)


def test_algorithm_rejects_invalid_reward_and_regime_type() -> None:
    """Update validates reward and regime shape before subclass logic."""

    oracle = DummyAlgorithm(name="CentralizedOracle", is_oracle=True)

    with pytest.raises(ValueError, match="numeric"):
        oracle.update(oracle_observation(), reward=True)
    with pytest.raises(ValueError, match="Regime"):
        oracle.update(oracle_observation(), reward=1.0, regime=object())


def test_update_batch_validates_regime_type_consistently() -> None:
    """update_batch rejects a non-Regime regime just like update does."""

    oracle = DummyAlgorithm(name="CentralizedOracle", is_oracle=True)
    transition = Transition(oracle_observation(), {"a": 1}, 1.0, oracle_observation(), False, {})
    batch = TrajectoryBatch([transition])

    with pytest.raises(ValueError, match="Regime"):
        oracle.update_batch(batch, regime=object())


def test_update_batch_rejects_hidden_regime_for_local() -> None:
    """Local algorithms cannot batch-update from a hidden Regime object."""

    local = DummyAlgorithm(name="local")
    transition = Transition(local_observation(), {"a": 1}, 1.0, local_observation(), False, {})
    batch = TrajectoryBatch([transition])

    with pytest.raises(ValueError, match="hidden Regime"):
        local.update_batch(batch, regime=Regime(z="z", g_int="i", g_comm="c"))

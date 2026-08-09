"""Tests for framework-neutral trajectory containers."""

import numpy as np
import pytest

from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.trajectory import TrajectoryBatch, Transition


def make_obs(value: float = 1.0) -> LocalObservation:
    return LocalObservation.for_agent("agent", features={"x": np.array([value], dtype=np.float32)})


def test_transition_accepts_numpy_reward_and_freezes_it() -> None:
    reward = np.array([1.0, 2.0], dtype=np.float32)
    transition = Transition(
        observation=make_obs(1.0),
        action={"a": 1},
        reward=reward,
        next_observation=make_obs(2.0),
        done=False,
        info={"step": 0},
    )
    reward[0] = 99.0

    assert np.array_equal(transition.reward, np.array([1.0, 2.0], dtype=np.float32))
    assert transition.reward.flags.writeable is False


def test_transition_rejects_hidden_action_and_info_payloads() -> None:
    """Action and info cannot become hidden-state side channels."""

    with pytest.raises(ValueError, match="forbidden key"):
        Transition(make_obs(), {"z": "hidden"}, 1.0, make_obs(), False, {})
    with pytest.raises(ValueError, match="forbidden key"):
        Transition(make_obs(), {"a": 1}, 1.0, make_obs(), False, {"global_state": [1, 2]})


def test_trajectory_batch_requires_transitions() -> None:
    transition = Transition(make_obs(), {"a": 1}, 1.0, make_obs(2.0), False, {})
    batch = TrajectoryBatch([transition])

    assert batch.transitions == (transition,)
    assert batch.rewards() == (1.0,)


def test_trajectory_rejects_object_reward_arrays() -> None:
    with pytest.raises(ValueError, match="object dtype"):
        Transition(make_obs(), {"a": 1}, np.array([{"z": "hidden"}], dtype=object), make_obs(), False, {})


def test_trajectory_batch_rejects_empty_or_non_transition() -> None:
    with pytest.raises(ValueError, match="at least one"):
        TrajectoryBatch([])
    with pytest.raises(ValueError, match="Transition"):
        TrajectoryBatch([object()])


def test_transition_rejects_nonfinite_reward() -> None:
    """Nonfinite scalar/array rewards are rejected at the trajectory boundary."""

    with pytest.raises(ValueError, match="finite"):
        Transition(make_obs(), {"a": 1}, float("nan"), make_obs(), False, {})
    with pytest.raises(ValueError, match="finite"):
        Transition(make_obs(), {"a": 1}, np.array([1.0, np.inf]), make_obs(), False, {})


def test_transition_rejects_nonfinite_action_arrays() -> None:
    """Nonfinite action arrays/values are rejected; actions must be executable."""

    with pytest.raises(ValueError, match="finite"):
        Transition(make_obs(), {"velocity": np.array([np.nan, 0.0])}, 1.0, make_obs(), False, {})
    with pytest.raises(ValueError, match="finite"):
        Transition(make_obs(), {"scalar": float("inf")}, 1.0, make_obs(), False, {})


def test_transition_allows_nonfinite_observation_masks() -> None:
    """Intentionally nonfinite observation masks are NOT prohibited globally."""

    masked = LocalObservation.for_agent("agent", features={"mask": np.array([np.nan, 1.0])})
    transition = Transition(masked, {"a": 1}, 1.0, masked, False, {})

    assert transition.observation.features["mask"].shape == (2,)

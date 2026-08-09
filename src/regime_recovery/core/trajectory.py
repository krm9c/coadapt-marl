"""Trajectory containers for framework-neutral rollout data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from regime_recovery.core.env_base import LocalObservation, _freeze_payload


def _reject_nonfinite_arrays(value: object, field_name: str) -> None:
    """Recursively reject NaN/inf numeric array leaves in an action payload.

    This enforces the trajectory-boundary rule that actions must be finite and
    executable, without touching observation payloads (which may legitimately
    carry nonfinite mask sentinels).
    """

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fc" and not np.all(np.isfinite(value)):
            raise ValueError(f"Transition {field_name} arrays must be finite.")
        return
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"Transition {field_name} values must be finite.")
    if isinstance(value, Mapping):
        for nested in value.values():
            _reject_nonfinite_arrays(nested, field_name)
        return
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            _reject_nonfinite_arrays(item, field_name)


@dataclass(frozen=True, slots=True)
class Transition:
    """One environment transition for batch-capable algorithms.

    The core stores observations/actions/rewards in framework-neutral Python and
    NumPy containers. Torch/JAX agents convert to device tensors inside their own
    update code.
    """

    observation: LocalObservation
    action: Mapping[str, object]
    reward: float | np.ndarray
    next_observation: LocalObservation
    done: bool
    info: Mapping[str, object]

    def __post_init__(self) -> None:
        if type(self.observation) is not LocalObservation:
            raise ValueError("Transition observation must be an exact LocalObservation.")
        if type(self.next_observation) is not LocalObservation:
            raise ValueError("Transition next_observation must be an exact LocalObservation.")
        if type(self.done) is not bool:
            raise ValueError("Transition done must be a bool.")
        if not isinstance(self.action, Mapping):
            raise ValueError("Transition action must be a mapping.")
        if not isinstance(self.info, Mapping):
            raise ValueError("Transition info must be a mapping.")
        object.__setattr__(self, "action", _freeze_payload(self.action, "action", is_oracle=False))
        object.__setattr__(self, "info", _freeze_payload(self.info, "info", is_oracle=False))
        # Reject nonfinite action arrays at the trajectory boundary. Actions must
        # be executable, so NaN/inf action leaves are a defect. Observations are
        # deliberately NOT constrained here so intentionally nonfinite observation
        # masks (e.g. unseen-cell sentinels) remain allowed.
        _reject_nonfinite_arrays(self.action, "action")
        if isinstance(self.reward, np.ndarray):
            if self.reward.dtype == object:
                raise ValueError("Transition reward arrays cannot have object dtype.")
            if not np.all(np.isfinite(self.reward)):
                raise ValueError("Transition reward arrays must be finite.")
            frozen_reward = np.array(self.reward, copy=True)
            frozen_reward.setflags(write=False)
            object.__setattr__(self, "reward", frozen_reward)
        elif type(self.reward) not in (int, float):
            raise ValueError("Transition reward must be numeric or a NumPy array.")
        elif not np.isfinite(self.reward):
            raise ValueError("Transition reward must be finite.")


@dataclass(frozen=True, slots=True)
class TrajectoryBatch:
    """Immutable batch of transitions for PPO/DQN/JAX/Torch adapters."""

    transitions: tuple[Transition, ...]

    def __init__(self, transitions: Sequence[Transition]) -> None:
        transition_tuple = tuple(transitions)
        if not transition_tuple:
            raise ValueError("TrajectoryBatch requires at least one transition.")
        for transition in transition_tuple:
            if type(transition) is not Transition:
                raise ValueError("TrajectoryBatch requires exact Transition objects.")
        object.__setattr__(self, "transitions", transition_tuple)

    def rewards(self) -> tuple[float | np.ndarray, ...]:
        """Return rewards for framework-specific conversion by algorithms."""

        return tuple(transition.reward for transition in self.transitions)

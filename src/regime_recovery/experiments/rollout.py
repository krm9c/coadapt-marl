"""Framework-neutral rollout collection for batch-capable algorithms."""

from __future__ import annotations

from typing import Callable, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.trajectory import TrajectoryBatch, Transition

StepCallback = Callable[[LocalObservation, Mapping[str, object]], tuple[LocalObservation, float, bool, Mapping[str, object]]]


def collect_trajectory(
    *,
    initial_observation: LocalObservation,
    algorithm: BaseAlgorithm,
    step_fn: StepCallback,
    horizon: int,
) -> TrajectoryBatch:
    """Collect a TrajectoryBatch through the common algorithm interface.

    Inputs: initial observation, algorithm, environment step callback, horizon.
    Outputs: TrajectoryBatch of Transition objects.
    Side effects: calls algorithm.act and step_fn sequentially.
    Hidden-state access: observation access is validated by BaseAlgorithm.act;
    step_fn is domain-owned and must preserve local/oracle boundaries.
    """

    if type(initial_observation) is not LocalObservation:
        raise ValueError("initial_observation must be an exact LocalObservation.")
    if not isinstance(algorithm, BaseAlgorithm):
        raise ValueError("algorithm must be a BaseAlgorithm.")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive int.")

    transitions: list[Transition] = []
    observation = initial_observation
    for _ in range(horizon):
        action = algorithm.act(observation)
        next_observation, reward, done, info = step_fn(observation, action)
        transition = Transition(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=next_observation,
            done=done,
            info=info,
        )
        transitions.append(transition)
        observation = next_observation
        if done:
            break
    return TrajectoryBatch(transitions)

"""Consensus baselines for communication-matrix harness tests."""

from __future__ import annotations

from typing import Any, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime


class StaticLocalOnlyAverage(BaseAlgorithm):
    """Local-only average estimator with no communication updates."""

    def __init__(self) -> None:
        super().__init__("StaticLocalOnly")
        self.estimates_by_agent: dict[str, float] = {}

    def reset(self) -> None:
        self.estimates_by_agent = {}

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"estimates": _ordered_estimates(self.estimates_by_agent)}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        self.estimates_by_agent[observation.agent_id] = float(observation.features["own_state"])


class StaticConsensusBaseline(BaseAlgorithm):
    """Frozen-initial consensus estimator.

    This baseline freezes the communication weights observed when an agent first
    appears. New agents keep self-loops, so the baseline is intentionally
    non-adaptive to network growth.
    """

    def __init__(self) -> None:
        super().__init__("StaticConsensusBaseline")
        self.estimates_by_agent: dict[str, float] = {}
        self.initial_weights_by_agent: dict[str, tuple[float, Mapping[str, float]]] = {}

    def reset(self) -> None:
        self.estimates_by_agent = {}
        self.initial_weights_by_agent = {}

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"estimates": _ordered_estimates(self.estimates_by_agent)}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        own_state = float(observation.features["own_state"])
        if observation.agent_id not in self.estimates_by_agent:
            self.estimates_by_agent[observation.agent_id] = own_state
            if not self.initial_weights_by_agent:
                self.initial_weights_by_agent[observation.agent_id] = _weights_from_observation(observation)
            else:
                # Agents absent from the initial topology are isolated for this frozen baseline.
                self.initial_weights_by_agent[observation.agent_id] = (1.0, {})
        self_weight, neighbor_weights = self.initial_weights_by_agent[observation.agent_id]
        self.estimates_by_agent[observation.agent_id] = _weighted_estimate(
            current=self.estimates_by_agent[observation.agent_id],
            self_weight=self_weight,
            neighbor_weights=neighbor_weights,
            messages=observation.messages,
        )


class LocalAdaptiveConsensus(BaseAlgorithm):
    """Consensus estimator that adapts to current local communication weights."""

    def __init__(self) -> None:
        super().__init__("LocalAdaptiveConsensus")
        self.estimates_by_agent: dict[str, float] = {}

    def reset(self) -> None:
        self.estimates_by_agent = {}

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"estimates": _ordered_estimates(self.estimates_by_agent)}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        own_state = float(observation.features["own_state"])
        if observation.agent_id not in self.estimates_by_agent:
            self.estimates_by_agent[observation.agent_id] = own_state
        self_weight, neighbor_weights = _weights_from_observation(observation)
        self.estimates_by_agent[observation.agent_id] = _weighted_estimate(
            current=self.estimates_by_agent[observation.agent_id],
            self_weight=self_weight,
            neighbor_weights=neighbor_weights,
            messages=observation.messages,
        )


class OracleAverage(BaseAlgorithm):
    """Oracle estimator that receives the true global average."""

    def __init__(self) -> None:
        super().__init__("OracleAverage", is_oracle=True)
        self.estimates: tuple[float, ...] = ()

    def reset(self) -> None:
        self.estimates = ()

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"estimates": self.estimates}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        average = float(observation.features["average"])
        n_agents = int(observation.features["n_agents"])
        self.estimates = tuple(average for _ in range(n_agents))


def _weights_from_observation(observation: LocalObservation) -> tuple[float, Mapping[str, float]]:
    """Read local self/neighbor weights from a local observation."""

    self_weight = float(observation.features["self_weight"])
    neighbor_weights = {agent_id: float(payload["weight"]) for agent_id, payload in observation.messages.items()}
    return self_weight, neighbor_weights


def _weighted_estimate(current: float, self_weight: float, neighbor_weights: Mapping[str, float], messages: Mapping[str, object]) -> float:
    """Compute one local weighted consensus update from neighbor messages."""

    estimate = self_weight * current
    for agent_id, weight in neighbor_weights.items():
        estimate += weight * float(messages[agent_id]["estimate"])
    return estimate


def _ordered_estimates(estimates_by_agent: Mapping[str, float]) -> tuple[float, ...]:
    """Return estimates sorted by numeric agent suffix."""

    def key(agent_id: str) -> int:
        return int(agent_id.split("_")[-1])

    return tuple(estimates_by_agent[agent_id] for agent_id in sorted(estimates_by_agent, key=key))

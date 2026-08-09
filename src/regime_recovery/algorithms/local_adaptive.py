"""Local adaptive baseline algorithm.

This module implements the simple local adaptive baseline from Step 0.10. It
updates an action from one local scalar feature and never sees hidden regime
state.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime


class LocalAdaptiveBaseline(BaseAlgorithm):
    """Local feature-threshold adaptive baseline.

    Formal object: local adaptive policy that changes action based only on one
    non-oracle local observation feature.

    Phase/domain: Phase 0 baseline ladder; later domains can configure the
    feature/action labels to represent simple local adaptations.

    Hidden-state access: non-oracle only; hidden Regime updates are rejected by
    BaseAlgorithm.

    Verified dependencies: Step 0.9 BaseAlgorithm author/reviewer PASS.
    """

    __slots__ = ("feature_key", "high_action", "last_reward", "low_action", "threshold")

    def __init__(
        self,
        feature_key: str,
        threshold: float,
        low_action: Mapping[str, Any],
        high_action: Mapping[str, Any],
        name: str = "LocalAdaptiveBaseline",
    ) -> None:
        """Construct a threshold-based local adaptive baseline.

        Inputs: local feature key, threshold, and action mappings.
        Outputs: initialized local algorithm.
        Side effects: none.
        Hidden-state access: none; adaptation uses only local observations and
        scalar rewards supplied without hidden Regime objects.
        """

        if type(feature_key) is not str or not feature_key:
            raise ValueError("feature_key must be a non-empty plain string.")
        if type(threshold) not in (int, float):
            raise ValueError("threshold must be numeric.")
        super().__init__(name=name, is_oracle=False)
        self.feature_key = feature_key
        self.threshold = float(threshold)
        self.low_action = deepcopy(dict(low_action))
        self.high_action = deepcopy(dict(high_action))
        self.last_reward: float | None = None

    def reset(self) -> None:
        """Clear reward memory.

        Inputs: none.
        Outputs: none.
        Side effects: clears last_reward.
        Hidden-state access: none.
        """

        self.last_reward = None

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Choose low/high action from one local scalar feature."""

        value = observation.features.get(self.feature_key)
        if type(value) not in (int, float):
            raise ValueError(f"Missing numeric local feature: {self.feature_key}")
        if value >= self.threshold:
            return deepcopy(self.high_action)
        return deepcopy(self.low_action)

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        """Store local reward summary after BaseAlgorithm validation."""

        self.last_reward = float(reward)

"""Static baseline algorithm.

This module implements the static/fixed-policy baseline from Step 0.10. It is a
minimal deterministic floor before adaptive or neural methods are introduced.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime


class StaticBaseline(BaseAlgorithm):
    """Deterministic fixed-action local baseline.

    Formal object: local baseline policy that ignores hidden regime state and
    uses only the verified non-oracle observation boundary.

    Phase/domain: Phase 0 baseline ladder; later domains can use the action
    mapping as a simple fixed intervention/action template.

    Hidden-state access: non-oracle only; full Regime objects are rejected by
    BaseAlgorithm.update.

    Verified dependencies: Step 0.9 BaseAlgorithm author/reviewer PASS.
    """

    __slots__ = ("action",)

    def __init__(self, action: Mapping[str, Any], name: str = "StaticBaseline") -> None:
        """Construct a deterministic static baseline.

        Inputs: action mapping and optional algorithm name.
        Outputs: initialized local algorithm.
        Side effects: none.
        Hidden-state access: none; action mapping is caller-provided local output.
        """

        super().__init__(name=name, is_oracle=False)
        self.action = deepcopy(dict(action))

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Return the fixed action after BaseAlgorithm access validation."""

        return deepcopy(self.action)

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        """Static baseline ignores updates.

        Inputs: validated local observation and reward.
        Outputs: none.
        Side effects: none.
        Hidden-state access: regime is always None for local baselines.
        """

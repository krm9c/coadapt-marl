"""Centralized oracle baseline algorithm.

This module implements the explicit oracle upper-bound baseline from Step 0.10.
It is not deployable and exists only to measure decentralization gaps.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime


class OracleBaseline(BaseAlgorithm):
    """Explicit hidden-mode oracle upper bound.

    Formal object: centralized oracle baseline that may consume oracle
    observations and full Regime objects.

    Phase/domain: Phase 0 baseline ladder; later domains use this only as an
    upper bound for decentralization gaps.

    Hidden-state access: explicit oracle only. It must be logged separately and
    is constructed with ``is_oracle=True``.

    Verified dependencies: Step 0.9 BaseAlgorithm author/reviewer PASS.
    """

    __slots__ = ("default_action", "mode_actions", "seen_regime")

    def __init__(
        self,
        mode_actions: Mapping[str, Mapping[str, Any]],
        default_action: Mapping[str, Any] | None = None,
        name: str = "CentralizedOracle",
    ) -> None:
        """Construct an oracle that maps hidden mode z to actions.

        Inputs: hidden-mode action map and optional default action.
        Outputs: initialized oracle algorithm.
        Side effects: none.
        Hidden-state access: mode_actions keys are hidden z labels, so this class
        is explicitly oracle-only.
        """

        for mode in mode_actions:
            if type(mode) is not str or not mode:
                raise ValueError("OracleBaseline mode keys must be non-empty plain strings.")
        super().__init__(name=name, is_oracle=True)
        self.mode_actions = {mode: deepcopy(dict(action)) for mode, action in mode_actions.items()}
        self.default_action = deepcopy(dict(default_action or {}))
        self.seen_regime: str | None = None

    def reset(self) -> None:
        """Clear stored oracle regime summary."""

        self.seen_regime = None

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Return an action selected from oracle-visible hidden mode z."""

        mode = observation.features.get("z")
        if type(mode) is not str:
            raise ValueError("Oracle observation must include hidden mode z as a string.")
        return deepcopy(self.mode_actions.get(mode, self.default_action))

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        """Store full regime identifier supplied through explicit oracle path."""

        if regime is None:
            raise ValueError("OracleBaseline update requires a Regime.")
        self.seen_regime = regime.identifier

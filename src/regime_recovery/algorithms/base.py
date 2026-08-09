"""Algorithm interface for decentralized regime recovery baselines.

This module implements Step 0.9 from PROJECT_EXECUTION_PLAN.md. It defines the
common act/update/reset contract and makes oracle access explicit so local
baselines cannot silently depend on hidden regime state.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime
from regime_recovery.core.trajectory import TrajectoryBatch


class BaseAlgorithm:
    """Common interface for local and oracle baselines.

    Formal object: this class represents a policy/update rule that consumes
    local histories or explicit oracle observations in the regime-recovery
    protocol.

    Phase/domain: Phase 0 shared algorithm contract. Static, local adaptive,
    communication, belief, and oracle baselines should subclass this interface.

    Hidden-state access: local algorithms have ``is_oracle=False`` and may only
    act on non-oracle LocalObservation objects. Oracle algorithms must be
    constructed with ``is_oracle=True`` and are logged separately as upper bounds.

    Verified dependencies: Steps 0.1-0.8 author/reviewer PASS.
    """

    __slots__ = ("_frozen", "is_oracle", "name")

    def __init__(self, name: str, *, is_oracle: bool = False) -> None:
        """Construct an algorithm interface instance.

        Inputs: exact-string name and explicit bool oracle flag.
        Outputs: initialized algorithm shell.
        Side effects: none.
        Hidden-state access: the oracle flag controls whether oracle
        observations and hidden regime updates are allowed.
        """

        if type(name) is not str or not name:
            raise ValueError("BaseAlgorithm name must be a non-empty plain string.")
        if type(is_oracle) is not bool:
            raise ValueError("BaseAlgorithm is_oracle must be a bool.")
        object.__setattr__(self, "_frozen", False)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "is_oracle", is_oracle)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject mutation of algorithm identity/access level after construction.

        Subclasses may still mutate their own state fields during reset/update;
        only the identity/access fields are frozen by the base interface.
        """

        if getattr(self, "_frozen", False) and name in {"_frozen", "is_oracle", "name"}:
            raise AttributeError("BaseAlgorithm identity is immutable after construction.")
        object.__setattr__(self, name, value)

    def reset(self) -> None:
        """Reset algorithm state at the start of a run.

        Inputs: none.
        Outputs: none.
        Side effects: subclasses may clear local memory.
        Hidden-state access: none in the base implementation.
        """

    def act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Return an action from a verified observation.

        Inputs: LocalObservation.
        Outputs: action mapping produced by subclass implementation.
        Side effects: subclass-defined.
        Hidden-state access: local algorithms reject oracle observations; oracle
        algorithms may accept them. The base class validates this before
        delegating to ``_act``.
        """

        self._validate_observation_access(observation)
        return self._act(observation)

    def update(self, observation: LocalObservation, reward: float, *, regime: Regime | None = None) -> None:
        """Update algorithm state from one transition summary.

        Inputs: observation, scalar reward, and optional hidden regime for
        explicitly oracle algorithms.
        Outputs: none.
        Side effects: subclass-defined.
        Hidden-state access: local algorithms reject oracle observations and any
        provided full Regime object.
        """

        self._validate_observation_access(observation)
        if regime is not None and not self.is_oracle:
            raise ValueError("Local algorithms cannot update from hidden Regime objects.")
        if regime is not None and not isinstance(regime, Regime):
            raise ValueError("regime must be a Regime when provided.")
        if type(reward) not in (int, float) and not isinstance(reward, np.ndarray):
            raise ValueError("reward must be numeric or a NumPy array.")
        self._update(observation=observation, reward=reward, regime=regime)

    def update_batch(self, batch: TrajectoryBatch, *, regime: Regime | None = None) -> None:
        """Update algorithm state from a trajectory batch.

        Inputs: framework-neutral TrajectoryBatch and optional hidden Regime for
        explicitly oracle algorithms.
        Outputs: none.
        Side effects: subclass-defined.
        Hidden-state access: local algorithms reject oracle observations inside
        the batch and any full Regime object.
        """

        if type(batch) is not TrajectoryBatch:
            raise ValueError("update_batch requires a TrajectoryBatch.")
        if regime is not None and not self.is_oracle:
            raise ValueError("Local algorithms cannot update from hidden Regime objects.")
        # Validate regime type consistently with update(): a non-None regime must
        # be a Regime object for oracle batch learners too.
        if regime is not None and not isinstance(regime, Regime):
            raise ValueError("regime must be a Regime when provided.")
        for transition in batch.transitions:
            self._validate_observation_access(transition.observation)
            self._validate_observation_access(transition.next_observation)
        self._update_batch(batch=batch, regime=regime)

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        """Subclass action implementation after access validation."""

        raise NotImplementedError("Subclasses must implement _act.")

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        """Subclass update implementation after access validation."""

        raise NotImplementedError("Subclasses must implement _update.")

    def _update_batch(self, batch: TrajectoryBatch, *, regime: Regime | None) -> None:
        """Subclass batch update implementation after access validation."""

        for transition in batch.transitions:
            self._update(transition.observation, transition.reward, regime=regime)

    def _validate_observation_access(self, observation: LocalObservation) -> None:
        """Validate local/oracle observation access before act/update."""

        if type(observation) is not LocalObservation:
            raise ValueError("Algorithms require exact LocalObservation inputs.")
        if observation.is_oracle and not self.is_oracle:
            raise ValueError("Local algorithms cannot consume oracle observations.")
        if self.is_oracle and not observation.is_oracle:
            raise ValueError("Oracle algorithms require explicitly labeled oracle observations.")

"""Environment-facing core containers.

This module starts Step 0.3 from PROJECT_EXECUTION_PLAN.md. It defines the
LocalObservation container used to represent what a single agent may observe
under decentralized partial observability. Environment dynamics and stepping are
intentionally deferred to later plan steps.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.regimes import Regime


class LocalObservation:
    """Observation available to exactly one agent at one time.

    Formal object: this class represents the local observation part of an
    agent's local history h_t^i. It is the boundary that keeps hidden mode z,
    full graph topology, and global state out of non-oracle agent inputs.

    Phase/domain: Phase 0 shared core. Later robotics, agentic workflow, and
    scientific scheduling environments should return this object, or a
    documented extension, from their local observation methods.

    Hidden-state access: non-oracle observations must be constructed with
    ``for_agent`` and cannot include forbidden keys. Oracle observations must be
    constructed with ``for_oracle`` and are explicitly labeled by ``is_oracle``.

    Verified dependencies: Step 0.1 Regime and Step 0.2 GraphBundle passed
    author/reviewer verification. This class depends on their access rules but
    does not store full Regime or GraphBundle objects.
    """

    __slots__ = ("_frozen", "agent_id", "features", "messages", "metadata", "is_oracle")

    _FORBIDDEN_LOCAL_KEYS = frozenset({
        "z",
        "hidden_mode",
        "regime",
        "full_graph",
        "g_int_full",
        "g_comm_full",
        "global_state",
        "oracle_metadata",
    })
    _ALLOWED_LOCAL_LEAF_TYPES = (str, int, float, bool, type(None))

    def __init__(
        self,
        agent_id: str,
        features: Mapping[str, Any],
        messages: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        is_oracle: bool = False,
    ) -> None:
        """Construct an immutable local or oracle observation.

        Inputs: agent id, feature mapping, optional incoming messages, optional
        metadata, and explicit oracle flag.
        Outputs: initialized observation container.
        Side effects: none; payloads are recursively copied into immutable
        containers.
        Hidden-state access: if ``is_oracle`` is false, forbidden keys and known
        hidden/topology carrier objects are rejected recursively.
        """

        if type(agent_id) is not str or not agent_id:
            raise ValueError("LocalObservation agent_id must be a non-empty plain string.")
        if not isinstance(is_oracle, bool):
            raise ValueError("LocalObservation is_oracle must be a bool.")

        object.__setattr__(self, "_frozen", False)
        _require_mapping(features, "features")
        if messages is not None:
            _require_mapping(messages, "messages")
        if metadata is not None:
            _require_mapping(metadata, "metadata")

        copied_features = _freeze_payload(features, "features", is_oracle=is_oracle)
        copied_messages = _freeze_payload({} if messages is None else messages, "messages", is_oracle=is_oracle)
        copied_metadata = _freeze_payload({} if metadata is None else metadata, "metadata", is_oracle=is_oracle)

        object.__setattr__(self, "agent_id", agent_id)
        object.__setattr__(self, "features", copied_features)
        object.__setattr__(self, "messages", copied_messages)
        object.__setattr__(self, "metadata", copied_metadata)
        object.__setattr__(self, "is_oracle", is_oracle)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject mutation after construction.

        Inputs: attribute name and value.
        Outputs: none.
        Side effects: raises AttributeError after initialization.
        Hidden-state access: prevents callers from replacing frozen non-oracle
        payloads with hidden mode, full graph, or global state after validation.
        """

        if getattr(self, "_frozen", False):
            raise AttributeError("LocalObservation is immutable after construction.")
        object.__setattr__(self, name, value)

    @classmethod
    def for_agent(
        cls,
        agent_id: str,
        features: Mapping[str, Any],
        messages: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LocalObservation":
        """Construct a non-oracle local observation.

        Inputs: local features, allowed incoming messages, and non-hidden
        metadata for one agent.
        Outputs: LocalObservation with ``is_oracle=False``.
        Side effects: none.
        Hidden-state access: rejects keys that would expose hidden mode, full
        graph topology, oracle metadata, or global state.
        """

        return cls(agent_id=agent_id, features=features, messages=messages, metadata=metadata, is_oracle=False)

    @classmethod
    def for_oracle(
        cls,
        agent_id: str,
        features: Mapping[str, Any],
        messages: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LocalObservation":
        """Construct an explicitly labeled oracle observation.

        Inputs: oracle-visible features, messages, and metadata.
        Outputs: LocalObservation with ``is_oracle=True``.
        Side effects: none.
        Hidden-state access: may include hidden mode, full graph, or global
        state because oracle baselines are explicit upper bounds.
        """

        return cls(agent_id=agent_id, features=features, messages=messages, metadata=metadata, is_oracle=True)

    def __repr__(self) -> str:
        """Return a non-leaking observation summary.

        Inputs: none.
        Outputs: summary string listing only counts and oracle flag.
        Side effects: none.
        Hidden-state access: does not render feature, message, or metadata
        contents, so debug output cannot leak hidden information.
        """

        return (
            "LocalObservation("
            f"agent_id={self.agent_id!r}, "
            f"num_features={len(self.features)}, "
            f"num_messages={len(self.messages)}, "
            f"num_metadata={len(self.metadata)}, "
            f"is_oracle={self.is_oracle}"
            ")"
        )


class Message:
    """Immutable one-hop communication payload m^{i->j}.

    Formal object: this class represents messages that may be included in local
    histories h_t^i. It does not decide delivery; MessageRouter enforces G_comm.

    Phase/domain: Phase 0 shared core. Later domains may attach local scalar
    diagnostics or small immutable payloads, but hidden/global/topology carriers
    are rejected by the same payload policy used for LocalObservation.

    Hidden-state access: messages are non-oracle communication objects and must
    not contain hidden z, full graph topology, or global state.

    Verified dependencies: Step 0.1 Regime, Step 0.2 GraphBundle, and Step 0.3
    LocalObservation passed author/reviewer verification.
    """

    __slots__ = ("_frozen", "payload", "receiver_id", "sender_id")

    def __init__(self, sender_id: str, receiver_id: str, payload: Mapping[str, Any]) -> None:
        """Construct an immutable message.

        Inputs: exact-string sender/receiver ids and a mapping payload.
        Outputs: initialized Message.
        Side effects: none.
        Hidden-state access: payload is recursively validated as non-oracle data.
        """

        if type(sender_id) is not str or not sender_id:
            raise ValueError("Message sender_id must be a non-empty plain string.")
        if type(receiver_id) is not str or not receiver_id:
            raise ValueError("Message receiver_id must be a non-empty plain string.")
        _require_mapping(payload, "payload")

        object.__setattr__(self, "_frozen", False)
        object.__setattr__(self, "sender_id", sender_id)
        object.__setattr__(self, "receiver_id", receiver_id)
        object.__setattr__(self, "payload", _freeze_payload(payload, "payload", is_oracle=False))
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject mutation after construction.

        Inputs: attribute name and value.
        Outputs: none.
        Side effects: raises AttributeError after initialization.
        Hidden-state access: prevents replacing validated payloads with hidden
        state after construction.
        """

        if getattr(self, "_frozen", False):
            raise AttributeError("Message is immutable after construction.")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        """Return a non-leaking message summary.

        Inputs: none.
        Outputs: summary string without payload contents.
        Side effects: none.
        Hidden-state access: does not render payload values.
        """

        return (
            "Message("
            f"sender_id={self.sender_id!r}, "
            f"receiver_id={self.receiver_id!r}, "
            f"num_payload={len(self.payload)}"
            ")"
        )


class MessageRouter:
    """Routes messages only through G_comm.

    Formal object: this class implements the communication-locality part of the
    decentralized formalism. It uses GraphBundle.comm_neighbors and never uses
    G_int to decide whether a message is delivered.

    Phase/domain: Phase 0 shared core. Later environments should call this
    router before constructing LocalObservation messages.

    Hidden-state access: none; the router sees communication topology and
    message endpoints only. It does not receive hidden mode z.

    Verified dependencies: Step 0.2 GraphBundle and Step 0.3 LocalObservation
    passed author/reviewer verification.
    """

    __slots__ = ("graphs", "radius")

    def __init__(self, graphs: GraphBundle, radius: int = 1) -> None:
        """Construct a communication router.

        Inputs: verified GraphBundle and nonnegative communication radius.
        Outputs: initialized MessageRouter.
        Side effects: none.
        Hidden-state access: none; routing uses G_comm only.
        """

        if not isinstance(graphs, GraphBundle):
            raise ValueError("MessageRouter graphs must be a GraphBundle.")
        if type(radius) is not int or radius < 0:
            raise ValueError("MessageRouter radius must be a nonnegative int.")
        self.graphs = graphs
        self.radius = radius

    def deliver(self, messages: tuple[Message, ...] | list[Message]) -> Mapping[str, tuple[Message, ...]]:
        """Deliver allowed messages grouped by receiver.

        Inputs: sequence of Message objects.
        Outputs: read-only mapping receiver_id -> tuple of delivered messages.
        Side effects: none.
        Hidden-state access: none; delivery is permitted only if receiver is
        within the configured G_comm radius from sender.
        """

        delivered: dict[str, list[Message]] = {}
        for message in messages:
            if not isinstance(message, Message):
                raise ValueError("MessageRouter can only deliver Message objects.")
            if self.can_deliver(message.sender_id, message.receiver_id):
                delivered.setdefault(message.receiver_id, []).append(message)
        return MappingProxyType({receiver: tuple(items) for receiver, items in delivered.items()})

    def can_deliver(self, sender_id: str, receiver_id: str) -> bool:
        """Return whether sender may communicate with receiver through G_comm.

        Inputs: sender and receiver ids.
        Outputs: True iff receiver is reachable within ``radius`` G_comm hops.
        Side effects: none.
        Hidden-state access: none; never consults G_int.
        """

        if self.radius == 0:
            return False
        frontier = (sender_id,)
        seen = {sender_id}
        for _ in range(self.radius):
            next_frontier: list[str] = []
            for current in frontier:
                for neighbor in self.graphs.comm_neighbors(current):
                    if neighbor == receiver_id:
                        return True
                    if neighbor not in seen:
                        seen.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = tuple(next_frontier)
            if not frontier:
                break
        return False


class NetworkedGameEnv:
    """Base class enforcing shared local-information boundaries.

    Formal object: this class is the shared environment shell for regimes
    rho=(z, G_int, G_comm), local observations h_t^i, and communication through
    G_comm. Domain dynamics and rewards are supplied by subclasses.

    Phase/domain: Phase 0 shared core. Later robotics, agentic workflow, and
    scientific scheduling domains should subclass this base to reuse local
    observation and message-routing checks.

    Hidden-state access: the environment stores the full Regime internally, but
    non-oracle observations are built only through ``build_local_observation``.
    Oracle observations are explicit and separately labeled.

    Verified dependencies: Step 0.1 Regime, Step 0.2 GraphBundle, Step 0.3
    LocalObservation, and Step 0.4 MessageRouter passed author/reviewer checks.
    """

    __slots__ = ("_communication_radius", "agent_ids", "graphs", "regime", "router", "t")

    def __init__(self, agent_ids: Sequence[str], communication_radius: int = 1) -> None:
        """Construct an uninitialized networked game environment.

        Inputs: exact-string agent ids and communication radius for the router.
        Outputs: initialized base shell; call ``reset`` with a Regime next.
        Side effects: none.
        Hidden-state access: none during construction.
        """

        if not agent_ids:
            raise ValueError("NetworkedGameEnv requires at least one agent id.")
        normalized: list[str] = []
        for agent_id in agent_ids:
            if type(agent_id) is not str or not agent_id:
                raise ValueError("NetworkedGameEnv agent ids must be non-empty plain strings.")
            if agent_id in normalized:
                raise ValueError(f"NetworkedGameEnv duplicate agent id: {agent_id}")
            normalized.append(agent_id)
        if type(communication_radius) is not int or communication_radius < 0:
            raise ValueError("NetworkedGameEnv communication_radius must be a nonnegative int.")

        self.agent_ids = tuple(normalized)
        self.regime: Regime | None = None
        self.graphs: GraphBundle | None = None
        self.router: MessageRouter | None = None
        self.t = 0
        self._communication_radius = communication_radius

    def reset(self, regime: Regime, graphs: GraphBundle) -> None:
        """Reset the environment to a regime and graph bundle.

        Inputs: verified Regime and GraphBundle.
        Outputs: none.
        Side effects: stores the hidden regime internally and resets time.
        Hidden-state access: stores hidden z internally; does not expose it to
        non-oracle observations.
        """

        if not isinstance(regime, Regime):
            raise ValueError("NetworkedGameEnv reset requires a Regime.")
        if not isinstance(graphs, GraphBundle):
            raise ValueError("NetworkedGameEnv reset requires a GraphBundle.")
        unknown_ids = tuple(agent_id for agent_id in graphs.known_ids() if agent_id not in self.agent_ids)
        if unknown_ids:
            raise ValueError(f"NetworkedGameEnv graph contains unknown agent ids: {unknown_ids}")
        self.regime = regime
        self.graphs = graphs
        self.router = MessageRouter(graphs=graphs, radius=self._communication_radius)
        self.t = 0

    def build_local_observation(
        self,
        agent_id: str,
        features: Mapping[str, Any],
        incoming_messages: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LocalObservation:
        """Construct a non-oracle observation for one agent.

        Inputs: agent id, local features, already-routed messages, and safe
        metadata.
        Outputs: LocalObservation with ``is_oracle=False``.
        Side effects: none.
        Hidden-state access: rejects unknown agents and delegates hidden-field
        rejection to LocalObservation.
        """

        self._require_known_agent(agent_id)
        return LocalObservation.for_agent(
            agent_id=agent_id,
            features=features,
            messages=incoming_messages,
            metadata=metadata,
        )

    def build_oracle_observation(
        self,
        agent_id: str,
        features: Mapping[str, Any],
        incoming_messages: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LocalObservation:
        """Construct an explicit oracle observation for one agent.

        Inputs: agent id and oracle-visible payloads.
        Outputs: LocalObservation with ``is_oracle=True``.
        Side effects: none.
        Hidden-state access: hidden/global fields are allowed only through this
        explicit oracle path.
        """

        self._require_known_agent(agent_id)
        return LocalObservation.for_oracle(
            agent_id=agent_id,
            features=features,
            messages=incoming_messages,
            metadata=metadata,
        )

    def route_messages(self, messages: Sequence[Message]) -> Mapping[str, tuple[Message, ...]]:
        """Route messages through the current G_comm router.

        Inputs: sequence of Message objects.
        Outputs: read-only mapping of receiver id to delivered messages.
        Side effects: none.
        Hidden-state access: none; delivery uses MessageRouter/G_comm only.
        """

        if self.router is None:
            raise RuntimeError("NetworkedGameEnv must be reset before routing messages.")
        for message in messages:
            if not isinstance(message, Message):
                raise ValueError("NetworkedGameEnv can only route Message objects.")
            self._require_known_agent(message.sender_id)
            self._require_known_agent(message.receiver_id)
        return self.router.deliver(tuple(messages))

    def routed_payloads_for(self, receiver_id: str, routed: Mapping[str, tuple[Message, ...]]) -> Mapping[str, Any]:
        """Convert routed Message objects into observation-safe sender payloads.

        Inputs: receiver id and output from ``route_messages``.
        Outputs: immutable mapping sender_id -> message payload for that receiver.
        Side effects: none.
        Hidden-state access: payloads were already validated by Message; this
        helper avoids putting Message objects themselves into LocalObservation.
        """

        self._require_known_agent(receiver_id)
        payloads: dict[str, Any] = {}
        for message in routed.get(receiver_id, ()):  # type: ignore[union-attr]
            self._require_known_agent(message.sender_id)
            if message.receiver_id != receiver_id:
                raise ValueError("Routed message receiver mismatch.")
            payloads[message.sender_id] = message.payload
        return _freeze_payload(payloads, "messages", is_oracle=False)

    def step(self, actions: Mapping[str, Any], messages: Sequence[Message] = ()) -> Mapping[str, Any]:
        """Advance one domain-specific step.

        Inputs: action mapping and optional outgoing messages.
        Outputs: domain-specific step result mapping.
        Side effects: subclasses may mutate domain state and should increment
        time through ``_advance_time``.
        Hidden-state access: subclasses must preserve local observation rules;
        this base method is abstract and performs no hidden-state exposure.
        """

        raise NotImplementedError("Subclasses must implement step.")

    def evaluate(self, policy: Any, regime: Regime) -> Mapping[str, Any]:
        """Evaluate a policy under a regime.

        Inputs: policy object and evaluation regime.
        Outputs: domain-specific evaluation mapping.
        Side effects: subclass-defined.
        Hidden-state access: non-oracle policies must receive only local
        observations; oracle policies must be labeled by the algorithm layer.
        """

        raise NotImplementedError("Subclasses must implement evaluate.")

    def _advance_time(self) -> None:
        """Increment environment time by one step.

        This protected helper exists so tests and subclasses use one shared time
        update rule.
        """

        self.t += 1

    def _require_known_agent(self, agent_id: str) -> None:
        """Validate local observation/message recipients against agent_ids.

        This protected helper prevents observations for unknown agents from
        becoming an implicit global side channel.
        """

        if agent_id not in self.agent_ids:
            raise ValueError(f"Unknown agent id: {agent_id}")


def _freeze_payload(value: Any, field_name: str, *, is_oracle: bool) -> Any:
    """Recursively copy, validate, and freeze observation payloads.

    This private helper exists because Step 0.3 is an information boundary:
    shallow read-only wrappers are insufficient when nested dictionaries can be
    mutated after construction or carry forbidden hidden-state keys.
    """

    if not is_oracle and isinstance(value, (Regime, GraphBundle)):
        raise ValueError(f"Non-oracle observation {field_name} contains forbidden object: {type(value).__name__}")

    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise ValueError(f"Observation {field_name} arrays cannot have object dtype.")
        array = np.array(value, copy=True)
        array.setflags(write=False)
        return array

    if isinstance(value, Mapping):
        frozen: dict[Any, Any] = {}
        for key, nested_value in value.items():
            if type(key) is not str:
                raise ValueError(f"Observation {field_name} keys must be plain strings.")
            if not is_oracle and key in LocalObservation._FORBIDDEN_LOCAL_KEYS:
                raise ValueError(f"Non-oracle observation {field_name} contains forbidden key: {key}")
            frozen[key] = _freeze_payload(nested_value, field_name, is_oracle=is_oracle)
        return MappingProxyType(frozen)

    if isinstance(value, list | tuple):
        return tuple(_freeze_payload(item, field_name, is_oracle=is_oracle) for item in value)

    if isinstance(value, set | frozenset):
        return frozenset(_freeze_payload(item, field_name, is_oracle=is_oracle) for item in value)

    if type(value) not in LocalObservation._ALLOWED_LOCAL_LEAF_TYPES:
        label = "Oracle" if is_oracle else "Non-oracle"
        raise ValueError(f"{label} observation {field_name} contains unsupported mutable/object value: {type(value).__name__}")

    return value


def _require_mapping(value: Any, field_name: str) -> None:
    """Validate top-level observation payload shape.

    This helper keeps LocalObservation's public contract explicit: features,
    messages, and metadata are mappings, not arbitrary payload roots.
    """

    if not isinstance(value, Mapping):
        raise ValueError(f"LocalObservation {field_name} must be a mapping.")

"""One-hop causal communication primitive for the common harness.

This module implements a single, auditable communication round used by every
communication example. Agents explicitly emit immutable ``Message`` snapshots.
``one_hop_exchange`` snapshots all emitted messages, routes them through a
``MessageRouter`` at radius 1 (direct ``G_comm`` edges only, no instant
multi-hop forwarding), and returns the delivered payloads per receiver together
with the measured ``DeliveryEvents``.

Guarantees:

- delivery only along direct G_comm edges present in this round;
- no receiver reads neighbor-private state -- they read only the frozen snapshot
  payloads senders chose to emit;
- communication cost is derived centrally from the returned immutable delivery
  events (sum of payload elements), not from a scalar a domain supplies;
- a noncommunicating policy that emits nothing yields empty delivery events.

Hidden-state access: none. The router uses G_comm only, never G_int or z.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from regime_recovery.core.env_base import Message, MessageRouter
from regime_recovery.core.evidence import (
    COMM_COST_UNIT,
    DeliveryEvent,
    DeliveryEvents,
)
from regime_recovery.core.graphs import GraphBundle

__all__ = ["COMM_COST_UNIT", "one_hop_exchange", "payload_scalar_count"]


def payload_scalar_count(payload: Mapping[str, object]) -> int:
    """Count scalar leaf elements in a (frozen) message payload.

    This defines the communication-cost unit: the number of scalar payload
    elements (ints/floats/bools/str/None counted as 1, plus every element of any
    nested array/sequence). It is deterministic and unit-testable.
    """

    return _count_leaves(payload)


def _count_leaves(value: object) -> int:
    """Recursively count scalar leaves for communication-cost measurement."""

    if isinstance(value, np.ndarray):
        return int(value.size)
    if isinstance(value, Mapping):
        return sum(_count_leaves(item) for item in value.values())
    if isinstance(value, (tuple, list, set, frozenset)):
        return sum(_count_leaves(item) for item in value)
    return 1


def one_hop_exchange(
    emitted: Sequence[Message],
    graphs: GraphBundle,
) -> tuple[Mapping[str, Mapping[str, Mapping[str, object]]], DeliveryEvents]:
    """Run exactly one synchronous one-hop communication round.

    Inputs: a sequence of immutable emitted ``Message`` snapshots and the active
    ``GraphBundle`` for this round.
    Outputs: ``(delivered, delivery_events)`` where ``delivered`` maps
    ``receiver_id -> {sender_id -> frozen payload}`` for messages that crossed a
    direct G_comm edge, and ``delivery_events`` is the measured ``DeliveryEvents``
    used for central cost derivation.
    Hidden-state access: none; routing uses G_comm at radius 1 only.
    """

    for message in emitted:
        if not isinstance(message, Message):
            raise ValueError("one_hop_exchange requires immutable Message snapshots.")

    router = MessageRouter(graphs=graphs, radius=1)
    routed = router.deliver(tuple(emitted))

    delivered: dict[str, dict[str, Mapping[str, object]]] = {}
    events: list[DeliveryEvent] = []
    for receiver_id, messages in routed.items():
        per_sender: dict[str, Mapping[str, object]] = {}
        for message in messages:
            per_sender[message.sender_id] = message.payload
            events.append(
                DeliveryEvent(
                    sender_id=message.sender_id,
                    receiver_id=message.receiver_id,
                    payload_elements=payload_scalar_count(message.payload),
                )
            )
        delivered[receiver_id] = per_sender

    delivery_events = DeliveryEvents(events=tuple(events), emitted_message_count=len(emitted))
    return delivered, delivery_events

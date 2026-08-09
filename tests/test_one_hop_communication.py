"""Tests for the central one-hop causal communication primitive.

These verify: no delivery across a missing edge, no instant multi-hop
forwarding, exact one-hop behavior, zero cost for noncommunicators, an explicit
payload-element cost unit, and that receivers cannot read a sender's state
mutated after emission (immutable snapshot semantics).
"""

import numpy as np
import pytest

from regime_recovery.core.communication import COMM_COST_UNIT, one_hop_exchange, payload_scalar_count
from regime_recovery.core.env_base import Message
from regime_recovery.core.graphs import GraphBundle


def test_one_hop_delivers_only_direct_edges_no_multihop() -> None:
    """Radius-1 delivery: a->b and b->c direct edges only; a->c is not multi-hop."""

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"], "b": ["c"]})
    emitted = [
        Message("a", "b", {"v": 1.0}),
        Message("a", "c", {"v": 2.0}),  # no a->c edge: must be dropped
        Message("b", "c", {"v": 3.0}),  # direct b->c edge: delivered
    ]

    delivered, evidence = one_hop_exchange(emitted, graphs)

    assert set(delivered) == {"b", "c"}
    assert set(delivered["b"]) == {"a"}
    assert set(delivered["c"]) == {"b"}  # only the direct b->c message, no a via b
    assert "a" not in delivered.get("c", {})


def test_no_delivery_across_missing_edge() -> None:
    """A message on a nonexistent G_comm edge is never delivered."""

    graphs = GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["c"]})
    delivered, evidence = one_hop_exchange([Message("a", "b", {"v": 1.0})], graphs)

    assert delivered == {}
    assert evidence.delivered_message_count == 0
    assert evidence.delivered_payload_elements == 0.0


def test_zero_cost_for_noncommunicators() -> None:
    """Emitting nothing incurs exactly zero communication cost."""

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    delivered, evidence = one_hop_exchange([], graphs)

    assert delivered == {}
    assert evidence.delivered_payload_elements == 0.0
    assert evidence.delivered_message_count == 0
    assert evidence.emitted_message_count == 0


def test_payload_scalar_count_defines_cost_unit() -> None:
    """The cost unit is the total scalar payload elements, including arrays."""

    assert payload_scalar_count({"x": 1.0}) == 1
    assert payload_scalar_count({"x": 1.0, "v": np.array([1.0, 2.0, 3.0])}) == 4
    assert payload_scalar_count({"nested": {"a": 1, "b": 2}}) == 2
    assert COMM_COST_UNIT == "payload_scalar_elements"


def test_delivered_cost_matches_delivered_payload_elements() -> None:
    """Delivered cost equals the sum of delivered payload element counts."""

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    emitted = [Message("a", "b", {"x": 1.0, "v": np.array([1.0, 2.0])})]

    _, evidence = one_hop_exchange(emitted, graphs)

    assert evidence.delivered_payload_elements == 3.0
    assert evidence.delivered_message_count == 1


def test_receiver_cannot_read_sender_state_mutated_after_emission() -> None:
    """Emitted Message snapshots are immutable; post-emission mutation is invisible."""

    sender_state = {"estimate": [1.0, 2.0]}
    message = Message("a", "b", {"estimate": sender_state["estimate"]})

    # Sender mutates its live state AFTER emitting the snapshot.
    sender_state["estimate"].append(999.0)

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    delivered, _ = one_hop_exchange([message], graphs)

    # The receiver sees the frozen snapshot (1.0, 2.0), not the mutated list.
    assert delivered["b"]["a"]["estimate"] == (1.0, 2.0)


def test_one_hop_rejects_non_message_inputs() -> None:
    """Only immutable Message snapshots may be exchanged."""

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    with pytest.raises(ValueError, match="Message snapshots"):
        one_hop_exchange(["not-a-message"], graphs)


def test_one_hop_returns_immutable_delivery_records() -> None:
    """Delivered events are an immutable tuple of DeliveryEvent records."""

    graphs = GraphBundle(g_int={}, g_comm={"a": ["b"]})
    _, delivery = one_hop_exchange([Message("a", "b", {"x": 1.0, "y": 2.0})], graphs)
    assert isinstance(delivery.events, tuple)
    assert delivery.delivered_message_count == 1
    assert delivery.delivered_payload_elements == 2
    assert delivery.emitted_message_count == 1

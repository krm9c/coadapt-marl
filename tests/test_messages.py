"""Tests for Step 0.4 Message and MessageRouter.

These tests target GATED_METRICS checks S1, S2, S5 and formalism checks F4/F6
for communication locality and oracle separation.
"""

import pytest

from regime_recovery.core.env_base import Message, MessageRouter
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.regimes import Regime


class SecretStr(str):
    """String subclass used to test exact-type message identifiers."""


def test_message_is_immutable_and_non_leaking() -> None:
    """Messages copy/freeze payloads and repr omits payload contents."""

    payload = {"diagnostic": {"local_delay": [1, 2]}}
    message = Message(sender_id="a", receiver_id="b", payload=payload)

    payload["diagnostic"]["local_delay"].append(3)

    assert message.sender_id == "a"
    assert message.receiver_id == "b"
    assert message.payload["diagnostic"]["local_delay"] == (1, 2)
    assert "local_delay" not in repr(message)
    with pytest.raises(AttributeError, match="immutable"):
        message.payload = {"z": "hidden"}


@pytest.mark.parametrize(
    ("sender", "receiver", "payload", "message"),
    [
        ("", "b", {}, "sender_id"),
        ("a", "", {}, "receiver_id"),
        (SecretStr("a"), "b", {}, "sender_id"),
        ("a", SecretStr("b"), {}, "receiver_id"),
        ("a", "b", [], "payload"),
        ("a", "b", {"z": "hidden"}, "forbidden key"),
        ("a", "b", {"carrier": Regime(z="hidden", g_int="i", g_comm="c")}, "forbidden object"),
    ],
)
def test_message_rejects_invalid_or_hidden_inputs(sender: object, receiver: object, payload: object, message: str) -> None:
    """Messages cannot carry hidden state or malformed endpoints."""

    with pytest.raises(ValueError, match=message):
        Message(sender_id=sender, receiver_id=receiver, payload=payload)


def test_router_delivers_only_along_communication_graph() -> None:
    """Delivery follows G_comm, not G_int."""

    graphs = GraphBundle(
        g_int={"a": ["b"]},
        g_comm={"a": ["c"]},
    )
    router = MessageRouter(graphs=graphs, radius=1)
    blocked = Message(sender_id="a", receiver_id="b", payload={"value": 1})
    delivered = Message(sender_id="a", receiver_id="c", payload={"value": 2})

    output = router.deliver([blocked, delivered])

    assert "b" not in output
    assert output["c"] == (delivered,)


def test_router_radius_zero_delivers_no_messages() -> None:
    """Radius 0 equals no communication."""

    graphs = GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["b"]})
    router = MessageRouter(graphs=graphs, radius=0)
    message = Message(sender_id="a", receiver_id="b", payload={"value": 1})

    assert router.deliver([message]) == {}
    assert router.can_deliver("a", "b") is False


def test_router_radius_two_exposes_only_two_hop_communication_neighborhood() -> None:
    """Radius-limited routing reaches exactly allowed G_comm neighborhoods."""

    graphs = GraphBundle(
        g_int={"a": ["d"]},
        g_comm={"a": ["b"], "b": ["c"], "c": ["d"]},
    )
    radius_one = MessageRouter(graphs=graphs, radius=1)
    radius_two = MessageRouter(graphs=graphs, radius=2)

    assert radius_one.can_deliver("a", "b") is True
    assert radius_one.can_deliver("a", "c") is False
    assert radius_two.can_deliver("a", "c") is True
    assert radius_two.can_deliver("a", "d") is False


def test_router_output_is_read_only() -> None:
    """Delivered-message groups cannot be mutated at the receiver map level."""

    graphs = GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["b"]})
    router = MessageRouter(graphs=graphs, radius=1)
    output = router.deliver([Message(sender_id="a", receiver_id="b", payload={"value": 1})])

    with pytest.raises(TypeError):
        output["c"] = ()


@pytest.mark.parametrize(
    ("graphs", "radius", "message"),
    [
        (object(), 1, "GraphBundle"),
        (GraphBundle(g_int={}, g_comm={}), -1, "radius"),
        (GraphBundle(g_int={}, g_comm={}), True, "radius"),
    ],
)
def test_router_rejects_invalid_constructor_inputs(graphs: object, radius: object, message: str) -> None:
    """Router construction is explicit about graph object and radius."""

    with pytest.raises(ValueError, match=message):
        MessageRouter(graphs=graphs, radius=radius)


def test_router_rejects_non_message_items() -> None:
    """Delivery inputs must be Message objects."""

    router = MessageRouter(graphs=GraphBundle(g_int={}, g_comm={}), radius=1)

    with pytest.raises(ValueError, match="Message objects"):
        router.deliver(["not-a-message"])

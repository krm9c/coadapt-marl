"""Tests for Step 0.5 NetworkedGameEnv.

These tests target GATED_METRICS checks S1, S2, S5 and formalism checks F1-F6
for the shared environment boundary.
"""

from typing import Any, Mapping, Sequence

import pytest

from regime_recovery.core.env_base import LocalObservation, Message, NetworkedGameEnv
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.regimes import Regime


class DummyEnv(NetworkedGameEnv):
    """Minimal deterministic subclass for Step 0.5 base-class verification."""

    def step(self, actions: Mapping[str, Any], messages: Sequence[Message] = ()) -> Mapping[str, Any]:
        """Advance one deterministic dummy step using only verified routing."""

        delivered = self.route_messages(messages)
        self._advance_time()
        return {"t": self.t, "actions": tuple(sorted(actions)), "delivered": delivered}

    def evaluate(self, policy: Any, regime: Regime) -> Mapping[str, Any]:
        """Return a minimal deterministic evaluation record for base tests."""

        return {"policy": str(policy), "regime": regime.identifier}


def make_env() -> DummyEnv:
    """Create a reset dummy environment for base-class tests."""

    env = DummyEnv(agent_ids=("a", "b", "c"), communication_radius=1)
    env.reset(
        regime=Regime(z="mode_a", g_int="int_a", g_comm="comm_a"),
        graphs=GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["c"]}),
    )
    return env


def test_reset_stores_regime_internally_without_local_exposure() -> None:
    """Reset accepts verified formal objects and local observations stay non-oracle."""

    env = make_env()
    obs = env.build_local_observation(agent_id="a", features={"local_value": 1}, metadata=env.regime.safe_metadata())

    assert env.regime is not None
    assert env.regime.z == "mode_a"
    assert obs.is_oracle is False
    assert "z" not in obs.metadata
    assert obs.metadata == {"g_int": "int_a", "g_comm": "comm_a"}


def test_local_observation_rejects_hidden_fields_through_base() -> None:
    """The base class delegates non-oracle hidden-field rejection to LocalObservation."""

    env = make_env()

    with pytest.raises(ValueError, match="forbidden key"):
        env.build_local_observation(agent_id="a", features={"z": "mode_a"})


def test_oracle_observation_is_explicitly_labeled() -> None:
    """The oracle path is separate and visibly labeled."""

    env = make_env()
    obs = env.build_oracle_observation(agent_id="a", features={"z": "mode_a"})

    assert isinstance(obs, LocalObservation)
    assert obs.is_oracle is True
    assert obs.features["z"] == "mode_a"


def test_base_routes_messages_only_through_current_comm_graph() -> None:
    """Routing through the base uses G_comm, not G_int."""

    env = make_env()
    blocked = Message(sender_id="a", receiver_id="b", payload={"value": 1})
    delivered = Message(sender_id="a", receiver_id="c", payload={"value": 2})

    routed = env.route_messages([blocked, delivered])

    assert "b" not in routed
    assert routed["c"] == (delivered,)


def test_routed_payloads_can_feed_local_observation_messages() -> None:
    """The base converts delivered Message objects into observation-safe payloads."""

    env = make_env()
    message = Message(sender_id="a", receiver_id="c", payload={"value": 2})
    routed = env.route_messages([message])
    safe_messages = env.routed_payloads_for("c", routed)
    obs = env.build_local_observation(agent_id="c", features={"local_value": 0}, incoming_messages=safe_messages)

    assert obs.messages["a"]["value"] == 2
    assert isinstance(obs, LocalObservation)
    assert obs.is_oracle is False


def test_route_messages_rejects_unknown_sender_or_receiver() -> None:
    """Messages cannot use graph ids outside the environment agent population."""

    env = make_env()
    unknown_sender = Message(sender_id="outside", receiver_id="c", payload={"value": 1})
    unknown_receiver = Message(sender_id="a", receiver_id="outside", payload={"value": 1})

    with pytest.raises(ValueError, match="Unknown agent"):
        env.route_messages([unknown_sender])
    with pytest.raises(ValueError, match="Unknown agent"):
        env.route_messages([unknown_receiver])


def test_routed_payloads_rejects_receiver_mismatch() -> None:
    """The conversion helper validates routed message receiver consistency."""

    env = make_env()
    message = Message(sender_id="a", receiver_id="c", payload={"value": 1})

    with pytest.raises(ValueError, match="receiver mismatch"):
        env.routed_payloads_for("b", {"b": (message,)})


def test_route_messages_requires_reset() -> None:
    """Routing before reset has no G_comm and must fail loudly."""

    env = DummyEnv(agent_ids=("a", "b"), communication_radius=1)
    message = Message(sender_id="a", receiver_id="b", payload={"value": 1})

    with pytest.raises(RuntimeError, match="reset"):
        env.route_messages([message])


def test_step_output_is_deterministic_under_fixed_inputs() -> None:
    """A dummy subclass can run one deterministic step through the base shell."""

    env_1 = make_env()
    env_2 = make_env()
    message = Message(sender_id="a", receiver_id="c", payload={"value": 1})

    result_1 = env_1.step(actions={"b": 0, "a": 1}, messages=[message])
    result_2 = env_2.step(actions={"b": 0, "a": 1}, messages=[message])

    assert result_1["t"] == 1
    assert result_1["actions"] == ("a", "b")
    assert result_1 == result_2


def test_unknown_agent_observation_is_rejected() -> None:
    """The base class cannot construct local observations for unknown agents."""

    env = make_env()

    with pytest.raises(ValueError, match="Unknown agent"):
        env.build_local_observation(agent_id="missing", features={})


@pytest.mark.parametrize(
    ("agent_ids", "radius", "message"),
    [
        ((), 1, "at least one"),
        (("a", "a"), 1, "duplicate"),
        (("",), 1, "agent ids"),
        (("a",), -1, "communication_radius"),
        (("a",), True, "communication_radius"),
    ],
)
def test_constructor_rejects_invalid_inputs(agent_ids: tuple[object, ...], radius: object, message: str) -> None:
    """Base construction validates agents and communication radius."""

    with pytest.raises(ValueError, match=message):
        DummyEnv(agent_ids=agent_ids, communication_radius=radius)


def test_reset_rejects_graph_with_unknown_agent_ids() -> None:
    """G_int/G_comm must be graphs over the environment agent population."""

    env = DummyEnv(agent_ids=("a", "c"), communication_radius=2)
    graphs = GraphBundle(g_int={"a": []}, g_comm={"a": ["ghost"], "ghost": ["c"]})

    with pytest.raises(ValueError, match="unknown agent ids"):
        env.reset(regime=Regime(z="z", g_int="i", g_comm="c"), graphs=graphs)


def test_reset_rejects_invalid_formal_objects() -> None:
    """Reset cannot accept non-Regime or non-GraphBundle objects."""

    env = DummyEnv(agent_ids=("a",), communication_radius=1)

    with pytest.raises(ValueError, match="Regime"):
        env.reset(regime=object(), graphs=GraphBundle(g_int={}, g_comm={}))
    with pytest.raises(ValueError, match="GraphBundle"):
        env.reset(regime=Regime(z="z", g_int="i", g_comm="c"), graphs=object())


def test_base_abstract_methods_raise_without_subclass() -> None:
    """The base class defines the contract but no domain dynamics."""

    env = NetworkedGameEnv(agent_ids=("a",), communication_radius=1)

    with pytest.raises(NotImplementedError):
        env.step(actions={})
    with pytest.raises(NotImplementedError):
        env.evaluate(policy="p", regime=Regime(z="z", g_int="i", g_comm="c"))

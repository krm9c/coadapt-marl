"""Tests for Step 0.3 LocalObservation.

These tests target GATED_METRICS checks S1, S2, S5 and formalism checks F1/F5
for the local information boundary.
"""

import numpy as np
import pytest

from types import SimpleNamespace

from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.regimes import Regime


class SecretStr(str):
    """String subclass used to test rejection of attribute-bearing leaves."""


class SecretInt(int):
    """Integer subclass used to test rejection of attribute-bearing leaves."""


def test_non_oracle_observation_contains_only_local_fields() -> None:
    """A local observation can store local features, messages, and safe metadata."""

    obs = LocalObservation.for_agent(
        agent_id="robot_1",
        features={"own_position": 3.0, "battery": 0.7},
        messages={"robot_0": {"relay_signal": 0.5}},
        metadata={"g_int": "role_graph_a", "g_comm": "line_comm"},
    )

    assert obs.agent_id == "robot_1"
    assert obs.features["own_position"] == 3.0
    assert dict(obs.messages["robot_0"]) == {"relay_signal": 0.5}
    assert obs.metadata == {"g_int": "role_graph_a", "g_comm": "line_comm"}
    assert obs.is_oracle is False


@pytest.mark.parametrize(
    ("field_name", "kwargs"),
    [
        ("features", {"features": {"z": "relay_failure"}}),
        ("features", {"features": {"hidden_mode": "tool_unreliable"}}),
        ("features", {"features": {"global_state": {"all_positions": [1, 2]}}}),
        ("messages", {"features": {}, "messages": {"z": "site_slowdown"}}),
        ("metadata", {"features": {}, "metadata": {"full_graph": {"a": ["b"]}}}),
        ("metadata", {"features": {}, "metadata": {"oracle_metadata": {"z": "slow_site"}}}),
        ("features", {"features": {"local": {"z": "nested_mode"}}}),
        ("metadata", {"features": {}, "metadata": {"safe": {"global_state": {"all": True}}}}),
    ],
)
def test_non_oracle_observation_rejects_hidden_or_global_fields(field_name: str, kwargs: dict[str, object]) -> None:
    """Non-oracle observations must reject direct hidden/global information."""

    with pytest.raises(ValueError, match=field_name):
        LocalObservation.for_agent(agent_id="agent", **kwargs)


@pytest.mark.parametrize(
    "payload",
    [
        Regime(z="hidden_mode", g_int="int_graph", g_comm="comm_graph"),
        GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["b"]}),
    ],
)
def test_non_oracle_observation_rejects_hidden_carrier_objects(payload: object) -> None:
    """Non-oracle observations must not carry Regime or GraphBundle objects."""

    with pytest.raises(ValueError, match="forbidden object"):
        LocalObservation.for_agent(agent_id="agent", features={"carrier": payload})


def test_nested_payloads_are_recursively_copied_and_frozen() -> None:
    """Nested caller mutations cannot alter a non-oracle observation."""

    nested = {"local": {"queue": [1, 2]}}
    obs = LocalObservation.for_agent(agent_id="scheduler", features=nested)

    nested["local"]["queue"].append(3)
    nested["local"]["z"] = "late_hidden_mode"

    assert obs.features["local"]["queue"] == (1, 2)
    assert "z" not in obs.features["local"]
    with pytest.raises(TypeError):
        obs.features["local"]["queue"] = (9,)


@pytest.mark.parametrize(
    "key",
    [
        Regime(z="hidden_mode", g_int="int_graph", g_comm="comm_graph"),
        GraphBundle(g_int={"a": ["b"]}, g_comm={"a": ["b"]}),
        7,
    ],
)
def test_observation_rejects_non_string_mapping_keys(key: object) -> None:
    """Payload keys must be strings so hidden objects cannot be exposed as keys."""

    with pytest.raises(ValueError, match="plain strings"):
        LocalObservation.for_agent(agent_id="agent", features={key: "value"})


@pytest.mark.parametrize(
    "payload",
    [
        bytearray(b"abc"),
        SimpleNamespace(z="hidden"),
        object(),
    ],
)
def test_non_oracle_observation_rejects_mutable_or_object_leaves(payload: object) -> None:
    """Non-oracle leaves are restricted to immutable scalar values."""

    with pytest.raises(ValueError, match="unsupported mutable/object value"):
        LocalObservation.for_agent(agent_id="agent", features={"payload": payload})


@pytest.mark.parametrize("payload", [SecretStr("safe_name"), SecretInt(3)])
def test_non_oracle_observation_rejects_scalar_subclass_leaves(payload: object) -> None:
    """Scalar subclasses can carry attributes, so non-oracle leaves require exact types."""

    with pytest.raises(ValueError, match="unsupported mutable/object value"):
        LocalObservation.for_agent(agent_id="agent", features={"payload": payload})


def test_observation_rejects_string_subclass_mapping_keys() -> None:
    """Mapping keys must be exact strings, not attribute-bearing string subclasses."""

    with pytest.raises(ValueError, match="plain strings"):
        LocalObservation.for_agent(agent_id="agent", features={SecretStr("local"): 1})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"features": 1}, "features"),
        ({"features": {}, "messages": []}, "messages"),
        ({"features": {}, "metadata": []}, "metadata"),
    ],
)
def test_observation_rejects_non_mapping_payload_roots(kwargs: dict[str, object], message: str) -> None:
    """Top-level observation payloads must be mappings."""

    with pytest.raises(ValueError, match=message):
        LocalObservation(agent_id="agent", **kwargs)


def test_agent_id_rejects_string_subclass() -> None:
    """Agent id cannot carry hidden attributes through a string subclass."""

    agent_id = SecretStr("agent")
    agent_id.z = "hidden"

    with pytest.raises(ValueError, match="plain string"):
        LocalObservation.for_agent(agent_id=agent_id, features={})


@pytest.mark.parametrize("payload", [bytearray(b"abc"), SimpleNamespace(z="hidden"), object()])
def test_oracle_observation_rejects_mutable_or_object_leaves(payload: object) -> None:
    """Oracle observations are also immutable snapshots, not mutable aliases."""

    with pytest.raises(ValueError, match="unsupported mutable/object value"):
        LocalObservation.for_oracle(agent_id="oracle", features={"payload": payload})


def test_oracle_observation_explicitly_allows_hidden_fields() -> None:
    """Oracle observations can include hidden information only when labeled oracle."""

    obs = LocalObservation.for_oracle(
        agent_id="oracle_agent",
        features={"z": "tool_unreliable", "global_state": {"success_rate": 0.2}},
        metadata={"full_graph": {"planner": ["tool"]}},
    )

    assert obs.is_oracle is True
    assert obs.features["z"] == "tool_unreliable"
    assert dict(obs.features["global_state"]) == {"success_rate": 0.2}
    assert dict(obs.metadata["full_graph"]) == {"planner": ("tool",)}


def test_observation_copies_inputs_before_wrapping() -> None:
    """Mutating caller-owned dictionaries must not mutate the observation."""

    features = {"local_queue": 2}
    messages = {"neighbor": "ok"}
    metadata = {"g_comm": "comm_a"}
    obs = LocalObservation.for_agent(agent_id="scheduler", features=features, messages=messages, metadata=metadata)

    features["local_queue"] = 99
    messages["neighbor"] = "changed"
    metadata["g_comm"] = "comm_b"

    assert obs.features["local_queue"] == 2
    assert obs.messages["neighbor"] == "ok"
    assert obs.metadata["g_comm"] == "comm_a"


def test_observation_mappings_are_read_only() -> None:
    """Agent code cannot mutate the observation mapping in place."""

    obs = LocalObservation.for_agent(agent_id="planner", features={"local_failure_rate": 0.1})

    with pytest.raises(TypeError):
        obs.features["local_failure_rate"] = 0.9


@pytest.mark.parametrize("attribute", ["features", "messages", "metadata", "is_oracle"])
def test_observation_attributes_are_immutable_after_construction(attribute: str) -> None:
    """Caller code cannot replace validated payloads after construction."""

    obs = LocalObservation.for_agent(agent_id="planner", features={"local_failure_rate": 0.1})

    with pytest.raises(AttributeError, match="immutable"):
        setattr(obs, attribute, {"z": "hidden"})


def test_direct_constructor_rejects_non_bool_oracle_flag() -> None:
    """Oracle access must use an explicit boolean label."""

    with pytest.raises(ValueError, match="is_oracle"):
        LocalObservation(agent_id="agent", features={"z": "hidden"}, is_oracle="yes")


def test_repr_does_not_expose_hidden_or_local_values() -> None:
    """Debug output must not leak feature, message, or metadata contents."""

    obs = LocalObservation.for_oracle(
        agent_id="oracle",
        features={"z": "secret_mode"},
        messages={"neighbor": "secret_message"},
        metadata={"full_graph": "secret_graph"},
    )

    rendered = repr(obs)

    assert "secret_mode" not in rendered
    assert "secret_message" not in rendered
    assert "secret_graph" not in rendered
    assert "num_features=1" in rendered
    assert "is_oracle=True" in rendered


def test_observation_accepts_numpy_arrays_as_immutable_snapshots() -> None:
    """Array payloads are copied and made read-only for tensor agents."""

    array = np.array([1.0, 2.0], dtype=np.float32)
    obs = LocalObservation.for_agent(agent_id="agent", features={"x": array})
    array[0] = 99.0

    assert np.array_equal(obs.features["x"], np.array([1.0, 2.0], dtype=np.float32))
    assert obs.features["x"].flags.writeable is False


def test_observation_rejects_object_dtype_arrays() -> None:
    """Object arrays can carry hidden Python objects and are rejected."""

    with pytest.raises(ValueError, match="object dtype"):
        LocalObservation.for_agent(agent_id="agent", features={"x": np.array([{"z": "hidden"}], dtype=object)})


def test_observation_rejects_empty_agent_id() -> None:
    """An empty agent id breaks local-history attribution."""

    with pytest.raises(ValueError, match="agent_id"):
        LocalObservation.for_agent(agent_id="", features={})

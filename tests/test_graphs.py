"""Tests for Step 0.2 GraphBundle.

These tests target GATED_METRICS checks S1, S2, S5 and formalism checks F1,
F3, and F4 for local graph access.
"""

import pytest

from regime_recovery.core.graphs import GraphBundle


def test_interaction_and_communication_neighbors_are_separate() -> None:
    """G_int and G_comm queries must not collapse into one graph."""

    graphs = GraphBundle.from_adjacency(
        g_int={"robot_a": ["robot_b"], "robot_b": ["robot_a", "robot_c"]},
        g_comm={"robot_a": ["robot_c"], "robot_b": []},
    )

    assert graphs.int_neighbors("robot_a") == ("robot_b",)
    assert graphs.comm_neighbors("robot_a") == ("robot_c",)
    assert graphs.int_neighbors("robot_a") != graphs.comm_neighbors("robot_a")


def test_neighbor_queries_are_deterministic_and_deduplicated() -> None:
    """Local neighborhoods have deterministic order independent of input order."""

    graphs = GraphBundle.from_adjacency(
        g_int={"planner": ["tool", "worker", "tool"]},
        g_comm={"planner": ["worker", "memory", "worker"]},
    )

    assert graphs.int_neighbors("planner") == ("tool", "worker")
    assert graphs.comm_neighbors("planner") == ("memory", "worker")


def test_missing_agent_has_empty_local_neighborhoods() -> None:
    """Unknown agents receive no implicit global graph access."""

    graphs = GraphBundle.from_adjacency(g_int={"a": ["b"]}, g_comm={"a": ["b"]})

    assert graphs.int_neighbors("missing") == ()
    assert graphs.comm_neighbors("missing") == ()


def test_comm_edge_predicate_uses_only_communication_graph() -> None:
    """Message permission must follow G_comm, not G_int."""

    graphs = GraphBundle.from_adjacency(
        g_int={"a": ["b"], "b": ["a"]},
        g_comm={"a": ["c"], "b": ["a"]},
    )

    assert graphs.has_comm_edge("a", "c") is True
    assert graphs.has_comm_edge("a", "b") is False


def test_public_constructor_validates_and_copies_inputs() -> None:
    """Callers cannot bypass validation/freezing by using GraphBundle directly."""

    g_int = {"a": ["b"]}
    g_comm = {"a": ["c"]}
    graphs = GraphBundle(g_int=g_int, g_comm=g_comm)

    g_int["a"].append("leaked")
    g_comm["a"].append("leaked")

    assert graphs.int_neighbors("a") == ("b",)
    assert graphs.comm_neighbors("a") == ("c",)


def test_known_ids_collects_keys_and_neighbors_without_edges() -> None:
    """Environment consistency checks can validate graph ids deterministically."""

    graphs = GraphBundle(g_int={"a": ["b"]}, g_comm={"c": ["d"]})

    assert graphs.known_ids() == ("a", "b", "c", "d")


def test_repr_does_not_expose_graph_contents() -> None:
    """Debug output must not leak full topology."""

    graphs = GraphBundle(g_int={"secret_agent": ["hidden_neighbor"]}, g_comm={"sender": ["receiver"]})

    rendered = repr(graphs)

    assert "secret_agent" not in rendered
    assert "hidden_neighbor" not in rendered
    assert "sender" not in rendered
    assert "receiver" not in rendered
    assert rendered == "GraphBundle(num_int_nodes=1, num_comm_nodes=1)"


@pytest.mark.parametrize(
    ("g_int", "g_comm", "message"),
    [
        ({"": ["b"]}, {"a": ["b"]}, "g_int agent ids"),
        ({"a": [""]}, {"a": ["b"]}, "g_int neighbor ids"),
        ({"a": ["b"]}, {"": ["b"]}, "g_comm agent ids"),
        ({"a": ["b"]}, {"a": [""]}, "g_comm neighbor ids"),
    ],
)
def test_graph_bundle_rejects_empty_identifiers(g_int: dict[str, list[str]], g_comm: dict[str, list[str]], message: str) -> None:
    """Empty graph identifiers are invalid because local access cannot be audited."""

    with pytest.raises(ValueError, match=message):
        GraphBundle.from_adjacency(g_int=g_int, g_comm=g_comm)


@pytest.mark.parametrize("neighbors", ["bcd", b"bcd", bytearray(b"bcd")])
def test_graph_bundle_rejects_str_or_bytes_neighbor_collections(neighbors: object) -> None:
    """A str/bytes neighbor collection would fabricate per-character neighbor ids."""

    with pytest.raises(ValueError, match="must not be a str/bytes"):
        GraphBundle(g_int={"a": neighbors}, g_comm={"a": ["b"]})
    with pytest.raises(ValueError, match="must not be a str/bytes"):
        GraphBundle(g_int={"a": ["b"]}, g_comm={"a": neighbors})

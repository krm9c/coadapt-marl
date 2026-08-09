"""Graph bundle for interaction and communication structure.

This module implements Step 0.2 from PROJECT_EXECUTION_PLAN.md. It keeps the
interaction graph G_int and communication graph G_comm separate and exposes
only local neighbor queries, which prevents non-oracle agents from receiving a
full graph object through the public interface.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping


NeighborMap = Mapping[str, tuple[str, ...]]


class GraphBundle:
    """Separated local views of G_int and G_comm.

    Formal object: this class represents the graph components of
    rho=(z, G_int, G_comm). It deliberately separates interaction/dependency
    neighbors from communication/information neighbors.

    Phase/domain: Phase 0 shared core. Every later domain should use this class
    or a documented extension to prevent accidental collapse of interaction and
    communication structure.

    Hidden-state access: this class stores graph topology, not hidden mode z.
    It should expose graph information to non-oracle agents only through local
    neighbor queries such as ``int_neighbors()`` and ``comm_neighbors()``. Its
    ``repr`` deliberately avoids printing full graph contents.

    Verified dependencies: Step 0.1 Regime passed author/reviewer verification;
    GraphBundle does not call Regime directly but preserves its graph fields.
    """

    __slots__ = ("_g_int", "_g_comm")

    def __init__(
        self,
        g_int: Mapping[str, Iterable[str]],
        g_comm: Mapping[str, Iterable[str]],
    ) -> None:
        """Construct immutable sorted local-neighbor maps.

        Inputs: adjacency mappings for G_int and G_comm keyed by agent id.
        Outputs: initialized GraphBundle with deterministic tuple neighborhoods.
        Side effects: none; input mappings are copied.
        Hidden-state access: none; no hidden mode is accepted or exposed. The
        public constructor enforces the same validation as every construction
        path, so callers cannot bypass freezing or identifier checks.
        """

        object.__setattr__(self, "_g_int", _freeze_adjacency(g_int, "g_int"))
        object.__setattr__(self, "_g_comm", _freeze_adjacency(g_comm, "g_comm"))

    @classmethod
    def from_adjacency(
        cls,
        g_int: Mapping[str, Iterable[str]],
        g_comm: Mapping[str, Iterable[str]],
    ) -> "GraphBundle":
        """Construct a GraphBundle from adjacency mappings.

        Inputs: adjacency mappings for G_int and G_comm keyed by agent id.
        Outputs: a GraphBundle with deterministic tuple-valued neighborhoods.
        Side effects: none; input mappings are copied.
        Hidden-state access: none; no hidden mode is accepted or exposed.
        """

        return cls(g_int=g_int, g_comm=g_comm)

    def __repr__(self) -> str:
        """Return a non-leaking representation.

        Inputs: none.
        Outputs: a summary string without agent ids or edges.
        Side effects: none.
        Hidden-state access: none; avoids exposing full graph topology through
        public debugging output.
        """

        return f"GraphBundle(num_int_nodes={len(self._g_int)}, num_comm_nodes={len(self._g_comm)})"

    def int_neighbors(self, agent_id: str) -> tuple[str, ...]:
        """Return only interaction/dependency neighbors for one agent.

        Inputs: an agent id.
        Outputs: deterministic tuple of local G_int neighbors.
        Side effects: none.
        Hidden-state access: none; this method exposes only the requested
        agent's local interaction neighborhood, not the full graph.
        """

        return self._g_int.get(agent_id, ())

    def comm_neighbors(self, agent_id: str) -> tuple[str, ...]:
        """Return only communication/information neighbors for one agent.

        Inputs: an agent id.
        Outputs: deterministic tuple of local G_comm neighbors.
        Side effects: none.
        Hidden-state access: none; this method exposes only the requested
        agent's local communication neighborhood, not the full graph.
        """

        return self._g_comm.get(agent_id, ())

    def has_comm_edge(self, sender_id: str, receiver_id: str) -> bool:
        """Check whether a one-hop message may pass along G_comm.

        Inputs: sender and receiver agent ids.
        Outputs: True iff receiver is a communication neighbor of sender.
        Side effects: none.
        Hidden-state access: none; this is the Step 0.2 locality predicate that
        Step 0.4 MessageRouter will build on.
        """

        return receiver_id in self.comm_neighbors(sender_id)

    def known_ids(self) -> tuple[str, ...]:
        """Return all ids mentioned by either graph component.

        Inputs: none.
        Outputs: deterministic tuple of node ids appearing as keys or neighbors.
        Side effects: none.
        Hidden-state access: none; this exposes ids only for environment-level
        graph/agent-set consistency checks, not full edge topology.
        """

        ids = set(self._g_int) | set(self._g_comm)
        for neighbors in self._g_int.values():
            ids.update(neighbors)
        for neighbors in self._g_comm.values():
            ids.update(neighbors)
        return tuple(sorted(ids))


def _freeze_adjacency(adjacency: Mapping[str, Iterable[str]], graph_name: str) -> NeighborMap:
    """Copy an adjacency map into deterministic immutable tuples.

    This private helper exists so both graph components enforce the same local
    representation and validation rules without duplicating code.
    """

    frozen: dict[str, tuple[str, ...]] = {}
    for agent_id, neighbors in adjacency.items():
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError(f"{graph_name} agent ids must be non-empty strings.")
        # A str/bytes neighbor collection would silently iterate characters/bytes
        # and fabricate spurious single-character neighbor ids. Reject it so a
        # caller who passes "abc" instead of ["abc"] fails loudly.
        if isinstance(neighbors, (str, bytes, bytearray)):
            raise ValueError(f"{graph_name} neighbor collection for {agent_id} must not be a str/bytes; use a list/tuple of ids.")
        unique_neighbors = tuple(sorted(set(neighbors)))
        for neighbor_id in unique_neighbors:
            if not isinstance(neighbor_id, str) or not neighbor_id:
                raise ValueError(f"{graph_name} neighbor ids must be non-empty strings.")
        frozen[agent_id] = unique_neighbors
    return MappingProxyType(frozen)

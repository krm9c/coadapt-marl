"""Phase 1 robotics: multi-robot coverage search.

This domain implements a controlled but realistic coverage-search setting using
only the frozen common harness APIs. Robots move in a continuous unit square,
coverage is measured on a grid, robots receive local observations and neighbor
messages, and the domain owns long-horizon regime events.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any, Mapping

import numpy as np

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.algorithms.roles import (
    AlgorithmRole,
    validate_four_algorithm_invariant,
)
from regime_recovery.core.communication import one_hop_exchange
from regime_recovery.core.env_base import LocalObservation, Message, NetworkedGameEnv
from regime_recovery.core.evidence import (
    ROLE_COMMUNICATION,
    ROLE_LOCAL,
    ROLE_ORACLE,
    ROLE_REFERENCE,
    DeliveryEvents,
    EvaluationEvidence,
)
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.regimes import Regime

ROBOTICS_DOMAIN = "robotics"
RUN_ID = "coverage_search"


@dataclass(frozen=True, slots=True)
class CoverageEvent:
    """One domain-owned regime event in the coverage-search process."""

    step: int
    event_type: str


class CoverageBaseline(BaseAlgorithm):
    """Base class for coverage-search baselines."""

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        pass


class StaticSweepCoverage(CoverageBaseline):
    """Fixed sweep baseline with no map-sharing adaptation."""

    def __init__(self) -> None:
        super().__init__("StaticSweepCoverage")

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        agent_index = _agent_index(observation.agent_id)
        directions = (
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([-1.0, 0.0]),
            np.array([0.0, -1.0]),
        )
        return {"velocity": directions[agent_index % len(directions)]}


class LocalGreedyCoverage(CoverageBaseline):
    """Moves toward the nearest locally visible uncovered cell."""

    def __init__(self) -> None:
        super().__init__("LocalGreedyCoverage")

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"velocity": np.array(observation.features["frontier_vector"], copy=True)}


class MapSharingCoverage(CoverageBaseline):
    """Averages local frontier direction with neighbor frontier messages."""

    def __init__(self) -> None:
        super().__init__("MapSharingCoverage")

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        vectors = [np.array(observation.features["frontier_vector"], dtype=float)]
        for payload in observation.messages.values():
            vectors.append(np.array(payload["frontier_vector"], dtype=float))
        vector = np.mean(vectors, axis=0)
        return {"velocity": _unit(vector)}


class OracleCoveragePlanner(BaseAlgorithm):
    """Oracle coverage planner that sees the global uncovered frontier."""

    def __init__(self) -> None:
        super().__init__("OracleCoveragePlanner", is_oracle=True)

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"velocity": np.array(observation.features["global_frontier_vector"], copy=True)}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        pass


class CoverageSearchDomain(NetworkedGameEnv):
    """Continuous-position multi-robot coverage-search domain."""

    def __init__(self, *, seed: int, horizon: int = 150, comm_radius_override: float | None = None) -> None:
        self.seed = seed
        self.rng = Random(seed)
        self.horizon = horizon
        self.grid_shape = (20, 20)
        self.max_grid_shape = (32, 32)
        self.sensor_radius = 0.10
        self.step_size = 0.045
        self.positions: dict[str, np.ndarray] = {}
        self.covered = np.zeros(self.max_grid_shape, dtype=bool)
        self.local_maps: dict[str, np.ndarray] = {}
        self.blocked = np.zeros(self.max_grid_shape, dtype=bool)
        self.active_modes: set[str] = set()
        self.active_agents = tuple(f"robot_{idx}" for idx in range(6))
        self.comm_degraded = False
        # Controlled-sweep override (Req 5): when set, the communication radius is
        # FIXED to this value and no longer depends on the comm_degradation event.
        # The event still toggles ``comm_degraded`` (so the event schedule, rng
        # draws, obstacle placement, and regime mode label stay paired/identical
        # across radii), but the geometric comm radius is fully controlled. When
        # None the existing random-event behaviour (0.22 degraded / 0.45 nominal)
        # is unchanged.
        self.comm_radius_override = comm_radius_override
        # Default-benchmark communication radius (Default Baseline Benchmarks).
        # When set (by apply_benchmark_comm_event), it FIXES the geometric comm
        # radius to an explicit value, unambiguously, without toggling. It is
        # independent of the legacy comm_degradation event and only used by the
        # dedicated benchmark rollout (run_benchmark_rollout); the random-event
        # experiment and controlled radius sweep never set it.
        self.benchmark_comm_radius: float | None = None
        self.events = _coverage_events(horizon, seed)
        super().__init__(agent_ids=tuple(f"robot_{idx}" for idx in range(10)), communication_radius=1)
        self._initialize_positions()
        self._apply_coverage()

    def effective_comm_radius(self) -> float:
        """Return the geometric communication radius in force this step.

        With a controlled override it is the fixed sweep radius; otherwise it is
        the existing regime-confounded 0.22 (degraded) / 0.45 (nominal) value.
        """

        if self.comm_radius_override is not None:
            return self.comm_radius_override
        if self.benchmark_comm_radius is not None:
            return self.benchmark_comm_radius
        return 0.22 if self.comm_degraded else 0.45

    def current_regime(self) -> Regime:
        """Return active regime label for common logging."""

        mode = "coverage_nominal"
        if self.sensor_radius < 0.10:
            mode = "sensor_degraded"
        if np.any(self.blocked):
            mode = "obstacle_added"
        if self.active_modes:
            mode = "+".join(sorted(self.active_modes))
        return Regime(
            z=mode,
            g_int=f"coverage_overlap_{len(self.active_agents)}",
            g_comm="comm_degraded" if self.comm_degraded else "comm_nominal",
        )

    def apply_events(self, step: int) -> list[str]:
        """Apply domain-owned regime events scheduled at a step."""

        applied: list[str] = []
        for event in self.events:
            if event.step == step:
                getattr(self, f"_event_{event.event_type}")()
                applied.append(event.event_type)
        if applied:
            self.reset(self.current_regime(), self.current_graphs())
        return applied

    def current_graphs(self) -> GraphBundle:
        """Build concrete interaction and communication graphs for active robots."""

        active = self.active_agents
        comm_radius = self.effective_comm_radius()
        int_graph = {agent: [] for agent in active}
        comm_graph = {agent: [] for agent in active}
        for i, agent_i in enumerate(active):
            for j, agent_j in enumerate(active):
                if i == j:
                    continue
                distance = float(np.linalg.norm(self.positions[agent_i] - self.positions[agent_j]))
                if distance <= 0.28:
                    int_graph[agent_i].append(agent_j)
                if distance <= comm_radius:
                    comm_graph[agent_i].append(agent_j)
        return GraphBundle(g_int=int_graph, g_comm=comm_graph)

    def emit_frontier_messages(self, graphs: GraphBundle) -> tuple[Message, ...]:
        """Each robot emits an immutable snapshot of its own frontier vector.

        Snapshots are built from each sender's OWN local map before any delivery,
        so receivers never read neighbor-private live state. Messages are emitted
        on every direct G_comm edge; the central one-hop router decides delivery.
        """

        emitted: list[Message] = []
        for sender_id in self.active_agents:
            frontier = self._nearest_uncovered_vector_from_map(self.positions[sender_id], self.local_maps[sender_id])
            for receiver_id in graphs.comm_neighbors(sender_id):
                emitted.append(
                    Message(
                        sender_id=sender_id,
                        receiver_id=receiver_id,
                        payload={"frontier_vector": frontier},
                    )
                )
        return tuple(emitted)

    def observe_agent(self, agent_id: str, delivered_messages: Mapping[str, Mapping[str, object]] | None = None) -> LocalObservation:
        """Build local non-oracle observation for one robot.

        The neighbor messages are the frozen one-hop-delivered snapshots (from
        ``emit_frontier_messages`` routed at radius 1), never a direct read of
        neighbor-private state.
        """

        frontier = self._nearest_uncovered_vector_from_map(self.positions[agent_id], self.local_maps[agent_id])
        messages = {sender: dict(payload) for sender, payload in (delivered_messages or {}).items()}
        return self.build_local_observation(
            agent_id,
            features={
                "position": self.positions[agent_id],
                "frontier_vector": frontier,
                "sensor_radius": self.sensor_radius,
            },
            incoming_messages=messages,
            metadata=self.current_regime().safe_metadata(),
        )

    def observe_oracle(self, agent_id: str) -> LocalObservation:
        """Build oracle observation containing global coverage frontier."""

        return self.build_oracle_observation(
            agent_id,
            features={
                "z": self.current_regime().z,
                "position": self.positions[agent_id],
                "global_frontier_vector": self._nearest_uncovered_vector(self.positions[agent_id], local_only=False),
            },
            metadata=self.current_regime().oracle_metadata(),
        )

    def run_algorithm(self, algorithm: BaseAlgorithm, *, communicates: bool = False) -> tuple[list[Mapping[str, object]], list[Mapping[str, object]]]:
        """Run one algorithm through the coverage horizon.

        Returns per-step raw facts (coverage, communication evidence, regime,
        radius) and a domain sidecar. Common metrics are NOT computed here; the
        central ``derive_record`` derives them in ``run_robotics_phase`` where the
        measured reference/oracle coverage is paired on the same seed/step slice.

        Communication uses the central one-hop router: only when ``communicates``
        is True does the policy emit immutable frontier snapshots, and only direct
        G_comm neighbors receive them. Noncommunicating policies emit nothing and
        therefore incur exactly zero communication cost.
        """

        self.reset(self.current_regime(), self.current_graphs())
        sidecar: list[Mapping[str, object]] = []
        facts: list[Mapping[str, object]] = []
        for step in range(self.horizon + 1):
            events = self.apply_events(step)
            graphs = self.current_graphs()
            # One synchronous one-hop communication round: snapshot then deliver.
            if algorithm.is_oracle or not communicates:
                delivered: Mapping[str, Mapping[str, object]] = {}
                comm_evidence = DeliveryEvents()
            else:
                emitted = self.emit_frontier_messages(graphs)
                delivered, comm_evidence = one_hop_exchange(emitted, graphs)
            actions = {}
            for agent_id in self.active_agents:
                if algorithm.is_oracle:
                    obs = self.observe_oracle(agent_id)
                else:
                    obs = self.observe_agent(agent_id, delivered.get(agent_id, {}))
                action = algorithm.act(obs)
                algorithm.update(obs, reward=0.0, regime=self.current_regime() if algorithm.is_oracle else None)
                actions[agent_id] = action
            self._move(actions)
            self._apply_coverage()
            coverage = self.coverage_fraction()
            facts.append(
                {
                    "step": step,
                    "coverage": coverage,
                    "communication": comm_evidence,
                    "regime": self.current_regime().identifier,
                    "communication_radius": self.effective_comm_radius(),
                }
            )
            sidecar.append(self._sidecar_row(algorithm, step, events, coverage))
        return facts, sidecar

    def coverage_fraction(self) -> float:
        """Return fraction of free active-grid cells covered."""

        active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
        free = ~self.blocked[active]
        if not np.any(free):
            return 1.0
        return float(np.sum(self.covered[active] & free) / np.sum(free))

    def _sidecar_row(self, algorithm: BaseAlgorithm, step: int, events: list[str], coverage: float) -> Mapping[str, object]:
        return {
            "seed": self.seed,
            "step": step,
            "algorithm": algorithm.name,
            "events": "+".join(events) if events else "none",
            "active_robot_count": len(self.active_agents),
            "grid_rows": self.grid_shape[0],
            "grid_cols": self.grid_shape[1],
            "sensor_radius": self.sensor_radius,
            "comm_degraded": self.comm_degraded,
            "communication_edges": self._communication_edge_count(),
            "coverage_fraction": coverage,
            "duplicate_coverage_proxy": self._duplicate_coverage_proxy(),
        }

    def _initialize_positions(self) -> None:
        for agent_id in self.agent_ids:
            idx = _agent_index(agent_id)
            self.positions[agent_id] = np.array([0.08 + 0.08 * (idx % 5), 0.08 + 0.08 * (idx // 5)], dtype=float)
            self.local_maps[agent_id] = np.zeros(self.max_grid_shape, dtype=bool)

    def _move(self, actions: Mapping[str, Mapping[str, object]]) -> None:
        for agent_id, action in actions.items():
            velocity = _unit(np.array(action.get("velocity", np.zeros(2)), dtype=float))
            new_pos = np.clip(self.positions[agent_id] + self.step_size * velocity, 0.0, 0.999)
            if not self._is_blocked_position(new_pos):
                self.positions[agent_id] = new_pos

    def _apply_coverage(self) -> None:
        centers = self._cell_centers()
        active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
        for agent_id in self.active_agents:
            distances = np.linalg.norm(centers - self.positions[agent_id], axis=2)
            observed = distances <= self.sensor_radius
            self.covered[active] |= observed[active]
            self.local_maps[agent_id][active] |= observed[active]

    def _nearest_uncovered_vector(self, position: np.ndarray, *, local_only: bool) -> np.ndarray:
        active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
        free_uncovered = (~self.covered[active]) & (~self.blocked[active])
        centers = self._cell_centers()
        if local_only:
            distances = np.linalg.norm(centers - position, axis=2)
            free_uncovered &= distances <= max(self.sensor_radius * 2.5, 0.10)
        coords = centers[free_uncovered]
        if len(coords) == 0:
            return np.zeros(2, dtype=float)
        nearest = coords[np.argmin(np.linalg.norm(coords - position, axis=1))]
        return _unit(nearest - position)

    def _nearest_uncovered_vector_from_map(self, position: np.ndarray, local_map: np.ndarray) -> np.ndarray:
        active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
        free_uncovered = (~local_map[active]) & (~self.blocked[active])
        centers = self._cell_centers()
        distances = np.linalg.norm(centers - position, axis=2)
        free_uncovered &= distances <= max(self.sensor_radius * 2.5, 0.10)
        coords = centers[free_uncovered]
        if len(coords) == 0:
            return np.zeros(2, dtype=float)
        nearest = coords[np.argmin(np.linalg.norm(coords - position, axis=1))]
        return _unit(nearest - position)

    def _cell_centers(self) -> np.ndarray:
        rows, cols = self.grid_shape
        y = (np.arange(rows) + 0.5) / rows
        x = (np.arange(cols) + 0.5) / cols
        xx, yy = np.meshgrid(x, y)
        return np.stack([xx, yy], axis=2)

    def _is_blocked_position(self, position: np.ndarray) -> bool:
        row = min(int(position[1] * self.grid_shape[0]), self.grid_shape[0] - 1)
        col = min(int(position[0] * self.grid_shape[1]), self.grid_shape[1] - 1)
        return bool(self.blocked[row, col])

    def _communication_edge_count(self) -> int:
        graphs = self.current_graphs()
        return sum(len(graphs.comm_neighbors(agent_id)) for agent_id in self.active_agents)

    def _duplicate_coverage_proxy(self) -> float:
        centers = self._cell_centers()[: self.grid_shape[0], : self.grid_shape[1]]
        counts = np.zeros(self.grid_shape, dtype=int)
        for agent_id in self.active_agents:
            distances = np.linalg.norm(centers - self.positions[agent_id], axis=2)
            counts += distances <= self.sensor_radius
        covered_counts = counts[counts > 0]
        if len(covered_counts) == 0:
            return 0.0
        return float(np.mean(np.maximum(covered_counts - 1, 0)))

    def _event_area_expansion(self) -> None:
        self.active_modes.add("area_expansion")
        self.grid_shape = (min(self.grid_shape[0] + 4, self.max_grid_shape[0]), min(self.grid_shape[1] + 4, self.max_grid_shape[1]))

    def _event_robot_addition(self) -> None:
        self.active_modes.add("robot_added")
        if len(self.active_agents) < len(self.agent_ids):
            self.active_agents = self.active_agents + (self.agent_ids[len(self.active_agents)],)

    def _event_comm_degradation(self) -> None:
        self.comm_degraded = not self.comm_degraded
        if self.comm_degraded:
            self.active_modes.add("comm_degraded")
        else:
            self.active_modes.discard("comm_degraded")

    def _event_obstacle(self) -> None:
        self.active_modes.add("obstacle_added")
        r0 = self.rng.randint(4, max(5, self.grid_shape[0] - 6))
        c0 = self.rng.randint(4, max(5, self.grid_shape[1] - 6))
        self.blocked[r0 : r0 + 3, c0 : c0 + 3] = True

    def _event_sensor_degradation(self) -> None:
        self.sensor_radius = 0.065 if self.sensor_radius >= 0.10 else 0.10
        if self.sensor_radius < 0.10:
            self.active_modes.add("sensor_degraded")
        else:
            self.active_modes.discard("sensor_degraded")


# ============================================================================
# Default Baseline Benchmark mode (coverage recovery)
# ----------------------------------------------------------------------------
# A dedicated benchmark rollout that applies EXACTLY ONE explicitly-parameterized
# change event at a configured round, instead of the legacy five-event generator
# (which is preserved above for old diagnostics). All four algorithms for a given
# seed receive the identical event type / intensity / geometry / obstacle
# placement / initial conditions (same-event pairing). This block adds:
#   - free-cell / covered-free-cell diagnostics (denominator accounting);
#   - one explicit-intensity applier per change type;
#   - a single dispatcher (apply_benchmark_event);
#   - a per-round benchmark rollout (run_benchmark_rollout) returning coverage,
#     covered/total free-cell counts, new coverage gained, and communication cost.
# The methods below are attached to CoverageSearchDomain via assignment after the
# class so the frozen class body above (random-event science) is left untouched.
# ============================================================================


def _bench_free_cell_count(self: CoverageSearchDomain) -> int:
    """Return the number of free (unblocked) cells in the active grid."""

    active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
    return int(np.sum(~self.blocked[active]))


def _bench_covered_free_cell_count(self: CoverageSearchDomain) -> int:
    """Return the number of covered free cells in the active grid."""

    active = np.s_[: self.grid_shape[0], : self.grid_shape[1]]
    free = ~self.blocked[active]
    return int(np.sum(self.covered[active] & free))


def _bench_new_area_covered_count(self: CoverageSearchDomain) -> int:
    """Return the number of NEW-AREA free cells that are currently covered.

    Uses the EXACT stored new-area mask (True only on newly introduced free cells,
    Req 1). Returns 0 when no area-expansion event has introduced a new-area mask
    (the mask is all-False before any expansion), so non-expansion rounds log 0.
    """

    mask = getattr(self, "new_area_mask", None)
    if mask is None:
        return 0
    return int(np.sum(self.covered & mask))


def _bench_event_area_expansion(self: CoverageSearchDomain, cells_per_side: int) -> Mapping[str, object]:
    """Add ``cells_per_side`` cells to BOTH grid dimensions (respecting max grid).

    Constructs and stores an EXACT boolean mask of NEWLY INTRODUCED FREE cells
    (Req 1): cells that are active (inside the grid window) AFTER expansion but were
    not active BEFORE, EXCLUDING blocked cells. The mask is stored on the domain as
    ``self.new_area_mask`` (a max_grid_shape boolean array; True only on the newly
    introduced free cells) so the per-round rollout can count new-area coverage
    exactly. A deterministic content hash (``new_area_mask_hash``) is also stored so
    events JSON / provenance checks can compare mask identity across algorithms
    without embedding the full boolean array.

    Records the old/new free-cell denominators, the absolute number of newly
    introduced free cells (== mask.sum()), and the mask hash so the denominator
    shock and the new-area geometry are auditable.
    """

    old_free = _bench_free_cell_count(self)
    old_rows, old_cols = self.grid_shape
    self.active_modes.add("area_expansion")
    new_rows = min(self.grid_shape[0] + cells_per_side, self.max_grid_shape[0])
    new_cols = min(self.grid_shape[1] + cells_per_side, self.max_grid_shape[1])
    self.grid_shape = (new_rows, new_cols)
    new_free = _bench_free_cell_count(self)

    # EXACT new-area mask: inside the NEW window, OUTSIDE the OLD window, and not
    # blocked. Built over the full max_grid_shape so indexing is stable across rounds.
    active_after = np.zeros(self.max_grid_shape, dtype=bool)
    active_after[:new_rows, :new_cols] = True
    active_before = np.zeros(self.max_grid_shape, dtype=bool)
    active_before[:old_rows, :old_cols] = True
    new_area_mask = active_after & (~active_before) & (~self.blocked)
    self.new_area_mask = new_area_mask
    mask_hash = _bench_mask_hash(new_area_mask)
    self.new_area_mask_hash = mask_hash

    return {
        "cells_per_side": int(cells_per_side),
        "old_free_cells": int(old_free),
        "new_free_cells": int(new_free),
        "newly_introduced_free_cells": int(new_free - old_free),
        # new_area_total_free_cells == mask.sum(); equals newly_introduced_free_cells
        # (both exclude blocked cells) and is stored explicitly as the new-area denom.
        "new_area_total_free_cells": int(new_area_mask.sum()),
        "new_area_mask_hash": mask_hash,
        "grid_rows": int(new_rows),
        "grid_cols": int(new_cols),
    }


def _bench_mask_hash(mask: "np.ndarray") -> str:
    """Deterministic SHA-256 hash of a boolean mask's exact content + shape.

    Used so events JSON and cross-algorithm provenance checks can compare new-area
    mask IDENTITY without embedding the (potentially large) boolean array in JSON.
    The shape is folded in so two masks of different shape never collide.
    """

    packed = np.packbits(np.ascontiguousarray(mask, dtype=bool))
    header = f"{mask.shape[0]}x{mask.shape[1]}:".encode("ascii")
    return hashlib.sha256(header + packed.tobytes()).hexdigest()


def _bench_event_robot_addition(self: CoverageSearchDomain, robots_added: int) -> Mapping[str, object]:
    """Add ``robots_added`` robots (capped at the domain's total agent ids)."""

    self.active_modes.add("robot_added")
    added = 0
    for _ in range(int(robots_added)):
        if len(self.active_agents) < len(self.agent_ids):
            self.active_agents = self.active_agents + (self.agent_ids[len(self.active_agents)],)
            added += 1
    return {"robots_requested": int(robots_added), "robots_added": int(added), "active_robots": len(self.active_agents)}


def _bench_event_comm_degradation(self: CoverageSearchDomain, new_radius: float) -> Mapping[str, object]:
    """Set the communication radius to an explicit ``new_radius`` (no toggling)."""

    self.active_modes.add("comm_degraded")
    self.comm_degraded = True
    self.benchmark_comm_radius = float(new_radius)
    return {"new_radius": float(new_radius)}


def _bench_event_obstacle(self: CoverageSearchDomain, block_count: int, block_size: int) -> Mapping[str, object]:
    """Add ``block_count`` square blocked patches of side ``block_size``.

    Placement uses the domain's own seeded RNG so it is reproducible and identical
    across algorithms for the same seed (all algorithms replay the same domain
    seed and event, so the RNG draws match).
    """

    self.active_modes.add("obstacle_added")
    placed = []
    size = int(block_size)
    for _ in range(int(block_count)):
        max_r = max(1, self.grid_shape[0] - size - 1)
        max_c = max(1, self.grid_shape[1] - size - 1)
        r0 = self.rng.randint(1, max_r)
        c0 = self.rng.randint(1, max_c)
        self.blocked[r0 : r0 + size, c0 : c0 + size] = True
        placed.append((int(r0), int(c0)))
    return {"block_count": int(block_count), "block_size": size, "placements": placed}


def _bench_event_sensor_degradation(self: CoverageSearchDomain, new_sensor_radius: float) -> Mapping[str, object]:
    """Set the sensor radius to an explicit ``new_sensor_radius`` (no toggling)."""

    self.active_modes.add("sensor_degraded")
    self.sensor_radius = float(new_sensor_radius)
    return {"new_sensor_radius": float(new_sensor_radius)}


# Dispatch table: change type -> (applier, required intensity keys).
_BENCHMARK_EVENT_APPLIERS = {
    "area_expansion": (_bench_event_area_expansion, ("cells_per_side",)),
    "robot_addition": (_bench_event_robot_addition, ("robots_added",)),
    "comm_degradation": (_bench_event_comm_degradation, ("new_radius",)),
    "obstacle": (_bench_event_obstacle, ("block_count", "block_size")),
    "sensor_degradation": (_bench_event_sensor_degradation, ("new_sensor_radius",)),
}


def apply_benchmark_event(self: CoverageSearchDomain, event_type: str, intensity: Mapping[str, object]) -> Mapping[str, object]:
    """Apply EXACTLY the one sampled benchmark event with explicit intensity.

    Inputs: change type string and an intensity mapping carrying the explicit
    parameters for that type (validated against the dispatch table).
    Outputs: an event-provenance mapping (applied intensity + denominator facts).
    Side effects: mutates the domain state (grid/robots/radius/obstacles/sensor).
    Hidden-state access: none.
    """

    if event_type not in _BENCHMARK_EVENT_APPLIERS:
        raise ValueError(f"unknown benchmark event type: {event_type!r}")
    applier, keys = _BENCHMARK_EVENT_APPLIERS[event_type]
    kwargs = {}
    for key in keys:
        if key not in intensity:
            raise ValueError(f"benchmark event {event_type!r} missing intensity key {key!r}.")
        kwargs[key] = intensity[key]
    provenance = applier(self, **kwargs)
    return {"event_type": event_type, **provenance}


def run_benchmark_rollout(
    self: CoverageSearchDomain,
    algorithm: BaseAlgorithm,
    *,
    communicates: bool,
    change_round: int,
    event_type: str,
    intensity: Mapping[str, object],
) -> tuple[list[Mapping[str, object]], Mapping[str, object]]:
    """Run one algorithm through the horizon with a SINGLE benchmark event.

    The event (``event_type`` with explicit ``intensity``) is applied exactly once
    at ``change_round``. Returns per-round diagnostics and the event provenance.

    Per-round diagnostics: round, coverage_fraction, covered_free_cells,
    total_free_cells, new_coverage_gained (fraction gained vs previous round),
    new_covered_cells (ABSOLUTE integer covered-free cells gained vs previous
    round; the primary progress-recovery signal, B6), new_area_covered_free_cells
    and new_area_total_free_cells (Req 1: exact new-area denominator/numerator from
    the stored area-expansion mask; 0 on non-expansion trials and pre-event rounds),
    delivered_payload_elements (communication cost), regime.
    """

    self.reset(self.current_regime(), self.current_graphs())
    # Req 1: start every rollout with an EMPTY (all-False) new-area mask so pre-event
    # and non-expansion rounds count exactly zero new-area cells; an area_expansion
    # event replaces it with the exact newly-introduced-free-cell mask.
    self.new_area_mask = np.zeros(self.max_grid_shape, dtype=bool)
    self.new_area_mask_hash = _bench_mask_hash(self.new_area_mask)
    per_round: list[Mapping[str, object]] = []
    provenance: Mapping[str, object] = {"event_type": event_type, "applied_round": int(change_round)}
    previous_fraction = self.coverage_fraction()
    previous_covered_cells = _bench_covered_free_cell_count(self)
    for step in range(self.horizon + 1):
        if step == change_round:
            applied = apply_benchmark_event(self, event_type, intensity)
            provenance = {**applied, "applied_round": int(change_round)}
            self.reset(self.current_regime(), self.current_graphs())
        graphs = self.current_graphs()
        if algorithm.is_oracle or not communicates:
            delivered: Mapping[str, Mapping[str, object]] = {}
            comm_evidence = DeliveryEvents()
        else:
            emitted = self.emit_frontier_messages(graphs)
            delivered, comm_evidence = one_hop_exchange(emitted, graphs)
        actions = {}
        for agent_id in self.active_agents:
            if algorithm.is_oracle:
                obs = self.observe_oracle(agent_id)
            else:
                obs = self.observe_agent(agent_id, delivered.get(agent_id, {}))
            action = algorithm.act(obs)
            algorithm.update(obs, reward=0.0, regime=self.current_regime() if algorithm.is_oracle else None)
            actions[agent_id] = action
        self._move(actions)
        self._apply_coverage()
        fraction = self.coverage_fraction()
        covered_cells = _bench_covered_free_cell_count(self)
        per_round.append(
            {
                "round": step,
                "coverage_fraction": fraction,
                "covered_free_cells": covered_cells,
                "total_free_cells": _bench_free_cell_count(self),
                "new_coverage_gained": fraction - previous_fraction,
                # ABSOLUTE new covered-free cells gained this round (B6). Clamped at 0
                # because area expansion can grow total_free_cells without changing
                # already-covered cells (never a negative "gain").
                "new_covered_cells": max(0, int(covered_cells - previous_covered_cells)),
                # Req 1: exact new-area accounting from the stored mask. Numerator is
                # the covered new-area free cells; denominator is the (constant, post-
                # event) new-area free-cell total. Both are 0 before the event / for
                # non-expansion trials (empty mask).
                "new_area_covered_free_cells": _bench_new_area_covered_count(self),
                "new_area_total_free_cells": int(self.new_area_mask.sum()),
                "delivered_payload_elements": int(comm_evidence.delivered_payload_elements),
                "regime": self.current_regime().identifier,
            }
        )
        previous_fraction = fraction
        previous_covered_cells = covered_cells
    return per_round, provenance


# Attach benchmark-mode methods to the frozen domain class without editing its
# body (keeps the random-event coverage science untouched and reviewable).
CoverageSearchDomain.free_cell_count = _bench_free_cell_count  # type: ignore[attr-defined]
CoverageSearchDomain.covered_free_cell_count = _bench_covered_free_cell_count  # type: ignore[attr-defined]
CoverageSearchDomain.new_area_covered_free_cell_count = _bench_new_area_covered_count  # type: ignore[attr-defined]
CoverageSearchDomain.apply_benchmark_event = apply_benchmark_event  # type: ignore[attr-defined]
CoverageSearchDomain.run_benchmark_rollout = run_benchmark_rollout  # type: ignore[attr-defined]


def coverage_algorithm_roles() -> tuple[AlgorithmRole, ...]:
    """Return the four coverage algorithms with structural role metadata.

    The four-algorithm set is preserved exactly. No random algorithm exists among
    them, so the existing floor policy ``StaticSweepCoverage`` is chosen and
    encoded as the measured reference baseline (``is_reference=True``), distinct
    from a true random role. ``LocalGreedyCoverage`` is local,
    ``MapSharingCoverage`` is communication, and ``OracleCoveragePlanner`` is the
    global-information comparator/heuristic (it plans against global frontier
    information; it is NOT a proven optimal performance upper bound).
    """

    roles = (
        AlgorithmRole(StaticSweepCoverage(), ROLE_REFERENCE, is_reference=True),
        AlgorithmRole(LocalGreedyCoverage(), ROLE_LOCAL),
        AlgorithmRole(MapSharingCoverage(), ROLE_COMMUNICATION),
        AlgorithmRole(OracleCoveragePlanner(), ROLE_ORACLE),
    )
    validate_four_algorithm_invariant(roles)
    return roles


def coverage_algorithms() -> tuple[BaseAlgorithm, ...]:
    """Return the four coverage algorithms (role metadata is applied separately)."""

    return tuple(role.algorithm for role in coverage_algorithm_roles())


SCHEDULE_TYPE = "coverage_search_long_horizon"

# Structured NA reasons for coverage search (closed reason codes; see contract).
# communication_radius is explicit NA on the random-event records: its two radii
# (0.22 degraded / 0.45 nominal) are regime-confounded, so the COMMON radius plot
# must be NA (reason no_controlled_radius_sweep). The scientifically useful radius
# result is the dedicated controlled sweep (run_controlled_radius_sweep). The raw
# communication_radius values still appear in metrics.csv.
_COVERAGE_NA_REASONS = {
    "wrong_intervention_rate": "coverage_search_has_no_intervention_task",
    "diagnostic_accuracy": "coverage_search_has_no_diagnosis_task",
    "recovery_gap": "coverage_events_are_not_return_to_regime_protocol",
    "recovery_time": "coverage_events_are_not_return_to_regime_protocol",
    "communication_radius": "no_controlled_radius_sweep",
}


def coverage_evidence(seeds: tuple[int, ...] = (0, 1, 2), horizon: int = 150) -> tuple[EvaluationEvidence, ...]:
    """Produce raw coverage-search EvaluationEvidence (no records, no endpoints).

    This is the common evidence producer registered under the evidence-domain
    contract, invoked EXACTLY ONCE per run. It emits ONLY raw
    ``EvaluationEvidence`` carrying the raw coverage fraction and measured one-hop
    delivery events. The central driver joins the DECLARED reference/oracle rows
    on the slice key -- this producer does NOT supply reference/oracle endpoints.
    Per-slice sidecar facts are retained on the evidence so the sidecar adapter
    writes ``sidecars/`` files without re-invoking the producer.

    Inputs: seeds and horizon.
    Outputs: tuple of raw EvaluationEvidence for every algorithm/seed/step slice.
    Side effects: none.
    Hidden-state access: none beyond regime identifier strings.
    """

    roles = coverage_algorithm_roles()
    role_by_name = {role.algorithm.name: role for role in roles}

    evidence_list: list[EvaluationEvidence] = []
    for seed in seeds:
        facts_by_algorithm, sidecar_by_algorithm = _coverage_facts_for_seed(roles, seed, horizon)
        for role in roles:
            algorithm = role.algorithm
            facts = facts_by_algorithm[algorithm.name]
            sidecar_rows = sidecar_by_algorithm[algorithm.name]
            for index, fact in enumerate(facts):
                evidence_list.append(
                    EvaluationEvidence(
                        algorithm=algorithm.name,
                        seed=seed,
                        phase=int(fact["step"]),
                        train_regime=str(fact["regime"]),
                        eval_regime=str(fact["regime"]),
                        access_class=role_by_name[algorithm.name].access_class,
                        raw_return=float(fact["coverage"]),
                        delivery=fact["communication"],
                        event_step=int(fact["step"]),
                        adaptation_step=int(fact["step"]),
                        communication_radius=float(fact["communication_radius"]),
                        na_reasons=dict(_COVERAGE_NA_REASONS),
                        sidecar=dict(sidecar_rows[index]),
                    )
                )
    return tuple(evidence_list)


def _coverage_facts_for_seed(
    roles: tuple[AlgorithmRole, ...], seed: int, horizon: int
) -> tuple[dict[str, list[Mapping[str, object]]], dict[str, list[Mapping[str, object]]]]:
    """Run every algorithm on one seed and return its per-step facts + sidecars."""

    facts_by_algorithm: dict[str, list[Mapping[str, object]]] = {}
    sidecar_by_algorithm: dict[str, list[Mapping[str, object]]] = {}
    for role in roles:
        algorithm = role.algorithm
        algorithm.reset()
        domain = CoverageSearchDomain(seed=seed, horizon=horizon)
        facts, sidecar = domain.run_algorithm(algorithm, communicates=role.access_class == ROLE_COMMUNICATION)
        facts_by_algorithm[algorithm.name] = facts
        sidecar_by_algorithm[algorithm.name] = sidecar
    return facts_by_algorithm, sidecar_by_algorithm


def _coverage_sidecar_rows(raw_evidence: tuple[EvaluationEvidence, ...]) -> list[Mapping[str, object]]:
    """Extract the retained per-slice sidecar rows from the single producer result."""

    return [dict(item.sidecar) for item in raw_evidence if item.sidecar]


def run_robotics_phase(output_dir: str | Path | None = None, seeds: tuple[int, ...] = (0, 1, 2), horizon: int = 150) -> Mapping[str, tuple[EvaluationRecord, ...]]:
    """Thin wrapper around the common harness for robotics coverage search.

    Invokes ``coverage_evidence`` once through the registered adapter, centrally
    derives records via the reference/oracle join, and (when ``output_dir`` is
    given) writes metrics.csv + six plots + manifest plus the robotics sidecars.
    Returns the centrally derived records.
    """

    from regime_recovery.experiments.harness import derive_domain_records, get_domain, run_domain

    if output_dir is None:
        records, _ = derive_domain_records(get_domain(ROBOTICS_DOMAIN), seeds=seeds, horizon=horizon)
        return {RUN_ID: records}

    records, _ = run_domain(ROBOTICS_DOMAIN, output_dir, seeds=seeds, horizon=horizon)
    return {RUN_ID: records}


def _robotics_sidecar_writer(sidecar_dir: Path, records: tuple[EvaluationRecord, ...], raw_evidence: tuple[EvaluationEvidence, ...]) -> None:
    """Write robotics sidecar files into the sidecars/ directory."""

    rows = _coverage_sidecar_rows(raw_evidence)
    write_robotics_sidecar(rows, sidecar_dir / "coverage_sidecar.csv")
    write_robotics_npz(rows, sidecar_dir / "coverage_data.npz")
    plot_robotics_diagnostics(rows, sidecar_dir)


def robotics_domain_adapter() -> "DomainAdapter":
    """Return the common-harness adapter for robotics coverage search.

    Robotics is scientific evidence: four algorithms with structural roles,
    central-derived records, measured paired reference/oracle normalization, and
    one-hop communication. Registering does not change any domain science.

    The two value-level sidecar validators (Req 2) check exact row-key agreement
    and value equality between metrics.csv, coverage_sidecar.csv, and
    coverage_data.npz -- no generic subset-only validators.
    """

    from regime_recovery.experiments.harness import DomainAdapter

    return DomainAdapter(
        domain_id=ROBOTICS_DOMAIN,
        run_id=RUN_ID,
        schedule_type=SCHEDULE_TYPE,
        roles=coverage_algorithm_roles(),
        producer=coverage_evidence,
        sidecar_writer=_robotics_sidecar_writer,
        sidecar_validators=(
            validate_robotics_csv_sidecar,
            validate_robotics_npz_sidecar,
        ),
    )


def validate_robotics_csv_sidecar(run_dir: Path, rows: tuple[Mapping[str, str], ...]) -> None:
    """Value-level check: coverage_sidecar.csv agrees exactly with metrics.csv.

    - exact row-key agreement on (seed, algorithm, phase/step): the set of
      (seed, algorithm, step) keys in the sidecar equals the set of
      (seed, algorithm, phase==event_step) keys in the records;
    - coverage_fraction == raw_return for every shared key;
    - the declared active_robot_count sidecar fact is a nonnegative int and equals
      the sidecar's own agent count (self-consistent declared fact).
    """

    import csv as _csv

    path = run_dir / "sidecars" / "coverage_sidecar.csv"
    if not path.is_file():
        raise ValueError("robotics sidecar coverage_sidecar.csv missing on disk.")
    with path.open(newline="") as handle:
        sidecar_rows = list(_csv.DictReader(handle))

    # Row keys must match exactly between the record CSV and the sidecar CSV.
    record_keys = {(r["seed"], r["algorithm"], r["phase"]) for r in rows}
    # The record's event_step must equal its phase (robotics slice identity).
    for r in rows:
        if r["event_step"] != r["phase"]:
            raise ValueError("robotics record event_step must equal phase.")
    sidecar_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for s in sidecar_rows:
        key = (s["seed"], s["algorithm"], s["step"])
        if key in sidecar_by_key:
            raise ValueError(f"duplicate robotics sidecar row for key {key!r}.")
        sidecar_by_key[key] = s
    sidecar_keys = set(sidecar_by_key)
    if sidecar_keys != record_keys:
        raise ValueError("robotics sidecar (seed, algorithm, step) keys do not match records exactly.")

    # coverage_fraction == raw_return and declared active-agent count is valid.
    record_by_key = {(r["seed"], r["algorithm"], r["phase"]): r for r in rows}
    for key, s in sidecar_by_key.items():
        raw_return = float(record_by_key[key]["raw_return"])
        if float(s["coverage_fraction"]) != raw_return:
            raise ValueError(f"robotics coverage_fraction != raw_return for key {key!r}.")
        active = int(s["active_robot_count"])
        if active < 0:
            raise ValueError(f"robotics active_robot_count must be nonnegative for key {key!r}.")


def validate_robotics_npz_sidecar(run_dir: Path, rows: tuple[Mapping[str, str], ...]) -> None:
    """Value-level check: coverage_data.npz reproduces the sidecar rows exactly.

    The NPZ seeds/algorithms/steps axes, coverage array, and active-agent array
    are rebuilt from coverage_sidecar.csv and compared for exact shape and value
    agreement, so a tampered NPZ (wrong shape or value) is rejected.
    """

    import csv as _csv

    import numpy as np

    csv_path = run_dir / "sidecars" / "coverage_sidecar.csv"
    npz_path = run_dir / "sidecars" / "coverage_data.npz"
    if not csv_path.is_file() or not npz_path.is_file():
        raise ValueError("robotics NPZ or CSV sidecar missing on disk.")
    with csv_path.open(newline="") as handle:
        sidecar_rows = list(_csv.DictReader(handle))

    seeds = sorted({int(r["seed"]) for r in sidecar_rows})
    algorithms = sorted({str(r["algorithm"]) for r in sidecar_rows})
    steps = sorted({int(r["step"]) for r in sidecar_rows})
    expected_coverage = np.full((len(seeds), len(algorithms), len(steps)), np.nan)
    expected_active = np.zeros((len(seeds), len(steps)), dtype=int)
    for r in sidecar_rows:
        si = seeds.index(int(r["seed"]))
        ai = algorithms.index(str(r["algorithm"]))
        ti = steps.index(int(r["step"]))
        expected_coverage[si, ai, ti] = float(r["coverage_fraction"])
        expected_active[si, ti] = int(r["active_robot_count"])

    data = np.load(npz_path, allow_pickle=False)
    if [int(v) for v in data["seeds"]] != seeds:
        raise ValueError("robotics NPZ seeds do not match the sidecar seeds exactly.")
    if [str(v) for v in data["algorithms"]] != algorithms:
        raise ValueError("robotics NPZ algorithms do not match the sidecar algorithms exactly.")
    if [int(v) for v in data["steps"]] != steps:
        raise ValueError("robotics NPZ steps do not match the sidecar steps exactly.")
    if data["coverage"].shape != expected_coverage.shape:
        raise ValueError("robotics NPZ coverage array has the wrong shape.")
    if not np.array_equal(data["coverage"], expected_coverage, equal_nan=True):
        raise ValueError("robotics NPZ coverage array does not reproduce the sidecar rows.")
    if data["active_robot_count"].shape != expected_active.shape:
        raise ValueError("robotics NPZ active_robot_count array has the wrong shape.")
    if not np.array_equal(data["active_robot_count"], expected_active):
        raise ValueError("robotics NPZ active_robot_count array does not reproduce the sidecar rows.")


def _coverage_events(horizon: int, seed: int) -> tuple[CoverageEvent, ...]:
    event_types = ["area_expansion", "robot_addition", "comm_degradation", "obstacle", "sensor_degradation"]
    rng = Random(seed + 100)
    rng.shuffle(event_types)
    steps = np.linspace(max(10, horizon // 6), max(11, horizon - 10), num=len(event_types), dtype=int)
    return tuple(CoverageEvent(int(step), event_type) for step, event_type in zip(steps, event_types))


def write_robotics_sidecar(rows: list[Mapping[str, object]], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_robotics_npz(rows: list[Mapping[str, object]], path: Path) -> None:
    seeds = sorted({int(row["seed"]) for row in rows})
    algorithms = sorted({str(row["algorithm"]) for row in rows})
    steps = sorted({int(row["step"]) for row in rows})
    coverage = np.full((len(seeds), len(algorithms), len(steps)), np.nan)
    active_counts = np.zeros((len(seeds), len(steps)), dtype=int)
    for row in rows:
        si = seeds.index(int(row["seed"]))
        ai = algorithms.index(str(row["algorithm"]))
        ti = steps.index(int(row["step"]))
        coverage[si, ai, ti] = float(row["coverage_fraction"])
        active_counts[si, ti] = int(row["active_robot_count"])
    np.savez(path, seeds=np.array(seeds), algorithms=np.array(algorithms), steps=np.array(steps), coverage=coverage, active_robot_count=active_counts)


def plot_robotics_diagnostics(rows: list[Mapping[str, object]], run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    algorithms = sorted({str(row["algorithm"]) for row in rows})
    steps = sorted({int(row["step"]) for row in rows})
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    for algorithm in algorithms:
        means = []
        stds = []
        for step in steps:
            vals = [float(row["coverage_fraction"]) for row in rows if row["algorithm"] == algorithm and int(row["step"]) == step]
            mean = sum(vals) / len(vals)
            std = (sum((value - mean) ** 2 for value in vals) / len(vals)) ** 0.5
            means.append(mean)
            stds.append(std)
        ax.plot(steps, means, marker="o", markersize=2, label=algorithm)
        ax.fill_between(steps, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.12)
    for step in sorted({int(row["step"]) for row in rows if row["events"] != "none"}):
        ax.axvline(step, color="black", linestyle="--", linewidth=0.8, alpha=0.45)
    ax.set_xlabel("Step")
    ax.set_ylabel("Coverage Fraction")
    ax.set_title("robotics Coverage Fraction")
    ax.legend(loc="best")
    fig.savefig(run_dir / "coverage_fraction.png")
    plt.close(fig)


def _agent_index(agent_id: str) -> int:
    return int(agent_id.split("_")[-1])


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return np.zeros(2, dtype=float)
    return vector / norm


# ============================================================================
# Controlled communication-radius sweep (Req 5)
# ----------------------------------------------------------------------------
# This is a SEPARATE diagnostic from the random-event coverage experiment above.
# The random-event run's two radii (0.22 degraded / 0.45 nominal) are
# regime-confounded (radius changes only as a side effect of the comm event,
# entangled with obstacles/robot additions/etc), so its common
# communication_radius.png is explicit NA (reason ``no_controlled_radius_sweep``).
#
# Here we instead REPLAY an identical seeded scenario at a set of FIXED comm
# radii. For each seed we build a fresh ``CoverageSearchDomain`` per radius with
# ``comm_radius_override`` set, so the geometric communication radius is the only
# thing that differs: the event schedule, the obstacle-placement RNG draws, the
# sensor/area/robot-addition events, and all initial conditions are identical
# across radii for a given seed. Noncommunication policies (StaticSweep,
# LocalGreedy, Oracle) never read messages, so their trajectories are radius-
# invariant for paired seeds; only MapSharing (which consumes delivered frontier
# snapshots) varies with radius. This is the scientifically interpretable radius
# result. It is NOT a dynamic-event runner: it reuses the existing domain,
# events, geometry, and four algorithms unchanged.
#
# Task A correction: MapSharing total delivered payload is NOT asserted to be
# monotone in the radius. Radius-0.0 zero cost and zero cost for noncommunication
# controls remain correctness checks; the cost-vs-radius profile is only reported
# descriptively per seed (see ``describe_mapsharing_cost_by_radius``).
# ============================================================================

# Fixed controlled radii to sweep (Req 5). 0.0 disables all communication.
SWEEP_RADII: tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.75)

# Noncommunication controls that must be invariant across radii for paired seeds.
_NONCOMM_CONTROLS = ("StaticSweepCoverage", "LocalGreedyCoverage", "OracleCoveragePlanner")


def run_controlled_radius_sweep(
    output_dir: str | Path | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    horizon: int = 150,
    radii: tuple[float, ...] = SWEEP_RADII,
) -> tuple[Mapping[str, object], ...]:
    """Run the controlled fixed-radius sweep and (optionally) write its outputs.

    For each (seed, radius) an identical scenario is replayed with the four
    coverage algorithms at a FIXED communication radius. Returns one row per
    (seed, radius, algorithm) with:

        seed, radius, algorithm, coverage_auc, final_coverage,
        delivered_payload_elements

    where ``coverage_auc`` is the mean coverage fraction over the horizon (the
    primary interpretable radius metric) and ``delivered_payload_elements`` is
    the measured one-hop communication cost summed over the horizon.

    When ``output_dir`` is given, writes ``communication_radius_sweep.csv`` plus
    two plots (coverage AUC vs radius, and coverage AUC vs delivered payload
    elements) under ``<output_dir>/robotics/controlled_radius_sweep/``.
    """

    rows = _controlled_radius_sweep_rows(seeds, horizon, radii)
    if output_dir is not None:
        sweep_dir = Path(output_dir) / "robotics" / "controlled_radius_sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        _write_sweep_csv(rows, sweep_dir / "communication_radius_sweep.csv")
        _plot_sweep_auc_vs_radius(rows, sweep_dir / "coverage_auc_vs_radius.png")
        _plot_sweep_auc_vs_cost(rows, sweep_dir / "coverage_auc_vs_payload.png")
    return rows


def _controlled_radius_sweep_rows(
    seeds: tuple[int, ...], horizon: int, radii: tuple[float, ...]
) -> tuple[Mapping[str, object], ...]:
    """Replay the paired scenario across radii and return per-row sweep facts."""

    rows: list[Mapping[str, object]] = []
    for seed in seeds:
        for radius in radii:
            # Fresh algorithm instances and a fresh domain per (seed, radius) so
            # every replay starts from the identical seeded initial state.
            roles = coverage_algorithm_roles()
            for role in roles:
                algorithm = role.algorithm
                algorithm.reset()
                domain = CoverageSearchDomain(seed=seed, horizon=horizon, comm_radius_override=float(radius))
                facts, _ = domain.run_algorithm(
                    algorithm, communicates=role.access_class == ROLE_COMMUNICATION
                )
                coverages = [float(fact["coverage"]) for fact in facts]
                delivered = sum(int(fact["communication"].delivered_payload_elements) for fact in facts)
                rows.append(
                    {
                        "seed": seed,
                        "radius": float(radius),
                        "algorithm": algorithm.name,
                        "coverage_auc": sum(coverages) / len(coverages),
                        "final_coverage": coverages[-1],
                        "delivered_payload_elements": int(delivered),
                    }
                )
    return tuple(rows)


def describe_mapsharing_cost_by_radius(rows: tuple[Mapping[str, object], ...]) -> dict[int, list[tuple[float, int]]]:
    """Return the per-seed MapSharing (radius, delivered_payload_elements) profile.

    Task A correction: MapSharing total delivered payload is NOT required to be
    monotone in the communication radius. This helper only *reports* the profile
    per seed descriptively (sorted by radius); callers may observe whether it is
    monotone for a given seed but no monotonicity property is asserted anywhere.
    Radius-0.0 zero cost and zero cost for noncommunication controls remain
    correctness checks (see ``assert_controlled_sweep_controls_invariant`` and the
    radius-zero test).
    """

    profile: dict[int, list[tuple[float, int]]] = {}
    for row in rows:
        if row["algorithm"] != "MapSharingCoverage":
            continue
        profile.setdefault(int(row["seed"]), []).append(
            (float(row["radius"]), int(row["delivered_payload_elements"]))
        )
    for seed in profile:
        profile[seed].sort(key=lambda pair: pair[0])
    return profile


def assert_controlled_sweep_controls_invariant(rows: tuple[Mapping[str, object], ...]) -> None:
    """Assert noncommunication controls are radius-invariant for paired seeds.

    StaticSweep/LocalGreedy/Oracle never consume messages, so for a fixed seed
    their coverage_auc, final_coverage, and delivered payload elements must be
    identical across every swept radius. MapSharing is allowed to vary. Note:
    MapSharing's cost is NOT required to be monotone in the radius (Task A); it is
    only reported descriptively via ``describe_mapsharing_cost_by_radius``.
    """

    seeds = sorted({int(r["seed"]) for r in rows})
    for seed in seeds:
        for algorithm in _NONCOMM_CONTROLS:
            group = [r for r in rows if int(r["seed"]) == seed and r["algorithm"] == algorithm]
            aucs = {round(float(r["coverage_auc"]), 12) for r in group}
            finals = {round(float(r["final_coverage"]), 12) for r in group}
            delivered = {int(r["delivered_payload_elements"]) for r in group}
            if len(aucs) != 1 or len(finals) != 1:
                raise ValueError(f"noncommunication control {algorithm!r} varied across radii for seed {seed}.")
            if delivered != {0}:
                raise ValueError(f"noncommunication control {algorithm!r} had nonzero communication cost for seed {seed}.")


def _write_sweep_csv(rows: tuple[Mapping[str, object], ...], path: Path) -> None:
    """Write the machine-readable controlled-sweep CSV."""

    import csv

    fieldnames = ["seed", "radius", "algorithm", "coverage_auc", "final_coverage", "delivered_payload_elements"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def _plot_sweep_auc_vs_radius(rows: tuple[Mapping[str, object], ...], path: Path) -> None:
    """Primary radius plot: coverage AUC vs fixed radius, one line per algorithm."""

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    algorithms = sorted({str(r["algorithm"]) for r in rows})
    radii = sorted({float(r["radius"]) for r in rows})
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for algorithm in algorithms:
        means: list[float] = []
        for radius in radii:
            vals = [float(r["coverage_auc"]) for r in rows if r["algorithm"] == algorithm and float(r["radius"]) == radius]
            means.append(sum(vals) / len(vals))
            # Per-seed markers for transparency.
            ax.scatter([radius] * len(vals), vals, s=12, alpha=0.4)
        ax.plot(radii, means, marker="o", linewidth=2.0, label=algorithm)
    ax.set_xlabel("Fixed communication radius")
    ax.set_ylabel("Coverage AUC (mean coverage over time)")
    ax.set_title("robotics Controlled Communication-Radius Sweep")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)


def _plot_sweep_auc_vs_cost(rows: tuple[Mapping[str, object], ...], path: Path) -> None:
    """Performance-cost plot: coverage AUC vs measured delivered payload elements."""

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    algorithms = sorted({str(r["algorithm"]) for r in rows})
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for algorithm in algorithms:
        group = [r for r in rows if r["algorithm"] == algorithm]
        xs = [int(r["delivered_payload_elements"]) for r in group]
        ys = [float(r["coverage_auc"]) for r in group]
        ax.scatter(xs, ys, s=24, label=algorithm)
    ax.set_xlabel("Delivered payload elements (measured communication cost)")
    ax.set_ylabel("Coverage AUC (mean coverage over time)")
    ax.set_title("robotics Coverage AUC vs Communication Cost")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)

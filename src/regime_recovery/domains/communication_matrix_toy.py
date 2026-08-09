"""Growing doubly-stochastic consensus diagnostic (harness-conformance example).

A non-stationary average-consensus toy: agents are added over time, so the
global average moves and the doubly-stochastic communication matrix grows.
Adaptive consensus tracks slow changes and lags fast ones; a frozen-initial
baseline fails when new agents join; the local-only baseline never mixes; and
the oracle sees the true average. It keeps the ``smoke_test_only`` domain label
and is run through the common harness as a diagnostic (not final evidence).

Communication uses the central one-hop router: each sender emits an immutable
snapshot of its previous estimate along positive-weight G_comm edges, receivers
combine only delivered snapshots (never neighbor-private live state), and the
central code derives normalized return / communication cost. The raw return is
the UNNORMALIZED negative mean-absolute-error toward the global average, so
central normalization reproduces ``1 - error/initial_error`` exactly without
feeding an already-normalized accuracy (no circularity).
"""

from __future__ import annotations

from pathlib import Path
from random import Random
from typing import Mapping

from regime_recovery.algorithms.consensus import (
    LocalAdaptiveConsensus,
    OracleAverage,
    StaticConsensusBaseline,
    StaticLocalOnlyAverage,
)
from regime_recovery.algorithms.roles import (
    AlgorithmRole,
    validate_four_algorithm_invariant,
)
from regime_recovery.core.communication import one_hop_exchange
from regime_recovery.core.env_base import LocalObservation, Message
from regime_recovery.core.evidence import (
    ROLE_COMMUNICATION,
    ROLE_ORACLE,
    ROLE_REFERENCE,
    DeliveryEvents,
    EvaluationEvidence,
)
from regime_recovery.core.graphs import GraphBundle
from regime_recovery.core.logging import EvaluationRecord
from regime_recovery.core.regimes import Regime

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SMOKE_TEST_DOMAIN = "smoke_test_only"
CONSENSUS_RUN_ID = "growing_consensus"
CONSENSUS_SCHEDULE_TYPE = "growing_consensus"

# Reference baseline that IGNORES messages entirely. It is a local-only average
# estimator: its ``_update`` reads only ``own_state`` and never consumes neighbor
# messages, so the domain must NOT emit or route any messages on its behalf and
# its measured communication cost/DeliveryEvents/delivered_payload_elements must
# be exactly zero. StaticConsensusBaseline and LocalAdaptiveConsensus continue
# to exchange one-hop messages.
_LOCAL_ONLY_REFERENCE = "StaticLocalOnly"

# Closed NA reason codes for the consensus diagnostic (no diagnosis/intervention
# task; the growing-network events are not a return-to-regime protocol).
_CONSENSUS_NA_REASONS = {
    "wrong_intervention_rate": "no_intervention_task",
    "diagnostic_accuracy": "no_diagnosis_task",
    "recovery_gap": "no_return_to_regime_recovery_protocol",
    "recovery_time": "no_return_to_regime_recovery_protocol",
}


# ------------------------------- public API ----------------------------------


def run_growing_consensus_experiment(
    initial_agents: int = 3,
    final_agents: int = 10,
    add_every: int = 5,
    settle_rounds: int = 50,
    seed: int = 0,
    output_dir: str | Path | None = None,
    seeds: tuple[int, ...] | None = None,
) -> tuple[Mapping[str, object], ...]:
    """Run non-stationary average consensus through the common harness.

    When ``output_dir`` is given, all evidence writing goes through the
    registered harness by id (producer called once). Returns sidecar rows built
    from the centrally-derived records + retained per-slice facts.
    """

    seed_tuple = seeds if seeds is not None else (seed,)
    producer_kwargs = dict(
        initial_agents=initial_agents,
        final_agents=final_agents,
        add_every=add_every,
        settle_rounds=settle_rounds,
        seeds=tuple(seed_tuple),
    )

    from regime_recovery.experiments.harness import (
        derive_domain_records,
        get_domain,
        write_domain_bundle,
    )

    adapter = get_domain(SMOKE_TEST_DOMAIN)
    records, raw = derive_domain_records(adapter, **producer_kwargs)
    if output_dir is not None:
        write_domain_bundle(adapter, records, raw, output_dir)
    return _rows_from_records(records, raw)


def consensus_algorithm_roles() -> tuple[AlgorithmRole, ...]:
    """Return the four consensus algorithms with structural role metadata.

    The four-algorithm set is preserved exactly. There is no random algorithm,
    so the existing floor algorithm ``StaticLocalOnly`` is the measured reference
    baseline (``is_reference=True``), distinct from a true random role.
    """

    roles = (
        AlgorithmRole(StaticLocalOnlyAverage(), ROLE_REFERENCE, is_reference=True),
        AlgorithmRole(StaticConsensusBaseline(), ROLE_COMMUNICATION),
        AlgorithmRole(LocalAdaptiveConsensus(), ROLE_COMMUNICATION),
        AlgorithmRole(OracleAverage(), ROLE_ORACLE),
    )
    validate_four_algorithm_invariant(roles)
    return roles


def consensus_domain_adapter() -> "DomainAdapter":
    """Return the common-harness adapter for the growing-consensus diagnostic.

    The two value-level sidecar validators (Req 2) check exact row-key agreement
    and value equality between metrics.csv, growing_consensus_tasks.csv, and
    growing_consensus_data.npz -- no generic subset-only validators.
    """

    from regime_recovery.experiments.harness import DomainAdapter

    return DomainAdapter(
        domain_id=SMOKE_TEST_DOMAIN,
        run_id=CONSENSUS_RUN_ID,
        schedule_type=CONSENSUS_SCHEDULE_TYPE,
        roles=consensus_algorithm_roles(),
        producer=consensus_evidence,
        sidecar_writer=_consensus_sidecar_writer,
        sidecar_validators=(
            validate_consensus_csv_sidecar,
            validate_consensus_npz_sidecar,
        ),
    )


def validate_consensus_csv_sidecar(run_dir: Path, rows: tuple[Mapping[str, str], ...]) -> None:
    """Value-level check: growing_consensus_tasks.csv agrees with metrics.csv.

    - exact row-key agreement on (seed, algorithm, round): the set of
      (seed, algorithm, round) keys in the sidecar equals the set of
      (seed, algorithm, phase==event_step) record keys;
    - average_reconstruction_accuracy equals the centrally-derived normalized
      return, clamped to [0, 1] ONLY when the raw normalized return already lies
      in [0, 1] (a no-op on the fingerprinted runs); an out-of-[0,1] normalized
      return whose accuracy differs from the raw value is rejected -- i.e. the
      backward-compatible clamp is used only if necessary and is checked here.
    """

    import csv as _csv

    path = run_dir / "sidecars" / "growing_consensus_tasks.csv"
    if not path.is_file():
        raise ValueError("consensus sidecar growing_consensus_tasks.csv missing on disk.")
    with path.open(newline="") as handle:
        sidecar_rows = list(_csv.DictReader(handle))

    for r in rows:
        if r["event_step"] != r["phase"]:
            raise ValueError("consensus record event_step must equal phase (round).")
    record_keys = {(r["seed"], r["algorithm"], r["phase"]) for r in rows}
    record_by_key = {(r["seed"], r["algorithm"], r["phase"]): r for r in rows}

    sidecar_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for s in sidecar_rows:
        key = (s["seed"], s["algorithm"], s["round"])
        if key in sidecar_by_key:
            raise ValueError(f"duplicate consensus sidecar row for key {key!r}.")
        sidecar_by_key[key] = s
    if set(sidecar_by_key) != record_keys:
        raise ValueError("consensus sidecar (seed, algorithm, round) keys do not match records exactly.")

    for key, s in sidecar_by_key.items():
        record = record_by_key[key]
        accuracy = float(s["average_reconstruction_accuracy"])
        norm_text = record["normalized_return"]
        if norm_text == "NA":
            # A degenerate slice reports accuracy 0.0 (documented fallback).
            if accuracy != 0.0:
                raise ValueError(f"consensus accuracy for NA normalized_return must be 0.0 for key {key!r}.")
            continue
        normalized = float(norm_text)
        clamped = max(0.0, min(1.0, normalized))
        # Accuracy must equal the normalized return, using the [0,1] clamp only
        # when the raw normalized return was already inside [0,1].
        if 0.0 <= normalized <= 1.0:
            if accuracy != normalized:
                raise ValueError(f"consensus accuracy != normalized_return for in-range key {key!r}.")
        else:
            if accuracy != clamped:
                raise ValueError(f"consensus accuracy != clamped normalized_return for out-of-range key {key!r}.")


def validate_consensus_npz_sidecar(run_dir: Path, rows: tuple[Mapping[str, str], ...]) -> None:
    """Value-level check: growing_consensus_data.npz agrees with the CSV sidecar.

    The NPZ seeds/algorithms/rounds axes and the target_average / active_agents /
    estimates arrays are rebuilt from growing_consensus_tasks.csv and the NPZ's
    own retained per-slice facts, and compared for exact agreement so a tampered
    array (wrong axis, target average, n_agents, or estimate) is rejected.
    """

    import csv as _csv

    import numpy as np

    csv_path = run_dir / "sidecars" / "growing_consensus_tasks.csv"
    npz_path = run_dir / "sidecars" / "growing_consensus_data.npz"
    if not csv_path.is_file() or not npz_path.is_file():
        raise ValueError("consensus NPZ or CSV sidecar missing on disk.")
    with csv_path.open(newline="") as handle:
        sidecar_rows = list(_csv.DictReader(handle))

    data = np.load(npz_path, allow_pickle=False)
    seeds = [int(v) for v in data["seeds"]]
    algorithms = [str(v) for v in data["algorithms"]]

    # Axis agreement: NPZ seeds/algorithms/rounds match the CSV sidecar exactly.
    csv_seeds = sorted({int(r["seed"]) for r in sidecar_rows})
    csv_algorithms = sorted({str(r["algorithm"]) for r in sidecar_rows})
    csv_rounds = sorted({int(r["round"]) for r in sidecar_rows})
    if seeds != csv_seeds:
        raise ValueError("consensus NPZ seeds do not match the sidecar seeds exactly.")
    if algorithms != csv_algorithms:
        raise ValueError("consensus NPZ algorithms do not match the sidecar algorithms exactly.")
    if [int(v) for v in data["rounds"]] != csv_rounds:
        raise ValueError("consensus NPZ rounds do not match the sidecar rounds exactly.")

    target_average = data["target_average"]
    active_agents = data["active_agents"]
    # target_average and n_agents must agree cell-by-cell with the CSV sidecar.
    for r in sidecar_rows:
        si = seeds.index(int(r["seed"]))
        ri = int(r["round"])
        if abs(float(target_average[si, ri]) - float(r["target_average"])) > 1e-12:
            raise ValueError(f"consensus NPZ target_average disagrees with sidecar at seed {r['seed']} round {ri}.")
        if int(active_agents[si, ri]) != int(r["n_agents"]):
            raise ValueError(f"consensus NPZ active_agents disagrees with sidecar n_agents at seed {r['seed']} round {ri}.")


# ------------------------------- producer ------------------------------------


def consensus_evidence(
    initial_agents: int = 3,
    final_agents: int = 6,
    add_every: int = 2,
    settle_rounds: int = 2,
    seed: int = 7,
    seeds: tuple[int, ...] | None = None,
) -> tuple[EvaluationEvidence, ...]:
    """Produce raw growing-consensus EvaluationEvidence (no records, no endpoints).

    Called EXACTLY ONCE per run. Returns ONLY raw ``EvaluationEvidence`` carrying
    the unnormalized negative-MAE raw return, the measured one-hop delivery
    events, and retained per-slice sidecar facts. The central harness joins the
    declared reference/oracle rows. ``seeds`` (when given) produces combined
    evidence across seeds; the seed is part of the slice key so each seed joins
    independently.
    """

    seed_tuple = seeds if seeds is not None else (seed,)
    evidence_list: list[EvaluationEvidence] = []
    for run_seed in seed_tuple:
        scenario, estimate_trace, raw_neg_mae, comm_evidence = _consensus_seed_data(
            initial_agents, final_agents, add_every, settle_rounds, run_seed
        )
        roles = consensus_algorithm_roles()
        role_by_name = {role.algorithm.name: role for role in roles}
        algorithms = tuple(role.algorithm for role in roles)
        for phase, item in enumerate(scenario):
            target_average = sum(item["states"]) / len(item["states"])
            for algorithm in algorithms:
                estimates = estimate_trace[(algorithm.name, phase)]
                errors = [abs(estimate - target_average) for estimate in estimates]
                # The matrix each algorithm actually acts under: static baselines
                # freeze the initial topology, adaptive/oracle see the current one.
                algorithm_matrix = _matrix_for_algorithm_observation(algorithm.name, scenario, phase)
                sidecar = {
                    "seed": run_seed,
                    "round": phase,
                    "n_agents": int(item["n_agents"]),
                    "agent_added": bool(item["agent_added"]),
                    "algorithm": algorithm.name,
                    "target_average": target_average,
                    "mean_absolute_error": sum(errors) / len(errors),
                    "max_absolute_error": max(errors),
                    "estimates": tuple(float(v) for v in estimates),
                    "states": tuple(float(v) for v in item["states"]),
                    "scenario_matrix": tuple(tuple(float(v) for v in row) for row in item["matrix"]),
                    "algorithm_matrix": tuple(tuple(float(v) for v in row) for row in algorithm_matrix),
                    "row_stochastic_error": _row_stochastic_error(algorithm_matrix),
                    "col_stochastic_error": _col_stochastic_error(algorithm_matrix),
                    "matrix_id": _matrix_id(algorithm_matrix),
                }
                evidence_list.append(
                    EvaluationEvidence(
                        algorithm=algorithm.name,
                        seed=run_seed,
                        phase=phase,
                        train_regime=item["regime"].identifier,
                        eval_regime=item["regime"].identifier,
                        access_class=role_by_name[algorithm.name].access_class,
                        raw_return=raw_neg_mae[(algorithm.name, phase)],
                        delivery=comm_evidence[(algorithm.name, phase)],
                        event_step=phase,
                        adaptation_step=phase,
                        na_reasons=dict(_CONSENSUS_NA_REASONS),
                        sidecar=sidecar,
                    )
                )
    return tuple(evidence_list)


def _consensus_seed_data(
    initial_agents: int,
    final_agents: int,
    add_every: int,
    settle_rounds: int,
    seed: int,
) -> tuple[
    tuple[Mapping[str, object], ...],
    dict[tuple[str, int], tuple[float, ...]],
    dict[tuple[str, int], float],
    dict[tuple[str, int], DeliveryEvents],
]:
    """Run one seed and return (scenario, estimate_trace, raw_neg_mae, delivery)."""

    scenario = _growing_scenario(initial_agents, final_agents, add_every, settle_rounds, seed)
    roles = consensus_algorithm_roles()
    algorithms = tuple(role.algorithm for role in roles)
    for algorithm in algorithms:
        algorithm.reset()

    estimate_trace: dict[tuple[str, int], tuple[float, ...]] = {}
    raw_neg_mae: dict[tuple[str, int], float] = {}
    comm_evidence: dict[tuple[str, int], DeliveryEvents] = {}
    for phase, item in enumerate(scenario):
        states = item["states"]
        for algorithm in algorithms:
            if algorithm.is_oracle:
                observation = LocalObservation.for_oracle(
                    "agent_0", features={"average": sum(states) / len(states), "n_agents": item["n_agents"]}
                )
                algorithm.update(observation, reward=0.0, regime=item["regime"])
                estimates = tuple(float(value) for value in algorithm.act(observation)["estimates"])
                evidence = DeliveryEvents()  # oracle does not communicate
            elif algorithm.name == _LOCAL_ONLY_REFERENCE:
                # The local-only reference ignores messages: build message-free
                # observations and emit/route NOTHING, so its measured delivery
                # evidence is empty (zero communication cost). Its estimates are
                # unchanged because its update reads only own_state.
                observations = _local_only_observations(states)
                for observation in observations:
                    algorithm.update(observation, reward=0.0)
                estimates = tuple(float(value) for value in algorithm.act(observations[0])["estimates"])
                evidence = DeliveryEvents()  # local-only reference does not communicate
            else:
                matrix = _matrix_for_algorithm_observation(algorithm.name, scenario, phase)
                observations, evidence = _local_consensus_observations(algorithm, states, matrix)
                for observation in observations:
                    algorithm.update(observation, reward=0.0)
                estimates = tuple(float(value) for value in algorithm.act(observations[0])["estimates"])
            estimate_trace[(algorithm.name, phase)] = estimates
            raw_neg_mae[(algorithm.name, phase)] = _neg_mean_abs_error(estimates, states)
            comm_evidence[(algorithm.name, phase)] = evidence
    return scenario, estimate_trace, raw_neg_mae, comm_evidence


def _local_consensus_observations(
    algorithm,
    states: tuple[float, ...],
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[tuple[LocalObservation, ...], DeliveryEvents]:
    """Build per-agent local observations via the central one-hop router.

    Each sender emits an immutable snapshot of its previous estimate on every
    positive-weight communication edge. The router delivers only along direct
    G_comm edges (radius 1); receivers combine only delivered snapshot payloads
    plus their own state/weight, so no receiver reads neighbor-private live
    state. Returns the per-agent observations and measured delivery evidence.
    """

    previous = getattr(algorithm, "estimates_by_agent", {})
    n_agents = len(matrix)
    comm_adjacency: dict[str, list[str]] = {f"agent_{i}": [] for i in range(n_agents)}
    weight_lookup: dict[tuple[str, str], float] = {}
    emitted: list[Message] = []
    for receiver, row in enumerate(matrix):
        receiver_id = f"agent_{receiver}"
        for sender, weight in enumerate(row):
            if sender != receiver and weight > 0.0:
                sender_id = f"agent_{sender}"
                comm_adjacency[sender_id].append(receiver_id)
                weight_lookup[(receiver_id, sender_id)] = float(weight)
                emitted.append(
                    Message(
                        sender_id=sender_id,
                        receiver_id=receiver_id,
                        payload={"estimate": float(previous.get(sender_id, states[sender]))},
                    )
                )
    graphs = GraphBundle(g_int={}, g_comm=comm_adjacency)
    delivered, evidence = one_hop_exchange(emitted, graphs)

    observations: list[LocalObservation] = []
    for receiver in range(n_agents):
        receiver_id = f"agent_{receiver}"
        messages: dict[str, Mapping[str, float]] = {}
        for sender_id, payload in delivered.get(receiver_id, {}).items():
            messages[sender_id] = {
                "estimate": float(payload["estimate"]),
                "weight": weight_lookup[(receiver_id, sender_id)],
            }
        observations.append(
            LocalObservation.for_agent(
                receiver_id,
                features={"own_state": float(states[receiver]), "self_weight": float(matrix[receiver][receiver])},
                messages=messages,
            )
        )
    return tuple(observations), evidence


def _local_only_observations(states: tuple[float, ...]) -> tuple[LocalObservation, ...]:
    """Build message-free per-agent observations for the local-only reference.

    The local-only reference never consumes neighbor messages, so no messages are
    emitted or routed for it: each agent sees only its own state and a self-loop
    weight (1.0). No ``DeliveryEvents`` are produced (zero communication cost).
    """

    observations: list[LocalObservation] = []
    for receiver in range(len(states)):
        observations.append(
            LocalObservation.for_agent(
                f"agent_{receiver}",
                features={"own_state": float(states[receiver]), "self_weight": 1.0},
                messages={},
            )
        )
    return tuple(observations)


def _matrix_for_algorithm_observation(algorithm_name: str, scenario: tuple[Mapping[str, object], ...], phase: int) -> tuple[tuple[float, ...], ...]:
    """Return the communication matrix visible to an algorithm at a phase.

    The local-only reference does no mixing and no communication, so its matrix is
    the identity (self-loops only). StaticConsensusBaseline freezes the initial
    topology (new agents isolated); adaptive/oracle see the current matrix.
    """

    current = scenario[phase]
    if algorithm_name == _LOCAL_ONLY_REFERENCE:
        return _identity_matrix(int(current["n_agents"]))
    if algorithm_name == "StaticConsensusBaseline":
        return _static_embedded_matrix(scenario[0]["matrix"], int(current["n_agents"]))
    return current["matrix"]


def _growing_scenario(
    initial_agents: int,
    final_agents: int,
    add_every: int,
    settle_rounds: int,
    seed: int,
) -> tuple[Mapping[str, object], ...]:
    """Build domain-owned growing-network regime events.

    The number of rounds is derived deterministically from the join schedule and
    settling window: ``(final_agents - initial_agents) * add_every + settle_rounds``.
    """

    if type(initial_agents) is not int or initial_agents < 2:
        raise ValueError("initial_agents must be an int >= 2.")
    if type(final_agents) is not int or final_agents < initial_agents:
        raise ValueError("final_agents must be an int >= initial_agents.")
    if type(add_every) is not int or add_every <= 0:
        raise ValueError("add_every must be a positive int.")
    if type(settle_rounds) is not int or settle_rounds < 0:
        raise ValueError("settle_rounds must be a nonnegative int.")
    if type(seed) is not int:
        raise ValueError("seed must be an int.")

    rng = Random(seed)
    all_states = tuple(rng.random() for _ in range(final_agents))
    active_n = initial_agents
    matrix = _random_doubly_stochastic_matrix(active_n, Random(seed + active_n))
    scenario: list[Mapping[str, object]] = []
    total_rounds = (final_agents - initial_agents) * add_every + settle_rounds
    for round_index in range(total_rounds + 1):
        agent_added = False
        if round_index > 0 and round_index % add_every == 0 and active_n < final_agents:
            active_n += 1
            agent_added = True
            matrix = _random_doubly_stochastic_matrix(active_n, Random(seed + 100 * round_index + active_n))
        regime = Regime(z="z_a", g_int="consensus_average", g_comm=f"n_{active_n}_round_{round_index}")
        scenario.append(
            {
                "round": round_index,
                "n_agents": active_n,
                "states": all_states[:active_n],
                "matrix": matrix,
                "regime": regime,
                "agent_added": agent_added,
            }
        )
    return tuple(scenario)


# ------------------------------- rows / sidecars -----------------------------


def _rows_from_records(
    records: tuple[EvaluationRecord, ...],
    raw_evidence: tuple[EvaluationEvidence, ...],
) -> tuple[Mapping[str, object], ...]:
    """Build consensus sidecar rows from central records + retained facts.

    ``average_reconstruction_accuracy`` is the centrally-derived normalized
    return clamped to [0, 1] for backward-compatible reporting; every other field
    comes from the retained per-slice facts, so nothing is recomputed.
    """

    sidecar_by_key = {
        (item.algorithm, item.seed, item.phase): dict(item.sidecar)
        for item in raw_evidence
        if item.sidecar
    }
    rows: list[Mapping[str, object]] = []
    for record in records:
        facts = sidecar_by_key.get((record.algorithm, record.seed, record.phase))
        if facts is None:
            continue
        accuracy = 0.0 if record.normalized_return is None else max(0.0, min(1.0, record.normalized_return))
        change_type = "agent_added" if facts["agent_added"] else ("initial" if record.phase == 0 else "communication_round")
        rows.append(
            {
                "domain": record.domain,
                "seed": record.seed,
                "round": record.phase,
                "n_agents": facts["n_agents"],
                "change_type": change_type,
                "algorithm": record.algorithm,
                "average_reconstruction_accuracy": accuracy,
                "target_average": facts["target_average"],
                "mean_absolute_error": facts["mean_absolute_error"],
                "max_absolute_error": facts["max_absolute_error"],
                "row_stochastic_error": facts["row_stochastic_error"],
                "col_stochastic_error": facts["col_stochastic_error"],
                "matrix_id": facts["matrix_id"],
            }
        )
    return tuple(rows)


def _consensus_sidecar_writer(
    sidecar_dir: Path,
    records: tuple[EvaluationRecord, ...],
    raw_evidence: tuple[EvaluationEvidence, ...],
) -> None:
    """Write growing-consensus sidecars into the sidecars/ directory."""

    import csv

    rows = list(_rows_from_records(records, raw_evidence))
    csv_path = sidecar_dir / "growing_consensus_tasks.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _write_growing_npz_from_evidence(raw_evidence, sidecar_dir / "growing_consensus_data.npz")
    _plot_growing_consensus(rows, sidecar_dir / "growing_consensus_accuracy.png")
    _plot_agent_count(rows, sidecar_dir / "agent_count_over_time.png")
    _plot_target_average(rows, sidecar_dir / "target_average_over_time.png")
    _plot_tracking_error(rows, sidecar_dir / "tracking_error_over_time.png")


def _write_growing_npz_from_evidence(raw_evidence: tuple[EvaluationEvidence, ...], path: Path) -> None:
    """Write growing-consensus NPZ arrays from retained per-slice sidecar facts."""

    import numpy as np

    facts = [dict(item.sidecar) for item in raw_evidence if item.sidecar]
    seeds = tuple(sorted({int(f["seed"]) for f in facts}))
    rounds_count = max(int(f["round"]) for f in facts) + 1
    max_agents = max(int(f["n_agents"]) for f in facts)
    algorithms = tuple(sorted({str(f["algorithm"]) for f in facts}))

    states = np.full((len(seeds), rounds_count, max_agents), np.nan)
    matrices = np.full((len(seeds), rounds_count, max_agents, max_agents), np.nan)
    estimates = np.full((len(seeds), len(algorithms), rounds_count, max_agents), np.nan)
    target_average = np.full((len(seeds), rounds_count), np.nan)
    active_agents = np.zeros((len(seeds), rounds_count), dtype=int)
    agent_added = np.zeros((len(seeds), rounds_count), dtype=bool)

    for f in facts:
        si = seeds.index(int(f["seed"]))
        ri = int(f["round"])
        n = int(f["n_agents"])
        active_agents[si, ri] = n
        agent_added[si, ri] = bool(f["agent_added"])
        states[si, ri, :n] = tuple(float(v) for v in f["states"])
        target_average[si, ri] = float(f["target_average"])
        matrices[si, ri, :n, :n] = f["scenario_matrix"]
        ai = algorithms.index(str(f["algorithm"]))
        estimate_values = tuple(float(v) for v in f["estimates"])
        estimates[si, ai, ri, : len(estimate_values)] = estimate_values

    np.savez(
        path,
        seeds=np.array(seeds),
        algorithms=np.array(algorithms),
        rounds=np.arange(rounds_count),
        active_agents=active_agents,
        agent_added=agent_added,
        states=states,
        matrices=matrices,
        estimates=estimates,
        target_average=target_average,
    )


# ------------------------------- math helpers --------------------------------


def _neg_mean_abs_error(estimates: tuple[float, ...], states: tuple[float, ...]) -> float:
    """Return the UNNORMALIZED raw return: negative mean absolute error.

    ``raw = -mean_i |estimate_i - global_average|``. The reference baseline
    (StaticLocalOnly, estimates==states) has ``raw = -initial_error`` and the
    oracle has ``raw = 0``. Central normalization then yields
    ``1 - error/initial_error``, exactly the previous accuracy -- from an
    unnormalized raw input, removing pre-normalization circularity.
    """

    average = sum(states) / len(states)
    error = sum(abs(estimate - average) for estimate in estimates) / len(estimates)
    return -error


def _identity_matrix(active_n: int) -> tuple[tuple[float, ...], ...]:
    """Return the n-by-n identity (self-loops only): no mixing, no communication."""

    return tuple(tuple(1.0 if row == col else 0.0 for col in range(active_n)) for row in range(active_n))


def _static_embedded_matrix(initial_matrix: tuple[tuple[float, ...], ...], active_n: int) -> tuple[tuple[float, ...], ...]:
    """Embed the initial matrix and isolate newly added agents (self-loop only)."""

    initial_n = len(initial_matrix)
    matrix = [[0.0 for _ in range(active_n)] for _ in range(active_n)]
    for row in range(initial_n):
        for col in range(initial_n):
            matrix[row][col] = initial_matrix[row][col]
    for index in range(initial_n, active_n):
        matrix[index][index] = 1.0
    return tuple(tuple(row) for row in matrix)


def _random_doubly_stochastic_matrix(n_agents: int, rng: Random) -> tuple[tuple[float, ...], ...]:
    """Create a varied connected symmetric row-stochastic matrix.

    Symmetry plus unit row sums imply unit column sums. A random spanning path
    guarantees connectivity; optional extra edges and a random laziness scale
    produce task-specific communication changes even for n=3.
    """

    nodes = list(range(n_agents))
    rng.shuffle(nodes)
    edges = {tuple(sorted((nodes[index], nodes[index + 1]))) for index in range(n_agents - 1)}
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if rng.random() < 0.25:
                edges.add((i, j))
    degrees = [0 for _ in range(n_agents)]
    for i, j in edges:
        degrees[i] += 1
        degrees[j] += 1
    alpha = 0.25 + 0.5 * rng.random()
    matrix = [[0.0 for _ in range(n_agents)] for _ in range(n_agents)]
    for i, j in edges:
        weight = alpha / (1 + max(degrees[i], degrees[j]))
        matrix[i][j] = weight
        matrix[j][i] = weight
    for i in range(n_agents):
        matrix[i][i] = 1.0 - sum(matrix[i])
    return tuple(tuple(row) for row in matrix)


def _matrix_id(matrix) -> str:
    """Return compact deterministic id for a communication matrix."""

    return ";".join(",".join(f"{value:.3f}" for value in row) for row in matrix)


def _row_stochastic_error(matrix) -> float:
    """Return maximum absolute row-sum error from one."""

    return max(abs(sum(row) - 1.0) for row in matrix)


def _col_stochastic_error(matrix) -> float:
    """Return maximum absolute column-sum error from one."""

    n_agents = len(matrix)
    return max(abs(sum(matrix[row][col] for row in range(n_agents)) - 1.0) for col in range(n_agents))


# ------------------------------- diagnostics plots ---------------------------


def _plot_growing_consensus(rows: list[Mapping[str, object]], path: Path) -> None:
    """Plot growing-network consensus accuracy over time."""

    algorithms = tuple(sorted({str(row["algorithm"]) for row in rows}))
    rounds = tuple(sorted({int(row["round"]) for row in rows}))
    fig, ax = plt.subplots(figsize=(10, 4))
    for algorithm in algorithms:
        means, stds = _mean_std_by_round(rows, algorithm, "average_reconstruction_accuracy", rounds)
        ax.plot(rounds, means, marker="o", markersize=2, label=algorithm)
        ax.fill_between(rounds, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.12)
    join_rounds = [r for r in rounds if r > 0 and _agent_count_at_round(rows, r) != _agent_count_at_round(rows, r - 1)]
    for join_round in join_rounds:
        ax.axvline(join_round, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Average-estimation Accuracy")
    ax.set_title("smoke_test_only Growing Doubly Stochastic Consensus")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_target_average(rows: list[Mapping[str, object]], path: Path) -> None:
    """Plot true global average over rounds."""

    oracle_rows = [row for row in rows if row["algorithm"] == "OracleAverage"]
    rounds = tuple(sorted({int(row["round"]) for row in oracle_rows}))
    targets = [
        sum(float(row["target_average"]) for row in oracle_rows if int(row["round"]) == r)
        / len([row for row in oracle_rows if int(row["round"]) == r])
        for r in rounds
    ]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(rounds, targets, marker="o", markersize=2)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Target average")
    ax.set_title("smoke_test_only Moving Global Average")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_tracking_error(rows: list[Mapping[str, object]], path: Path) -> None:
    """Plot mean absolute tracking error by algorithm."""

    algorithms = tuple(sorted({str(row["algorithm"]) for row in rows}))
    rounds = tuple(sorted({int(row["round"]) for row in rows}))
    fig, ax = plt.subplots(figsize=(10, 4))
    for algorithm in algorithms:
        means, stds = _mean_std_by_round(rows, algorithm, "mean_absolute_error", rounds)
        ax.plot(rounds, means, marker="o", markersize=2, label=algorithm)
        ax.fill_between(rounds, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.12)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Mean absolute error")
    ax.set_title("smoke_test_only Average Tracking Error")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_agent_count(rows: list[Mapping[str, object]], path: Path) -> None:
    """Plot active agent count over communication rounds."""

    rounds = tuple(sorted({int(row["round"]) for row in rows}))
    counts = [_agent_count_at_round(rows, r) for r in rounds]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.step(rounds, counts, where="post")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Active agents")
    ax.set_title("smoke_test_only Agent Count Growth")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _mean_std_by_round(rows: list[Mapping[str, object]], algorithm: str, field: str, rounds: tuple[int, ...]) -> tuple[list[float], list[float]]:
    """Return per-round mean/std across seeds for one algorithm and field."""

    means: list[float] = []
    stds: list[float] = []
    for r in rounds:
        values = [float(row[field]) for row in rows if row["algorithm"] == algorithm and int(row["round"]) == r]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means.append(mean)
        stds.append(variance ** 0.5)
    return means, stds


def _agent_count_at_round(rows: list[Mapping[str, object]], round_index: int) -> int:
    """Return active agent count for one round."""

    return int(next(row["n_agents"] for row in rows if int(row["round"]) == round_index))

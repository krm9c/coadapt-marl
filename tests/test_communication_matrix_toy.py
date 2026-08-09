"""Tests for the growing doubly-stochastic consensus diagnostic."""

from pathlib import Path
from random import Random

from regime_recovery.domains.communication_matrix_toy import (
    _local_consensus_observations,
    _local_only_observations,
    _random_doubly_stochastic_matrix,
    run_growing_consensus_experiment,
)


def test_local_consensus_observations_do_not_expose_full_state_or_matrix() -> None:
    """Non-oracle consensus observations contain own state and neighbor messages only."""

    states = (0.1, 0.2, 0.3, 0.4)
    matrix = _random_doubly_stochastic_matrix(4, Random(7))
    observations, evidence = _local_consensus_observations(type("A", (), {"estimates_by_agent": {}})(), states, matrix)

    for index, observation in enumerate(observations):
        assert set(observation.features) == {"own_state", "self_weight"}
        assert observation.features["own_state"] == states[index]
        assert "states" not in observation.features
        assert "matrix" not in observation.features
        for sender_id, payload in observation.messages.items():
            assert set(payload) == {"estimate", "weight"}
            assert sender_id != observation.agent_id
    # Communication is measured one-hop delivery evidence (sum of payload elements).
    assert evidence.delivered_payload_elements >= 0
    assert evidence.emitted_message_count >= 0


def test_local_only_observations_carry_no_messages() -> None:
    """The local-only reference sees only its own state; it receives no messages.

    No messages are routed for it, so its observations contain an empty message
    map and a self-loop weight of 1.0 (no mixing).
    """

    states = (0.1, 0.2, 0.3, 0.4)
    observations = _local_only_observations(states)

    assert len(observations) == len(states)
    for index, observation in enumerate(observations):
        assert observation.messages == {}
        assert observation.features["own_state"] == states[index]
        assert observation.features["self_weight"] == 1.0


def test_growing_consensus_slow_changes_recover_but_fast_changes_lag() -> None:
    """If the global average changes faster than mixing, consensus tracks poorly."""

    slow_rows = run_growing_consensus_experiment(initial_agents=3, final_agents=10, add_every=60, settle_rounds=60, seed=21)
    fast_rows = run_growing_consensus_experiment(initial_agents=3, final_agents=10, add_every=1, settle_rounds=3, seed=21)

    def final_accuracy(rows, algorithm: str) -> float:
        final_round = max(int(row["round"]) for row in rows)
        return next(
            float(row["average_reconstruction_accuracy"])
            for row in rows
            if row["algorithm"] == algorithm and row["round"] == final_round
        )

    assert final_accuracy(slow_rows, "LocalAdaptiveConsensus") > 0.95
    assert final_accuracy(fast_rows, "LocalAdaptiveConsensus") < 0.95
    assert final_accuracy(slow_rows, "LocalAdaptiveConsensus") > final_accuracy(slow_rows, "StaticConsensusBaseline")


def test_growing_consensus_agent_count_and_matrices_are_doubly_stochastic() -> None:
    """Growing-network toy increases matrix size while preserving stochasticity.

    The static baseline froze the initial topology, so its per-round matrix id
    differs from the adaptive algorithm's at the first agent-join round.
    """

    rows = run_growing_consensus_experiment(initial_agents=3, final_agents=10, add_every=2, settle_rounds=2, seed=21)

    assert min(int(row["n_agents"]) for row in rows) == 3
    assert max(int(row["n_agents"]) for row in rows) == 10
    assert {row["change_type"] for row in rows}.issuperset({"initial", "communication_round", "agent_added"})
    join_round = min(int(row["round"]) for row in rows if row["change_type"] == "agent_added")
    join_rows = {row["algorithm"]: row for row in rows if row["round"] == join_round}
    assert join_rows["StaticConsensusBaseline"]["matrix_id"] != join_rows["LocalAdaptiveConsensus"]["matrix_id"]
    assert all(float(row["row_stochastic_error"]) < 1e-12 for row in rows)
    assert all(float(row["col_stochastic_error"]) < 1e-12 for row in rows)


def test_growing_consensus_writes_common_and_sidecar_outputs(tmp_path: Path) -> None:
    """Growing consensus writes the common bundle plus consensus sidecars."""

    run_growing_consensus_experiment(initial_agents=3, final_agents=10, add_every=2, settle_rounds=2, seed=21, output_dir=tmp_path)

    run_dir = tmp_path / "smoke_test_only" / "growing_consensus"
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "plots" / "performance_sequence.png").exists()
    assert (run_dir / "sidecars" / "growing_consensus_tasks.csv").exists()
    assert (run_dir / "sidecars" / "growing_consensus_accuracy.png").exists()
    assert (run_dir / "sidecars" / "agent_count_over_time.png").exists()
    assert (run_dir / "sidecars" / "growing_consensus_accuracy.png").stat().st_size > 0

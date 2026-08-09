"""Tests for rollout collection and batch runner plumbing."""

from typing import Any, Mapping

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.core.env_base import LocalObservation
from regime_recovery.core.regimes import Regime
from regime_recovery.experiments.protocol import run_regime_recovery_protocol
from regime_recovery.experiments.rollout import collect_trajectory


class BatchCountingAlgorithm(BaseAlgorithm):
    """Algorithm that records batch updates for runner tests."""

    def __init__(self, *, is_oracle: bool = False) -> None:
        super().__init__("BatchCountingOracle" if is_oracle else "BatchCountingAlgorithm", is_oracle=is_oracle)
        self.batch_updates = 0

    def _act(self, observation: LocalObservation) -> Mapping[str, Any]:
        return {"move": 1}

    def _update(self, observation: LocalObservation, reward: float, *, regime: Regime | None) -> None:
        pass

    def _update_batch(self, batch, *, regime):
        self.batch_updates += 1


def test_collect_trajectory_emits_transition_batch() -> None:
    """collect_trajectory produces standard Transition batches."""

    algorithm = BatchCountingAlgorithm()
    initial = LocalObservation.for_agent("agent", features={"x": 0.0})

    def step_fn(observation, action):
        next_obs = LocalObservation.for_agent("agent", features={"x": observation.features["x"] + 1.0})
        return next_obs, 1.0, False, {"action": action["move"]}

    batch = collect_trajectory(initial_observation=initial, algorithm=algorithm, step_fn=step_fn, horizon=3)

    assert len(batch.transitions) == 3
    assert batch.transitions[-1].next_observation.features["x"] == 3.0


def test_protocol_runner_can_collect_batches_per_adaptation_step() -> None:
    """Shared runner can feed TrajectoryBatch objects to algorithms."""

    algorithm = BatchCountingAlgorithm()
    oracle = BatchCountingAlgorithm(is_oracle=True)
    regime = Regime(z="z", g_int="i", g_comm="c")

    def adapt(*args):
        pass

    def collect_batch(algorithm, phase, step, train_regime, seed):
        make_obs = LocalObservation.for_oracle if algorithm.is_oracle else LocalObservation.for_agent
        initial = make_obs("agent", features={"x": float(step)})
        return collect_trajectory(
            initial_observation=initial,
            algorithm=algorithm,
            step_fn=lambda observation, action: (make_obs("agent", features={"x": observation.features["x"] + 1.0}), 1.0, True, {}),
            horizon=1,
        )

    def evaluate_step(algorithm, phase, step, train_regime, eval_regime, seed):
        return {
            "normalized_return": float(algorithm.batch_updates),
            "recovery_gap": None,
            "recovery_time": None,
            "communication_cost": 0.0,
            "decentralization_gap": None,
            "wrong_intervention_rate": None,
            "diagnostic_accuracy": None,
        }

    records = run_regime_recovery_protocol(
        run_id="run",
        domain="smoke_test_only",
        schedule_type="batch_test",
        regimes=(regime,),
        algorithms=(algorithm, oracle),
        seeds=(0,),
        adapt=adapt,
        evaluate=lambda *args: {},
        evaluate_seen_regimes=False,
        adaptation_steps=3,
        collect_batch=collect_batch,
        evaluate_step=evaluate_step,
    )

    assert algorithm.batch_updates == 3
    assert oracle.batch_updates == 3
    assert [record.normalized_return for record in records if record.algorithm == "BatchCountingAlgorithm"] == [1.0, 2.0, 3.0]

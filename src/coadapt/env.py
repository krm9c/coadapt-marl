"""The environment contract: EnvSpec + the base class every world implements.

An environment here is ONLY the task/world dynamics:
  - it holds the hidden target the team must match,
  - it produces each actor's own *internal measurement* (what agent i physically senses),
  - it turns the agents' actions into a shared team reward.

It does NOT handle communication — that is the job of network.py. Keeping the two apart is
what makes "partial observability lives in the network" true and testable.

The world is functional (JAX-friendly): reset/step take a key and a state and return new
values instead of mutating anything, so we can `scan` over time and `vmap` over seeds.

    reset(key)                -> (measurement, world)
    step(key, world, actions) -> (measurement, world, reward, done, info)

    measurement : float32 [N, meas_dim]   what each actor senses of ITSELF/the world
    world       : a small frozen dataclass holding the hidden task state
    reward      : scalar shared team reward in [0, 1]
    actions     : shape depends on the action space (see spaces.py)
    info        : dict; MUST contain "per_actor_error" -> float32 [N] (per-actor tracking
                  error). The rollout records it for the error-vs-distance metric, so every
                  env's step must return this key. Additional keys are free-form.

Reference bound note: `solvers.random_oracle.oracle_return` assumes the relay measurement
layout (measurement[:,0]=is_source flag, measurement[:,1]=target-if-source). A new world with
a different measurement layout should provide its own oracle/ceiling rather than rely on that
one (it raises TypeError for action spaces it does not cover).
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EnvSpec:
    """Everything a solver needs to know about a world without looking inside it."""
    num_agents: int                    # N actors (== number of agents; the 1:1 binding)
    meas_dim: int                      # width of each actor's own measurement vector
    action_space: Any                  # a spaces.Discrete / MultiDiscrete / Box
    horizon: int                       # default episode length (overridable at rollout time)
    jittable: bool = True              # False only for the real-LLM world


class Env:
    """Base world. Subclasses set `self.spec` and implement reset/step."""

    spec: EnvSpec

    def reset(self, key):
        raise NotImplementedError

    def step(self, key, world, actions):
        raise NotImplementedError

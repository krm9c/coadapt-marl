"""relay_discrete — the discrete reference-tracking world (the Phase-1 toy, in JAX).

The story in one paragraph:
  There is a hidden scalar target theta_t in [0,1] that the whole team must match. Only the
  SOURCE actor (actor 0) senses theta_t directly. Every other actor senses only its own last
  action. So a non-source actor can only learn theta_t from what its neighbours tell it
  (handled by network.py) — and because messages are delayed, information about a drifting
  target arrives late the further you are from the source. The team reward rewards everyone
  for matching theta_t. When theta_t drifts (nu > 0), distant actors chase a stale value and
  the reward collapses. When theta_t is fixed (nu = 0), it is an easy static task (the control).

This file owns ONLY the target, the drift, the per-actor measurement, and the reward. Who
hears whom (and how stale) is network.py's job.

Action space: Discrete(K)  — each actor outputs an integer in {0..K-1}; a/(K-1) is its guess
of theta_t in [0,1].
"""

import jax
import jax.numpy as jnp
import chex

from ..env import Env, EnvSpec
from ..spaces import Discrete


@chex.dataclass
class RelayWorld:
    """The hidden task state. A chex.dataclass so it is a JAX pytree we can scan over."""
    theta: jnp.ndarray        # scalar hidden target in [0,1]
    last_action: jnp.ndarray  # [N] each actor's most recent integer action
    t: jnp.ndarray            # scalar round counter


class RelayDiscreteEnv(Env):
    def __init__(self, N=8, K=5, horizon=60, nu=0.0, source=0):
        # N actors, K action bins, episode length `horizon`, drift rate nu (0 = static).
        self.N, self.K, self.nu, self.source = N, K, nu, source
        # measurement each actor senses of itself: [is_source, theta_if_source_else_0, own_last_action]
        self.spec = EnvSpec(num_agents=N, meas_dim=3,
                            action_space=Discrete(K), horizon=horizon)

    def _measurement(self, world):
        # Build the [N, 3] measurement. Only the source's theta slot is filled in.
        is_source = (jnp.arange(self.N) == self.source).astype(jnp.float32)   # [N]
        theta_seen = is_source * world.theta                                  # [N] source only
        own = world.last_action / (self.K - 1)                                # [N] in [0,1]
        return jnp.stack([is_source, theta_seen, own], axis=-1)              # [N, 3]

    def reset(self, key):
        k1, k2 = jax.random.split(key)
        theta = jax.random.uniform(k1, (), minval=0.2, maxval=0.8)           # random start
        last_action = jax.random.randint(k2, (self.N,), 0, self.K)           # random actions
        world = RelayWorld(theta=theta, last_action=last_action, t=jnp.int32(0))
        return self._measurement(world), world

    def step(self, key, world, actions):
        # actions: [N] integers in {0..K-1}. Reward = how well everyone matches theta_t.
        a_norm = actions / (self.K - 1)                                       # [N] in [0,1]
        track = 1.0 - jnp.abs(a_norm - world.theta)                          # [N] in [0,1]
        reward = jnp.mean(track)                                             # shared team scalar

        # advance the hidden target by a bounded random walk (a martingale when nu>0)
        noise = self.nu * jax.random.normal(key)
        theta_next = jnp.clip(world.theta + noise, 0.0, 1.0)
        world_next = RelayWorld(theta=theta_next, last_action=actions, t=world.t + 1)

        done = world_next.t >= self.spec.horizon
        # info carries the per-actor tracking error (used by metrics/plots later)
        info = {"per_actor_error": jnp.abs(a_norm - world.theta), "theta": world.theta}
        return self._measurement(world_next), world_next, reward, done, info

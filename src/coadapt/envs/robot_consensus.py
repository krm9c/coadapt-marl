"""robot_consensus — the continuous world (a leader-follower platoon).

The story:
  N robots on a line. The leader (actor 0) knows a target position ref. Every other robot
  wants to sit at ref too, but only senses the robot ahead of it (through the network, so
  possibly delayed). Actions are continuous positions in [low, high]. The reward is how
  close the whole platoon is to ref. This is the continuous twin of relay_discrete: same
  "information arrives late down the line" story, but with a continuous action so we exercise
  the Box action space and a Gaussian policy.

Owns ONLY the target, its drift, the per-robot measurement, and the reward. Communication
(who senses whom, delayed) is network.py's job.

Action space: Box((1,), low, high) — each robot outputs its next position.
"""

import jax
import jax.numpy as jnp
import chex

from ..env import Env, EnvSpec
from ..spaces import Box


@chex.dataclass
class RobotWorld:
    ref: jnp.ndarray          # scalar leader target position
    pos: jnp.ndarray          # [N] each robot's current position
    t: jnp.ndarray            # scalar round counter


class RobotConsensusEnv(Env):
    def __init__(self, N=8, horizon=60, nu=0.0, source=0, low=-1.0, high=1.0):
        self.N, self.nu, self.source = N, nu, source
        self.low, self.high = low, high
        # measurement each robot senses of itself: [is_leader, ref_if_leader_else_0, own_pos]
        self.spec = EnvSpec(num_agents=N, meas_dim=3,
                            action_space=Box((1,), low, high), horizon=horizon)

    def _measurement(self, world):
        is_leader = (jnp.arange(self.N) == self.source).astype(jnp.float32)   # [N]
        ref_seen = is_leader * world.ref                                      # [N] leader only
        own = (world.pos - self.low) / (self.high - self.low)                 # [N] in [0,1]
        return jnp.stack([is_leader, ref_seen, own], axis=-1)                # [N, 3]

    def reset(self, key):
        k1, k2 = jax.random.split(key)
        # sample the target across most of the action range so "just sit in the middle" is a
        # poor policy -> the task is discriminative and learning is clearly visible.
        span = self.high - self.low
        ref = jax.random.uniform(k1, (), minval=self.low + 0.1 * span, maxval=self.high - 0.1 * span)
        pos = jax.random.uniform(k2, (self.N,), minval=self.low, maxval=self.high)
        world = RobotWorld(ref=ref, pos=pos, t=jnp.int32(0))
        return self._measurement(world), world

    def step(self, key, world, actions):
        # actions: [N, 1] continuous positions. Flatten to [N].
        pos = actions[..., 0]                                                 # [N]
        err = jnp.abs(pos - world.ref)                                        # [N]
        reward = jnp.mean(jnp.exp(-err))                                      # in (0,1], 1 = perfect

        # optional drifting target
        ref_next = jnp.clip(world.ref + self.nu * jax.random.normal(key), self.low, self.high)
        world_next = RobotWorld(ref=ref_next, pos=pos, t=world.t + 1)

        done = world_next.t >= self.spec.horizon
        info = {"per_actor_error": err, "ref": world.ref}
        return self._measurement(world_next), world_next, reward, done, info

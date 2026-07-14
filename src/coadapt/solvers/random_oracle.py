"""random_oracle.py — reference policies that bound every result.

  random_return : uniform-random actions. The floor any learner should beat.
  oracle_return : the best simple decentralized policy for the relay task — copy the
                  freshest thing you can about the target. On the relay worlds this is the
                  "copy your delayed parent, or use the target if you are the source" rule.
                  It is the achievable ceiling given the staleness in the channel, so it
                  shows how much of the collapse is the SETTING (not the learner).

Both return the mean per-step team reward, averaged over seeds — directly comparable to
REINFORCE's return_curve entries.
"""

import jax
import jax.numpy as jnp

from ..rollout import observation
from ..spaces import Discrete, Box


# The relay worlds share the same obs layout: obs = [own measurement (meas_dim), channel msg].
# The channel message's first `feature_size` entries are the parent's normalized action.
def _run(env, net, act_fn, key, n_seeds, horizon):
    """Minimal batched rollout that uses a fixed `act_fn(obs, key)->actions` (no learning).
    Kept separate from the learning rollout so the reference policies are dead simple."""
    horizon = env.spec.horizon if horizon is None else horizon
    space = env.spec.action_space

    def one_episode(key):
        kr, kloop = jax.random.split(key)
        meas, world = env.reset(kr)
        net_state = net.init_state()

        def one_round(carry, _):
            meas, world, net_state, key = carry
            key, ka, ks = jax.random.split(key, 3)
            channel = net.ping_channel(net_state)              # [N, msg_dim]
            obs = observation(meas, channel)
            actions = act_fn(obs, ka, env, net)                # fixed rule
            meas2, world2, reward, done, info = env.step(ks, world, actions)
            feature = space.feature(actions)
            # oracle/random don't broadcast dist params; pad with zeros to keep msg_dim
            zeros = jnp.zeros((env.spec.num_agents, space.param_size))
            message = net.make_message(feature, zeros)
            net2 = net.push(net_state, message)
            return (meas2, world2, net2, key), reward

        _, rewards = jax.lax.scan(one_round, (meas, world, net_state, kloop), None, length=horizon)
        return rewards.mean()                                  # mean per-step reward this episode

    keys = jax.random.split(key, n_seeds)
    return float(jax.vmap(one_episode)(keys).mean())


# ---------------------------------------------------------------------------- random
def random_return(env, net, key, n_seeds=16, horizon=None):
    space = env.spec.action_space

    def act_fn(obs, key, env, net):
        params = jax.random.normal(key, (env.spec.num_agents, space.param_size))
        keys = jax.random.split(key, env.spec.num_agents)
        return jax.vmap(space.sample)(params, keys)

    return _run(env, net, act_fn, key, n_seeds, horizon)


# ---------------------------------------------------------------------------- oracle
def oracle_return(env, net, key, n_seeds=16, horizon=None):
    """Copy-the-freshest-target rule. obs = [own meas (meas_dim), channel msg (msg_dim)].
    For the relay worlds: measurement[:,0]=is_source, measurement[:,1]=target if source.
    The channel message's first `feature_size` slots = parent's normalized action."""
    space = env.spec.action_space
    meas_dim = env.spec.meas_dim
    fs = space.feature_size

    def act_fn(obs, key, env, net):
        is_source = obs[:, 0] > 0.5                         # [N]
        target = obs[:, 1]                                  # [N] valid only where source
        parent_feat = obs[:, meas_dim:meas_dim + fs]        # [N, fs] parent's normalized action
        if isinstance(space, Discrete):
            # source: round target to a bin; others: copy parent's bin
            src_a = jnp.round(target * (space.n - 1)).astype(jnp.int32)
            other_a = jnp.round(parent_feat[:, 0] * (space.n - 1)).astype(jnp.int32)
            return jnp.where(is_source, src_a, other_a)     # [N] int
        elif isinstance(space, Box):
            # source: go to target; others: copy parent's position (rescaled to [low,high])
            src_a = target
            other_a = space.low + parent_feat[:, 0] * (space.high - space.low)
            a = jnp.where(is_source, src_a, other_a)        # [N]
            return a[:, None]                                # [N, 1]
        else:
            raise TypeError(f"oracle not defined for {type(space).__name__}")

    return _run(env, net, act_fn, key, n_seeds, horizon)

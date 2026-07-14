"""rollout.py — the one loop that runs a whole episode: observe -> act -> step -> communicate.

Each round, for every agent i at once (vmapped over the agent axis):
  1. observe : obs_i = own measurement (from env)  ++  delayed parent message (from network)
  2. act     : actions, dist_params, logp = agents act on their obs
  3. step    : env turns actions into the next world + the shared team reward
  4. commun. : pack this round's messages and push them into the network's delay buffer

We `scan` over time (one compiled loop) and `vmap` over seeds (many episodes in parallel).
`horizon` and `n_seeds` are arguments, so any run can use an arbitrary episode length and an
arbitrary number of seeds — this is what makes the harness scale on a GPU.

A Traj bundles the per-round records we need for learning and for metrics:
    obs   [T, N, obs_dim]   actions [T, N, ...]   logp [T, N]
    reward[T]               per_actor_error [T, N]   dist [T, N] (hops to source, constant)
"""

import jax
import jax.numpy as jnp

from . import agent as agent_mod


def observation(env_meas, channel_msg):
    """Assemble each agent's observation: own measurement ++ delayed parent message.
    This is the ONLY function that decides what a policy sees, so partial observability is
    localized here and in network.ping_channel."""
    return jnp.concatenate([env_meas, channel_msg], axis=-1)   # [N, meas_dim + msg_dim]


def obs_dim(env, net):
    """The width of an agent's observation vector = own measurement + one parent message.
    Also checks the 1:1 binding: the env's actor count must equal the network's node count
    (each solver then builds exactly this many independent policies)."""
    assert env.spec.num_agents == net.N, (
        f"agent<->actor binding broken: env has {env.spec.num_agents} actors "
        f"but network has {net.N} nodes")
    return env.spec.meas_dim + net.msg_dim


def rollout(env, net, agents, key, horizon=None):
    """Run ONE episode. Returns a Traj (dict of [T, ...] arrays)."""
    horizon = env.spec.horizon if horizon is None else horizon
    space = env.spec.action_space

    kr, kloop = jax.random.split(key)
    meas, world = env.reset(kr)                 # meas: [N, meas_dim]
    net_state = net.init_state()               # empty message buffer

    def one_round(carry, _):
        meas, world, net_state, key = carry
        key, ka, ks = jax.random.split(key, 3)

        # 1. observe: own measurement + delayed parent message
        channel = net.ping_channel(net_state)                  # [N, msg_dim] (delayed)
        obs = observation(meas, channel)                       # [N, obs_dim]

        # 2. act (all agents at once, each on its own obs)
        actions, dist_params, logp = agent_mod.act(agents, obs, ka, space)

        # 3. step the world
        meas_next, world_next, reward, done, info = env.step(ks, world, actions)

        # 4. communicate: this round's message = [action feature, dist params], pushed to buffer
        feature = space.feature(actions)                       # [N, feature_size]
        message = net.make_message(feature, dist_params)       # [N, msg_dim]
        net_next = net.push(net_state, message)

        record = {"obs": obs, "actions": actions, "logp": logp,
                  "reward": reward, "per_actor_error": info["per_actor_error"]}
        return (meas_next, world_next, net_next, key), record

    init = (meas, world, net_state, kloop)
    _, traj = jax.lax.scan(one_round, init, None, length=horizon)
    # attach the (constant) hops-to-source so metrics can plot error-vs-distance
    traj["dist"] = net.init_state().dist
    return traj


def rollout_batch(env, net, agents, key, n_seeds, horizon=None):
    """Run `n_seeds` independent episodes in parallel (vmap over seeds).
    Returns a Traj with a leading seed axis: [S, T, ...] (all fields are batched over seeds,
    including the per-round dist -> [S, N])."""
    keys = jax.random.split(key, n_seeds)
    batched = jax.vmap(lambda k: rollout(env, net, agents, k, horizon))(keys)
    return batched

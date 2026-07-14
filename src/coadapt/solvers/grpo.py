"""grpo.py — Group Relative Policy Optimization, from scratch, per agent.

GRPO is PPO WITHOUT a critic. Instead of learning a value baseline, it uses the batch of
parallel episodes as a "group": an agent's advantage for an episode is its return minus the
group mean, divided by the group std. Our rollout already runs `n_seeds` episodes in
parallel, so the group is free — this makes GRPO the cheapest of the strong baselines here
(no second network to train).

Same as ppo.py otherwise: independent per-agent actors (no parameter sharing), a clipped
surrogate, several epochs per batch, and greedy evaluation.

The advantage is per-EPISODE (one number per seed per agent), broadcast across time, which is
the group-relative signal REINFORCE-with-a-mean-baseline lacks the normalization of.
"""

import jax
import jax.numpy as jnp

from .. import agent as agent_mod
from ..rollout import rollout_batch, obs_dim
from . import common
from .ppo import _greedy_return          # reuse PPO's greedy evaluation


_HP = {
    "relay_discrete":  dict(lr=3e-3, gamma=0.98, clip=0.2, epochs=4, ent_coef=0.01, hidden=64),
    "robot_consensus": dict(lr=1e-3, gamma=0.98, clip=0.2, epochs=4, ent_coef=0.0,  hidden=64),
}


def default_hparams(env_name):
    return dict(_HP.get(env_name, _HP["relay_discrete"]))


def _group_advantage(rewards, gamma):
    """Group-relative advantage [S,T,N]: per-episode discounted return, normalized across the
    seed group (per agent), broadcast over time.
    rewards [S,T] shared team reward."""
    G = common.discounted_returns(rewards, gamma)      # [S,T]
    ep_return = G[:, 0]                                 # [S] full-episode return per seed
    mean = ep_return.mean()
    std = ep_return.std() + 1e-6
    adv_seed = (ep_return - mean) / std                # [S] group-relative, one per episode
    # broadcast to [S,T,N]: every step/agent in an episode shares that episode's advantage
    S = rewards.shape[0]
    return jnp.broadcast_to(adv_seed[:, None, None], rewards.shape + (1,))  # [S,T,1]


def _actor_loss(actor, obs, actions, adv, old_logp, space, clip, ent_coef):
    """Clipped surrogate + entropy, summed over agents. adv is [S,T,1] broadcast over agents."""
    dist_params = common.actor_params_all(actor, obs)          # [S,T,N,P]
    logp = space.log_prob(dist_params, actions)               # [S,T,N]
    ratio = jnp.exp(logp - old_logp)
    a = jnp.broadcast_to(adv, logp.shape)                     # [S,T,N]
    surrogate = jnp.minimum(ratio * a, jnp.clip(ratio, 1 - clip, 1 + clip) * a).mean((0, 1))
    entropy = space.entropy(dist_params).mean((0, 1))
    return -(surrogate + ent_coef * entropy).sum()


def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, lr=3e-3, gamma=0.98,
          clip=0.2, epochs=4, ent_coef=0.01, hidden=64):
    """Train N independent GRPO agents. Returns {actor, return_curve, final_return}."""
    space = env.spec.action_space
    od = obs_dim(env, net)
    N = env.spec.num_agents

    key, ka = jax.random.split(key)
    actor = agent_mod.init_agents(ka, N, od, space.param_size, hidden)
    m_a, v_a = common.adam_init(actor)
    actor_grad = jax.grad(_actor_loss)

    @jax.jit
    def train_iter(actor, m_a, v_a, t, key):
        key, kr = jax.random.split(key)
        traj = rollout_batch(env, net, actor, kr, n_seeds, horizon)
        obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]
        adv = _group_advantage(rewards, gamma)                     # [S,T,1] critic-free
        old_logp = space.log_prob(common.actor_params_all(actor, obs), actions)

        def epoch(carry, _):
            actor, m_a, v_a = carry
            g = actor_grad(actor, obs, actions, adv, old_logp, space, clip, ent_coef)
            actor, m_a, v_a = common.adam_step(actor, g, m_a, v_a, t, lr)
            return (actor, m_a, v_a), None
        (actor, m_a, v_a), _ = jax.lax.scan(epoch, (actor, m_a, v_a), None, length=epochs)
        return actor, m_a, v_a, key

    curve = []
    for it in range(1, n_iters + 1):
        actor, m_a, v_a, key = train_iter(actor, m_a, v_a, jnp.float32(it), key)
        key, ke = jax.random.split(key)
        curve.append(_greedy_return(env, net, actor, ke, n_seeds, horizon, space))

    return {"actor": actor, "return_curve": curve,
            "final_return": common.final_return(curve, n_iters)}

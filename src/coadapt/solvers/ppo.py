"""ppo.py — from-scratch PPO, one INDEPENDENT learner per agent.

Same decentralized setup as reinforce.py (each agent has its own actor, no parameter
sharing), but with the three things that make PPO strong and stable:
  1. a per-agent CRITIC (a second MLP, reusing agent.forward) that estimates each agent's
     value, giving a low-variance advantage via GAE,
  2. a CLIPPED surrogate objective so each update cannot move the policy too far,
  3. several epochs of minibatch-free full-batch updates per collected rollout.

Everything is vmapped over the agent axis, so the N critics/actors are independent but run in
one call. We reuse agent.py's MLP for BOTH the actor (outputs action-dist params) and the
critic (outputs a single value) — the critic is just an MLP with param_size = 1. This keeps
the change confined to solvers/ (agent.py is untouched).

Evaluation metric (`final_return`) uses GREEDY actions (argmax / distribution mean) so the
reported number reflects the learned policy without exploration noise — this is what lets
PPO get close to the oracle ceiling.
"""

import jax
import jax.numpy as jnp

from .. import agent as agent_mod
from ..rollout import rollout_batch, obs_dim, observation
from . import common


# per-env hyperparameters (kept small and readable; tune on GPU for the full sweep)
_HP = {
    "relay_discrete":  dict(lr=3e-3, gamma=0.98, lam=0.95, clip=0.2, epochs=4,
                            ent_coef=0.01, vf_coef=0.5, hidden=64),
    "robot_consensus": dict(lr=1e-3, gamma=0.98, lam=0.95, clip=0.2, epochs=4,
                            ent_coef=0.0,  vf_coef=0.5, hidden=64),
}


def default_hparams(env_name):
    return dict(_HP.get(env_name, _HP["relay_discrete"]))


def _actor_loss(actor, obs, actions, adv, old_logp, space, clip, ent_coef):
    """Clipped PPO surrogate + entropy bonus, summed over agents (independent per agent)."""
    dist_params = common.actor_params_all(actor, obs)          # [S,T,N,P]
    logp = space.log_prob(dist_params, actions)               # [S,T,N]
    ratio = jnp.exp(logp - old_logp)                          # [S,T,N] importance ratio
    unclipped = ratio * adv
    clipped = jnp.clip(ratio, 1 - clip, 1 + clip) * adv
    surrogate = jnp.minimum(unclipped, clipped).mean(axis=(0, 1))   # [N]
    entropy = space.entropy(dist_params).mean(axis=(0, 1))          # [N]
    per_agent = -(surrogate + ent_coef * entropy)                   # maximize surrogate+ent
    return per_agent.sum()


def _critic_loss(critic, obs, ret):
    """Mean-squared value error, summed over agents (each critic fits its own returns)."""
    values = common.critic_values_all(critic, obs)            # [S,T,N]
    return ((values - ret) ** 2).mean(axis=(0, 1)).sum()


def _greedy_action(space, dist_params):
    """Deterministic action from distribution params: mode of the distribution.
      Discrete       -> argmax logits
      MultiDiscrete  -> argmax per factor
      Box            -> squashed mean
    Kept here (not in spaces.py) so the change stays inside solvers/."""
    from ..spaces import Discrete, MultiDiscrete, Box
    if isinstance(space, Discrete):
        return dist_params.argmax(-1)                              # [N]
    if isinstance(space, MultiDiscrete):
        logits = dist_params.reshape(dist_params.shape[:-1] + (space.F, space.K))
        return logits.argmax(-1)                                   # [N, F]
    if isinstance(space, Box):
        mean, _ = jnp.split(dist_params, 2, axis=-1)
        return space._squash(mean)                                 # [N, D]
    raise TypeError(f"greedy not defined for {type(space).__name__}")


def _greedy_return(env, net, actor, key, n_seeds, horizon, space):
    """Mean per-step team reward using GREEDY actions (no sampling) — the eval metric.
    Reuses the fixed-policy runner from random_oracle so eval matches the reference bounds."""
    from .random_oracle import _run
    def act_fn(obs, key, env, net):
        dist_params = jax.vmap(agent_mod.forward)(actor, obs)      # [N, P]
        return _greedy_action(space, dist_params)
    return _run(env, net, act_fn, key, n_seeds, horizon)


def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, lr=3e-3, gamma=0.98,
          lam=0.95, clip=0.2, epochs=4, ent_coef=0.01, vf_coef=0.5, hidden=64):
    """Train N independent PPO agents. Returns {actor, critic, return_curve, final_return}.
    return_curve[it] is the GREEDY mean per-step team reward (comparable to oracle/random)."""
    space = env.spec.action_space
    od = obs_dim(env, net)
    N = env.spec.num_agents

    key, ka, kc = jax.random.split(key, 3)
    actor = agent_mod.init_agents(ka, N, od, space.param_size, hidden)
    critic = agent_mod.init_agents(kc, N, od, 1, hidden)       # value head: param_size = 1
    m_a, v_a = common.adam_init(actor)
    m_c, v_c = common.adam_init(critic)

    actor_grad = jax.grad(_actor_loss)
    critic_grad = jax.grad(_critic_loss)

    @jax.jit
    def train_iter(actor, critic, m_a, v_a, m_c, v_c, t, key):
        key, kr = jax.random.split(key)
        traj = rollout_batch(env, net, actor, kr, n_seeds, horizon)
        obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]

        # advantage from the critic (GAE), standardized per agent; old log-probs are fixed
        values = common.critic_values_all(critic, obs)                 # [S,T,N]
        adv, ret = common.gae(rewards, values, gamma, lam)             # [S,T,N] each
        adv = common.standardize_per_agent(adv)
        old_dp = common.actor_params_all(actor, obs)
        old_logp = space.log_prob(old_dp, actions)                     # [S,T,N] frozen

        # several PPO epochs on the same batch
        def epoch(carry, _):
            actor, critic, m_a, v_a, m_c, v_c = carry
            g_a = actor_grad(actor, obs, actions, adv, old_logp, space, clip, ent_coef)
            actor, m_a, v_a = common.adam_step(actor, g_a, m_a, v_a, t, lr)
            g_c = critic_grad(critic, obs, ret)
            critic, m_c, v_c = common.adam_step(critic, g_c, m_c, v_c, t, vf_coef * lr)
            return (actor, critic, m_a, v_a, m_c, v_c), None
        (actor, critic, m_a, v_a, m_c, v_c), _ = jax.lax.scan(
            epoch, (actor, critic, m_a, v_a, m_c, v_c), None, length=epochs)
        return actor, critic, m_a, v_a, m_c, v_c, key

    curve = []
    for it in range(1, n_iters + 1):
        actor, critic, m_a, v_a, m_c, v_c, key = train_iter(
            actor, critic, m_a, v_a, m_c, v_c, jnp.float32(it), key)
        key, ke = jax.random.split(key)
        curve.append(_greedy_return(env, net, actor, ke, n_seeds, horizon, space))

    return {"actor": actor, "critic": critic, "return_curve": curve,
            "final_return": common.final_return(curve, n_iters)}

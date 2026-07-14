"""common.py — shared building blocks for the from-scratch solvers.

Kept in one place so every solver (ppo, grpo, trpo, recurrent) reads the same way and we do
not repeat the returns / GAE / Adam code. Nothing here touches the environment or the agent
definition — these are pure array helpers.
"""

import jax
import jax.numpy as jnp

from .. import agent as agent_mod


# ------------------------------------------------------------------- returns / advantages
def discounted_returns(rewards, gamma):
    """rewards [S, T] -> discounted-to-go G [S, T] (reverse scan over time)."""
    def step(carry, r_t):
        carry = r_t + gamma * carry
        return carry, carry
    _, G_rev = jax.lax.scan(step, jnp.zeros(rewards.shape[0]), jnp.flip(rewards, 1).T)
    return jnp.flip(G_rev.T, 1)


def gae(rewards, values, gamma, lam):
    """Generalized Advantage Estimation.

    rewards [S, T]        shared team reward
    values  [S, T, N]     per-agent value estimates
    returns adv [S, T, N], ret [S, T, N]  (ret = adv + values, the critic target)
    """
    r = rewards[:, :, None]                              # [S, T, 1] broadcast to agents
    # value of the next step; 0 after the last step (fixed-horizon bootstrap)
    v_next = jnp.concatenate([values[:, 1:], jnp.zeros_like(values[:, :1])], axis=1)
    delta = r + gamma * v_next - values                 # [S, T, N] TD residual

    def step(carry, d_t):
        carry = d_t + gamma * lam * carry
        return carry, carry
    # scan backwards over time (axis 1). Move T to the front for the scan.
    d_rev = jnp.flip(delta, 1).transpose(1, 0, 2)       # [T, S, N]
    _, adv_rev = jax.lax.scan(step, jnp.zeros_like(values[:, 0]), d_rev)
    adv = jnp.flip(adv_rev.transpose(1, 0, 2), 1)       # [S, T, N]
    return adv, adv + values


def standardize_per_agent(adv):
    """Zero-mean/unit-std per agent over the (seed, time) batch — stabilizes the gradient."""
    mean = adv.mean(axis=(0, 1), keepdims=True)
    std = adv.std(axis=(0, 1), keepdims=True) + 1e-6
    return (adv - mean) / std


# ------------------------------------------------------------------------ Adam (by hand)
def adam_init(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return m, v


def adam_step(params, grads, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam update over a whole pytree (per-parameter, hence per-agent)."""
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, v, grads)
    mhat = jax.tree_util.tree_map(lambda m_: m_ / (1 - b1 ** t), m)
    vhat = jax.tree_util.tree_map(lambda v_: v_ / (1 - b2 ** t), v)
    params = jax.tree_util.tree_map(
        lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, mhat, vhat)
    return params, m, v


# --------------------------------------------------------- per-(seed,time,agent) forwards
def actor_params_all(actor, obs):
    """Run every agent's actor over a batched obs [S,T,N,obs_dim] -> dist params [S,T,N,P].
    vmap innermost over the agent axis, then over T, then over S."""
    per_step = lambda o: jax.vmap(agent_mod.forward)(actor, o)     # [N,obs]->[N,P]
    return jax.vmap(jax.vmap(per_step))(obs)


def critic_values_all(critic, obs):
    """Run every agent's critic over obs [S,T,N,obs_dim] -> values [S,T,N]."""
    per_step = lambda o: jax.vmap(agent_mod.forward)(critic, o)[:, 0]   # [N,obs]->[N]
    return jax.vmap(jax.vmap(per_step))(obs)


def final_return(curve, n_iters):
    """Mean per-step team reward over the last 10% of iterations (same metric for all
    solvers, so the comparison table is apples-to-apples)."""
    k = max(1, n_iters // 10)
    return float(sum(curve[-k:]) / k)

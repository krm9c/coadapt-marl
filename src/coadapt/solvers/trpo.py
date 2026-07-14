"""trpo.py — Trust Region Policy Optimization, from scratch, one INDEPENDENT learner per agent.

TRPO takes the largest policy step that stays within a KL "trust region" of the current
policy. For a single agent, each iteration solves:

    maximize   surrogate advantage
    subject to mean_KL(old || new) <= delta

via the natural gradient:  step direction = F^{-1} g (g = policy gradient, F = Fisher matrix).
We never form F; we solve `F x = g` with CONJUGATE GRADIENT using Fisher-vector products, then
a backtracking LINE SEARCH scales the step so the KL constraint holds and the surrogate improves.

STRICT DECENTRALIZATION: the entire TRPO update (gradient, CG, trust-region step-scale, and the
accept/reject line search) is defined for ONE agent on ONE agent's own trajectory, then vmapped
over the agent axis. So each agent has its own natural-gradient direction, its OWN trust-region
scale, and its OWN accept decision — no agent's update depends on another's curvature or KL.
(The earlier version summed KL/surrogate over agents and used a single global step-scale and a
joint accept, which coupled the agents; that is fixed here.)

A per-agent critic (like PPO) supplies the GAE advantage. The critic MSE is a sum of per-agent
terms, so its gradient is also independent per agent.
"""

import jax
import jax.numpy as jnp

from .. import agent as agent_mod
from ..rollout import rollout_batch, obs_dim
from . import common
from .ppo import _greedy_return


_HP = {
    "relay_discrete":  dict(gamma=0.98, lam=0.95, delta=0.01, cg_iters=10,
                            vf_lr=3e-3, vf_epochs=4, hidden=64),
    "robot_consensus": dict(gamma=0.98, lam=0.95, delta=0.01, cg_iters=10,
                            vf_lr=1e-3, vf_epochs=4, hidden=64),
}


def default_hparams(env_name):
    return dict(_HP.get(env_name, _HP["relay_discrete"]))


# ---------------------------------------------------- pytree vector helpers (single agent)
def _tree_dot(a, b):
    leaves = jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: (x * y).sum(), a, b))
    return sum(leaves)


def _tree_add(a, b, s=1.0):
    return jax.tree_util.tree_map(lambda x, y: x + s * y, a, b)


def _tree_scale(a, s):
    return jax.tree_util.tree_map(lambda x: x * s, a)


def _conjugate_gradient(fvp, b, iters):
    """Solve F x = b with conjugate gradient; fvp(v) = F v. Operates on ONE agent's pytree."""
    x = jax.tree_util.tree_map(jnp.zeros_like, b)
    r = b                                   # residual = b - F x, with x = 0
    p = r
    rdotr = _tree_dot(r, r)

    def body(carry, _):
        x, r, p, rdotr = carry
        Fp = fvp(p)
        alpha = rdotr / (_tree_dot(p, Fp) + 1e-10)
        x = _tree_add(x, p, alpha)
        r = _tree_add(r, Fp, -alpha)
        new_rdotr = _tree_dot(r, r)
        p = _tree_add(r, p, new_rdotr / (rdotr + 1e-10))
        return (x, r, p, new_rdotr), None

    (x, _, _, _), _ = jax.lax.scan(body, (x, r, p, rdotr), None, length=iters)
    return x


# ---------------------------------------------- single-agent surrogate + KL (no agent axis)
def _surrogate_one(params, obs, actions, adv, old_logp, space):
    """Importance-weighted advantage for ONE agent. obs [S,T,obs_dim], adv/old_logp [S,T]."""
    dp = agent_mod.forward(params, obs)               # [S,T,P]
    ratio = jnp.exp(space.log_prob(dp, actions) - old_logp)
    return (ratio * adv).mean()                       # scalar (this agent only)


def _kl_one(params, ref, obs, space):
    """Mean KL(ref || params) for ONE agent over its (seed,time) batch -> scalar."""
    from ..spaces import Discrete, MultiDiscrete, Box
    dp = agent_mod.forward(params, obs)
    dp_ref = jax.lax.stop_gradient(agent_mod.forward(ref, obs))
    if isinstance(space, MultiDiscrete):
        shp = dp.shape[:-1] + (space.F, space.K)
        lp = jax.nn.log_softmax(dp.reshape(shp), -1)
        lp_ref = jax.nn.log_softmax(dp_ref.reshape(shp), -1)
        kl = (jnp.exp(lp_ref) * (lp_ref - lp)).sum(-1).sum(-1)     # [S,T]
    elif isinstance(space, Discrete):
        lp = jax.nn.log_softmax(dp, -1)
        lp_ref = jax.nn.log_softmax(dp_ref, -1)
        kl = (jnp.exp(lp_ref) * (lp_ref - lp)).sum(-1)             # [S,T]
    elif isinstance(space, Box):
        m, ls = jnp.split(dp, 2, -1); m_r, ls_r = jnp.split(dp_ref, 2, -1)
        ls = jnp.clip(ls, -5, 2); ls_r = jnp.clip(ls_r, -5, 2)
        var, var_r = jnp.exp(2 * ls), jnp.exp(2 * ls_r)
        kl = (ls - ls_r + (var_r + (m_r - m) ** 2) / (2 * var) - 0.5).sum(-1)   # [S,T]
    else:
        raise TypeError(type(space).__name__)
    return kl.mean()


def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, gamma=0.98, lam=0.95,
          delta=0.01, cg_iters=10, vf_lr=3e-3, vf_epochs=4, hidden=64):
    """Train N independent TRPO agents. Returns {policy, critic, return_curve, final_return}."""
    space = env.spec.action_space
    od = obs_dim(env, net)
    N = env.spec.num_agents
    fracs = 0.5 ** jnp.arange(6)                       # line-search backtracking fractions

    key, ka, kc = jax.random.split(key, 3)
    actor = agent_mod.init_agents(ka, N, od, space.param_size, hidden)
    critic = agent_mod.init_agents(kc, N, od, 1, hidden)
    m_c, v_c = common.adam_init(critic)
    critic_grad = jax.grad(lambda c, o, r: ((common.critic_values_all(c, o) - r) ** 2)
                           .mean((0, 1)).sum())

    def agent_update(params, obs, actions, adv, old_logp):
        """The full TRPO step for ONE agent (vmapped over the agent axis below)."""
        g = jax.grad(_surrogate_one)(params, obs, actions, adv, old_logp, space)

        # Fisher-vector product for THIS agent: F v = d/dp[(d KL/dp) . v]
        def fvp(v):
            _, hvp = jax.jvp(lambda p: jax.grad(_kl_one)(p, params, obs, space),
                             (params,), (v,))
            return _tree_add(hvp, v, 1e-2)            # damping for stability

        step_dir = _conjugate_gradient(fvp, g, cg_iters)          # F^{-1} g
        sFs = _tree_dot(step_dir, fvp(step_dir))                  # this agent's curvature
        full_step = _tree_scale(step_dir, jnp.sqrt(2.0 * delta / (sFs + 1e-10)))
        old_surr = _surrogate_one(params, obs, actions, adv, old_logp, space)

        # backtracking line search — this agent's OWN accept decision
        def pick(carry, frac):
            acc, done = carry
            cand = _tree_add(params, full_step, frac)
            kl = _kl_one(cand, params, obs, space)
            surr = _surrogate_one(cand, obs, actions, adv, old_logp, space)
            take = (kl <= delta) & (surr > old_surr) & (~done)
            acc = jax.tree_util.tree_map(lambda a, c: jnp.where(take, c, a), acc, cand)
            return (acc, done | take), None
        (new_params, _), _ = jax.lax.scan(pick, (params, jnp.bool_(False)), fracs)
        return new_params

    @jax.jit
    def train_iter(actor, critic, m_c, v_c, t, key):
        key, kr = jax.random.split(key)
        traj = rollout_batch(env, net, actor, kr, n_seeds, horizon)
        obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]

        values = common.critic_values_all(critic, obs)
        adv, ret = common.gae(rewards, values, gamma, lam)
        adv = common.standardize_per_agent(adv)
        old_logp = space.log_prob(common.actor_params_all(actor, obs), actions)   # [S,T,N]

        # vmap the per-agent TRPO update over the agent axis:
        #   params leaves are [N,...] (axis 0); obs/actions/adv/old_logp put agents on axis 2.
        actor = jax.vmap(agent_update, in_axes=(0, 2, 2, 2, 2))(
            actor, obs, actions, adv, old_logp)

        # critic update (per-agent MSE summed -> independent per agent)
        def vf_epoch(carry, _):
            critic, m_c, v_c = carry
            gc = critic_grad(critic, obs, ret)
            critic, m_c, v_c = common.adam_step(critic, gc, m_c, v_c, t, vf_lr)
            return (critic, m_c, v_c), None
        (critic, m_c, v_c), _ = jax.lax.scan(vf_epoch, (critic, m_c, v_c), None, length=vf_epochs)
        return actor, critic, m_c, v_c, key

    curve = []
    for it in range(1, n_iters + 1):
        actor, critic, m_c, v_c, key = train_iter(actor, critic, m_c, v_c, jnp.float32(it), key)
        key, ke = jax.random.split(key)
        curve.append(_greedy_return(env, net, actor, ke, n_seeds, horizon, space))

    return {"policy": actor, "critic": critic, "return_curve": curve,
            "final_return": common.final_return(curve, n_iters)}

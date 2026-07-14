"""trpo.py — Trust Region Policy Optimization, from scratch, per agent.

TRPO takes the largest policy step that stays within a KL "trust region" of the current
policy. Instead of a clipped surrogate (PPO) it solves, each iteration:

    maximize   surrogate advantage
    subject to mean_KL(old || new) <= delta

via the natural gradient:  step direction = F^{-1} g, where g is the policy-gradient and F is
the Fisher information matrix. We never form F; we solve `F x = g` with CONJUGATE GRADIENT
using Fisher-vector products (F v = grad of the KL-gradient dotted with v). A backtracking
LINE SEARCH then scales the step so the KL constraint holds and the surrogate improves.

We keep a per-agent CRITIC (like PPO) for a GAE advantage. The TRPO machinery (CG, FVP, line
search) is applied to the ENTIRE stacked actor pytree at once; because each agent's loss and
KL depend only on its own parameters, the natural-gradient step is block-diagonal across
agents — i.e. still independent learners, computed together.

This is the heaviest baseline; kept as readable as the math allows, with each step named.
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


# ---- pytree <-> flat vector helpers (CG works on a flat vector per... we keep it as a pytree)
def _tree_dot(a, b):
    """Inner product of two pytrees (sum of elementwise products)."""
    leaves = jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: (x * y).sum(), a, b))
    return sum(leaves)


def _tree_add(a, b, s=1.0):
    return jax.tree_util.tree_map(lambda x, y: x + s * y, a, b)


def _tree_scale(a, s):
    return jax.tree_util.tree_map(lambda x: x * s, a)


def _conjugate_gradient(fvp, b, iters):
    """Solve F x = b for x using conjugate gradient, where fvp(v) = F v. All pytrees."""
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


def _surrogate(actor, obs, actions, adv, old_logp, space):
    """Mean importance-weighted advantage (the thing TRPO maximizes), summed over agents."""
    dp = common.actor_params_all(actor, obs)
    logp = space.log_prob(dp, actions)
    ratio = jnp.exp(logp - old_logp)
    return (ratio * adv).mean(axis=(0, 1)).sum()


def _mean_kl(actor, ref_actor, obs, space):
    """Mean KL(ref || actor) over the batch, summed over agents. Uses a generic
    logit/gaussian KL via the distribution params (categorical or diagonal Gaussian)."""
    from ..spaces import Discrete, MultiDiscrete, Box
    dp = common.actor_params_all(actor, obs)          # [S,T,N,P]
    dp_ref = jax.lax.stop_gradient(common.actor_params_all(ref_actor, obs))

    if isinstance(space, (Discrete, MultiDiscrete)):
        # categorical KL summed over factors if MultiDiscrete
        if isinstance(space, MultiDiscrete):
            shp = dp.shape[:-1] + (space.F, space.K)
            lp = jax.nn.log_softmax(dp.reshape(shp), -1)
            lp_ref = jax.nn.log_softmax(dp_ref.reshape(shp), -1)
            p_ref = jnp.exp(lp_ref)
            kl = (p_ref * (lp_ref - lp)).sum(-1).sum(-1)      # [S,T,N]
        else:
            lp = jax.nn.log_softmax(dp, -1)
            lp_ref = jax.nn.log_softmax(dp_ref, -1)
            p_ref = jnp.exp(lp_ref)
            kl = (p_ref * (lp_ref - lp)).sum(-1)              # [S,T,N]
    elif isinstance(space, Box):
        m, ls = jnp.split(dp, 2, -1); m_r, ls_r = jnp.split(dp_ref, 2, -1)
        ls = jnp.clip(ls, -5, 2); ls_r = jnp.clip(ls_r, -5, 2)
        var = jnp.exp(2 * ls); var_r = jnp.exp(2 * ls_r)
        # KL(N_ref || N) for diagonal Gaussians, summed over dims
        kl = (ls - ls_r + (var_r + (m_r - m) ** 2) / (2 * var) - 0.5).sum(-1)  # [S,T,N]
    else:
        raise TypeError(type(space).__name__)
    return kl.mean(axis=(0, 1)).sum()


def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, gamma=0.98, lam=0.95,
          delta=0.01, cg_iters=10, vf_lr=3e-3, vf_epochs=4, hidden=64):
    """Train N independent TRPO agents. Returns {actor, critic, return_curve, final_return}."""
    space = env.spec.action_space
    od = obs_dim(env, net)
    N = env.spec.num_agents

    key, ka, kc = jax.random.split(key, 3)
    actor = agent_mod.init_agents(ka, N, od, space.param_size, hidden)
    critic = agent_mod.init_agents(kc, N, od, 1, hidden)
    m_c, v_c = common.adam_init(critic)
    critic_grad = jax.grad(lambda c, o, r: ((common.critic_values_all(c, o) - r) ** 2)
                           .mean((0, 1)).sum())

    @jax.jit
    def train_iter(actor, critic, m_c, v_c, t, key):
        key, kr = jax.random.split(key)
        traj = rollout_batch(env, net, actor, kr, n_seeds, horizon)
        obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]

        values = common.critic_values_all(critic, obs)
        adv, ret = common.gae(rewards, values, gamma, lam)
        adv = common.standardize_per_agent(adv)
        old_logp = space.log_prob(common.actor_params_all(actor, obs), actions)

        # policy gradient g of the surrogate at the current actor
        g = jax.grad(_surrogate)(actor, obs, actions, adv, old_logp, space)

        # Fisher-vector product: F v = grad_x [ (grad_x KL) . v ] at x = actor
        def fvp(v):
            kl_grad = jax.grad(_mean_kl)(actor, actor, obs, space)
            _, hvp = jax.jvp(lambda a: jax.grad(_mean_kl)(a, actor, obs, space),
                             (actor,), (v,))
            return _tree_add(hvp, v, 1e-2)          # damping for numerical stability

        step_dir = _conjugate_gradient(fvp, g, cg_iters)      # F^{-1} g
        # scale to the trust region: sqrt(2 delta / (s^T F s))
        sFs = _tree_dot(step_dir, fvp(step_dir))
        step_scale = jnp.sqrt(2.0 * delta / (sFs + 1e-10))
        full_step = _tree_scale(step_dir, step_scale)

        # backtracking line search: shrink until KL <= delta and surrogate improves
        old_surr = _surrogate(actor, obs, actions, adv, old_logp, space)
        def try_step(frac):
            cand = _tree_add(actor, full_step, frac)
            kl = _mean_kl(cand, actor, obs, space)
            surr = _surrogate(cand, obs, actions, adv, old_logp, space)
            ok = (kl <= delta * N) & (surr > old_surr)         # N agents summed
            return ok, cand
        # try fractions 1, 0.5, 0.25, ... ; take the first that passes, else no step
        fracs = 0.5 ** jnp.arange(6)
        def pick(carry, frac):
            chosen, actor_acc, done = carry
            ok, cand = try_step(frac)
            take = ok & (~done)
            actor_acc = jax.tree_util.tree_map(
                lambda a, c: jnp.where(take, c, a), actor_acc, cand)
            return (chosen | take, actor_acc, done | take), None
        (_, actor, _), _ = jax.lax.scan(pick, (jnp.bool_(False), actor, jnp.bool_(False)), fracs)

        # critic update (plain Adam, several epochs)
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

    return {"actor": actor, "critic": critic, "return_curve": curve,
            "final_return": common.final_return(curve, n_iters)}

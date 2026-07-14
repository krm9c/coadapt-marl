"""reinforce.py — REINFORCE written from scratch, one INDEPENDENT learner per agent.

No RL library. The only borrowed machinery is `jax.grad` for autodiff; the algorithm
(returns, baseline, loss, Adam update) is all here in plain code so the flow is readable.

Why "one independent learner per agent":
  - The reward is a shared team scalar (cooperative task), so at time t every agent sees the
    same reward r_t. We form the discounted return G_t from that shared reward.
  - But each agent has its OWN policy parameters and its OWN log-probs. Agent i's loss uses
    only agent i's log-probs and its own baseline; we take the gradient of agent i's loss
    w.r.t. agent i's parameters ONLY. There is no pooling of gradients across agents.
  - Concretely: we build a per-agent loss, then `jax.grad` w.r.t. the stacked agent pytree.
    Because agent i's loss depends only on agent i's leaves, the gradient for agent j's
    leaves comes only from agent j — the learners are independent, just computed in one
    vectorised call.

Optimizer: plain Adam, hand-coded, with per-parameter moment estimates stored alongside the
policy parameters (same pytree shape).
"""

import jax
import jax.numpy as jnp

from .. import agent as agent_mod
from ..rollout import rollout_batch, obs_dim


# --------------------------------------------------------------------- returns + loss
def _discounted_returns(rewards, gamma):
    """rewards: [S, T] shared team reward. Returns G: [S, T] discounted-to-go.
    Done with a reverse scan (readable and JAX-friendly)."""
    def step(carry, r_t):
        carry = r_t + gamma * carry          # G_t = r_t + gamma * G_{t+1}
        return carry, carry
    # scan over time reversed; carry starts at 0 (episode ends with bootstrap 0)
    rev = jnp.flip(rewards, axis=1)          # [S, T] reversed in time
    _, G_rev = jax.lax.scan(step, jnp.zeros(rewards.shape[0]), rev.T)  # scan over T axis
    return jnp.flip(G_rev.T, axis=1)         # back to [S, T]


def _policy_loss(agents, traj, action_space, gamma, ent_coef):
    """The total loss whose gradient gives every agent's REINFORCE update.

    We RE-COMPUTE log-probs from the stored obs/actions so the loss is differentiable in
    `agents` (the rollout used sampled logp with no graph). Each agent's advantage uses the
    shared return minus that agent's own baseline, standardized for stable gradients. A small
    entropy bonus keeps exploration alive (important for the continuous Gaussian policy).

    traj fields (batched): obs [S,T,N,obs_dim], actions [S,T,N,...], reward [S,T].
    """
    obs = traj["obs"]                        # [S, T, N, obs_dim]
    actions = traj["actions"]                # [S, T, N, ...]
    rewards = traj["reward"]                 # [S, T]

    # G_t is shared across agents (team reward). Broadcast to [S, T, N] later.
    G = _discounted_returns(rewards, gamma)  # [S, T]

    # recompute dist params for every (s,t,agent): vmap the single-agent forward over agents,
    # and map that over the S and T axes.
    def params_for_agents(obs_snt):          # obs_snt: [N, obs_dim] -> [N, param_size]
        return jax.vmap(agent_mod.forward)(agents, obs_snt)
    dist_params = jax.vmap(jax.vmap(params_for_agents))(obs)   # [S, T, N, param_size]

    logp = action_space.log_prob(dist_params, actions)         # [S, T, N]

    # Advantage = discounted return minus a per-agent baseline, then standardized over the
    # batch (per agent). Standardizing keeps the gradient scale sane for both action types.
    G_n = jnp.broadcast_to(G[:, :, None], logp.shape)          # [S, T, N]
    mean = G_n.mean(axis=(0, 1), keepdims=True)                # [1,1,N] per-agent baseline
    std = G_n.std(axis=(0, 1), keepdims=True) + 1e-6
    adv = jax.lax.stop_gradient((G_n - mean) / std)            # [S, T, N]

    # Per-agent REINFORCE loss with an entropy bonus. Summed over agents to make one scalar
    # for jax.grad; agent i's terms depend only on agent i's params, so the gradient stays
    # independent per agent (that is the "independent learners" property).
    entropy = action_space.entropy(dist_params)               # [S, T, N]
    per_agent_loss = -(logp * adv).mean(axis=(0, 1)) - ent_coef * entropy.mean(axis=(0, 1))
    return per_agent_loss.sum()


# ------------------------------------------------------------------------ Adam (by hand)
def _adam_init(agents):
    """Zero first/second moment estimates, same pytree shape as the parameters."""
    m = jax.tree_util.tree_map(jnp.zeros_like, agents)
    v = jax.tree_util.tree_map(jnp.zeros_like, agents)
    return m, v


def _adam_step(agents, grads, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam update over the whole stacked pytree (per-parameter, so per-agent)."""
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, v, grads)
    mhat = jax.tree_util.tree_map(lambda m_: m_ / (1 - b1 ** t), m)
    vhat = jax.tree_util.tree_map(lambda v_: v_ / (1 - b2 ** t), v)
    agents = jax.tree_util.tree_map(
        lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), agents, mhat, vhat)
    return agents, m, v


# Per-env hyperparameters. Discrete likes a small entropy bonus; the continuous Gaussian is
# higher-variance so it uses a gentler learning rate and no entropy bonus.
_HP = {
    "relay_discrete":  dict(lr=5e-3, ent_coef=0.01, gamma=0.98),
    "robot_consensus": dict(lr=3e-3, ent_coef=0.0,  gamma=0.98),
}


def default_hparams(env_name):
    """Sensible hyperparameters for this env (falls back to the discrete defaults)."""
    return dict(_HP.get(env_name, _HP["relay_discrete"]))


# ------------------------------------------------------------------------------- solve
def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, lr=3e-3, gamma=0.98,
          hidden=32, ent_coef=0.01):
    """Train N independent REINFORCE agents on `env` communicating over `net`.

    Returns {"agents", "return_curve", "final_return"} where return_curve[it] is the mean
    per-step team reward at iteration it (so it is comparable to the random/oracle baselines).
    """
    space = env.spec.action_space
    od = obs_dim(env, net)

    key, ki = jax.random.split(key)
    agents = agent_mod.init_agents(ki, env.spec.num_agents, od, space.param_size, hidden)
    m, v = _adam_init(agents)

    # one training iteration, jitted for speed: collect a batch, compute grad, Adam step.
    loss_and_grad = jax.value_and_grad(_policy_loss)

    @jax.jit
    def train_iter(agents, m, v, t, key):
        key, kr = jax.random.split(key)
        traj = rollout_batch(env, net, agents, kr, n_seeds, horizon)
        loss, grads = loss_and_grad(agents, traj, space, gamma, ent_coef)
        agents, m, v = _adam_step(agents, grads, m, v, t, lr)
        mean_reward = traj["reward"].mean()        # mean per-step team reward this batch
        return agents, m, v, key, mean_reward

    curve = []
    for it in range(1, n_iters + 1):
        agents, m, v, key, mean_reward = train_iter(agents, m, v, jnp.float32(it), key)
        curve.append(float(mean_reward))

    return {
        "agents": agents,
        "return_curve": curve,
        "final_return": float(sum(curve[-max(1, n_iters // 10):]) / max(1, n_iters // 10)),
    }

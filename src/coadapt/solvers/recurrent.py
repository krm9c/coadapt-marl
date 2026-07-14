"""recurrent.py — PPO with a self-contained per-agent GRU (a belief over stale messages).

This is the partial-observability baseline. Memoryless policies cannot integrate DELAYED
messages into an estimate of the moving target, so they hit a structural ceiling below the
oracle. A recurrent policy carries a hidden state through time, letting each agent build a
belief from the history of its own (stale) observations — the standard POMDP remedy.

Constraint honored: the recurrence lives ENTIRELY inside this solver. It defines its own GRU
parameters and its own rollout; it does NOT modify agent.py or the environment. The problem
setup (env, network, obs) is unchanged — only the policy that consumes the obs has memory.

Each agent has its OWN GRU + heads (no parameter sharing), all stacked on a leading [N,...]
axis and vmapped, exactly like the memoryless agents. We reuse the environment/network step
functions but run our own scan so we can thread the hidden state.
"""

import jax
import jax.numpy as jnp

from ..rollout import observation, obs_dim
from ..network import Network
from . import common


_HP = {
    "relay_discrete":  dict(lr=3e-3, gamma=0.98, lam=0.95, clip=0.2, epochs=4,
                            ent_coef=0.01, vf_coef=0.5, hidden=64),
    "robot_consensus": dict(lr=1e-3, gamma=0.98, lam=0.95, clip=0.2, epochs=4,
                            ent_coef=0.0,  vf_coef=0.5, hidden=64),
}


def default_hparams(env_name):
    return dict(_HP.get(env_name, _HP["relay_discrete"]))


# --------------------------------------------------------------- one agent's GRU policy net
def _init_one(key, obs_dim, param_size, hidden):
    """Parameters for ONE agent: input encoder -> GRU cell -> actor head + critic head."""
    ks = jax.random.split(key, 6)
    g = lambda k, shp: jax.random.normal(k, shp) * (1.0 / jnp.sqrt(shp[0]))
    return {
        "enc": g(ks[0], (obs_dim, hidden)), "enc_b": jnp.zeros((hidden,)),
        # GRU weights (update z, reset r, candidate h): input->3H and hidden->3H
        "wi": g(ks[1], (hidden, 3 * hidden)), "wh": g(ks[2], (hidden, 3 * hidden)),
        "gb": jnp.zeros((3 * hidden,)),
        "pi": g(ks[3], (hidden, param_size)), "pi_b": jnp.zeros((param_size,)),
        "vf": g(ks[4], (hidden, 1)), "vf_b": jnp.zeros((1,)),
    }


def _init_agents(key, N, obs_dim, param_size, hidden):
    keys = jax.random.split(key, N)
    return jax.vmap(lambda k: _init_one(k, obs_dim, param_size, hidden))(keys)


def _gru_step(p, x, h):
    """One GRU update for ONE agent. x:[obs_dim], h:[hidden] -> (dist_params, value, h')."""
    e = jnp.tanh(x @ p["enc"] + p["enc_b"])              # encode obs -> [hidden]
    gates = e @ p["wi"] + h @ p["wh"] + p["gb"]          # [3H]
    H = h.shape[-1]
    z = jax.nn.sigmoid(gates[:H])                        # update gate
    r = jax.nn.sigmoid(gates[H:2 * H])                   # reset gate
    hcand = jnp.tanh(e @ p["wi"][:, 2 * H:] + (r * h) @ p["wh"][:, 2 * H:] + p["gb"][2 * H:])
    h_new = (1 - z) * h + z * hcand                      # [hidden]
    dist_params = h_new @ p["pi"] + p["pi_b"]            # [param_size]
    value = (h_new @ p["vf"] + p["vf_b"])[0]             # scalar
    return dist_params, value, h_new


# --------------------------------------------------------------- recurrent rollout (its own)
def _rollout(env, net, agents, key, horizon, hidden, space, greedy=False):
    """Run one episode carrying a per-agent GRU hidden state. Returns a traj dict with
    obs/actions/logp/value/reward, each [T, N, ...]. If greedy, take the distribution mode."""
    from .ppo import _greedy_action
    N = env.spec.num_agents
    kr, kloop = jax.random.split(key)
    meas, world = env.reset(kr)
    net_state = net.init_state()
    h0 = jnp.zeros((N, hidden))

    def one_round(carry, _):
        meas, world, net_state, h, key = carry
        key, ka, ks = jax.random.split(key, 3)
        obs = observation(meas, net.ping_channel(net_state))          # [N, obs_dim]
        # all agents' GRU step at once (vmap over agent axis)
        dist_params, value, h_new = jax.vmap(_gru_step)(agents, obs, h)
        if greedy:
            actions = _greedy_action(space, dist_params)
        else:
            keys = jax.random.split(ka, N)
            actions = jax.vmap(space.sample)(dist_params, keys)
        logp = space.log_prob(dist_params, actions)                   # [N]
        meas2, world2, reward, done, info = env.step(ks, world, actions)
        feature = space.feature(actions)
        message = net.make_message(feature, dist_params)
        net2 = net.push(net_state, message)
        rec = {"obs": obs, "actions": actions, "logp": logp, "value": value, "reward": reward}
        return (meas2, world2, net2, h_new, key), rec

    _, traj = jax.lax.scan(one_round, (meas, world, net_state, h0, kloop), None, length=horizon)
    return traj


def _rollout_batch(env, net, agents, key, n_seeds, horizon, hidden, space, greedy=False):
    keys = jax.random.split(key, n_seeds)
    return jax.vmap(lambda k: _rollout(env, net, agents, k, horizon, hidden, space, greedy))(keys)


# ---------------------------------------------------------------- losses (recompute w/ scan)
def _forward_seq(agents, obs, hidden):
    """Re-run the GRU over a stored obs sequence to get differentiable dist_params + values.
    obs [S,T,N,obs_dim] -> dist_params [S,T,N,P], values [S,T,N]. Scans over time per seed."""
    N = obs.shape[2]

    def per_seed(obs_TN):                        # obs_TN: [T, N, obs_dim]
        def step(h, o_t):                        # o_t: [N, obs_dim]
            dp, val, h_new = jax.vmap(_gru_step)(agents, o_t, h)
            return h_new, (dp, val)
        h0 = jnp.zeros((N, agents["enc"].shape[-1]))   # zero initial hidden per agent
        _, (dp, val) = jax.lax.scan(step, h0, obs_TN)
        return dp, val                           # [T,N,P], [T,N]

    dp, val = jax.vmap(per_seed)(obs)            # [S,T,N,P], [S,T,N]
    return dp, val


def _actor_loss(agents, obs, actions, adv, old_logp, space, clip, ent_coef, hidden):
    dp, _ = _forward_seq(agents, obs, hidden)
    logp = space.log_prob(dp, actions)
    ratio = jnp.exp(logp - old_logp)
    surr = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv).mean((0, 1))
    ent = space.entropy(dp).mean((0, 1))
    return -(surr + ent_coef * ent).sum()


def _critic_loss(agents, obs, ret, hidden):
    _, val = _forward_seq(agents, obs, hidden)
    return ((val - ret) ** 2).mean((0, 1)).sum()


def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, lr=3e-3, gamma=0.98,
          lam=0.95, clip=0.2, epochs=4, ent_coef=0.01, vf_coef=0.5, hidden=64):
    """Train N independent recurrent-PPO agents. Returns {agents, return_curve, final_return}.
    Actor and critic share the GRU trunk (one net per agent with two heads)."""
    space = env.spec.action_space
    horizon = env.spec.horizon if horizon is None else horizon
    od = obs_dim(env, net)
    N = env.spec.num_agents

    key, ki = jax.random.split(key)
    agents = _init_agents(ki, N, od, space.param_size, hidden)
    m, v = common.adam_init(agents)
    actor_grad = jax.grad(_actor_loss)
    critic_grad = jax.grad(_critic_loss)

    @jax.jit
    def train_iter(agents, m, v, t, key):
        key, kr = jax.random.split(key)
        traj = _rollout_batch(env, net, agents, kr, n_seeds, horizon, hidden, space)
        obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]
        values = traj["value"]                                     # [S,T,N] from the rollout
        adv, ret = common.gae(rewards, values, gamma, lam)
        adv = common.standardize_per_agent(adv)
        old_logp = traj["logp"]                                    # [S,T,N] frozen

        def epoch(carry, _):
            agents, m, v = carry
            g_a = actor_grad(agents, obs, actions, adv, old_logp, space, clip, ent_coef, hidden)
            agents, m, v = common.adam_step(agents, g_a, m, v, t, lr)
            g_c = critic_grad(agents, obs, ret, hidden)
            agents, m, v = common.adam_step(agents, g_c, m, v, t, vf_coef * lr)
            return (agents, m, v), None
        (agents, m, v), _ = jax.lax.scan(epoch, (agents, m, v), None, length=epochs)
        return agents, m, v, key

    curve = []
    for it in range(1, n_iters + 1):
        agents, m, v, key = train_iter(agents, m, v, jnp.float32(it), key)
        key, ke = jax.random.split(key)
        # greedy eval rollout (mean per-step team reward)
        traj = _rollout_batch(env, net, agents, ke, n_seeds, horizon, hidden, space, greedy=True)
        curve.append(float(traj["reward"].mean()))

    return {"agents": agents, "return_curve": curve,
            "final_return": common.final_return(curve, n_iters)}

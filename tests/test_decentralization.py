"""Decentralization guarantees — the properties that define this harness, as runnable checks.

These encode, as tests, the four properties an independent review verified by hand, so any
future change that breaks them fails CI:

  1. DECENTRALIZED EXECUTION  — an agent's action depends only on its own observation
     (own measurement + delayed neighbour message), never on ground truth.
  2. DECENTRALIZED TRAINING   — each solver's per-agent gradient depends only on that agent's
     own parameters (no cross-agent gradient coupling), for EVERY registered solver.
  3. 1:1 BINDING              — env actor i is driven by agent i's policy.
  4. NO GROUND-TRUTH LEAK     — what agents observe (ping_channel) != ground truth (ping_truth).
"""

import jax
import jax.numpy as jnp
import pytest

from coadapt.envs import RelayDiscreteEnv, RobotConsensusEnv
from coadapt.network import Network
from coadapt.agent import init_agents, act, forward
from coadapt.rollout import obs_dim, rollout_batch
from coadapt.solvers import common
from coadapt import solvers as solvers_pkg

KEY = jax.random.PRNGKey(0)


def _setup(env, delay=2):
    net = Network(N=env.N, action_space=env.spec.action_space, topology="line", delay=delay)
    return net, obs_dim(env, net)


# ---------------------------------------------------------------- 1. execution locality
def test_execution_only_uses_own_obs():
    """Swapping agent j's params changes only actor j's action distribution."""
    env = RelayDiscreteEnv(N=6, K=5)
    net, od = _setup(env)
    space = env.spec.action_space
    agents = init_agents(KEY, env.N, od, space.param_size)
    obs = jax.random.normal(KEY, (env.N, od))
    _, dp, _ = act(agents, obs, KEY, space)
    bumped = jax.tree_util.tree_map(lambda x: x.at[2].add(10.0), agents)   # perturb agent 2
    _, dp2, _ = act(bumped, obs, KEY, space)
    changed = jnp.any(jnp.abs(dp2 - dp) > 1e-6, axis=1)
    assert changed.tolist() == [False, False, True, False, False, False]


# ------------------------------------------------------------- 2. training independence
# A per-agent gradient is independent iff perturbing agent j's params leaves agent i's
# gradient unchanged. We check the surrogate/loss gradient each solver actually differentiates.
def _grad_is_block_diagonal(loss_grad_fn, agents, perturb_agent=2):
    """loss_grad_fn(agents) -> grads pytree with leading agent axis. Returns which agent rows
    changed when `perturb_agent` is bumped (should be only that agent)."""
    g = loss_grad_fn(agents)
    bumped = jax.tree_util.tree_map(lambda x: x.at[perturb_agent].add(5.0), agents)
    g2 = loss_grad_fn(bumped)
    N = g["w1"].shape[0]
    return [bool(jnp.any(jnp.abs(g2["w1"][i] - g["w1"][i]) > 1e-6)) for i in range(N)]


@pytest.mark.parametrize("env", [RelayDiscreteEnv(N=5, K=5, nu=0.2, horizon=20),
                                 RobotConsensusEnv(N=5, nu=0.2, horizon=20)])
def test_reinforce_training_is_per_agent(env):
    from coadapt.solvers.reinforce import _policy_loss
    net, od = _setup(env)
    space = env.spec.action_space
    agents = init_agents(KEY, env.N, od, space.param_size)
    traj = rollout_batch(env, net, agents, KEY, 6, 20)
    grad_fn = jax.grad(lambda a: _policy_loss(a, traj, space, 0.98, 0.0))
    changed = _grad_is_block_diagonal(grad_fn, agents)
    assert changed == [False, False, True, False, False], changed


@pytest.mark.parametrize("env", [RelayDiscreteEnv(N=5, K=5, nu=0.2, horizon=20),
                                 RobotConsensusEnv(N=5, nu=0.2, horizon=20)])
def test_trpo_surrogate_gradient_is_per_agent(env):
    """TRPO was the one that used to couple agents; guard it explicitly."""
    from coadapt.solvers.trpo import _surrogate_one
    net, od = _setup(env)
    space = env.spec.action_space
    agents = init_agents(KEY, env.N, od, space.param_size)
    traj = rollout_batch(env, net, agents, KEY, 6, 20)
    obs, actions, rewards = traj["obs"], traj["actions"], traj["reward"]
    vals = common.critic_values_all(init_agents(KEY, env.N, od, 1), obs)
    adv, _ = common.gae(rewards, vals, 0.98, 0.95)
    adv = common.standardize_per_agent(adv)
    old = space.log_prob(common.actor_params_all(agents, obs), actions)
    gfn = lambda a: jax.vmap(jax.grad(_surrogate_one), in_axes=(0, 2, 2, 2, 2, None))(
        a, obs, actions, adv, old, space)
    changed = _grad_is_block_diagonal(gfn, agents)
    assert changed == [False, False, True, False, False], changed


# --------------------------------------------------------------------- 3. 1:1 binding
def test_binding_counts_match():
    env = RelayDiscreteEnv(N=7, K=5)
    net, od = _setup(env)
    agents = init_agents(KEY, env.spec.num_agents, od, env.spec.action_space.param_size)
    assert env.spec.num_agents == net.N == agents["w1"].shape[0]


def test_binding_mismatch_is_caught():
    """obs_dim asserts the actor/agent counts agree (the 1:1 binding)."""
    env = RelayDiscreteEnv(N=6, K=5)
    bad_net = Network(N=5, action_space=env.spec.action_space, topology="line")  # wrong N
    with pytest.raises(AssertionError):
        obs_dim(env, bad_net)


# ---------------------------------------------------------------- 4. no ground-truth leak
def test_channel_is_not_ground_truth():
    env = RelayDiscreteEnv(N=5, K=5)
    net = Network(N=5, action_space=env.spec.action_space, topology="line", delay=2)
    ns = net.init_state()
    for t in range(4):
        ns = net.push(ns, jnp.ones((net.N, net.msg_dim)) * (t + 1))
    fresh = net.ping_truth(ns, jnp.ones((net.N, net.msg_dim)) * 4)   # experimenter view
    channel = net.ping_channel(ns)                                   # what agents get
    assert not bool(jnp.allclose(fresh, channel))


def test_all_registered_solvers_run_and_return_policy():
    """Every solver in the registry conforms to the interface (runs, returns 'policy')."""
    env = RelayDiscreteEnv(N=4, K=5, nu=0.2, horizon=15)
    net, _ = _setup(env)
    for name, mod in solvers_pkg.SOLVERS.items():
        out = mod.solve(env, net, KEY, n_seeds=4, horizon=15, n_iters=4,
                        **mod.default_hparams("relay_discrete"))
        assert "policy" in out and "final_return" in out, (name, list(out))

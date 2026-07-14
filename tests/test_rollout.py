"""Rollout: runs with arbitrary seeds and arbitrary horizon on both envs; shapes + finite."""

import jax
import jax.numpy as jnp
import pytest

from coadapt.envs import RelayDiscreteEnv, RobotConsensusEnv
from coadapt.network import Network
from coadapt.agent import init_agents
from coadapt.rollout import rollout, rollout_batch, obs_dim

KEY = jax.random.PRNGKey(0)


def _setup(env):
    net = Network(N=env.N, action_space=env.spec.action_space, topology="line", delay=2)
    agents = init_agents(KEY, env.N, obs_dim(env, net), env.spec.action_space.param_size)
    return net, agents


@pytest.mark.parametrize("env", [RelayDiscreteEnv(N=6, K=5), RobotConsensusEnv(N=6)])
@pytest.mark.parametrize("horizon", [5, 50])
def test_arbitrary_horizon(env, horizon):
    net, agents = _setup(env)
    tr = rollout(env, net, agents, KEY, horizon=horizon)
    assert tr["reward"].shape == (horizon,)
    assert bool(jnp.all(jnp.isfinite(tr["reward"])))


@pytest.mark.parametrize("env", [RelayDiscreteEnv(N=6, K=5), RobotConsensusEnv(N=6)])
@pytest.mark.parametrize("n_seeds", [1, 7])
def test_arbitrary_seeds(env, n_seeds):
    net, agents = _setup(env)
    b = rollout_batch(env, net, agents, KEY, n_seeds=n_seeds, horizon=20)
    assert b["reward"].shape == (n_seeds, 20)
    assert bool(jnp.all(jnp.isfinite(b["reward"])))

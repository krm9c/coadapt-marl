"""Agents: N independent local policies, and the env<->agent 1:1 binding.

Guards the core architectural claim: each agent's policy is local, and changing agent i's
parameters changes only actor i's behaviour.
"""

import jax
import jax.numpy as jnp

from coadapt.agent import init_agents, act, Agent
from coadapt.spaces import Discrete
from coadapt.envs import RelayDiscreteEnv
from coadapt.network import Network
from coadapt.rollout import obs_dim

KEY = jax.random.PRNGKey(0)


def test_perturbing_one_agent_changes_only_that_agent():
    space = Discrete(5)
    N, od = 6, 8
    agents = init_agents(KEY, N, od, space.param_size)
    obs = jax.random.normal(KEY, (N, od))
    _, dp, _ = act(agents, obs, KEY, space)
    # bump agent 2's weights only
    bumped = jax.tree_util.tree_map(lambda x: x.at[2].add(10.0), agents)
    _, dp2, _ = act(bumped, obs, KEY, space)
    changed = jnp.any(jnp.abs(dp2 - dp) > 1e-6, axis=1)          # [N] which agents changed
    assert changed.tolist() == [False, False, True, False, False, False]   # only agent 2


def test_agent_handle_is_local_view():
    agents = init_agents(KEY, 4, 8, 5)
    a2 = Agent(agents, 2)
    # the handle's params equal the 2nd slice of every leaf
    assert bool(jnp.allclose(a2.policy["w1"], agents["w1"][2]))


def test_env_agent_binding_shapes():
    """N actors must match N agents; obs width = own measurement + one parent message."""
    env = RelayDiscreteEnv(N=6, K=5)
    net = Network(N=6, action_space=env.spec.action_space, topology="line", delay=1)
    agents = init_agents(KEY, env.spec.num_agents, obs_dim(env, net), env.spec.action_space.param_size)
    # one leaf carries the agent axis == num_agents
    assert agents["w1"].shape[0] == env.spec.num_agents
    assert obs_dim(env, net) == env.spec.meas_dim + net.msg_dim

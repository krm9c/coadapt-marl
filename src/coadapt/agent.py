"""agent.py — N independent local policies, one per actor, with NO parameter sharing.

Each agent is a small memoryless MLP:  obs -> hidden (tanh) -> action-distribution params.
The obs an agent sees is its OWN measurement (from the env) concatenated with the DELAYED
message from its parent (from the network). That concatenation is the only thing the policy
ever sees — partial observability is therefore structural.

How we keep N *independent* policies while staying fast on a GPU:
  - We store all N policies as ONE pytree whose leaves have a leading agent axis [N, ...].
    Agent i's parameters are just the i-th slice of every leaf.
  - `jax.vmap(single_policy_forward)(params, obs)` runs all N MLPs at once, each on its own
    parameters and its own obs. Same math as a Python loop over agents, but vectorised.
  - Because every agent has its own leaf slice, updating agent i never touches agent j
    (guaranteed; there is no shared weight tensor). This is what "strictly decentralized"
    means here, in contrast to the old shared-parameter IPPO.

The `Agent(params, i)` handle is a thin convenience view for the experimenter / tests: it
exposes agent i's own parameters. The hot path uses the vmapped functions directly.
"""

import jax
import jax.numpy as jnp


# --------------------------------------------------------- one agent's network (functional)
def init_params(key, obs_dim, param_size, hidden=32):
    """Random parameters for ONE agent's MLP: obs_dim -> hidden -> param_size.
    Plain dict of arrays (a pytree). Small Glorot-ish init."""
    k1, k2 = jax.random.split(key)
    scale1 = 1.0 / jnp.sqrt(obs_dim)
    scale2 = 1.0 / jnp.sqrt(hidden)
    return {
        "w1": jax.random.normal(k1, (obs_dim, hidden)) * scale1,
        "b1": jnp.zeros((hidden,)),
        "w2": jax.random.normal(k2, (hidden, param_size)) * scale2,
        "b2": jnp.zeros((param_size,)),
    }


def forward(params, obs):
    """One agent: obs [obs_dim] -> action-distribution params [param_size]."""
    h = jnp.tanh(obs @ params["w1"] + params["b1"])       # hidden layer
    return h @ params["w2"] + params["b2"]                 # raw dist params (logits / mean+logstd)


# ----------------------------------------------------- the N-agent bundle (stacked pytree)
def init_agents(key, N, obs_dim, param_size, hidden=32):
    """Build N INDEPENDENT policies as one stacked pytree with leading axis [N, ...].

    We split the key N ways and vmap init_params, so each agent gets its own random weights.
    """
    keys = jax.random.split(key, N)                        # [N, 2]
    return jax.vmap(lambda k: init_params(k, obs_dim, param_size, hidden))(keys)


def act(agents, obs, key, action_space):
    """All N agents act at once on their own obs (the decentralized-execution step).

    agents : stacked pytree, leaves [N, ...]
    obs    : [N, obs_dim]  each agent's own (partial) observation
    returns:
        actions      : env-native action array (shape depends on the space)
        dist_params  : [N, param_size]  each agent's raw distribution params (also the message)
        logp         : [N]  log-prob of the action each agent took
    """
    # vmap forward over the agent axis: agent i uses params[i] on obs[i].
    dist_params = jax.vmap(forward)(agents, obs)           # [N, param_size]
    # each agent samples with its own key
    keys = jax.random.split(key, obs.shape[0])            # [N, 2]
    actions = jax.vmap(action_space.sample)(dist_params, keys)
    logp = action_space.log_prob(dist_params, actions)     # [N]
    return actions, dist_params, logp


# ------------------------------------------------------------------ experimenter handle
class Agent:
    """A read-only view of ONE agent inside the stacked bundle. For tests / introspection.

    `agents` is the stacked pytree; `i` is the agent index. `.policy` returns agent i's own
    parameter pytree (its leaf slices), demonstrating that each agent's policy is local.
    """

    def __init__(self, agents, i):
        self._agents = agents
        self.i = i

    @property
    def policy(self):
        # slice out agent i's leaves -> a normal single-agent param dict
        return jax.tree_util.tree_map(lambda leaf: leaf[self.i], self._agents)

    def forward(self, obs_i):
        """Run just this agent's policy on a single obs [obs_dim] -> dist params."""
        return forward(self.policy, obs_i)

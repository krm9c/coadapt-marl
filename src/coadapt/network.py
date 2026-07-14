"""network.py — the communication layer, and the ONLY place partial observability lives.

What this module does:
  - builds a communication graph over the N actors (line / ring / star / grid / tree),
  - from a chosen source, computes each actor's PARENT (the neighbour one hop toward the
    source) and DISTANCE (hops to the source),
  - keeps a delay buffer of recent MESSAGES so that what an actor hears from its neighbour
    is `d` rounds stale (messages arrive late; information from far away arrives later),
  - exposes the two pings the plan requires:
        ping_channel(net, i)  -> what agent i is ALLOWED to hear (delayed neighbour message)
        ping_truth(net,...)   -> ground truth, for the experimenter's logs/plots ONLY.

A "message" from actor j is the concatenation of:
    [ state-feature(j) , action-distribution-params(j) ]
i.e. what j did (its normalized action) and how j's policy is currently behaving. Agents
communicate BOTH, per the design. Messages are compact float vectors so the delay buffer
stays small.

The key modelling choice (kept simple on purpose): an actor's channel observation is the
delayed message of its PARENT. On a line this reproduces the classic result that information
about a change is stale by ~ distance x (1 + delay) — the "information-arrival wall". The
source has no parent, so it hears nothing over the channel (it already senses the target).
"""

from collections import deque

import numpy as np
import jax
import jax.numpy as jnp
import chex


# --------------------------------------------------------------- graph construction (numpy)
def _adjacency(N, topology):
    """Neighbour lists for a topology. Plain numpy — built once at setup, never in a scan."""
    adj = [[] for _ in range(N)]
    def link(a, b):
        adj[a].append(b); adj[b].append(a)
    if topology == "line":
        for i in range(N - 1):
            link(i, i + 1)
    elif topology == "ring":
        for i in range(N):
            link(i, (i + 1) % N)
    elif topology == "star":
        for i in range(1, N):
            link(0, i)
    elif topology == "grid":
        # near-square grid; link right and down neighbours
        w = int(np.ceil(np.sqrt(N)))
        for i in range(N):
            r, c = divmod(i, w)
            if c + 1 < w and i + 1 < N:
                link(i, i + 1)
            if i + w < N:
                link(i, i + w)
    elif topology == "tree":
        # binary tree: parent of i is (i-1)//2
        for i in range(1, N):
            link(i, (i - 1) // 2)
    else:
        raise ValueError(f"unknown topology {topology!r}")
    return adj


def _bfs_parent_dist(adj, source):
    """Breadth-first from the source.
    parent[i] = the neighbour of i on the shortest path toward the source (parent[source]=source).
    dist[i]   = number of hops from i to the source.
    """
    N = len(adj)
    parent = [source] * N
    dist = [-1] * N
    dist[source] = 0
    q = deque([source])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return np.asarray(parent, np.int32), np.asarray(dist, np.int32)


# ------------------------------------------------------------------------- network state
@chex.dataclass
class NetState:
    """Everything about communication. The static graph fields never change during a run;
    only `buffer` advances each round. Kept in one pytree so it scans cleanly."""
    parent: jnp.ndarray    # [N] neighbour-toward-source for each actor (static)
    dist: jnp.ndarray      # [N] hops to source for each actor (static)
    buffer: jnp.ndarray    # [D, N, msg_dim] last D rounds of messages, newest at index 0


class Network:
    """Holds the graph shape + message size and knows how to build/advance NetState.

    `msg_dim = state_feature_size + action_param_size`. We fix it at construction so the
    delay buffer has a static shape (required by JAX).
    """

    def __init__(self, N, action_space, topology="line", source=0, delay=0):
        self.N = N
        self.source = source
        self.delay = delay
        self.topology = topology
        # message = [ normalized action feature , action-distribution params ]
        self.state_feature_size = action_space.feature_size
        self.action_param_size = action_space.param_size
        self.msg_dim = self.state_feature_size + self.action_param_size
        # buffer depth: we need to look back `delay` rounds, plus the current slot.
        self.D = delay + 1
        # build the static graph once (numpy) and freeze as jax arrays
        adj = _adjacency(N, topology)
        parent, dist = _bfs_parent_dist(adj, source)
        self._parent = jnp.asarray(parent)
        self._dist = jnp.asarray(dist)

    def init_state(self):
        """A fresh NetState with an empty (zero) message buffer."""
        buffer = jnp.zeros((self.D, self.N, self.msg_dim), jnp.float32)
        return NetState(parent=self._parent, dist=self._dist, buffer=buffer)

    def make_message(self, action_feature, action_params):
        """Pack one round of messages: [N, msg_dim] = concat(feature, dist-params)."""
        return jnp.concatenate([action_feature, action_params], axis=-1)   # [N, msg_dim]

    def push(self, net, message):
        """Advance the delay buffer by inserting this round's message at the front and
        dropping the oldest. buffer[0] is newest; buffer[delay] is `delay` rounds old."""
        new_buffer = jnp.concatenate([message[None], net.buffer[:-1]], axis=0)  # [D,N,msg_dim]
        return net.replace(buffer=new_buffer)

    # ----------------------------------------------------- the two pings (the whole point)
    def ping_channel(self, net):
        """What every agent is ALLOWED to hear this round: the DELAYED message of its parent.

        Returns [N, msg_dim]. The source hears a zero message (it has no parent / no need).
        This is the only communication an agent's observation may use — enforced by tests.
        """
        stale = net.buffer[self.delay]                 # [N, msg_dim] messages `delay` rounds ago
        parent_msg = stale[net.parent]                 # [N, msg_dim] each actor's parent's message
        # zero out the source: it has no parent-toward-itself to relay from
        is_source = (jnp.arange(self.N) == self.source)[:, None]   # [N,1]
        return jnp.where(is_source, 0.0, parent_msg)

    def ping_truth(self, net, message):
        """GROUND TRUTH for the experimenter only: the *current* (undelayed) message of
        every actor. Never wire this into an agent's observation — it would erase partial
        observability. Used by storage/plotting to see what actually happened."""
        return message                                 # [N, msg_dim], fresh, all actors

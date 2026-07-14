"""Network: graph structure, delay, and — most importantly — no ground-truth leak.

The last test is the one that guards partial observability: what an agent hears over the
channel must NOT equal the fresh ground-truth messages.
"""

import jax
import jax.numpy as jnp

from coadapt.network import Network
from coadapt.spaces import Discrete

KEY = jax.random.PRNGKey(0)


def _net(N=5, topology="line", delay=2):
    return Network(N=N, action_space=Discrete(5), topology=topology, delay=delay)


def test_line_parent_and_distance():
    net = _net()
    assert net._parent.tolist() == [0, 0, 1, 2, 3]     # each relays from the one toward source
    assert net._dist.tolist() == [0, 1, 2, 3, 4]       # hops grow along the line


def test_channel_is_delayed():
    net = _net(delay=2)
    ns = net.init_state()
    # push 4 rounds where round t's message is all (t+1)
    for t in range(4):
        ns = net.push(ns, jnp.ones((net.N, net.msg_dim)) * (t + 1))
    ch = net.ping_channel(ns)                           # [N, msg_dim]
    # newest push was 4; with delay=2 agents hear round value 2 (from their parent)
    assert float(ch[1, 0]) == 2.0
    # the source has no parent -> it hears a zero message
    assert bool(jnp.all(ch[0] == 0.0))


def test_no_ground_truth_leak():
    """ping_truth (fresh, all actors) must differ from ping_channel (delayed parent only)."""
    net = _net(delay=2)
    ns = net.init_state()
    for t in range(4):
        msg = jnp.ones((net.N, net.msg_dim)) * (t + 1)
        ns = net.push(ns, msg)
    fresh = net.ping_truth(ns, msg)                     # experimenter ground truth = latest msg
    channel = net.ping_channel(ns)                      # what agents actually get
    # they must not be equal — otherwise partial observability is broken
    assert not bool(jnp.allclose(fresh, channel))
    # concretely: ground truth is the latest (value 4), channel is stale (value 2)
    assert float(fresh[1, 0]) == 4.0 and float(channel[1, 0]) == 2.0


def test_more_delay_is_more_stale():
    ns_small = _net(delay=1); ns_big = _net(delay=3)
    s = ns_small.init_state(); b = ns_big.init_state()
    for t in range(5):
        s = ns_small.push(s, jnp.ones((ns_small.N, ns_small.msg_dim)) * (t + 1))
        b = ns_big.push(b, jnp.ones((ns_big.N, ns_big.msg_dim)) * (t + 1))
    # latest push = 5; delay 1 -> hears 4, delay 3 -> hears 2 (more stale)
    assert float(ns_small.ping_channel(s)[1, 0]) > float(ns_big.ping_channel(b)[1, 0])

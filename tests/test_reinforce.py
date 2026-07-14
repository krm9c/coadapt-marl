"""REINFORCE: the 'things work' gate — each agent's independent learner beats random on the
static (nu=0) setting, for BOTH the discrete and the continuous env, and stays below oracle.
"""

import jax

from coadapt.envs import RelayDiscreteEnv, RobotConsensusEnv
from coadapt.network import Network
from coadapt.solvers import reinforce_solve, random_return, oracle_return

KEY = jax.random.PRNGKey(0)


def test_reinforce_learns_discrete():
    env = RelayDiscreteEnv(N=6, K=5, nu=0.0, horizon=40)
    net = Network(N=6, action_space=env.spec.action_space, topology="line", delay=0)
    rnd = random_return(env, net, KEY, n_seeds=16, horizon=40)
    orc = oracle_return(env, net, KEY, n_seeds=16, horizon=40)
    out = reinforce_solve(env, net, KEY, n_seeds=16, horizon=40, n_iters=200,
                          lr=5e-3, ent_coef=0.01)
    assert out["final_return"] > rnd + 0.03, (out["final_return"], rnd)
    assert out["final_return"] < orc + 1e-6


def test_reinforce_learns_continuous():
    env = RobotConsensusEnv(N=6, nu=0.0, horizon=40)
    net = Network(N=6, action_space=env.spec.action_space, topology="line", delay=0)
    rnd = random_return(env, net, KEY, n_seeds=16, horizon=40)
    orc = oracle_return(env, net, KEY, n_seeds=16, horizon=40)
    out = reinforce_solve(env, net, KEY, n_seeds=16, horizon=40, n_iters=250,
                          lr=3e-3, ent_coef=0.0)
    assert out["final_return"] > rnd + 0.03, (out["final_return"], rnd)
    assert out["final_return"] < orc + 1e-6

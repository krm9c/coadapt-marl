"""coadapt — a small, decentralized multi-agent RL harness under partial observability.

Pipeline (read the modules in this order to follow the flow):

    spaces   -> what an action looks like (Discrete / MultiDiscrete / Box)
    env      -> the Env contract + EnvSpec (the base class)
    envs/    -> the N-actor worlds: task state, per-actor measurement, team reward
    network  -> the communication layer: who hears whom, and how stale (partial obs)
    agent    -> N independent local policies (one per actor), no parameter sharing
    rollout  -> the observe -> act -> step -> communicate loop (scan over time)
    solvers  -> from-scratch REINFORCE (one independent learner per agent)
    storage  -> save a run as a structured dict file
    plotting -> read those dict files and draw the standard figures

The whole point of the design: environment actor i is bound 1:1 to agent i, each agent
sees only its own measurement plus *delayed* messages from graph neighbours, and each
agent trains its own policy — a decentralized, partially-observed cooperative setting.
"""

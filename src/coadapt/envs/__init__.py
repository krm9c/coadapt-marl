"""Concrete worlds, each implementing the Env contract in ../env.py.

Stage 1 ships two:
  relay_discrete  — discrete actions (the Phase-1 reference-tracking toy)
  robot_consensus — continuous actions (a leader-follower platoon)

Later stages add the checklist (multi-discrete) and coordination worlds.
"""

from .relay_discrete import RelayDiscreteEnv
from .robot_consensus import RobotConsensusEnv

# name -> builder, so scripts/run.py can pick a world by string
ENVS = {
    "relay_discrete": RelayDiscreteEnv,
    "robot_consensus": RobotConsensusEnv,
}

__all__ = ["RelayDiscreteEnv", "RobotConsensusEnv", "ENVS"]

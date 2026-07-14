# Solver comparison

Condition: nu=0.2, delay=2, horizon=30, seeds=8, iters=25. `p` = fraction of the random->oracle gap captured (1.0 = reaches oracle).

| env | N | random | oracle | reinforce | reinforce p | ppo | ppo p | grpo | grpo p | trpo | trpo p | recurrent | recurrent p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| relay_discrete | 4 | 0.608 | 0.734 | 0.654 | 0.37 | 0.674 | 0.53 | 0.672 | 0.51 | 0.693 | 0.68 | 0.671 | 0.50 |
| robot_consensus | 4 | 0.518 | 0.755 | 0.572 | 0.23 | 0.664 | 0.62 | 0.674 | 0.66 | 0.654 | 0.57 | 0.637 | 0.50 |

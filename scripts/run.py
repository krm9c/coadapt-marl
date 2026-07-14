#!/usr/bin/env python3
"""run.py — one entry point: run ANY registered solver on an environment, save + plot.

Examples:
    PYTHONPATH=src python3 scripts/run.py --env relay_discrete  --solver ppo  --seeds 16 --horizon 60 --iters 300
    PYTHONPATH=src python3 scripts/run.py --env robot_consensus --solver grpo --seeds 16 --horizon 60 --iters 300

The solver is looked up in coadapt.solvers.SOLVERS, so any baseline in that registry
(reinforce / ppo / grpo / trpo / recurrent) works here with no change to this script. Each
solver supplies its own per-env hyperparameters via `default_hparams(env_name)`.

The flow mirrors the package pipeline:
    build env -> build network -> run solver -> compare vs random/oracle
    -> storage.save_run -> plotting.plot_learning_curve
Everything lands under results/<env>/<solver>.{json,npz,png}.
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax

from coadapt.envs import ENVS
from coadapt.network import Network
from coadapt.solvers import SOLVERS, random_return, oracle_return
from coadapt.storage import save_run, load_run
from coadapt.plotting import plot_learning_curve

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="relay_discrete", choices=list(ENVS))
    ap.add_argument("--solver", default="ppo", choices=list(SOLVERS))
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--delay", type=int, default=0, help="message staleness (hops)")
    ap.add_argument("--nu", type=float, default=0.0, help="target drift rate (0 = static)")
    ap.add_argument("--topology", default="line")
    args = ap.parse_args()

    print("JAX devices:", jax.devices())          # confirms CPU vs GPU at run time

    # 1. build the world and the communication network over it
    env = ENVS[args.env](N=args.N, horizon=args.horizon, nu=args.nu)
    net = Network(N=args.N, action_space=env.spec.action_space,
                  topology=args.topology, delay=args.delay)
    key = jax.random.PRNGKey(0)

    # 2. reference bounds (random floor, oracle ceiling)
    rnd = random_return(env, net, key, n_seeds=args.seeds, horizon=args.horizon)
    orc = oracle_return(env, net, key, n_seeds=args.seeds, horizon=args.horizon)

    # 3. run the chosen solver with its own per-env hyperparameters
    solver = SOLVERS[args.solver]
    hp = solver.default_hparams(args.env)
    out = solver.solve(env, net, key, n_seeds=args.seeds, horizon=args.horizon,
                       n_iters=args.iters, **hp)

    print(f"=== {args.env} / {args.solver}  N={args.N} seeds={args.seeds} "
          f"horizon={args.horizon} delay={args.delay} nu={args.nu} ===")
    print(f"  random={rnd:.3f}  {args.solver}={out['final_return']:.3f}  oracle={orc:.3f}")

    # 4. store the run (structured dict file) and plot it
    run = {
        "config": {"env": args.env, "solver": args.solver, "N": args.N,
                   "seeds": args.seeds, "horizon": args.horizon, "delay": args.delay,
                   "nu": args.nu, "topology": args.topology, **hp},
        "metrics": {"final_return": out["final_return"], "random": rnd, "oracle": orc},
        "curves": {"return_curve": out["return_curve"]},
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    outdir = os.path.join(RESULTS, args.env)
    json_path = save_run(os.path.join(outdir, f"{args.solver}.json"), run)
    png = plot_learning_curve(load_run(json_path), os.path.join(outdir, f"{args.solver}.png"))
    print("  wrote", json_path)
    print("  wrote", png)


if __name__ == "__main__":
    main()

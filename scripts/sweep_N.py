#!/usr/bin/env python3
"""sweep_N.py — sweep the network size N and consolidate random / REINFORCE / oracle.

For each N we run two conditions:
    static : nu=0, delay=0   — the easy control (no drift, fresh messages)
    wall   : nu, delay>0     — drift + stale messages (the information-arrival wall)
and record the mean per-step team reward for the random floor, trained REINFORCE, and the
oracle ceiling. The consolidated numbers + one figure land in results/sweeps/.

Run:
    PYTHONPATH=src python3 scripts/sweep_N.py
    PYTHONPATH=src python3 scripts/sweep_N.py --Ns 3 5 8 12 16 --iters 250 --seeds 16
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax

from coadapt.envs import ENVS
from coadapt.network import Network
from coadapt.solvers import reinforce_solve, random_return, oracle_return
from coadapt.storage import save_run, load_run
from coadapt.plotting import plot_sweep

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", "sweeps")

# Per-env REINFORCE hyperparameters (same as scripts/run.py).
HP = {
    "relay_discrete":  dict(lr=5e-3, ent_coef=0.01, gamma=0.98),
    "robot_consensus": dict(lr=3e-3, ent_coef=0.0,  gamma=0.98),
}


def one_point(env_name, N, nu, delay, seeds, horizon, iters, key):
    """Return (random, reinforce, oracle) mean per-step reward for one (N, condition)."""
    env = ENVS[env_name](N=N, horizon=horizon, nu=nu)
    net = Network(N=N, action_space=env.spec.action_space, topology="line", delay=delay)
    rnd = random_return(env, net, key, n_seeds=seeds, horizon=horizon)
    orc = oracle_return(env, net, key, n_seeds=seeds, horizon=horizon)
    out = reinforce_solve(env, net, key, n_seeds=seeds, horizon=horizon,
                          n_iters=iters, **HP[env_name])
    return rnd, out["final_return"], orc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="relay_discrete", choices=list(ENVS))
    ap.add_argument("--Ns", type=int, nargs="+", default=[3, 5, 8, 12, 16])
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--nu", type=float, default=0.2, help="drift rate for the 'wall' condition")
    ap.add_argument("--delay", type=int, default=2, help="staleness for the 'wall' condition")
    args = ap.parse_args()

    key = jax.random.PRNGKey(0)
    conditions = {"static": dict(nu=0.0, delay=0),
                  "wall":   dict(nu=args.nu, delay=args.delay)}

    # collect: series_data[(cond, solver)] = [value per N]
    series_data = {(c, s): [] for c in conditions for s in ("random", "reinforce", "oracle")}

    print(f"=== sweep N over {args.Ns}  env={args.env}  seeds={args.seeds} "
          f"horizon={args.horizon} iters={args.iters} ===")
    header = f"{'N':>3} | " + " | ".join(
        f"{c[:4]}:{s[:4]}" for c in conditions for s in ("random", "reinforce", "oracle"))
    print(header)
    for N in args.Ns:
        row = [f"{N:>3}"]
        for cond, cfg in conditions.items():
            rnd, rf, orc = one_point(args.env, N, cfg["nu"], cfg["delay"],
                                     args.seeds, args.horizon, args.iters, key)
            series_data[(cond, "random")].append(rnd)
            series_data[(cond, "reinforce")].append(rf)
            series_data[(cond, "oracle")].append(orc)
            row.append(f"{rnd:.2f} {rf:.2f} {orc:.2f}")
        print(" | ".join(row))

    # store consolidated result as one structured dict, then plot it
    series = [[c, s] for c in conditions for s in ("random", "reinforce", "oracle")]
    curves = {"N": args.Ns}
    for (c, s), vals in series_data.items():
        curves[f"{c}_{s}"] = vals
    run = {
        "config": {"env": args.env, "sweep": "N", "Ns": args.Ns, "seeds": args.seeds,
                   "horizon": args.horizon, "iters": args.iters,
                   "wall_nu": args.nu, "wall_delay": args.delay, "series": series},
        "metrics": {},
        "curves": curves,
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    json_path = save_run(os.path.join(RESULTS, f"{args.env}_sweep_N.json"), run)
    png = plot_sweep(load_run(json_path), os.path.join(RESULTS, f"{args.env}_sweep_N.png"))
    print("\nwrote", json_path)
    print("wrote", png)


if __name__ == "__main__":
    main()

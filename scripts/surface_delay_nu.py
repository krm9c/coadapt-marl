#!/usr/bin/env python3
"""surface_delay_nu.py — 3-D collapse surface over (delay, nu), one surface per N.

For each network size N we grid the achievable (ORACLE) reward over:
    x = delay   (message staleness, hops)
    y = nu      (target drift rate)
    z = oracle mean per-step team reward
The oracle is the best simple decentralized policy (copy the freshest target), so this is
the *achievable ceiling*: it shows how much of the collapse is the SETTING, with no learner
involved. As N grows the surface sinks — that is the information-arrival wall in full.

We use the oracle (not REINFORCE) on purpose: it is exact (no training noise) and cheap, so
we can grid densely and stack several N.

Run:
    PYTHONPATH=src python3 scripts/surface_delay_nu.py
    PYTHONPATH=src python3 scripts/surface_delay_nu.py --Ns 4 8 16 --delays 0 1 2 3 4 --nus 0.0 0.1 0.2 0.3 0.4
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import jax

from coadapt.envs import ENVS
from coadapt.network import Network
from coadapt.solvers import oracle_return
from coadapt.storage import save_run, load_run
from coadapt.plotting import plot_surface_3d

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", "surfaces")


def oracle_grid(env_name, N, delays, nus, seeds, horizon, key):
    """Return Z[len(nus), len(delays)] = oracle reward for one N."""
    Z = np.zeros((len(nus), len(delays)))
    for i, nu in enumerate(nus):
        for j, d in enumerate(delays):
            env = ENVS[env_name](N=N, horizon=horizon, nu=nu)
            net = Network(N=N, action_space=env.spec.action_space, topology="line", delay=d)
            Z[i, j] = oracle_return(env, net, key, n_seeds=seeds, horizon=horizon)
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="relay_discrete", choices=list(ENVS))
    ap.add_argument("--Ns", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--nus", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=60)
    args = ap.parse_args()

    key = jax.random.PRNGKey(0)
    print(f"=== surface (delay x nu) per N  env={args.env}  Ns={args.Ns} "
          f"delays={args.delays} nus={args.nus} seeds={args.seeds} ===")

    curves = {"delays": args.delays, "nus": args.nus}
    for N in args.Ns:
        Z = oracle_grid(args.env, N, args.delays, args.nus, args.seeds, args.horizon, key)
        curves[f"oracle_N{N}"] = Z
        # print the corner-to-corner collapse for a quick read
        print(f"  N={N:2d}: oracle best (d=0,nu=0)={Z[0,0]:.3f} -> "
              f"worst (d={args.delays[-1]},nu={args.nus[-1]})={Z[-1,-1]:.3f}")

    run = {
        "config": {"env": args.env, "sweep": "delay_nu_per_N", "Ns": args.Ns,
                   "seeds": args.seeds, "horizon": args.horizon},
        "metrics": {},
        "curves": curves,
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "note": "z = oracle (achievable) reward; surface sinks as N grows"},
    }
    json_path = save_run(os.path.join(RESULTS, f"{args.env}_surface_delay_nu.json"), run)
    png = plot_surface_3d(load_run(json_path),
                          os.path.join(RESULTS, f"{args.env}_surface_delay_nu.png"))
    print("\nwrote", json_path)
    print("wrote", png)


if __name__ == "__main__":
    main()

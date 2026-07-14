#!/usr/bin/env python3
"""compare.py — run every registered solver across an env x N grid and emit a comparison table.

For each (env, N) we compute the random floor and oracle ceiling once, then run every solver
in coadapt.solvers.SOLVERS. We report, per solver, the final greedy return AND the fraction
of the achievable gap it captured:

    p = (solver - random) / (oracle - random)      # 0 = no better than random, 1 = oracle

The consolidated numbers are stored (one dict file) and a Markdown table is written, so the
comparison is regenerable and version-controllable. This is the baseline table to grow as new
solvers are added — nothing here is solver-specific; it just iterates the registry.

Run (small, CPU):
    PYTHONPATH=src python3 scripts/compare.py --Ns 4 8 --iters 60 --seeds 8
Run (full, GPU):
    PYTHONPATH=src python3 scripts/compare.py --Ns 4 8 16 --iters 400 --seeds 32 --nu 0.2 --delay 2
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
from coadapt.storage import save_run

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", "compare")


def run_cell(env_name, N, nu, delay, seeds, horizon, iters, key):
    """Return dict: {'random','oracle', solver_name: final_return, ...} for one (env, N)."""
    env = ENVS[env_name](N=N, horizon=horizon, nu=nu)
    net = Network(N=N, action_space=env.spec.action_space, topology="line", delay=delay)
    cell = {"random": random_return(env, net, key, n_seeds=seeds, horizon=horizon),
            "oracle": oracle_return(env, net, key, n_seeds=seeds, horizon=horizon)}
    for sname, mod in SOLVERS.items():
        hp = mod.default_hparams(env_name)
        out = mod.solve(env, net, key, n_seeds=seeds, horizon=horizon, n_iters=iters, **hp)
        cell[sname] = out["final_return"]
    return cell


def fraction(val, rnd, orc):
    """Fraction of the random->oracle gap captured (clipped to [0,1] for readability)."""
    denom = orc - rnd
    if denom <= 1e-6:
        return float("nan")
    return max(0.0, min(1.0, (val - rnd) / denom))


def markdown_table(results, envs, Ns, solver_names):
    """Build a Markdown table: rows = (env, N), columns = random, oracle, then each solver's
    final return and its fraction-of-ceiling p."""
    header = ["env", "N", "random", "oracle"]
    for s in solver_names:
        header += [f"{s}", f"{s} p"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for env_name in envs:
        for N in Ns:
            c = results[env_name][str(N)]
            row = [env_name, str(N), f"{c['random']:.3f}", f"{c['oracle']:.3f}"]
            for s in solver_names:
                p = fraction(c[s], c["random"], c["oracle"])
                row += [f"{c[s]:.3f}", f"{p:.2f}"]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    ap.add_argument("--Ns", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--nu", type=float, default=0.2, help="drift rate (the 'wall' condition)")
    ap.add_argument("--delay", type=int, default=2, help="message staleness (hops)")
    args = ap.parse_args()

    print("JAX devices:", jax.devices())
    key = jax.random.PRNGKey(0)
    solver_names = list(SOLVERS)

    results = {e: {} for e in args.envs}
    print(f"=== compare  envs={args.envs} Ns={args.Ns} solvers={solver_names} "
          f"seeds={args.seeds} horizon={args.horizon} iters={args.iters} "
          f"nu={args.nu} delay={args.delay} ===")
    for env_name in args.envs:
        for N in args.Ns:
            cell = run_cell(env_name, N, args.nu, args.delay,
                            args.seeds, args.horizon, args.iters, key)
            results[env_name][str(N)] = cell
            best = max(solver_names, key=lambda s: cell[s])
            print(f"  {env_name:16s} N={N:2d}  random={cell['random']:.3f} "
                  f"oracle={cell['oracle']:.3f}  best={best}({cell[best]:.3f})")

    # store the raw numbers as a structured dict
    run = {
        "config": {"envs": args.envs, "Ns": args.Ns, "solvers": solver_names,
                   "seeds": args.seeds, "horizon": args.horizon, "iters": args.iters,
                   "nu": args.nu, "delay": args.delay},
        "metrics": {},
        "curves": {},                       # per-cell scalars live in meta for readability
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results},
    }
    os.makedirs(RESULTS, exist_ok=True)
    json_path = save_run(os.path.join(RESULTS, "comparison.json"), run)

    # write the Markdown table
    table = markdown_table(results, args.envs, args.Ns, solver_names)
    md_path = os.path.join(RESULTS, "comparison.md")
    with open(md_path, "w") as fh:
        fh.write(f"# Solver comparison\n\n"
                 f"Condition: nu={args.nu}, delay={args.delay}, horizon={args.horizon}, "
                 f"seeds={args.seeds}, iters={args.iters}. "
                 f"`p` = fraction of the random->oracle gap captured (1.0 = reaches oracle).\n\n")
        fh.write(table + "\n")
    print("\n" + table)
    print("\nwrote", json_path)
    print("wrote", md_path)


if __name__ == "__main__":
    main()

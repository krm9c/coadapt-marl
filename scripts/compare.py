#!/usr/bin/env python3
"""compare.py — run a chosen set of solvers across an env x N grid and write a result SHARD.

Designed for a cluster with a small cap on concurrent jobs: each invocation runs only the
solvers you name (`--solvers`) and writes to its OWN shard file (`--tag`), so several
per-solver jobs can run in parallel without clobbering each other. `merge_compare.py` then
stitches the shards into the unified comparison table.

Key robustness:
  * INCREMENTAL CHECKPOINT after every solver -> a walltime-killed job still leaves a usable
    partial shard.
  * flush=True on every print -> progress shows even when stdout is redirected to a file.
  * a solver that errors is recorded as NaN and the sweep continues.

Examples:
    # one shard per expensive solver (run as separate jobs, 2 at a time):
    python scripts/compare.py --solvers trpo      --tag trpo      --Ns 4 8 16 --iters 250 --seeds 16
    python scripts/compare.py --solvers recurrent --tag recurrent --Ns 4 8 16 --iters 250 --seeds 16
    # cheap solvers clubbed into one shard:
    python scripts/compare.py --solvers reinforce ppo grpo --tag cheap --Ns 4 8 16 --iters 250 --seeds 16
    # then combine:
    python scripts/merge_compare.py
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
SHARDS = os.path.join(RESULTS, "shards")


def fraction(val, rnd, orc):
    """Fraction of the random->oracle gap captured (clipped to [0,1]). NaN if undefined."""
    denom = orc - rnd
    if denom <= 1e-6 or val != val:            # val != val catches NaN
        return float("nan")
    return max(0.0, min(1.0, (val - rnd) / denom))


def shard_markdown(results, solver_names, config):
    """A quick per-shard Markdown view (the authoritative merged table is merge_compare.py)."""
    header = ["env", "N", "random", "oracle"]
    for s in solver_names:
        header += [s, f"{s} p"]
    lines = [f"# Shard: {config['tag']}  (solvers: {', '.join(solver_names)})\n",
             "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for env_name in config["envs"]:
        for N in config["Ns"]:
            c = results.get(env_name, {}).get(str(N))
            if not c:
                continue
            rnd, orc = c.get("random"), c.get("oracle")
            row = [env_name, str(N), f"{rnd:.3f}", f"{orc:.3f}"]
            for s in solver_names:
                if s in c:
                    p = fraction(c[s], rnd, orc)
                    row += [f"{c[s]:.3f}", ("--" if p != p else f"{p:.2f}")]
                else:
                    row += ["", ""]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def checkpoint(results, solver_names, config):
    """Write the current (partial) shard to shards/<tag>.{json,md}. Called after every solver."""
    os.makedirs(SHARDS, exist_ok=True)
    run = {"config": config, "metrics": {}, "curves": {},
           "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results}}
    save_run(os.path.join(SHARDS, f"{config['tag']}.json"), run)
    with open(os.path.join(SHARDS, f"{config['tag']}.md"), "w") as fh:
        fh.write(shard_markdown(results, solver_names, config))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    ap.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=list(SOLVERS),
                    help="which solvers this job runs (subset -> a shard)")
    ap.add_argument("--tag", default=None, help="shard name (default: solvers joined by '_')")
    ap.add_argument("--Ns", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--nu", type=float, default=0.2, help="drift rate (the 'wall' condition)")
    ap.add_argument("--delay", type=int, default=2, help="message staleness (hops)")
    args = ap.parse_args()

    tag = args.tag or "_".join(args.solvers)
    print("JAX devices:", jax.devices(), flush=True)
    key = jax.random.PRNGKey(0)
    config = {"envs": args.envs, "Ns": args.Ns, "solvers": args.solvers, "tag": tag,
              "seeds": args.seeds, "horizon": args.horizon, "iters": args.iters,
              "nu": args.nu, "delay": args.delay}

    print(f"=== shard '{tag}'  envs={args.envs} Ns={args.Ns} solvers={args.solvers} "
          f"seeds={args.seeds} horizon={args.horizon} iters={args.iters} "
          f"nu={args.nu} delay={args.delay} ===", flush=True)

    results = {e: {} for e in args.envs}
    for env_name in args.envs:
        for N in args.Ns:
            t0 = time.time()
            env = ENVS[env_name](N=N, horizon=args.horizon, nu=args.nu)
            net = Network(N=N, action_space=env.spec.action_space,
                          topology="line", delay=args.delay)
            cell = {"random": random_return(env, net, key, n_seeds=args.seeds, horizon=args.horizon),
                    "oracle": oracle_return(env, net, key, n_seeds=args.seeds, horizon=args.horizon)}
            results[env_name][str(N)] = cell
            checkpoint(results, args.solvers, config)
            print(f"  {env_name:16s} N={N:2d}  random={cell['random']:.3f} "
                  f"oracle={cell['oracle']:.3f}", flush=True)

            for sname in args.solvers:
                mod = SOLVERS[sname]
                st = time.time()
                try:
                    hp = mod.default_hparams(env_name)
                    out = mod.solve(env, net, key, n_seeds=args.seeds,
                                    horizon=args.horizon, n_iters=args.iters, **hp)
                    cell[sname] = out["final_return"]
                    status = f"{cell[sname]:.3f}"
                except Exception as e:
                    cell[sname] = float("nan")
                    status = f"FAILED ({type(e).__name__})"
                results[env_name][str(N)] = cell
                checkpoint(results, args.solvers, config)          # <- survives a kill
                print(f"      {sname:10s} {status:22s} ({time.time()-st:5.1f}s)", flush=True)
            print(f"    cell done in {time.time()-t0:5.1f}s", flush=True)

    print(f"\nshard '{tag}' complete -> {os.path.join(SHARDS, tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()

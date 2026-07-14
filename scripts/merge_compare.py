#!/usr/bin/env python3
"""merge_compare.py — stitch per-solver shards into one unified comparison table.

Reads every results/compare/shards/*.json (each written by a compare.py job for a subset of
solvers) and merges their per-cell numbers into a single comparison.{md,json}. Safe to run at
any time, even while some shards are still partial — missing solver cells show blank.

Run:  PYTHONPATH=src python3 scripts/merge_compare.py
"""

import os
import sys
import glob
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from coadapt.storage import load_run, save_run

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", "compare")
SHARDS = os.path.join(RESULTS, "shards")


def fraction(val, rnd, orc):
    denom = orc - rnd
    if denom <= 1e-6 or val != val:
        return float("nan")
    return max(0.0, min(1.0, (val - rnd) / denom))


def main():
    shard_files = sorted(glob.glob(os.path.join(SHARDS, "*.json")))
    if not shard_files:
        print("no shards found in", SHARDS); return

    merged = {}                                  # env -> N(str) -> {random, oracle, <solver>: val}
    all_solvers, envs, Ns, cfg = [], [], [], {}
    for f in shard_files:
        run = load_run(f)
        cfg = run["config"]                      # last one wins for the shared condition fields
        for s in cfg.get("solvers", []):
            if s not in all_solvers:
                all_solvers.append(s)
        for e in cfg.get("envs", []):
            if e not in envs:
                envs.append(e)
        for N in cfg.get("Ns", []):
            if N not in Ns:
                Ns.append(N)
        for env_name, cells in run["meta"]["results"].items():
            for Nk, cell in cells.items():
                dst = merged.setdefault(env_name, {}).setdefault(Nk, {})
                for k, v in cell.items():
                    dst[k] = v               # random/oracle/solver values

    # canonical solver order (registry order) intersected with what we actually have
    from coadapt.solvers import SOLVERS
    solver_names = [s for s in SOLVERS if s in all_solvers]

    header = ["env", "N", "random", "oracle"]
    for s in solver_names:
        header += [s, f"{s} p"]
    lines = [
        "# Solver comparison (merged)\n",
        (f"Condition: nu={cfg.get('nu')}, delay={cfg.get('delay')}, "
         f"horizon={cfg.get('horizon')}, seeds={cfg.get('seeds')}, iters={cfg.get('iters')}. "
         "`p` = fraction of the random->oracle gap captured (1.0 = reaches oracle). "
         f"Merged from {len(shard_files)} shard(s).\n"),
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for env_name in envs:
        for N in Ns:
            c = merged.get(env_name, {}).get(str(N))
            if not c:
                continue
            rnd, orc = c.get("random"), c.get("oracle")
            row = [env_name, str(N),
                   f"{rnd:.3f}" if rnd is not None else "",
                   f"{orc:.3f}" if orc is not None else ""]
            for s in solver_names:
                if s in c and rnd is not None and orc is not None:
                    p = fraction(c[s], rnd, orc)
                    row += [f"{c[s]:.3f}", ("--" if p != p else f"{p:.2f}")]
                else:
                    row += ["", ""]
            lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines) + "\n"

    with open(os.path.join(RESULTS, "comparison.md"), "w") as fh:
        fh.write(table)
    save_run(os.path.join(RESULTS, "comparison.json"),
             {"config": {**cfg, "solvers": solver_names},
              "metrics": {}, "curves": {},
              "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "results": merged, "n_shards": len(shard_files)}})
    print(table)
    print("wrote", os.path.join(RESULTS, "comparison.md"))
    print("merged shards:", [os.path.basename(f) for f in shard_files])


if __name__ == "__main__":
    main()

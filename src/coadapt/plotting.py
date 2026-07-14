"""plotting.py — the plotting harness: read stored run dicts and draw standard figures.

This module is a PURE CONSUMER of storage.py output. It never runs a simulation; it only
turns saved numbers into pictures. That separation means a figure can always be regenerated
from a saved run without recomputing anything.

Each function takes a loaded run dict (see storage.load_run) and an output path, draws one
sensible figure, and returns the path written.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no display needed; write files
import matplotlib.pyplot as plt


def plot_learning_curve(run, path):
    """A learning curve: mean per-step team reward vs iteration, with random/oracle lines
    if they were recorded in metrics. `run` is a loaded run dict."""
    curve = np.asarray(run["curves"]["return_curve"])
    cfg, met = run["config"], run["metrics"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve, label=f"{cfg.get('solver', 'solver')} (learned)")
    if "random" in met:
        ax.axhline(met["random"], ls="--", color="gray", label="random floor")
    if "oracle" in met:
        ax.axhline(met["oracle"], ls=":", color="green", label="oracle ceiling")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("mean per-step team reward")
    title = f"{cfg.get('env', '')}  N={cfg.get('N', '?')}  seeds={cfg.get('seeds', '?')}"
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_error_by_distance(run, path):
    """Per-agent tracking error vs hops-from-source (the information-arrival wall).
    Expects curves['error_by_distance'] = [max_dist+1] and curves['dist'] optional."""
    err = np.asarray(run["curves"]["error_by_distance"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(len(err)), err, marker="o")
    ax.set_xlabel("distance from source (hops)")
    ax.set_ylabel("mean tracking error")
    ax.set_title(run["config"].get("env", "") + " — error grows with distance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_sweep(run, path):
    """Consolidated sweep figure: mean per-step team reward vs N, one line per
    (condition, solver). Expects curves['N'] and curves['<condition>_<solver>'] arrays.
    `run['config']['series']` lists the (condition, solver) keys to draw."""
    curves = run["curves"]
    Ns = np.asarray(curves["N"])
    series = run["config"]["series"]                 # e.g. [["static","oracle"], ...]

    # colour by solver, linestyle by condition, so the legend reads cleanly
    solver_color = {"random": "gray", "oracle": "tab:green", "reinforce": "tab:blue",
                    "ppo": "tab:orange", "grpo": "tab:purple", "trpo": "tab:red",
                    "recurrent": "tab:brown"}
    cond_style = {"static": "-", "wall": "--"}

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cond, solver in series:
        y = np.asarray(curves[f"{cond}_{solver}"])
        ax.plot(Ns, y, marker="o", color=solver_color.get(solver, "black"),
                ls=cond_style.get(cond, "-"), label=f"{solver} ({cond})")
    ax.set_xlabel("N (network size / #agents)")
    ax.set_ylabel("mean per-step team reward")
    ax.set_title(f"{run['config'].get('env', '')} — sweep across N")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_surface_3d(run, path):
    """3-D collapse surfaces: z = achievable (oracle) reward over (delay, nu), one subplot
    per N. Shows how the surface sinks as the network grows — the information-arrival wall.

    Expects curves['delays'], curves['nus'], and one Z array per N named 'oracle_N<k>' of
    shape [len(nus), len(delays)]. config['Ns'] lists the N values (subplot order).
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the '3d' projection)

    delays = np.asarray(run["curves"]["delays"])
    nus = np.asarray(run["curves"]["nus"])
    Ns = run["config"]["Ns"]
    X, Y = np.meshgrid(delays, nus)          # X: delay (cols), Y: nu (rows)

    # share one colour scale across subplots so the sinking is visually comparable
    Zs = [np.asarray(run["curves"][f"oracle_N{N}"]) for N in Ns]
    vmin = min(float(Z.min()) for Z in Zs)
    vmax = max(float(Z.max()) for Z in Zs)

    fig = plt.figure(figsize=(4.6 * len(Ns), 4.4))
    for i, (N, Z) in enumerate(zip(Ns, Zs)):
        ax = fig.add_subplot(1, len(Ns), i + 1, projection="3d")
        ax.plot_surface(X, Y, Z, cmap="viridis", vmin=vmin, vmax=vmax, edgecolor="none")
        ax.set_xlabel("delay")
        ax.set_ylabel("drift nu")
        ax.set_zlabel("oracle reward")
        ax.set_zlim(vmin, vmax)
        ax.set_title(f"N = {N}")
        ax.view_init(elev=26, azim=-120)
    fig.suptitle(f"{run['config'].get('env', '')} — achievable-ceiling collapse over (delay, nu)")
    fig.tight_layout()
    _save(fig, path)
    return path


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)

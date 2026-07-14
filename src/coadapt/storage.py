"""storage.py — the storage harness: save/load a run as ONE structured dict file.

Every experiment is stored the same way so results are machine-readable and comparable, and
so plotting.py never has to know how a run was produced. The schema is fixed:

    {
      "config":  {...},    # what was run (env, solver, N, seeds, horizon, hyperparams)
      "metrics": {...},     # scalar summary numbers (final_return, random, oracle, ...)
      "curves":  {...},     # 1-D arrays over iterations/agents (return_curve, error_by_dist)
      "meta":    {...},     # free-form notes (git-free: timestamp passed in, versions, ...)
    }

Small scalars/lists live in a human-readable JSON; any bulky arrays go in a sidecar .npz so
the JSON stays readable. `load_run` stitches them back into one dict.
"""

import os
import json

import numpy as np


# keys whose values are big arrays -> stored in the .npz sidecar, not the JSON
def _is_big(value):
    arr = np.asarray(value)
    return arr.ndim >= 1 and arr.size > 64          # anything longer than ~64 numbers


def save_run(path, run):
    """Write a run dict to `path` (a .json). Big arrays go to `path`-with-.npz.

    `run` must have the four top-level sections; missing ones default to {}.
    Returns the json path written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    run = {"config": {}, "metrics": {}, "curves": {}, "meta": {}, **run}

    # split out big arrays into a sidecar so the JSON is readable
    sidecar = {}
    def externalize(section_name, section):
        out = {}
        for k, val in section.items():
            if _is_big(val):
                tag = f"{section_name}/{k}"
                sidecar[tag] = np.asarray(val)
                out[k] = {"__npz__": tag}            # a marker the loader resolves
            else:
                out[k] = _to_jsonable(val)
        return out

    doc = {name: externalize(name, run[name]) for name in ("config", "metrics", "curves", "meta")}

    with open(path, "w") as fh:
        json.dump(doc, fh, indent=2)
    if sidecar:
        np.savez(os.path.splitext(path)[0] + ".npz", **sidecar)
    return path


def load_run(path):
    """Read back a run dict saved by save_run, resolving any .npz-backed arrays."""
    with open(path) as fh:
        doc = json.load(fh)
    npz_path = os.path.splitext(path)[0] + ".npz"
    store = np.load(npz_path) if os.path.exists(npz_path) else {}

    def resolve(section):
        out = {}
        for k, val in section.items():
            if isinstance(val, dict) and "__npz__" in val:
                out[k] = store[val["__npz__"]]
            else:
                out[k] = val
        return out

    return {name: resolve(doc.get(name, {})) for name in ("config", "metrics", "curves", "meta")}


def _to_jsonable(val):
    """Turn small numpy scalars/arrays into plain Python so json.dump accepts them."""
    arr = np.asarray(val)
    if arr.ndim == 0:
        return arr.item()
    return arr.tolist()

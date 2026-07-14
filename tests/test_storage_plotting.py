"""Storage + plotting: round-trip a run dict; plotting reads a stored dict and writes a
figure without running any simulation."""

import os

import numpy as np

from coadapt.storage import save_run, load_run
from coadapt.plotting import plot_learning_curve


def _run():
    return {
        "config": {"env": "relay_discrete", "solver": "reinforce", "N": 6, "seeds": 16},
        "metrics": {"final_return": 0.72, "random": 0.66, "oracle": 0.92},
        "curves": {"return_curve": list(np.linspace(0.68, 0.72, 200))},
        "meta": {"note": "unit test"},
    }


def test_roundtrip(tmp_path):
    p = save_run(str(tmp_path / "run.json"), _run())
    back = load_run(p)
    assert back["config"] == _run()["config"]
    # a long curve is externalized to a sidecar .npz but restored transparently
    assert os.path.exists(str(tmp_path / "run.npz"))
    assert len(back["curves"]["return_curve"]) == 200


def test_plot_from_stored_dict(tmp_path):
    p = save_run(str(tmp_path / "run.json"), _run())
    png = plot_learning_curve(load_run(p), str(tmp_path / "curve.png"))
    assert os.path.exists(png) and os.path.getsize(png) > 0

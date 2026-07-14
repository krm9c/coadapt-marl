# Examples

Each shell script here is a thin, commented wrapper around a Python entry point in
`scripts/`. Run them from the **repo root**:

```bash
bash examples/01_train_single.sh
```

Every script prints the JAX devices it is using (CPU locally, GPU on JLSE) and writes its
outputs under `results/`. They are ordered from simplest to most involved.

| script | what it does | entry point | outputs |
|---|---|---|---|
| `01_train_single.sh`      | train one solver on one env, plot the learning curve | `scripts/run.py` | `results/<env>/<solver>.{json,npz,png}` |
| `02_sweep_N.sh`           | sweep network size N (static vs "wall"), consolidate | `scripts/sweep_N.py` | `results/sweeps/<env>_sweep_N.{json,png}` |
| `03_surface_delay_nu.sh`  | 3-D collapse surface over (delay, drift) per N       | `scripts/surface_delay_nu.py` | `results/surfaces/<env>_surface_delay_nu.{json,png}` |
| `04_compare_solvers.sh`   | run every solver across an env×N grid, emit a table  | `scripts/compare.py` | `results/compare/comparison.{json,md}` |
| `jlse_job.sh`             | template: launch an interactive A100 job on JLSE     | (qsub)          | — |

The four solvers under comparison are `reinforce`, `ppo`, `grpo`, `trpo`, `recurrent`
(see `src/coadapt/solvers/`). All share one interface, so adding a baseline makes it appear
in `01` and `04` automatically.

See `docs/TUTORIAL.md` for a walk-through of the whole pipeline.

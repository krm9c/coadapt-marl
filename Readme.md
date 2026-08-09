# coadapt-marl

This repository contains the promoted `regime_recovery` benchmark harness for
networked regime recovery experiments. Code under `unverified/` remains historical
or under review; the tracked source tree at `src/regime_recovery/` is the promoted
runtime.

## Setup

Use Python 3.10+ from the repository root. The package uses a `src/` layout, so set
`PYTHONPATH=src` when running scripts directly.

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests
```

Current verified test result: `423 passed`.

## Default Benchmarks

The default benchmark pair is configured by TOML files:

```text
configs/consensus_recovery.toml
configs/coverage_recovery.toml
```

Run both default benchmarks:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/run_default_benchmarks.py
```

Run only consensus:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/run_default_benchmarks.py --consensus-only
```

Run only coverage:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/run_default_benchmarks.py --coverage-only
```

Use custom configs:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/run_default_benchmarks.py \
  --consensus-config configs/consensus_recovery.toml \
  --coverage-config configs/coverage_recovery.toml \
  --baseline-out outputs/default_benchmarks/benchmark_baseline.json
```

## Outputs

The default command writes:

```text
outputs/default_benchmarks/
  benchmark_baseline.json

  consensus/
    consensus_raw.csv
    consensus_events.csv
    consensus_summary.json
    config_snapshot.json
    config_snapshot.toml
    consensus_mae_vs_round.png
    consensus_recovery_summary.png

  coverage/
    coverage_raw.csv
    coverage_recovery.csv
    coverage_events.json
    coverage_summary.json
    config_snapshot.json
    config_snapshot.toml
    coverage_fraction_vs_round.png
    coverage_intensity_summary.png
```

`benchmark_baseline.json` contains computed invariants and observed three-seed
regression bands. These bands are diagnostic, not theory.

## Consensus Benchmark

The consensus default uses high-contrast arrivals:

- initial agents are sampled in `[0.45, 0.55]`;
- every new agent is sampled at `0.0` or `1.0`;
- each arrival adds 5 agents;
- slow and fast schedules differ by interarrival time.

The primary recovery metric is significant-event recovery fraction. Current default
result:

```text
slow significant recovery fraction: 0.8667
fast significant recovery fraction: 0.5968
slow significant censored events: 2
fast significant censored events: 25
```

## Coverage Benchmark

The coverage default is stratified by change type. For each configured change type
and seed, all four algorithms receive the same event and intensity.

Change types:

```text
area_expansion
robot_addition
comm_degradation
obstacle
sensor_degradation
```

Area expansion is tracked with exact new-area mask accounting, so denominator shocks
are separated from actual new-area coverage.

## Benchmark Regression Rule

Before accepting a new benchmark or changing a domain, rerun:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/run_default_benchmarks.py
```

Then compare against `outputs/default_benchmarks/benchmark_baseline.json`.
Intentional semantic changes require regenerating that baseline and documenting the
reason in the verification log. Do not silently loosen bands to hide regressions.

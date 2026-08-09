"""Experiment protocol utilities for decentralized regime recovery."""

from regime_recovery.experiments.harness import (
    DomainAdapter,
    derive_domain_records,
    get_domain,
    register_domain,
    registered_domain_ids,
    run_domain,
    validate_run,
    write_domain_bundle,
)
from regime_recovery.experiments.plots import generate_common_plots, required_plot_files
from regime_recovery.experiments.protocol import run_regime_recovery_protocol
from regime_recovery.experiments.rollout import collect_trajectory

__all__ = [
    "DomainAdapter",
    "collect_trajectory",
    "derive_domain_records",
    "generate_common_plots",
    "get_domain",
    "register_domain",
    "registered_domain_ids",
    "required_plot_files",
    "run_domain",
    "run_regime_recovery_protocol",
    "validate_run",
    "write_domain_bundle",
]

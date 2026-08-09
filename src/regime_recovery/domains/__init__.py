"""Domain implementations for decentralized regime recovery.

This module holds the single, explicit registry table binding each scientific
domain id to its common-harness ``DomainAdapter``. New domains are added here and
implement the same adapter interface (four AlgorithmRole entries + a raw-evidence
producer). Registration has no import side effects beyond populating the table.
"""

from regime_recovery.domains.communication_matrix_toy import (
    consensus_domain_adapter,
    consensus_evidence,
    run_growing_consensus_experiment,
)
from regime_recovery.domains.robotics import (
    CoverageSearchDomain,
    apply_benchmark_event,
    coverage_evidence,
    robotics_domain_adapter,
    run_benchmark_rollout,
    run_controlled_radius_sweep,
    run_robotics_phase,
)
from regime_recovery.domains.smoke_test import SmokeTestDomain, run_smoke_test_protocol
from regime_recovery.experiments.harness import register_domain

# Explicit registration table. Robotics is scientific evidence; consensus is a
# harness-conformance diagnostic (it keeps the smoke_test_only label but runs the
# same central path). The legacy smoke_test domain is intentionally NOT an
# evidence domain and is not registered.
register_domain(robotics_domain_adapter())
register_domain(consensus_domain_adapter())

__all__ = [
    "CoverageSearchDomain",
    "SmokeTestDomain",
    "apply_benchmark_event",
    "consensus_domain_adapter",
    "consensus_evidence",
    "coverage_evidence",
    "robotics_domain_adapter",
    "run_benchmark_rollout",
    "run_controlled_radius_sweep",
    "run_growing_consensus_experiment",
    "run_robotics_phase",
    "run_smoke_test_protocol",
]

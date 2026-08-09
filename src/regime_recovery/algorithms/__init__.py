"""Baseline algorithms for decentralized regime recovery."""

from regime_recovery.algorithms.base import BaseAlgorithm
from regime_recovery.algorithms.consensus import LocalAdaptiveConsensus, OracleAverage, StaticConsensusBaseline, StaticLocalOnlyAverage
from regime_recovery.algorithms.local_adaptive import LocalAdaptiveBaseline
from regime_recovery.algorithms.oracle import OracleBaseline
from regime_recovery.algorithms.static import StaticBaseline

__all__ = [
    "BaseAlgorithm",
    "LocalAdaptiveBaseline",
    "LocalAdaptiveConsensus",
    "OracleAverage",
    "OracleBaseline",
    "StaticBaseline",
    "StaticConsensusBaseline",
    "StaticLocalOnlyAverage",
]

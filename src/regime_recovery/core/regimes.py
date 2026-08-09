"""Regime object for decentralized regime recovery.

This module implements the shared formal object rho=(z, G_int, G_comm). Domain
code owns regime-change processes; the core harness only defines what one active
regime is and how to expose safe metadata without hidden mode z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class Regime:
    """Formal regime rho=(z, G_int, G_comm) for all domains.

    Formal object: this class represents one active regime. It stores hidden
    mode z and separate interaction/communication graph identifiers.

    Phase/domain: shared core. Each domain may define its own regime-change
    process, but active regimes should be representable by this object or a
    documented extension.

    Hidden-state access: the ``z`` attribute is hidden from non-oracle agents.
    Environment internals, logging, and explicitly named oracle baselines may
    access it. Non-oracle observations should use ``safe_metadata()`` and must
    not receive the full object.

    Verified dependencies: none; this is the first core dependency.
    """

    z: str
    g_int: str
    g_comm: str

    def __post_init__(self) -> None:
        """Validate regime identifiers without exposing hidden state.

        Inputs: dataclass fields supplied at construction.
        Outputs: none; raises ValueError for empty identifiers.
        Side effects: none.
        Hidden-state access: validates ``z`` but does not expose it.
        """

        for field_name, value in (
            ("z", self.z),
            ("g_int", self.g_int),
            ("g_comm", self.g_comm),
        ):
            if type(value) is not str or not value:
                raise ValueError(f"Regime {field_name} must be a non-empty plain string.")

    @property
    def identifier(self) -> str:
        """Return a deterministic full identifier for oracle/logging use.

        Inputs: none.
        Outputs: a stable string containing all regime components.
        Side effects: none.
        Hidden-state access: includes hidden ``z`` and is therefore not safe for
        non-oracle agent observations.
        """

        return f"z={self.z}|g_int={self.g_int}|g_comm={self.g_comm}"

    def safe_metadata(self) -> Mapping[str, str]:
        """Return non-oracle metadata that excludes the hidden mode.

        Inputs: none.
        Outputs: a mapping with public graph labels only.
        Side effects: none.
        Hidden-state access: deliberately omits ``z`` so this mapping can be
        used in local observations or non-oracle diagnostics without revealing
        the hidden mode.
        """

        return {
            "g_int": self.g_int,
            "g_comm": self.g_comm,
        }

    def oracle_metadata(self) -> Mapping[str, str]:
        """Return full regime metadata for oracle baselines and logging.

        Inputs: none.
        Outputs: a mapping containing all formal regime components.
        Side effects: none.
        Hidden-state access: includes ``z`` and must only be used by explicitly
        named oracle/logging code.
        """

        return {
            "z": self.z,
            "g_int": self.g_int,
            "g_comm": self.g_comm,
        }

"""Stable public API for the EpiTwin research artifact.

The large experiment runners remain scripts under :mod:`experiments`. This
package exposes only the small, reusable mechanisms whose behavior is covered
by compatibility tests.
"""

from .gates import (
    MixtureEGate,
    QuantileMixtureEGate,
    bernoulli_e_factor_expectation,
)
from .structural import (
    DEFAULT_CAUSAL_EDGES,
    is_structurally_eligible,
    route_structural_policy,
)

__all__ = [
    "DEFAULT_CAUSAL_EDGES",
    "MixtureEGate",
    "QuantileMixtureEGate",
    "bernoulli_e_factor_expectation",
    "is_structurally_eligible",
    "route_structural_policy",
]

__version__ = "0.1.0"

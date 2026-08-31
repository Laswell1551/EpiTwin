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
    ATOMIC_ABSTENTION,
    ContractDecision,
    DEFAULT_CAUSAL_EDGES,
    ELIGIBLE_ATOMIC,
    ELIGIBLE_COMPONENT,
    INVALID_CONTRACT,
    NO_ALARM,
    NO_PATH,
    NOT_REQUESTED,
    PARTIAL_ELIGIBILITY,
    ResponseContract,
    ResponseProposal,
    TypedManagementGraph,
    is_structurally_eligible,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
    route_structural_policy,
)

__all__ = [
    "ATOMIC_ABSTENTION",
    "ContractDecision",
    "DEFAULT_CAUSAL_EDGES",
    "ELIGIBLE_ATOMIC",
    "ELIGIBLE_COMPONENT",
    "INVALID_CONTRACT",
    "MixtureEGate",
    "NO_ALARM",
    "NO_PATH",
    "NOT_REQUESTED",
    "PARTIAL_ELIGIBILITY",
    "QuantileMixtureEGate",
    "ResponseContract",
    "ResponseProposal",
    "TypedManagementGraph",
    "bernoulli_e_factor_expectation",
    "is_structurally_eligible",
    "operation_fingerprint",
    "register_response_contract",
    "route_response_contract",
    "route_structural_policy",
]

__version__ = "0.1.0"

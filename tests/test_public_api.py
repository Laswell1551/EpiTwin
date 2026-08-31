"""Contract and error-boundary tests for the small public API."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

import epitwin
from epitwin import (
    MixtureEGate,
    QuantileMixtureEGate,
    bernoulli_e_factor_expectation,
    is_structurally_eligible,
    route_structural_policy,
)


def test_top_level_exports_are_intentional() -> None:
    assert set(epitwin.__all__) == {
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
    }
    assert epitwin.__version__ == "0.1.0"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_observations": 0}, "max_observations"),
        ({"max_observations": 2, "alpha": 0.0}, "alpha"),
        ({"max_observations": 2, "alpha": 1.0}, "alpha"),
        ({"max_observations": 2, "rho_grid": ()}, "rho_grid"),
        ({"max_observations": 2, "rho_grid": (1.0,)}, "exceed one"),
        ({"max_observations": 2, "rho_grid": (np.nan,)}, "finite"),
    ],
)
def test_mixture_constructor_boundaries(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MixtureEGate(**kwargs)


def test_mixture_update_boundaries_and_horizon() -> None:
    gate = MixtureEGate(2)
    with pytest.raises(ValueError, match="degrees_of_freedom"):
        gate.update(np.array([1.0]), 0)
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="invalid NIS"):
            gate.update(np.array([invalid]), 1)

    assert not gate.update(np.array([0.2, 0.3, 1e9]), 1)
    assert gate.observations == 2


def test_mixture_alarm_is_absorbing() -> None:
    gate = MixtureEGate(10, alpha=0.5)
    assert gate.update(np.array([1e6]), 1)
    alarm_observation = gate.alarm_observation
    assert gate.update(np.array([np.nan]), 1)
    assert gate.alarm_observation == alarm_observation


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_observations": 0}, "max_observations"),
        ({"max_observations": 2, "alpha": 0.0}, "alpha"),
        ({"max_observations": 2, "tail_prob_grid": ()}, "tail_prob_grid"),
        (
            {"max_observations": 2, "tail_prob_grid": (0.1, 0.1)},
            "unique",
        ),
        ({"max_observations": 2, "tail_prob_grid": (0.0,)}, "lie in"),
        ({"max_observations": 2, "tail_prob_grid": (np.nan,)}, "finite"),
        ({"max_observations": 2, "inflation_grid": ()}, "inflation_grid"),
        ({"max_observations": 2, "inflation_grid": (1.0,)}, "exceed one"),
        ({"max_observations": 2, "inflation_grid": (np.inf,)}, "finite"),
        (
            {
                "max_observations": 2,
                "tail_prob_grid": (0.8,),
                "inflation_grid": (2.0,),
            },
            "no feasible",
        ),
    ],
)
def test_quantile_constructor_boundaries(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        QuantileMixtureEGate(**kwargs)


def test_quantile_update_boundaries() -> None:
    gate = QuantileMixtureEGate(5)
    with pytest.raises(ValueError, match="shape"):
        gate.update_exceedances(np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="one threshold"):
        gate.update_scores(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="shape"):
        gate.update_scores(np.array([1.0, 2.0]), np.ones((1, 4)))
    with pytest.raises(ValueError, match="finite"):
        gate.update_scores(np.array([np.nan]), np.ones(4))
    with pytest.raises(ValueError, match="finite"):
        gate.update_scores(np.array([1.0]), np.array([1.0, 2.0, 3.0, np.inf]))


def test_bernoulli_expectation_contract() -> None:
    assert bernoulli_e_factor_expectation(0.1, 0.1, 0.2) == pytest.approx(1.0)
    assert bernoulli_e_factor_expectation(0.0, 0.1, 0.2) < 1.0
    for values in (
        (-0.1, 0.1, 0.2),
        (0.2, 0.1, 0.3),
        (0.0, 0.0, 0.2),
        (0.1, 0.1, 0.1),
        (0.1, 0.2, 1.0),
    ):
        with pytest.raises(ValueError, match="require"):
            bernoulli_e_factor_expectation(*values)


def test_structural_default_routes() -> None:
    assert is_structurally_eligible("controlled")
    assert is_structurally_eligible("packet")
    assert not is_structurally_eligible("ran")

    routed, diagnostics = route_structural_policy("controlled", "causal")
    assert routed == "egate"
    assert diagnostics == {
        "causal_edge_count": 2,
        "causal_response_enabled": 1,
        "causal_abstained": 0,
        "causal_witness_violation": 0,
    }
    routed, diagnostics = route_structural_policy("ran", "causal")
    assert routed == "voi_only"
    assert diagnostics["causal_abstained"] == 1
    routed, diagnostics = route_structural_policy("ran", "round_robin")
    assert routed == "round_robin"
    assert diagnostics["causal_abstained"] == 0


def test_structural_custom_route_and_boundaries() -> None:
    edges = MappingProxyType({"custom": 3})
    routed, diagnostics = route_structural_policy(
        "custom",
        "guarded",
        causal_edges=edges,
        structural_label="guarded",
        response_policy="refresh",
        fallback_policy="pure",
    )
    assert routed == "refresh"
    assert diagnostics["causal_edge_count"] == 3

    with pytest.raises(ValueError, match="unknown domain"):
        is_structurally_eligible("missing")
    with pytest.raises(ValueError, match="nonempty string"):
        route_structural_policy("ran", "")
    with pytest.raises(ValueError, match="nonnegative int"):
        is_structurally_eligible("bad", causal_edges={"bad": -1})
    with pytest.raises(ValueError, match="nonnegative int"):
        is_structurally_eligible("bad", causal_edges={"bad": True})

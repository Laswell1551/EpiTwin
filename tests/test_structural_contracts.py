"""Contract-binding and mixed-component routing tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from epitwin import (
    ATOMIC_ABSTENTION,
    INVALID_CONTRACT,
    PARTIAL_ELIGIBILITY,
    ResponseContract,
    ResponseProposal,
    TypedManagementGraph,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
)


COMPONENTS = ("A1", "A2", "A3")
OPERATIONS = {
    component: operation_fingerprint("operation", {"component": component})
    for component in COMPONENTS
}
FALLBACK = operation_fingerprint("baseline", {"revision": 1})
WITNESSES = {
    "A1": ("telemetry:kpm", "belief:twin", "A1", "state:q", "loss:delay"),
    "A2": None,
    "A3": ("controller:mode", "A3", "state:load", "loss:sla"),
}
GRAPH = TypedManagementGraph(
    version="graph-1",
    node_types={
        "telemetry:kpm": "telemetry",
        "belief:twin": "belief",
        "controller:mode": "configuration",
        "A1": "action",
        "A2": "action",
        "A3": "action",
        "state:q": "state",
        "state:load": "state",
        "loss:delay": "loss",
        "loss:sla": "loss",
    },
    edges={
        "telemetry:kpm": ("belief:twin",),
        "belief:twin": ("A1",),
        "A1": ("state:q",),
        "state:q": ("loss:delay",),
        "controller:mode": ("A3",),
        "A3": ("state:load",),
        "state:load": ("loss:sla",),
    },
)


def make_contract(response_id: str, atomic: bool) -> ResponseContract:
    return register_response_contract(
        response_id=response_id,
        schema_version="schema-1",
        graph=GRAPH,
        affected_sources=("telemetry:kpm", "controller:mode"),
        affected_components=COMPONENTS,
        operation_fingerprints=OPERATIONS,
        fallback_fingerprint=FALLBACK,
        atomic=atomic,
    )


def make_proposal(response_id: str) -> ResponseProposal:
    return ResponseProposal(
        response_id=response_id,
        schema_version="schema-1",
        graph_version="graph-1",
        affected_components=COMPONENTS,
        operation_fingerprints=OPERATIONS,
        baseline_fingerprint=FALLBACK,
    )


def test_operation_fingerprint_is_canonical() -> None:
    left = operation_fingerprint("op", {"b": 2, "a": 1})
    right = operation_fingerprint("op", {"a": 1, "b": 2})
    assert left == right
    assert left != operation_fingerprint("op", {"a": 1, "b": 3})


def test_registration_computes_typed_path_witnesses() -> None:
    contract = make_contract("registered", False)
    assert contract.path_witnesses["A1"] == WITNESSES["A1"]
    assert contract.path_witnesses["A2"] is None
    assert contract.path_witnesses["A3"] == WITNESSES["A3"]


def test_mixed_component_masks_for_decomposable_and_atomic_contracts() -> None:
    decomposable = make_contract("decomposable", False)
    atomic = make_contract("atomic", True)
    decision = route_response_contract(
        {decomposable.response_id: decomposable},
        make_proposal(decomposable.response_id),
        alarm_active=True,
    )
    assert tuple(decision.component_masks.values()) == (1, 0, 1)
    assert decision.reason_code == PARTIAL_ELIGIBILITY
    atomic_decision = route_response_contract(
        {atomic.response_id: atomic},
        make_proposal(atomic.response_id),
        alarm_active=True,
    )
    assert tuple(atomic_decision.component_masks.values()) == (0, 0, 0)
    assert atomic_decision.reason_code == ATOMIC_ABSTENTION


@pytest.mark.parametrize(
    ("mutation", "audit_prefix"),
    [
        ({"response_id": "unknown"}, "UNKNOWN_RESPONSE_ID"),
        ({"schema_version": "schema-0"}, "SCHEMA_VERSION_MISMATCH"),
        ({"graph_version": "graph-0"}, "GRAPH_VERSION_MISMATCH"),
        (
            {
                "affected_components": ("A1", "A2", "A4"),
                "operation_fingerprints": {
                    "A1": OPERATIONS["A1"],
                    "A2": OPERATIONS["A2"],
                    "A4": operation_fingerprint("operation", {"component": "A4"}),
                },
            },
            "UNDECLARED_COMPONENT",
        ),
        (
            {
                "operation_fingerprints": {
                    **OPERATIONS,
                    "A1": operation_fingerprint("different-operation"),
                }
            },
            "OPERATION_FINGERPRINT_MISMATCH:A1",
        ),
        (
            {"baseline_fingerprint": operation_fingerprint("different-baseline")},
            "FALLBACK_FINGERPRINT_MISMATCH",
        ),
    ],
)
def test_contract_mismatches_fail_closed(
    mutation: dict[str, object],
    audit_prefix: str,
) -> None:
    contract = make_contract("decomposable", False)
    proposal = replace(make_proposal(contract.response_id), **mutation)
    decision = route_response_contract(
        {contract.response_id: contract}, proposal, alarm_active=True
    )
    assert not decision.contract_valid
    assert decision.reason_code == INVALID_CONTRACT
    assert decision.audit_code.startswith(audit_prefix)
    assert not any(decision.component_masks.values())


def test_atomic_contract_requires_exact_component_set() -> None:
    contract = make_contract("atomic", True)
    proposal = replace(
        make_proposal(contract.response_id),
        affected_components=("A1", "A2"),
        operation_fingerprints={"A1": OPERATIONS["A1"], "A2": OPERATIONS["A2"]},
    )
    decision = route_response_contract(
        {contract.response_id: contract}, proposal, alarm_active=True
    )
    assert decision.reason_code == INVALID_CONTRACT
    assert decision.audit_code == "ATOMIC_COMPONENT_SET_MISMATCH"
    assert tuple(decision.component_masks.values()) == (0, 0)


def test_decomposable_contract_allows_registered_subset() -> None:
    contract = make_contract("decomposable", False)
    proposal = replace(
        make_proposal(contract.response_id),
        affected_components=("A1", "A3"),
        operation_fingerprints={"A1": OPERATIONS["A1"], "A3": OPERATIONS["A3"]},
    )
    decision = route_response_contract(
        {contract.response_id: contract}, proposal, alarm_active=True
    )
    assert decision.contract_valid
    assert tuple(decision.component_masks.values()) == (1, 0, 1)


def test_contract_constructor_rejects_unbound_operations() -> None:
    with pytest.raises(ValueError, match="exactly the affected components"):
        ResponseContract(
            response_id="bad",
            schema_version="schema-1",
            graph_version="graph-1",
            affected_sources=("telemetry:kpm",),
            affected_components=("A1", "A2"),
            operation_fingerprints={"A1": OPERATIONS["A1"]},
            fallback_fingerprint=FALLBACK,
            path_witnesses={"A1": None, "A2": None},
        )

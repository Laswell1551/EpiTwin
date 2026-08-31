"""Dependency-free structural eligibility and contract-routing helpers.

Declared reachability is an eligibility screen under a registered response
contract, not evidence that an admitted response is beneficial.  The legacy
domain helpers mirror the frozen experiments; the contract API additionally
binds runtime response identifiers, versions, component sets, operations, and
fallbacks before applying component-wise or atomic masks.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any


DEFAULT_CAUSAL_EDGES: Mapping[str, int] = MappingProxyType(
    {"controlled": 2, "packet": 1, "ran": 0}
)


INVALID_CONTRACT = "INVALID_CONTRACT"
NO_ALARM = "NO_ALARM"
NO_PATH = "NO_PATH"
ELIGIBLE_COMPONENT = "ELIGIBLE_COMPONENT"
ELIGIBLE_ATOMIC = "ELIGIBLE_ATOMIC"
ATOMIC_ABSTENTION = "ATOMIC_ABSTENTION"
PARTIAL_ELIGIBILITY = "PARTIAL_ELIGIBILITY"
NOT_REQUESTED = "NOT_REQUESTED"

_NODE_TYPES = frozenset(
    {
        "telemetry",
        "belief",
        "configuration",
        "parameter",
        "action",
        "state",
        "loss",
    }
)
_UPSTREAM_TYPES = frozenset(
    {"telemetry", "belief", "configuration", "parameter"}
)


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _unique_strings(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{name} must be a nonempty sequence of strings")
    try:
        frozen = tuple(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a nonempty sequence of strings"
        ) from exc
    if not frozen or any(not isinstance(item, str) or not item for item in frozen):
        raise ValueError(f"{name} must be a nonempty sequence of strings")
    if len(set(frozen)) != len(frozen):
        raise ValueError(f"{name} must contain unique strings")
    return frozen


def _freeze_string_map(
    values: Mapping[str, str],
    name: str,
) -> Mapping[str, str]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping")
    frozen: dict[str, str] = {}
    for key, value in values.items():
        frozen[_nonempty_string(key, f"{name} key")] = _nonempty_string(
            value, f"{name} value"
        )
    return MappingProxyType(frozen)


def operation_fingerprint(
    operation_id: str,
    parameters: Mapping[str, Any] | None = None,
) -> str:
    """Return a deterministic SHA-256 fingerprint for an operation descriptor."""

    operation_id = _nonempty_string(operation_id, "operation_id")
    if parameters is not None and not isinstance(parameters, Mapping):
        raise ValueError("parameters must be a mapping or None")
    payload = {"operation_id": operation_id, "parameters": dict(parameters or {})}
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("operation descriptor must be JSON serializable") from exc
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class TypedManagementGraph:
    """Versioned typed graph used during offline contract registration."""

    version: str
    node_types: Mapping[str, str]
    edges: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "version", _nonempty_string(self.version, "version")
        )
        if not isinstance(self.node_types, Mapping) or not self.node_types:
            raise ValueError("node_types must be a nonempty mapping")
        node_types: dict[str, str] = {}
        for node, node_type in self.node_types.items():
            node = _nonempty_string(node, "node_types key")
            node_type = _nonempty_string(node_type, f"node type for {node!r}")
            if node_type not in _NODE_TYPES:
                known = ", ".join(sorted(_NODE_TYPES))
                raise ValueError(f"unknown node type {node_type!r}; expected: {known}")
            node_types[node] = node_type
        if not isinstance(self.edges, Mapping):
            raise ValueError("edges must be a mapping")
        adjacency: dict[str, tuple[str, ...]] = {
            node: () for node in node_types
        }
        for source, targets in self.edges.items():
            source = _nonempty_string(source, "edges key")
            if source not in node_types:
                raise ValueError(f"edge source {source!r} has no declared node type")
            frozen_targets = tuple(targets)
            if len(set(frozen_targets)) != len(frozen_targets):
                raise ValueError(f"edge targets for {source!r} must be unique")
            for target in frozen_targets:
                if not isinstance(target, str) or target not in node_types:
                    raise ValueError(
                        f"edge target {target!r} has no declared node type"
                    )
            adjacency[source] = frozen_targets
        object.__setattr__(self, "node_types", MappingProxyType(node_types))
        object.__setattr__(self, "edges", MappingProxyType(adjacency))


def _reconstruct_path(
    parent: Mapping[object, object | None],
    endpoint: object,
) -> tuple[str, ...]:
    path: list[str] = []
    cursor: object | None = endpoint
    while cursor is not None:
        node = cursor[0] if isinstance(cursor, tuple) else cursor
        path.append(str(node))
        cursor = parent[cursor]
    path.reverse()
    return tuple(path)


def _upstream_to_component_path(
    graph: TypedManagementGraph,
    sources: tuple[str, ...],
    component: str,
) -> tuple[str, ...] | None:
    queue: deque[str] = deque(sources)
    parent: dict[str, str | None] = {source: None for source in sources}
    while queue:
        node = queue.popleft()
        if node == component:
            return _reconstruct_path(parent, node)
        for target in graph.edges[node]:
            if target in parent:
                continue
            target_type = graph.node_types[target]
            if target != component and target_type in {"state", "loss"}:
                continue
            parent[target] = node
            queue.append(target)
    return None


def _component_to_loss_path(
    graph: TypedManagementGraph,
    component: str,
) -> tuple[str, ...] | None:
    start = (component, False)
    queue: deque[tuple[str, bool]] = deque([start])
    parent: dict[tuple[str, bool], tuple[str, bool] | None] = {start: None}
    while queue:
        node, seen_state = queue.popleft()
        for target in graph.edges[node]:
            target_type = graph.node_types[target]
            next_seen_state = seen_state or target_type == "state"
            state = (target, next_seen_state)
            if state in parent:
                continue
            parent[state] = (node, seen_state)
            if target_type == "loss" and next_seen_state:
                return _reconstruct_path(parent, state)
            queue.append(state)
    return None


def _typed_path_witness(
    graph: TypedManagementGraph,
    sources: tuple[str, ...],
    component: str,
) -> tuple[str, ...] | None:
    prefix = _upstream_to_component_path(graph, sources, component)
    if prefix is None:
        return None
    suffix = _component_to_loss_path(graph, component)
    if suffix is None:
        return None
    return prefix + suffix[1:]


@dataclass(frozen=True)
class ResponseContract:
    """Registered authorization contract for one response identifier."""

    response_id: str
    schema_version: str
    graph_version: str
    affected_sources: tuple[str, ...]
    affected_components: tuple[str, ...]
    operation_fingerprints: Mapping[str, str]
    fallback_fingerprint: str
    path_witnesses: Mapping[str, tuple[str, ...] | None]
    atomic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "response_id", _nonempty_string(self.response_id, "response_id")
        )
        object.__setattr__(
            self,
            "schema_version",
            _nonempty_string(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "graph_version",
            _nonempty_string(self.graph_version, "graph_version"),
        )
        sources = _unique_strings(self.affected_sources, "affected_sources")
        components = _unique_strings(
            self.affected_components, "affected_components"
        )
        object.__setattr__(self, "affected_sources", sources)
        object.__setattr__(self, "affected_components", components)
        operations = _freeze_string_map(
            self.operation_fingerprints, "operation_fingerprints"
        )
        if set(operations) != set(components):
            raise ValueError(
                "operation_fingerprints must have exactly the affected components"
            )
        object.__setattr__(self, "operation_fingerprints", operations)
        object.__setattr__(
            self,
            "fallback_fingerprint",
            _nonempty_string(self.fallback_fingerprint, "fallback_fingerprint"),
        )
        if not isinstance(self.path_witnesses, Mapping):
            raise ValueError("path_witnesses must be a mapping")
        if set(self.path_witnesses) != set(components):
            raise ValueError(
                "path_witnesses must have exactly the affected components"
            )
        witnesses: dict[str, tuple[str, ...] | None] = {}
        source_set = set(sources)
        for component in components:
            path = self.path_witnesses[component]
            if path is None:
                witnesses[component] = None
                continue
            frozen_path = _unique_strings(path, f"path_witnesses[{component!r}]")
            if len(frozen_path) < 3:
                raise ValueError("each path witness must contain at least three nodes")
            if frozen_path[0] not in source_set or component not in frozen_path:
                raise ValueError(
                    "each path witness must start at an affected source and include "
                    "its action component"
                )
            witnesses[component] = frozen_path
        object.__setattr__(self, "path_witnesses", MappingProxyType(witnesses))
        if not isinstance(self.atomic, bool):
            raise ValueError("atomic must be bool")


def register_response_contract(
    *,
    response_id: str,
    schema_version: str,
    graph: TypedManagementGraph,
    affected_sources: tuple[str, ...],
    affected_components: tuple[str, ...],
    operation_fingerprints: Mapping[str, str],
    fallback_fingerprint: str,
    atomic: bool = False,
) -> ResponseContract:
    """Validate a typed graph and cache one path witness per action component."""

    if not isinstance(graph, TypedManagementGraph):
        raise ValueError("graph must be a TypedManagementGraph")
    sources = _unique_strings(affected_sources, "affected_sources")
    components = _unique_strings(
        affected_components, "affected_components"
    )
    for source in sources:
        if source not in graph.node_types:
            raise ValueError(f"affected source {source!r} is absent from graph")
        if graph.node_types[source] not in _UPSTREAM_TYPES:
            raise ValueError(
                f"affected source {source!r} must have an upstream node type"
            )
    for component in components:
        if component not in graph.node_types:
            raise ValueError(f"affected component {component!r} is absent from graph")
        if graph.node_types[component] != "action":
            raise ValueError(
                f"affected component {component!r} must have node type 'action'"
            )
    witnesses = {
        component: _typed_path_witness(graph, sources, component)
        for component in components
    }
    return ResponseContract(
        response_id=response_id,
        schema_version=schema_version,
        graph_version=graph.version,
        affected_sources=sources,
        affected_components=components,
        operation_fingerprints=operation_fingerprints,
        fallback_fingerprint=fallback_fingerprint,
        path_witnesses=witnesses,
        atomic=atomic,
    )


@dataclass(frozen=True)
class ResponseProposal:
    """Slot-start response descriptor presented to the contract router."""

    response_id: str
    schema_version: str
    graph_version: str
    affected_components: tuple[str, ...]
    operation_fingerprints: Mapping[str, str]
    baseline_fingerprint: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "response_id", _nonempty_string(self.response_id, "response_id")
        )
        object.__setattr__(
            self,
            "schema_version",
            _nonempty_string(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "graph_version",
            _nonempty_string(self.graph_version, "graph_version"),
        )
        components = _unique_strings(
            self.affected_components, "affected_components"
        )
        object.__setattr__(self, "affected_components", components)
        operations = _freeze_string_map(
            self.operation_fingerprints, "operation_fingerprints"
        )
        if set(operations) != set(components):
            raise ValueError(
                "operation_fingerprints must have exactly the proposed components"
            )
        object.__setattr__(self, "operation_fingerprints", operations)
        object.__setattr__(
            self,
            "baseline_fingerprint",
            _nonempty_string(self.baseline_fingerprint, "baseline_fingerprint"),
        )


@dataclass(frozen=True)
class ContractDecision:
    """Auditable output of one contract-routing decision."""

    contract_valid: bool
    atomic: bool | None
    component_masks: Mapping[str, int]
    component_reasons: Mapping[str, str]
    selected_fingerprints: Mapping[str, str]
    reason_code: str
    audit_code: str

    def __post_init__(self) -> None:
        if not isinstance(self.contract_valid, bool):
            raise ValueError("contract_valid must be bool")
        if self.atomic is not None and not isinstance(self.atomic, bool):
            raise ValueError("atomic must be bool or None")
        masks = dict(self.component_masks)
        if any(value not in (0, 1) for value in masks.values()):
            raise ValueError("component masks must be binary")
        reasons = dict(self.component_reasons)
        selected = dict(self.selected_fingerprints)
        if set(masks) != set(reasons) or set(masks) != set(selected):
            raise ValueError("decision maps must have identical component keys")
        object.__setattr__(self, "component_masks", MappingProxyType(masks))
        object.__setattr__(self, "component_reasons", MappingProxyType(reasons))
        object.__setattr__(self, "selected_fingerprints", MappingProxyType(selected))
        object.__setattr__(
            self, "reason_code", _nonempty_string(self.reason_code, "reason_code")
        )
        object.__setattr__(
            self, "audit_code", _nonempty_string(self.audit_code, "audit_code")
        )


def _invalid_contract_decision(
    proposal: ResponseProposal,
    audit_code: str,
    *,
    atomic: bool | None = None,
) -> ContractDecision:
    components = proposal.affected_components
    return ContractDecision(
        contract_valid=False,
        atomic=atomic,
        component_masks={component: 0 for component in components},
        component_reasons={component: INVALID_CONTRACT for component in components},
        selected_fingerprints={
            component: proposal.baseline_fingerprint for component in components
        },
        reason_code=INVALID_CONTRACT,
        audit_code=audit_code,
    )


def _proposal_mismatch(
    contract: ResponseContract,
    proposal: ResponseProposal,
) -> str | None:
    if proposal.response_id != contract.response_id:
        return "RESPONSE_ID_MISMATCH"
    if proposal.schema_version != contract.schema_version:
        return "SCHEMA_VERSION_MISMATCH"
    if proposal.graph_version != contract.graph_version:
        return "GRAPH_VERSION_MISMATCH"
    proposed = set(proposal.affected_components)
    registered = set(contract.affected_components)
    if contract.atomic and proposed != registered:
        return "ATOMIC_COMPONENT_SET_MISMATCH"
    if not contract.atomic and not proposed.issubset(registered):
        return "UNDECLARED_COMPONENT"
    for component in proposal.affected_components:
        if (
            proposal.operation_fingerprints[component]
            != contract.operation_fingerprints[component]
        ):
            return f"OPERATION_FINGERPRINT_MISMATCH:{component}"
    if proposal.baseline_fingerprint != contract.fallback_fingerprint:
        return "FALLBACK_FINGERPRINT_MISMATCH"
    return None


def route_response_contract(
    registry: Mapping[str, ResponseContract],
    proposal: ResponseProposal,
    *,
    alarm_active: bool,
) -> ContractDecision:
    """Validate and route a response proposal against a registered contract.

    Any identity, version, component, operation, or fallback mismatch returns
    ``INVALID_CONTRACT`` with every proposed component on the supplied baseline.
    A valid decomposable contract masks components independently; a valid atomic
    contract admits all components only when every registered witness exists.
    """

    if not isinstance(registry, Mapping):
        raise ValueError("registry must be a mapping")
    if not isinstance(proposal, ResponseProposal):
        raise ValueError("proposal must be a ResponseProposal")
    if not isinstance(alarm_active, bool):
        raise ValueError("alarm_active must be bool")
    contract = registry.get(proposal.response_id)
    if contract is None:
        return _invalid_contract_decision(proposal, "UNKNOWN_RESPONSE_ID")
    if not isinstance(contract, ResponseContract):
        return _invalid_contract_decision(proposal, "MALFORMED_REGISTRY_ENTRY")
    if contract.response_id != proposal.response_id:
        return _invalid_contract_decision(
            proposal, "REGISTRY_ID_MISMATCH", atomic=contract.atomic
        )
    mismatch = _proposal_mismatch(contract, proposal)
    if mismatch is not None:
        return _invalid_contract_decision(
            proposal, mismatch, atomic=contract.atomic
        )

    masks = {component: 0 for component in contract.affected_components}
    reasons = {
        component: (
            NO_ALARM if component in proposal.affected_components else NOT_REQUESTED
        )
        for component in contract.affected_components
    }
    selected = {
        component: contract.fallback_fingerprint
        for component in contract.affected_components
    }
    if not alarm_active:
        return ContractDecision(
            contract_valid=True,
            atomic=contract.atomic,
            component_masks=masks,
            component_reasons=reasons,
            selected_fingerprints=selected,
            reason_code=NO_ALARM,
            audit_code=NO_ALARM,
        )

    requested = set(proposal.affected_components)
    missing = [
        component
        for component in contract.affected_components
        if component in requested and contract.path_witnesses[component] is None
    ]
    if contract.atomic:
        if missing:
            for component in contract.affected_components:
                reasons[component] = ATOMIC_ABSTENTION
            return ContractDecision(
                contract_valid=True,
                atomic=True,
                component_masks=masks,
                component_reasons=reasons,
                selected_fingerprints=selected,
                reason_code=ATOMIC_ABSTENTION,
                audit_code="MISSING_PATH:" + ",".join(missing),
            )
        for component in contract.affected_components:
            masks[component] = 1
            reasons[component] = ELIGIBLE_ATOMIC
            selected[component] = contract.operation_fingerprints[component]
        return ContractDecision(
            contract_valid=True,
            atomic=True,
            component_masks=masks,
            component_reasons=reasons,
            selected_fingerprints=selected,
            reason_code=ELIGIBLE_ATOMIC,
            audit_code=ELIGIBLE_ATOMIC,
        )

    for component in proposal.affected_components:
        if contract.path_witnesses[component] is None:
            reasons[component] = NO_PATH
            continue
        masks[component] = 1
        reasons[component] = ELIGIBLE_COMPONENT
        selected[component] = contract.operation_fingerprints[component]
    admitted = sum(masks.values())
    if admitted == len(proposal.affected_components):
        reason_code = ELIGIBLE_COMPONENT
    elif admitted == 0:
        reason_code = NO_PATH
    else:
        reason_code = PARTIAL_ELIGIBILITY
    return ContractDecision(
        contract_valid=True,
        atomic=False,
        component_masks=masks,
        component_reasons=reasons,
        selected_fingerprints=selected,
        reason_code=reason_code,
        audit_code=(
            reason_code
            if not missing
            else "MISSING_PATH:" + ",".join(missing)
        ),
    )


def _edge_count(domain: str, causal_edges: Mapping[str, int]) -> int:
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a nonempty string")
    if domain not in causal_edges:
        known = ", ".join(sorted(causal_edges))
        raise ValueError(f"unknown domain {domain!r}; expected one of: {known}")
    edges = causal_edges[domain]
    if isinstance(edges, bool) or not isinstance(edges, int) or edges < 0:
        raise ValueError("each declared causal edge count must be a nonnegative int")
    return edges


def is_structurally_eligible(
    domain: str,
    *,
    causal_edges: Mapping[str, int] = DEFAULT_CAUSAL_EDGES,
) -> bool:
    """Return whether a legacy frozen domain declares a response edge."""

    return _edge_count(domain, causal_edges) > 0


def route_structural_policy(
    domain: str,
    label: str,
    *,
    causal_edges: Mapping[str, int] = DEFAULT_CAUSAL_EDGES,
    structural_label: str = "causal",
    response_policy: str = "egate",
    fallback_policy: str = "voi_only",
) -> tuple[str, dict[str, int]]:
    """Route one policy label through the declared structural gate.

    Baseline labels pass through unchanged. ``structural_label`` routes to
    ``response_policy`` when a declared path exists and to ``fallback_policy``
    otherwise. The diagnostic dictionary preserves the keys and integer
    values emitted by the frozen experiment helper.
    """

    if not isinstance(label, str) or not label:
        raise ValueError("label must be a nonempty string")
    for name, value in (
        ("structural_label", structural_label),
        ("response_policy", response_policy),
        ("fallback_policy", fallback_policy),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a nonempty string")

    edges = _edge_count(domain, causal_edges)
    if label != structural_label:
        return label, {
            "causal_edge_count": edges,
            "causal_response_enabled": 0,
            "causal_abstained": 0,
            "causal_witness_violation": 0,
        }

    enabled = int(edges > 0)
    routed = response_policy if enabled else fallback_policy
    return routed, {
        "causal_edge_count": edges,
        "causal_response_enabled": enabled,
        "causal_abstained": int(not enabled),
        "causal_witness_violation": int(
            (enabled and edges <= 0) or ((not enabled) and edges > 0)
        ),
    }


__all__ = [
    "ATOMIC_ABSTENTION",
    "ContractDecision",
    "DEFAULT_CAUSAL_EDGES",
    "ELIGIBLE_ATOMIC",
    "ELIGIBLE_COMPONENT",
    "INVALID_CONTRACT",
    "NO_ALARM",
    "NO_PATH",
    "NOT_REQUESTED",
    "PARTIAL_ELIGIBILITY",
    "ResponseContract",
    "ResponseProposal",
    "TypedManagementGraph",
    "is_structurally_eligible",
    "operation_fingerprint",
    "register_response_contract",
    "route_response_contract",
    "route_structural_policy",
]

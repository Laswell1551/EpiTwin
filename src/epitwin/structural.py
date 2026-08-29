"""Dependency-free structural eligibility and routing helpers.

Structural reachability is a necessary response gate, not evidence that an
exploration response is beneficial. The defaults mirror the declarations in
``experiments/run_causal_reachability_gate.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType


DEFAULT_CAUSAL_EDGES: Mapping[str, int] = MappingProxyType(
    {"controlled": 2, "packet": 1, "ran": 0}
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
    """Return whether ``domain`` declares at least one causal response edge."""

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
    "DEFAULT_CAUSAL_EDGES",
    "is_structurally_eligible",
    "route_structural_policy",
]

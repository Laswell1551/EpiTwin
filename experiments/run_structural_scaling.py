"""Measure contract registration and cached structural-routing overhead."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from epitwin import (
    ResponseContract,
    ResponseProposal,
    TypedManagementGraph,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "generated" / "structural_scaling"
FULL_GRAPH_SIZES = (1_000, 5_000, 10_000, 25_000)
FULL_COMPONENT_COUNTS = (1, 8, 32)
FULL_REGISTRATION_REPEATS = 5
FULL_ROUTE_ITERATIONS = 5_000
FULL_BATCH_RESPONSES = 32
FULL_BATCH_REPEATS = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_scaling_graph(
    total_nodes: int,
    component_count: int,
    *,
    version: str,
) -> TypedManagementGraph:
    if component_count < 1:
        raise ValueError("component_count must be positive")
    if total_nodes < component_count + 4:
        raise ValueError("total_nodes must leave room for two path layers")

    remaining = total_nodes - component_count - 2
    belief_count = remaining // 2
    state_count = remaining - belief_count
    source = "telemetry:root"
    loss = "loss:service"
    beliefs = tuple(f"belief:{index}" for index in range(belief_count))
    states = tuple(f"state:{index}" for index in range(state_count))
    components = tuple(f"A{index}" for index in range(component_count))

    node_types: dict[str, str] = {source: "telemetry", loss: "loss"}
    node_types.update({node: "belief" for node in beliefs})
    node_types.update({node: "state" for node in states})
    node_types.update({node: "action" for node in components})

    edges: dict[str, tuple[str, ...]] = {source: (beliefs[0],)}
    edges.update(
        {beliefs[index]: (beliefs[index + 1],) for index in range(belief_count - 1)}
    )
    edges[beliefs[-1]] = components
    edges.update({component: (states[0],) for component in components})
    edges.update(
        {states[index]: (states[index + 1],) for index in range(state_count - 1)}
    )
    edges[states[-1]] = (loss,)

    graph = TypedManagementGraph(
        version=version,
        node_types=node_types,
        edges=edges,
    )
    if len(graph.node_types) != total_nodes:
        raise AssertionError("constructed graph has the wrong node count")
    return graph


def edge_count(graph: TypedManagementGraph) -> int:
    return sum(len(targets) for targets in graph.edges.values())


def component_names(component_count: int) -> tuple[str, ...]:
    return tuple(f"A{index}" for index in range(component_count))


def operation_map(component_count: int) -> dict[str, str]:
    return {
        component: operation_fingerprint(
            "scaled-operation", {"component": component, "revision": 1}
        )
        for component in component_names(component_count)
    }


def register_benchmark_contract(
    graph: TypedManagementGraph,
    component_count: int,
    response_id: str,
) -> ResponseContract:
    return register_response_contract(
        response_id=response_id,
        schema_version="scaling-schema-1",
        graph=graph,
        affected_sources=("telemetry:root",),
        affected_components=component_names(component_count),
        operation_fingerprints=operation_map(component_count),
        fallback_fingerprint=operation_fingerprint(
            "scaling-baseline", {"revision": 1}
        ),
        atomic=False,
    )


def proposal_for(contract: ResponseContract) -> ResponseProposal:
    return ResponseProposal(
        response_id=contract.response_id,
        schema_version=contract.schema_version,
        graph_version=contract.graph_version,
        affected_components=contract.affected_components,
        operation_fingerprints=contract.operation_fingerprints,
        baseline_fingerprint=contract.fallback_fingerprint,
    )


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def time_routes(
    registry: dict[str, ResponseContract],
    proposals: tuple[ResponseProposal, ...],
    iterations: int,
) -> tuple[float, float]:
    warmup = min(200, max(20, iterations // 10))
    for index in range(warmup):
        proposal = proposals[index % len(proposals)]
        decision = route_response_contract(registry, proposal, alarm_active=True)
        if not all(decision.component_masks.values()):
            raise AssertionError("scaling graph must admit every component")

    elapsed_microseconds: list[float] = []
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for index in range(iterations):
            proposal = proposals[index % len(proposals)]
            started = time.perf_counter_ns()
            decision = route_response_contract(
                registry,
                proposal,
                alarm_active=True,
            )
            elapsed_microseconds.append((time.perf_counter_ns() - started) / 1_000.0)
            if not all(decision.component_masks.values()):
                raise AssertionError("cached route returned an ineligible mask")
    finally:
        if gc_enabled:
            gc.enable()
    return percentile(elapsed_microseconds, 50), percentile(elapsed_microseconds, 95)


def benchmark_cell(
    total_nodes: int,
    component_count: int,
    registration_repeats: int,
    route_iterations: int,
) -> dict[str, Any]:
    graph = build_scaling_graph(
        total_nodes,
        component_count,
        version=f"scale-{total_nodes}-{component_count}",
    )
    registration_ms: list[float] = []
    contract: ResponseContract | None = None
    for repeat in range(registration_repeats):
        gc.collect()
        started = time.perf_counter_ns()
        contract = register_benchmark_contract(
            graph,
            component_count,
            response_id=f"scale-response-{repeat}",
        )
        registration_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
    if contract is None:
        raise AssertionError("registration did not produce a contract")
    proposal = proposal_for(contract)
    route_p50_us, route_p95_us = time_routes(
        {contract.response_id: contract},
        (proposal,),
        route_iterations,
    )
    return {
        "graph_nodes": len(graph.node_types),
        "graph_edges": edge_count(graph),
        "components": component_count,
        "registration_repeats": registration_repeats,
        "registration_p50_ms": percentile(registration_ms, 50),
        "registration_p95_ms": percentile(registration_ms, 95),
        "route_iterations": route_iterations,
        "cached_route_p50_us": route_p50_us,
        "cached_route_p95_us": route_p95_us,
        "all_components_admitted": True,
    }


def benchmark_registry_batch(
    *,
    total_nodes: int,
    component_count: int,
    responses: int,
    registration_repeats: int,
    route_iterations: int,
) -> dict[str, Any]:
    graph = build_scaling_graph(
        total_nodes,
        component_count,
        version=f"batch-{total_nodes}-{component_count}",
    )
    batch_ms: list[float] = []
    registry: dict[str, ResponseContract] = {}
    for repeat in range(registration_repeats):
        gc.collect()
        current: dict[str, ResponseContract] = {}
        started = time.perf_counter_ns()
        for index in range(responses):
            response_id = f"batch-response-{index}"
            current[response_id] = register_benchmark_contract(
                graph,
                component_count,
                response_id=response_id,
            )
        batch_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
        registry = current
    proposals = tuple(proposal_for(contract) for contract in registry.values())
    route_p50_us, route_p95_us = time_routes(
        registry,
        proposals,
        route_iterations,
    )
    return {
        "graph_nodes": len(graph.node_types),
        "graph_edges": edge_count(graph),
        "responses": responses,
        "components_per_response": component_count,
        "registered_components": responses * component_count,
        "registration_repeats": registration_repeats,
        "batch_registration_p50_ms": percentile(batch_ms, 50),
        "batch_registration_p95_ms": percentile(batch_ms, 95),
        "registration_p50_ms_per_response": percentile(batch_ms, 50) / responses,
        "route_iterations": route_iterations,
        "cached_route_p50_us": route_p50_us,
        "cached_route_p95_us": route_p95_us,
        "all_components_admitted": True,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        graph_sizes = (200, 1_000)
        component_counts = (1, 4)
        registration_repeats = 2
        route_iterations = 200
        batch_responses = 4
        batch_repeats = 2
        batch_nodes = 1_000
        batch_components = 4
    else:
        graph_sizes = FULL_GRAPH_SIZES
        component_counts = FULL_COMPONENT_COUNTS
        registration_repeats = FULL_REGISTRATION_REPEATS
        route_iterations = FULL_ROUTE_ITERATIONS
        batch_responses = FULL_BATCH_RESPONSES
        batch_repeats = FULL_BATCH_REPEATS
        batch_nodes = 10_000
        batch_components = 8

    rows = [
        benchmark_cell(
            total_nodes,
            component_count,
            registration_repeats,
            route_iterations,
        )
        for total_nodes in graph_sizes
        for component_count in component_counts
    ]
    batch = benchmark_registry_batch(
        total_nodes=batch_nodes,
        component_count=batch_components,
        responses=batch_responses,
        registration_repeats=batch_repeats,
        route_iterations=route_iterations,
    )
    qa = {
        "status": "pass",
        "expected_cells": len(graph_sizes) * len(component_counts),
        "observed_cells": len(rows),
        "node_counts_exact": all(
            row["graph_nodes"] in graph_sizes for row in rows
        ),
        "all_components_admitted": all(
            row["all_components_admitted"] for row in rows
        )
        and bool(batch["all_components_admitted"]),
        "batch_response_count": batch["responses"],
    }
    if not (
        qa["observed_cells"] == qa["expected_cells"]
        and qa["node_counts_exact"]
        and qa["all_components_admitted"]
        and qa["batch_response_count"] == batch_responses
    ):
        qa["status"] = "fail"
        raise AssertionError(f"structural-scaling QA failed: {qa}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "scaling.csv", rows)
    write_csv(args.out / "registry_batch.csv", [batch])
    (args.out / "qa.json").write_text(
        json.dumps(qa, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    environment = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "unreported"),
    }
    manifest = {
        "experiment": "contract registration and cached routing microbenchmark",
        "protocol": "research/preregistrations/STRUCTURAL_ROUTING_EXTENSION_PROTOCOL.md",
        "quick": args.quick,
        "graph_sizes": list(graph_sizes),
        "component_counts": list(component_counts),
        "registration_repeats": registration_repeats,
        "route_iterations": route_iterations,
        "batch": {
            "graph_nodes": batch_nodes,
            "responses": batch_responses,
            "components_per_response": batch_components,
            "registration_repeats": batch_repeats,
        },
        "timing_boundary": (
            "graph construction excluded; registration includes typed path search "
            "and witness materialization; routing uses cached witnesses and "
            "materializes component decisions"
        ),
        "environment": environment,
        "source_hashes": {
            "runner": sha256_file(Path(__file__)),
            "contract_router": sha256_file(ROOT / "src" / "epitwin" / "structural.py"),
        },
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    largest = rows[-1]
    print(
        "structural scaling: "
        f"cells={len(rows)}; largest={largest['graph_nodes']} nodes/"
        f"{largest['components']} components; "
        f"route-p95={largest['cached_route_p95_us']:.3f} us; "
        f"qa={qa['status']}; out={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()


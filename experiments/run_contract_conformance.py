"""Deterministic failure-injection audit for versioned response contracts."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

from epitwin import (
    ATOMIC_ABSTENTION,
    INVALID_CONTRACT,
    PARTIAL_ELIGIBILITY,
    ResponseProposal,
    TypedManagementGraph,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "reference" / "contract_conformance"
COMPONENTS = ("A1", "A2", "A3")
SOURCES = ("telemetry:kpm", "controller:mode")
OPERATIONS = {
    "A1": operation_fingerprint("reserve-query", {"entity": "slice-1"}),
    "A2": operation_fingerprint("reserve-query", {"entity": "slice-2"}),
    "A3": operation_fingerprint("switch-controller", {"profile": "safe"}),
}
FALLBACK = operation_fingerprint("baseline-policy", {"revision": 7})
GRAPH = TypedManagementGraph(
    version="management-graph-11",
    node_types={
        "telemetry:kpm": "telemetry",
        "belief:twin": "belief",
        "controller:mode": "configuration",
        "A1": "action",
        "A2": "action",
        "A3": "action",
        "state:queue": "state",
        "state:served-load": "state",
        "loss:delay": "loss",
        "loss:sla": "loss",
    },
    edges={
        "telemetry:kpm": ("belief:twin",),
        "belief:twin": ("A1",),
        "A1": ("state:queue",),
        "state:queue": ("loss:delay",),
        "controller:mode": ("A3",),
        "A3": ("state:served-load",),
        "state:served-load": ("loss:sla",),
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_contract(response_id: str, *, atomic: bool):
    return register_response_contract(
        response_id=response_id,
        schema_version="controller-schema-7",
        graph=GRAPH,
        affected_sources=SOURCES,
        affected_components=COMPONENTS,
        operation_fingerprints=OPERATIONS,
        fallback_fingerprint=FALLBACK,
        atomic=atomic,
    )


def make_proposal(response_id: str) -> ResponseProposal:
    return ResponseProposal(
        response_id=response_id,
        schema_version="controller-schema-7",
        graph_version="management-graph-11",
        affected_components=COMPONENTS,
        operation_fingerprints=OPERATIONS,
        baseline_fingerprint=FALLBACK,
    )


def run_cases() -> list[dict[str, Any]]:
    decomposable = make_contract("vector-decomposable", atomic=False)
    atomic = make_contract("vector-atomic", atomic=True)
    registry = {
        decomposable.response_id: decomposable,
        atomic.response_id: atomic,
    }
    decomp_proposal = make_proposal(decomposable.response_id)
    atomic_proposal = make_proposal(atomic.response_id)
    mismatched_operations = dict(OPERATIONS)
    mismatched_operations["A1"] = operation_fingerprint(
        "reserve-query", {"entity": "unregistered-slice"}
    )
    undeclared_operations = {
        "A1": OPERATIONS["A1"],
        "A2": OPERATIONS["A2"],
        "A4": operation_fingerprint("unregistered-operation"),
    }

    cases = [
        {
            "case": "valid_decomposable_mixed_paths",
            "condition": "A1/A3 paths; A2 no path",
            "proposal": decomp_proposal,
            "expected_mask": "1/0/1",
            "expected_reason": PARTIAL_ELIGIBILITY,
            "expected_valid": True,
        },
        {
            "case": "valid_atomic_mixed_paths",
            "condition": "A1/A3 paths; A2 no path",
            "proposal": atomic_proposal,
            "expected_mask": "0/0/0",
            "expected_reason": ATOMIC_ABSTENTION,
            "expected_valid": True,
        },
        {
            "case": "unknown_response_id",
            "condition": "unregistered response identifier",
            "proposal": replace(decomp_proposal, response_id="unknown-response"),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "schema_version_mismatch",
            "condition": "stale controller schema",
            "proposal": replace(decomp_proposal, schema_version="controller-schema-6"),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "graph_version_mismatch",
            "condition": "stale management graph",
            "proposal": replace(decomp_proposal, graph_version="management-graph-10"),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "undeclared_component",
            "condition": "proposal adds A4",
            "proposal": replace(
                decomp_proposal,
                affected_components=("A1", "A2", "A4"),
                operation_fingerprints=undeclared_operations,
            ),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "atomic_component_omission",
            "condition": "atomic proposal omits A3",
            "proposal": replace(
                atomic_proposal,
                affected_components=("A1", "A2"),
                operation_fingerprints={"A1": OPERATIONS["A1"], "A2": OPERATIONS["A2"]},
            ),
            "expected_mask": "0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "operation_fingerprint_mismatch",
            "condition": "A1 operation differs from registration",
            "proposal": replace(
                decomp_proposal,
                operation_fingerprints=mismatched_operations,
            ),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
        {
            "case": "fallback_fingerprint_mismatch",
            "condition": "runtime baseline differs from fallback",
            "proposal": replace(
                decomp_proposal,
                baseline_fingerprint=operation_fingerprint(
                    "baseline-policy", {"revision": 6}
                ),
            ),
            "expected_mask": "0/0/0",
            "expected_reason": INVALID_CONTRACT,
            "expected_valid": False,
        },
    ]

    rows: list[dict[str, Any]] = []
    for case in cases:
        proposal = case["proposal"]
        decision = route_response_contract(
            registry,
            proposal,
            alarm_active=True,
        )
        order = proposal.affected_components
        mask = "/".join(str(decision.component_masks[item]) for item in order)
        passed = bool(
            mask == case["expected_mask"]
            and decision.reason_code == case["expected_reason"]
            and decision.contract_valid == case["expected_valid"]
        )
        rows.append(
            {
                "case": case["case"],
                "condition": case["condition"],
                "component_order": "/".join(order),
                "observed_mask": mask,
                "contract_valid": decision.contract_valid,
                "reason_code": decision.reason_code,
                "audit_code": decision.audit_code,
                "expected_mask": case["expected_mask"],
                "expected_reason": case["expected_reason"],
                "pass": passed,
            }
        )
    if not all(row["pass"] for row in rows):
        raise AssertionError("one or more contract-conformance cases failed")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = run_cases()
    csv_path = args.out / "contract_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "experiment": "EpiTwin-SR deterministic contract-conformance audit",
        "case_count": len(rows),
        "all_pass": all(row["pass"] for row in rows),
        "mixed_decomposable_mask": rows[0]["observed_mask"],
        "mixed_atomic_mask": rows[1]["observed_mask"],
        "invalid_cases_fail_closed": all(
            row["observed_mask"].replace("/", "").replace("0", "") == ""
            for row in rows[2:]
        ),
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "contract_router": sha256(ROOT / "src" / "epitwin" / "structural.py"),
        },
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"cases={len(rows)}; all_pass={manifest['all_pass']}; "
        f"outputs={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

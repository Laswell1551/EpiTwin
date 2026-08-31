"""Paired stochastic audit of mixed-component structural routing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from epitwin import (
    ResponseProposal,
    TypedManagementGraph,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "generated" / "mixed_component_workload"
COMPONENTS = ("A1", "A2", "A3")
POLICIES = (
    "baseline",
    "alarm_only",
    "sr_decomposable",
    "sr_atomic",
    "sr_missing_a3",
    "sr_spurious_a2",
)
HORIZON = 120
SHIFT_SLOT = 20
NOMINAL_ARRIVAL = np.asarray((0.70, 0.55), dtype=float)
SHIFTED_ARRIVAL = np.asarray((1.10, 0.92), dtype=float)
BASE_SERVICE = np.asarray((0.90, 0.75), dtype=float)
SERVICE_INCREMENT = np.asarray((0.35, 0.30), dtype=float)
LOSS_WEIGHTS = np.asarray((1.00, 1.25), dtype=float)
SLA_THRESHOLDS = np.asarray((5.0, 5.0), dtype=float)

OPERATIONS = {
    "A1": operation_fingerprint(
        "increase-service-capacity", {"queue": 1, "increment": 0.35}
    ),
    "A2": operation_fingerprint(
        "emit-read-only-diagnostic", {"stream": "auxiliary"}
    ),
    "A3": operation_fingerprint(
        "increase-service-capacity", {"queue": 2, "increment": 0.30}
    ),
}
FALLBACK = operation_fingerprint("baseline-service", {"revision": 1})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_graph(variant: str = "registered") -> TypedManagementGraph:
    if variant not in {"registered", "missing_a3", "spurious_a2"}:
        raise ValueError(f"unknown graph variant: {variant}")
    edges: dict[str, tuple[str, ...]] = {
        "telemetry:queues": ("belief:queues",),
        "belief:queues": COMPONENTS,
        "A1": ("state:queue-1",),
        "A3": ("state:queue-2",),
        "state:queue-1": ("loss:weighted-backlog",),
        "state:queue-2": ("loss:weighted-backlog",),
    }
    if variant == "missing_a3":
        edges.pop("A3")
    elif variant == "spurious_a2":
        edges["A2"] = ("state:queue-1",)
    return TypedManagementGraph(
        version=f"mixed-queue-graph-1-{variant}",
        node_types={
            "telemetry:queues": "telemetry",
            "belief:queues": "belief",
            "A1": "action",
            "A2": "action",
            "A3": "action",
            "state:queue-1": "state",
            "state:queue-2": "state",
            "loss:weighted-backlog": "loss",
        },
        edges=edges,
    )


def make_contract_bundle() -> dict[str, tuple[dict[str, Any], ResponseProposal]]:
    bundle: dict[str, tuple[dict[str, Any], ResponseProposal]] = {}
    specifications = (
        ("sr_decomposable", False, "registered"),
        ("sr_atomic", True, "registered"),
        ("sr_missing_a3", False, "missing_a3"),
        ("sr_spurious_a2", False, "spurious_a2"),
    )
    for policy, atomic, variant in specifications:
        graph = make_graph(variant)
        response_id = f"mixed-vector-{policy.removeprefix('sr_')}"
        contract = register_response_contract(
            response_id=response_id,
            schema_version="mixed-queue-schema-1",
            graph=graph,
            affected_sources=("telemetry:queues",),
            affected_components=COMPONENTS,
            operation_fingerprints=OPERATIONS,
            fallback_fingerprint=FALLBACK,
            atomic=atomic,
        )
        proposal = ResponseProposal(
            response_id=response_id,
            schema_version=contract.schema_version,
            graph_version=contract.graph_version,
            affected_components=COMPONENTS,
            operation_fingerprints=OPERATIONS,
            baseline_fingerprint=FALLBACK,
        )
        bundle[policy] = ({response_id: contract}, proposal)
    return bundle


def route_masks(
    policy: str,
    alarm_active: bool,
    bundle: dict[str, tuple[dict[str, Any], ResponseProposal]],
) -> tuple[tuple[int, int, int], str]:
    if policy == "baseline" or not alarm_active:
        return (0, 0, 0), "BASELINE" if policy == "baseline" else "NO_ALARM"
    if policy == "alarm_only":
        return (1, 1, 1), "ALARM_ONLY"
    registry, proposal = bundle[policy]
    decision = route_response_contract(
        registry,
        proposal,
        alarm_active=alarm_active,
    )
    masks = tuple(int(decision.component_masks[item]) for item in COMPONENTS)
    return masks, decision.reason_code


def trajectory_hash(values: np.ndarray) -> str:
    normalized = np.asarray(values, dtype="<f8")
    return hashlib.sha256(normalized.tobytes(order="C")).hexdigest()


def simulate(
    seed: int,
    policy: str,
    bundle: dict[str, tuple[dict[str, Any], ResponseProposal]],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rates = np.repeat(NOMINAL_ARRIVAL[None, :], HORIZON, axis=0)
    rates[SHIFT_SLOT:] = SHIFTED_ARRIVAL
    arrivals = rng.poisson(rates).astype(float)

    queue = np.zeros(2, dtype=float)
    losses: list[float] = []
    violations: list[int] = []
    unsupported_operations = 0
    eligible_operations = 0
    total_proposed_operations = 0
    active_masks: set[tuple[int, int, int]] = set()
    active_reasons: set[str] = set()

    for slot in range(HORIZON):
        alarm_active = slot >= SHIFT_SLOT
        masks, reason = route_masks(policy, alarm_active, bundle)
        if alarm_active:
            active_masks.add(masks)
            active_reasons.add(reason)
        service = BASE_SERVICE + np.asarray(
            (
                masks[0] * SERVICE_INCREMENT[0],
                masks[2] * SERVICE_INCREMENT[1],
            ),
            dtype=float,
        )
        queue = np.maximum(queue + arrivals[slot] - service, 0.0)
        losses.append(float(np.dot(LOSS_WEIGHTS, queue)))
        violations.append(int(np.any(queue > SLA_THRESHOLDS)))
        unsupported_operations += masks[1]
        eligible_operations += masks[0] + masks[2]
        total_proposed_operations += sum(masks)

    post_loss = np.asarray(losses[SHIFT_SLOT:], dtype=float)
    post_violations = np.asarray(violations[SHIFT_SLOT:], dtype=float)
    if len(active_masks) != 1 or len(active_reasons) != 1:
        raise AssertionError("active route must be time invariant in this audit")
    active_mask = next(iter(active_masks))
    active_reason = next(iter(active_reasons))
    return {
        "seed": seed,
        "policy": policy,
        "post_shift_mean_loss": float(post_loss.mean()),
        "post_shift_sla_violation": float(post_violations.mean()),
        "unsupported_operations": unsupported_operations,
        "eligible_operations": eligible_operations,
        "total_proposed_operations": total_proposed_operations,
        "active_mask": "/".join(str(value) for value in active_mask),
        "active_reason": active_reason,
        "loss_trajectory_sha256": trajectory_hash(post_loss),
    }


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    half = float(
        stats.t.ppf(0.975, len(values) - 1)
        * values.std(ddof=1)
        / math.sqrt(len(values))
    )
    return mean, mean - half, mean + half


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for policy in POLICIES:
        selected = [row for row in rows if row["policy"] == policy]
        loss = np.asarray([row["post_shift_mean_loss"] for row in selected])
        sla = np.asarray([row["post_shift_sla_violation"] for row in selected])
        loss_mean, loss_low, loss_high = mean_ci(loss)
        sla_mean, sla_low, sla_high = mean_ci(sla)
        output.append(
            {
                "policy": policy,
                "seeds": len(selected),
                "active_mask": selected[0]["active_mask"],
                "mean_loss": loss_mean,
                "loss_ci_low": loss_low,
                "loss_ci_high": loss_high,
                "mean_sla_violation": sla_mean,
                "sla_ci_low": sla_low,
                "sla_ci_high": sla_high,
                "mean_unsupported_operations": float(
                    np.mean([row["unsupported_operations"] for row in selected])
                ),
                "mean_eligible_operations": float(
                    np.mean([row["eligible_operations"] for row in selected])
                ),
            }
        )
    return output


def paired_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_policy = {
        policy: {
            int(row["seed"]): row
            for row in rows
            if row["policy"] == policy
        }
        for policy in POLICIES
    }
    pairs = (
        ("baseline", "sr_decomposable", "loss", "post_shift_mean_loss"),
        ("alarm_only", "sr_decomposable", "loss", "post_shift_mean_loss"),
        ("baseline", "sr_atomic", "loss", "post_shift_mean_loss"),
        (
            "alarm_only",
            "sr_decomposable",
            "unsupported_operations",
            "unsupported_operations",
        ),
        ("sr_missing_a3", "sr_decomposable", "loss", "post_shift_mean_loss"),
        ("sr_spurious_a2", "sr_decomposable", "loss", "post_shift_mean_loss"),
        (
            "sr_spurious_a2",
            "sr_decomposable",
            "unsupported_operations",
            "unsupported_operations",
        ),
    )
    output: list[dict[str, Any]] = []
    for left, right, metric, field in pairs:
        seeds = sorted(set(by_policy[left]) & set(by_policy[right]))
        left_values = np.asarray([by_policy[left][seed][field] for seed in seeds])
        right_values = np.asarray([by_policy[right][seed][field] for seed in seeds])
        differences = left_values - right_values
        mean, low, high = mean_ci(differences)
        if np.all(differences == differences[0]):
            p_value = 1.0 if differences[0] == 0 else 0.0
        else:
            p_value = float(stats.ttest_rel(left_values, right_values).pvalue)
        relative = np.divide(
            differences,
            left_values,
            out=np.zeros_like(differences, dtype=float),
            where=left_values != 0,
        )
        rel_mean, rel_low, rel_high = mean_ci(100.0 * relative)
        output.append(
            {
                "left_policy": left,
                "right_policy": right,
                "metric": metric,
                "paired_seeds": len(seeds),
                "left_minus_right_mean": mean,
                "ci_low": low,
                "ci_high": high,
                "relative_mean_percent": rel_mean,
                "relative_ci_low_percent": rel_low,
                "relative_ci_high_percent": rel_high,
                "paired_t_p_value": p_value,
            }
        )
    return output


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
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=26090100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds < 2:
        raise ValueError("--seeds must be at least 2")
    bundle = make_contract_bundle()
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    rows = [
        simulate(seed, policy, bundle)
        for seed in seeds
        for policy in POLICIES
    ]
    summary = summarize(rows)
    effects = paired_effects(rows)

    grouped = {
        policy: [row for row in rows if row["policy"] == policy]
        for policy in POLICIES
    }
    alarm_by_seed = {
        int(row["seed"]): row for row in grouped["alarm_only"]
    }
    decomp_by_seed = {
        int(row["seed"]): row for row in grouped["sr_decomposable"]
    }
    baseline_by_seed = {
        int(row["seed"]): row for row in grouped["baseline"]
    }
    atomic_by_seed = {
        int(row["seed"]): row for row in grouped["sr_atomic"]
    }
    spurious_by_seed = {
        int(row["seed"]): row for row in grouped["sr_spurious_a2"]
    }
    decomp_alarm_identity = all(
        alarm_by_seed[seed]["loss_trajectory_sha256"]
        == decomp_by_seed[seed]["loss_trajectory_sha256"]
        for seed in alarm_by_seed
    )
    atomic_baseline_identity = all(
        baseline_by_seed[seed]["loss_trajectory_sha256"]
        == atomic_by_seed[seed]["loss_trajectory_sha256"]
        for seed in baseline_by_seed
    )
    spurious_decomp_identity = all(
        spurious_by_seed[seed]["loss_trajectory_sha256"]
        == decomp_by_seed[seed]["loss_trajectory_sha256"]
        for seed in spurious_by_seed
    )
    expected_unsupported = HORIZON - SHIFT_SLOT
    qa = {
        "status": "pass",
        "expected_rows": args.seeds * len(POLICIES),
        "observed_rows": len(rows),
        "decomposable_mask": grouped["sr_decomposable"][0]["active_mask"],
        "atomic_mask": grouped["sr_atomic"][0]["active_mask"],
        "missing_a3_mask": grouped["sr_missing_a3"][0]["active_mask"],
        "spurious_a2_mask": grouped["sr_spurious_a2"][0]["active_mask"],
        "decomposable_alarm_only_loss_identity": decomp_alarm_identity,
        "atomic_baseline_loss_identity": atomic_baseline_identity,
        "spurious_a2_decomposable_loss_identity": spurious_decomp_identity,
        "alarm_only_unsupported_per_seed": expected_unsupported,
        "decomposable_unsupported_per_seed": 0,
    }
    checks = (
        qa["observed_rows"] == qa["expected_rows"],
        qa["decomposable_mask"] == "1/0/1",
        qa["atomic_mask"] == "0/0/0",
        qa["missing_a3_mask"] == "1/0/0",
        qa["spurious_a2_mask"] == "1/1/1",
        decomp_alarm_identity,
        atomic_baseline_identity,
        spurious_decomp_identity,
        all(
            row["unsupported_operations"] == expected_unsupported
            for row in grouped["alarm_only"]
        ),
        all(
            row["unsupported_operations"] == 0
            for row in grouped["sr_decomposable"]
        ),
        all(
            row["unsupported_operations"] == expected_unsupported
            for row in grouped["sr_spurious_a2"]
        ),
        float(
            np.mean(
                [row["post_shift_mean_loss"] for row in grouped["sr_missing_a3"]]
            )
        )
        > float(
            np.mean(
                [row["post_shift_mean_loss"] for row in grouped["sr_decomposable"]]
            )
        ),
    )
    if not all(checks):
        qa["status"] = "fail"
        raise AssertionError(f"mixed-component QA failed: {qa}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "runs.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "paired_effects.csv", effects)
    (args.out / "qa.json").write_text(
        json.dumps(qa, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "experiment": "stochastic mixed-component structural routing",
        "protocol": "research/preregistrations/STRUCTURAL_ROUTING_EXTENSION_PROTOCOL.md",
        "seed_start": args.seed_start,
        "seed_count": args.seeds,
        "seed_end": args.seed_start + args.seeds - 1,
        "policies": list(POLICIES),
        "horizon": HORIZON,
        "shift_slot": SHIFT_SLOT,
        "nominal_arrival": NOMINAL_ARRIVAL.tolist(),
        "shifted_arrival": SHIFTED_ARRIVAL.tolist(),
        "base_service": BASE_SERVICE.tolist(),
        "service_increment": SERVICE_INCREMENT.tolist(),
        "loss_weights": LOSS_WEIGHTS.tolist(),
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
    baseline_effect = effects[0]
    print(
        "mixed-component audit: "
        f"seeds={args.seeds}; rows={len(rows)}; "
        f"baseline-minus-decomposable={baseline_effect['left_minus_right_mean']:.6f}; "
        f"qa={qa['status']}; out={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

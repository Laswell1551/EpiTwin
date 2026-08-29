"""Fresh 20-seed confirmatory evaluation for EpiTwin-CR."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import pilot_active_sync as control
import run_causal_reachability_gate as dev


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "causal_reachability_final"
PREREG = ROOT / "research" / "EpiTwin_CAUSAL_REACHABILITY_FINAL_PREREG.md"
CONTROL_SEEDS = tuple(range(14_200_000, 14_200_020))
RAN_SEED_BASES = {
    "throughput_opportunity": 14_300_000,
    "service_urgency": 14_310_000,
}
PACKET_SEED_BASES = {
    "nominal": 14_400_000,
    "load_interference_shift": 14_410_000,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def controlled_worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    scenario, budget, seed, label = task
    routed, diag = dev.route("controlled", label)
    cfg = control.Config(
        horizon=1800,
        burn_in=200,
        seeds=len(CONTROL_SEEDS),
        budgets=(2, 3, 4),
    )
    row = control.simulate_run(
        cfg, dev.CONTROL_MAP[routed], budget, scenario, seed
    )
    row["method"] = label
    row.update(diag)
    return row


def run_parallel(
    worker: Any,
    tasks: list[Any],
    workers: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, row in enumerate(executor.map(worker, tasks, chunksize=1), 1):
            rows.append(row)
            if index % max(1, len(tasks) // 20) == 0:
                print(f"progress {index}/{len(tasks)}", flush=True)
    return rows


def paired_stats(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    baseline: str = "voi_only",
    target: str = "causal",
) -> dict[str, float | int]:
    work = runs.copy()
    for column, value in filters.items():
        work = work[work[column] == value]
    left = work[work.method == baseline][
        ["seed", "decision_regret"]
    ].rename(columns={"decision_regret": "baseline"})
    right = work[work.method == target][
        ["seed", "decision_regret"]
    ].rename(columns={"decision_regret": "target"})
    paired = left.merge(right, on="seed", validate="one_to_one")
    effect = paired.baseline.to_numpy(float) - paired.target.to_numpy(float)
    mean = float(np.mean(effect))
    radius = float(stats.t.ppf(0.975, len(effect) - 1) * stats.sem(effect))
    relative = float(np.mean(
        effect / np.maximum(paired.baseline.to_numpy(float), 1e-12)
    ))
    p = (
        float(stats.ttest_rel(paired.baseline, paired.target).pvalue)
        if not np.all(effect == 0)
        else 1.0
    )
    return {
        "paired_seeds": len(paired),
        "baseline_mean": float(paired.baseline.mean()),
        "target_mean": float(paired.target.mean()),
        "mean_difference": mean,
        "ci95_low": mean - radius,
        "ci95_high": mean + radius,
        "mean_relative_gain": relative,
        "p_two_sided": p,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def no_alarm_identity(controlled: pd.DataFrame) -> tuple[bool, int]:
    metrics = ("decision_regret", "exact_action_agreement", "state_mse")
    target = controlled[
        (controlled.method == "causal")
        & (controlled.e_gate_alarm_slot < 0)
    ][["scenario", "budget", "seed", *metrics]]
    pure = controlled[controlled.method == "voi_only"][
        ["scenario", "budget", "seed", *metrics]
    ]
    paired = target.merge(
        pure,
        on=["scenario", "budget", "seed"],
        suffixes=("_target", "_pure"),
        validate="one_to_one",
    )
    passed = bool(
        len(paired) == len(target) > 0
        and all(np.array_equal(
            paired[f"{metric}_target"].to_numpy(),
            paired[f"{metric}_pure"].to_numpy(),
        ) for metric in metrics)
    )
    return passed, len(paired)


def evaluate(
    controlled: pd.DataFrame,
    ran_runs: pd.DataFrame,
    packet_runs: pd.DataFrame,
) -> dict[str, Any]:
    expected = {"controlled": 720, "ran": 240, "packet": 240}
    unique = (
        not controlled.duplicated(["scenario", "budget", "seed", "method"]).any()
        and not ran_runs.duplicated(
            ["score_definition", "seed", "method"]
        ).any()
        and not packet_runs.duplicated(["scenario", "seed", "method"]).any()
    )
    integrity = bool(
        len(controlled) == expected["controlled"]
        and len(ran_runs) == expected["ran"]
        and len(packet_runs) == expected["packet"]
        and unique
        and np.isfinite(controlled.decision_regret).all()
        and np.isfinite(ran_runs.decision_regret).all()
        and np.isfinite(packet_runs.decision_regret).all()
    )

    no_alarm_pass, no_alarm_runs = no_alarm_identity(controlled)
    ran_metrics = (
        "decision_regret",
        "exact_action_agreement",
        "score_mse",
        "queries_per_slot",
    )
    ran_identity = {
        score: dev.exact_match(
            ran_runs,
            {"score_definition": score},
            "causal",
            "voi_only",
            ran_metrics,
        )
        for score in RAN_SEED_BASES
    }
    ran_target = ran_runs[ran_runs.method == "causal"]
    abstention = bool(
        all(ran_identity.values())
        and (ran_target.causal_response_enabled == 0).all()
        and (ran_target.causal_abstained == 1).all()
    )

    primary = {
        "controlled_shift_b4": paired_stats(
            controlled, {"scenario": "shift", "budget": 4}
        ),
        "packet_shift": paired_stats(
            packet_runs, {"scenario": "load_interference_shift"}
        ),
    }
    adjusted = holm_adjust(
        [primary[name]["p_two_sided"] for name in primary]
    )
    for name, value in zip(primary, adjusted):
        primary[name]["p_holm"] = value
    efficacy = bool(all(
        result["mean_relative_gain"] >= 0.02
        and result["ci95_low"] > 0.0
        and result["p_holm"] < 0.05
        for result in primary.values()
    ))

    controlled_identity = all(
        dev.exact_match(
            controlled,
            {"scenario": scenario, "budget": budget},
            "causal",
            "egate",
            ("decision_regret", "exact_action_agreement", "state_mse"),
        )
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
    )
    packet_identity = all(
        dev.exact_match(
            packet_runs,
            {"scenario": scenario},
            "causal",
            "egate",
            (
                "decision_regret",
                "mean_packet_delay_slots",
                "goodput_packets_per_slot",
                "drop_rate",
            ),
        )
        for scenario in PACKET_SEED_BASES
    )
    reachable_identity = bool(controlled_identity and packet_identity)

    task_stats: dict[str, dict[str, float | int]] = {}
    for scenario in ("stationary", "shift"):
        for budget in (2, 3, 4):
            task_stats[f"controlled:{scenario}:b{budget}"] = paired_stats(
                controlled, {"scenario": scenario, "budget": budget}
            )
    for score in RAN_SEED_BASES:
        task_stats[f"ran:{score}"] = paired_stats(
            ran_runs, {"score_definition": score}
        )
    for scenario in PACKET_SEED_BASES:
        task_stats[f"packet:{scenario}"] = paired_stats(
            packet_runs, {"scenario": scenario}
        )
    safety = bool(all(
        result["mean_relative_gain"] >= -0.02
        and result["ci95_high"] >= 0.0
        for result in task_stats.values()
    ))

    targets = pd.concat(
        [
            controlled[controlled.method == "causal"],
            ran_target,
            packet_runs[packet_runs.method == "causal"],
        ],
        ignore_index=True,
        sort=False,
    )
    witness = bool(
        targets.causal_witness_violation.sum() == 0
        and (
            (targets.causal_response_enabled == 1)
            == (targets.causal_edge_count > 0)
        ).all()
        and (
            (targets.causal_abstained == 1)
            == (targets.causal_edge_count == 0)
        ).all()
    )

    gates = {
        "F1_integrity": {
            "pass": integrity,
            "observed_rows": {
                "controlled": len(controlled),
                "ran": len(ran_runs),
                "packet": len(packet_runs),
            },
            "expected_rows": expected,
            "unique_keys": unique,
        },
        "F2_no_alarm_identity": {
            "pass": no_alarm_pass,
            "checked_runs": no_alarm_runs,
        },
        "F3_unreachable_abstention": {
            "pass": abstention,
            "ran_identity": ran_identity,
        },
        "F4_co_primary_efficacy": {
            "pass": efficacy,
            "tests": primary,
        },
        "F5_reachable_implementation_identity": {
            "pass": reachable_identity,
            "controlled_equals_egate": controlled_identity,
            "packet_equals_egate": packet_identity,
        },
        "F6_cross_task_safety": {
            "pass": safety,
            "task_stats": task_stats,
        },
        "F7_witness_consistency": {
            "pass": witness,
            "violations": int(targets.causal_witness_violation.sum()),
        },
    }
    return {
        "final_promotion_pass": all(item["pass"] for item in gates.values()),
        "gates": gates,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(1, os.cpu_count() or 1))
    print(f"workers={workers}", flush=True)

    controlled_tasks = [
        (scenario, budget, seed, method)
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
        for seed in CONTROL_SEEDS
        for method in dev.METHODS
    ]
    controlled = pd.DataFrame(
        run_parallel(controlled_worker, controlled_tasks, workers)
    )
    controlled.to_csv(OUT / "runs_controlled.csv", index=False)

    ran_tasks = [
        (score, base + i, method)
        for score, base in RAN_SEED_BASES.items()
        for i in range(20)
        for method in dev.METHODS
    ]
    ran_runs = pd.DataFrame(
        run_parallel(dev.ran_worker, ran_tasks, workers)
    )
    ran_runs.to_csv(OUT / "runs_ran.csv", index=False)

    packet_tasks = [
        (scenario, base + i, method)
        for scenario, base in PACKET_SEED_BASES.items()
        for i in range(20)
        for method in dev.METHODS
    ]
    packet_runs = pd.DataFrame(
        run_parallel(dev.packet_worker, packet_tasks, workers)
    )
    packet_runs.to_csv(OUT / "runs_packet.csv", index=False)

    dev.summarize(
        controlled,
        ["scenario", "budget"],
        (
            "decision_regret",
            "post_shift_regret",
            "exact_action_agreement",
            "state_mse",
            "causal_response_enabled",
        ),
    ).to_csv(OUT / "summary_controlled.csv", index=False)
    dev.summarize(
        ran_runs,
        ["score_definition"],
        (
            "decision_regret",
            "exact_action_agreement",
            "score_mse",
            "causal_response_enabled",
        ),
    ).to_csv(OUT / "summary_ran.csv", index=False)
    dev.summarize(
        packet_runs,
        ["scenario"],
        (
            "decision_regret",
            "mean_packet_delay_slots",
            "p95_packet_delay_slots",
            "goodput_packets_per_slot",
            "drop_rate",
            "causal_response_enabled",
        ),
    ).to_csv(OUT / "summary_packet.csv", index=False)
    dev.paired_effects(
        controlled, ["scenario", "budget"]
    ).to_csv(OUT / "paired_controlled.csv", index=False)
    dev.paired_effects(
        ran_runs, ["score_definition"]
    ).to_csv(OUT / "paired_ran.csv", index=False)
    dev.paired_effects(
        packet_runs, ["scenario"]
    ).to_csv(OUT / "paired_packet.csv", index=False)

    decision = evaluate(controlled, ran_runs, packet_runs)
    (OUT / "final_gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment": "EpiTwin-CR structural causal-reachability confirmatory",
        "evidence_boundary": (
            "fresh 20-seed confirmatory evaluation on retained tasks; "
            "not native multi-UE O-RAN performance"
        ),
        "preregistration": str(PREREG.relative_to(ROOT)),
        "methods": list(dev.METHODS),
        "causal_edges": dev.CAUSAL_EDGES,
        "final_seeds": {
            "controlled": [CONTROL_SEEDS[0], CONTROL_SEEDS[-1]],
            "ran_seed_bases": RAN_SEED_BASES,
            "packet_seed_bases": PACKET_SEED_BASES,
        },
        "expected_rows": {
            "controlled": len(controlled_tasks),
            "ran": len(ran_tasks),
            "packet": len(packet_tasks),
        },
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "preregistration": sha256(PREREG),
            "development_runner": sha256(Path(dev.__file__)),
            "mismatch_gate": sha256(
                ROOT / "experiments" / "sequential_e_gate.py"
            ),
            "controlled": sha256(
                ROOT / "experiments" / "pilot_active_sync.py"
            ),
            "ran": sha256(
                ROOT / "experiments" / "run_ran_trace_replay.py"
            ),
            "packet": sha256(
                ROOT / "experiments" / "run_trace_packet_emulator.py"
            ),
        },
        "final_promotion_pass": decision["final_promotion_pass"],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"final_promotion_pass={decision['final_promotion_pass']}; "
        f"outputs={OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()

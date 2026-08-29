"""Development evaluation of the structural causal-reachability gate."""

from __future__ import annotations

import argparse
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
import run_disagreement_actionability_gate as prior
import run_ran_trace_replay as ran
import run_switchback_selector as common
import run_trace_packet_emulator as packet


ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "research" / "EpiTwin_CAUSAL_REACHABILITY_PREREG.md"
CONTROL_SEEDS = tuple(range(13_200_000, 13_200_005))
RAN_SEED_BASES = {
    "throughput_opportunity": 13_300_000,
    "service_urgency": 13_310_000,
}
PACKET_SEED_BASES = {
    "nominal": 13_400_000,
    "load_interference_shift": 13_410_000,
}
METHODS = ("voi_only", "egate", "fixed", "efe", "round_robin", "causal")
CONTROL_MAP = {
    "voi_only": "episync_voi",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "aif_efe_proxy",
    "round_robin": "round_robin",
    "causal": "episync_egate",
}
TRACE_MAP = {
    "voi_only": "voi_only",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "efe_proxy",
    "round_robin": "round_robin",
    "causal": "episync_egate",
}
CAUSAL_EDGES = {"controlled": 2, "packet": 1, "ran": 0}
_RAN_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
_PACKET_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def route(domain: str, label: str) -> tuple[str, dict[str, int]]:
    edges = CAUSAL_EDGES[domain]
    if label != "causal":
        return label, {
            "causal_edge_count": edges,
            "causal_response_enabled": 0,
            "causal_abstained": 0,
            "causal_witness_violation": 0,
        }
    enabled = int(edges > 0)
    internal = "egate" if enabled else "voi_only"
    return internal, {
        "causal_edge_count": edges,
        "causal_response_enabled": enabled,
        "causal_abstained": int(not enabled),
        "causal_witness_violation": int(
            (enabled and edges <= 0) or ((not enabled) and edges > 0)
        ),
    }


def controlled_worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    scenario, budget, seed, label = task
    routed, diag = route("controlled", label)
    cfg = control.Config(
        horizon=1800,
        burn_in=200,
        seeds=len(CONTROL_SEEDS),
        budgets=(2, 3, 4),
    )
    row = control.simulate_run(
        cfg, CONTROL_MAP[routed], budget, scenario, seed
    )
    row["method"] = label
    row.update(diag)
    return row


def ran_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _RAN_CACHE
    score_name, seed, label = task
    if _RAN_CACHE is None:
        _RAN_CACHE = ran.build_panel()
    panel, active, _, metadata = _RAN_CACHE
    routed, diag = route("ran", label)
    row = prior.simulate_ran_common_noise(
        panel,
        active,
        ran.SCORE_WEIGHTS[score_name],
        np.asarray(metadata["process_var"]),
        np.asarray(metadata["obs_var"]),
        routed,
        seed,
    )
    row["method"] = label
    row["score_definition"] = score_name
    row.update(diag)
    return row


def packet_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _PACKET_CACHE
    scenario, seed, label = task
    routed, diag = route("packet", label)
    if _PACKET_CACHE is None:
        _PACKET_CACHE = packet.build_trace_drivers()
    arrivals, service, valid, _ = _PACKET_CACHE
    row = packet.simulate(
        arrivals,
        service,
        valid,
        scenario,
        TRACE_MAP[routed],
        seed,
        packet.HORIZON,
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
            if index % max(1, len(tasks) // 10) == 0:
                print(f"progress {index}/{len(tasks)}", flush=True)
    return rows


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, np.nan, np.nan
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def summarize(
    runs: pd.DataFrame,
    group_cols: list[str],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in runs.groupby(group_cols + ["method"], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols + ["method"], keys))
        for metric in metrics:
            mean, low, high = mean_ci(group[metric].to_numpy(float))
            rows.append({
                **base,
                "metric": metric,
                "mean": mean,
                "ci95_low": low,
                "ci95_high": high,
                "seeds": group.seed.nunique(),
            })
    return pd.DataFrame(rows)


def paired_effects(
    runs: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in runs.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        target = group[group.method == "causal"][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target"})
        for baseline in METHODS[:-1]:
            base = group[group.method == baseline][
                ["seed", "decision_regret"]
            ].rename(columns={"decision_regret": "baseline"})
            paired = base.merge(target, on="seed", validate="one_to_one")
            effect = paired.baseline.to_numpy() - paired.target.to_numpy()
            mean, low, high = mean_ci(effect)
            rows.append({
                **dict(zip(group_cols, keys)),
                "baseline": baseline,
                "paired_seeds": len(paired),
                "baseline_minus_causal": mean,
                "ci95_low": low,
                "ci95_high": high,
                "p_two_sided": (
                    float(stats.ttest_rel(
                        paired.baseline, paired.target
                    ).pvalue)
                    if len(paired) > 1
                    else np.nan
                ),
            })
    return pd.DataFrame(rows)


def relative_gain(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    baseline: str = "voi_only",
    target: str = "causal",
) -> float:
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
    denominator = np.maximum(paired.baseline.to_numpy(float), 1e-12)
    return float(np.mean(
        (paired.baseline.to_numpy(float) - paired.target.to_numpy(float))
        / denominator
    ))


def exact_match(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    left_method: str,
    right_method: str,
    metrics: tuple[str, ...],
) -> bool:
    work = runs.copy()
    for column, value in filters.items():
        work = work[work[column] == value]
    left = work[work.method == left_method][["seed", *metrics]]
    right = work[work.method == right_method][["seed", *metrics]]
    paired = left.merge(
        right,
        on="seed",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    return bool(
        len(paired) == len(left) == len(right)
        and all(np.array_equal(
            paired[f"{metric}_left"].to_numpy(),
            paired[f"{metric}_right"].to_numpy(),
        ) for metric in metrics)
    )


def evaluate_gates(
    controlled: pd.DataFrame,
    ran_runs: pd.DataFrame,
    packet_runs: pd.DataFrame,
    seed_count: int,
) -> dict[str, Any]:
    expected = {
        "controlled": 2 * 3 * seed_count * len(METHODS),
        "ran": 2 * seed_count * len(METHODS),
        "packet": 2 * seed_count * len(METHODS),
    }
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

    no_alarm_target = controlled[
        (controlled.method == "causal")
        & (controlled.e_gate_alarm_slot < 0)
    ][
        [
            "scenario",
            "budget",
            "seed",
            "decision_regret",
            "exact_action_agreement",
            "state_mse",
        ]
    ]
    no_alarm_pure = controlled[controlled.method == "voi_only"][
        [
            "scenario",
            "budget",
            "seed",
            "decision_regret",
            "exact_action_agreement",
            "state_mse",
        ]
    ]
    no_alarm_pairs = no_alarm_target.merge(
        no_alarm_pure,
        on=["scenario", "budget", "seed"],
        suffixes=("_target", "_pure"),
        validate="one_to_one",
    )
    no_alarm_identity = bool(
        len(no_alarm_pairs) == len(no_alarm_target) > 0
        and all(
            np.array_equal(
                no_alarm_pairs[f"{metric}_target"].to_numpy(),
                no_alarm_pairs[f"{metric}_pure"].to_numpy(),
            )
            for metric in (
                "decision_regret",
                "exact_action_agreement",
                "state_mse",
            )
        )
    )

    ran_metrics = (
        "decision_regret",
        "exact_action_agreement",
        "score_mse",
        "queries_per_slot",
    )
    ran_identity = {
        score: exact_match(
            ran_runs,
            {"score_definition": score},
            "causal",
            "voi_only",
            ran_metrics,
        )
        for score in RAN_SEED_BASES
    }
    ran_target = ran_runs[ran_runs.method == "causal"]
    unreachable_abstention = bool(
        all(ran_identity.values())
        and (ran_target.causal_response_enabled == 0).all()
        and (ran_target.causal_abstained == 1).all()
    )

    control_gain = relative_gain(
        controlled, {"scenario": "shift", "budget": 4}
    )
    packet_gain = relative_gain(
        packet_runs, {"scenario": "load_interference_shift"}
    )
    useful = bool(control_gain >= 0.02 and packet_gain >= 0.02)

    controlled_identity = all(
        exact_match(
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
        exact_match(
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

    effects: dict[str, float] = {}
    for scenario in ("stationary", "shift"):
        for budget in (2, 3, 4):
            effects[f"controlled:{scenario}:b{budget}"] = relative_gain(
                controlled, {"scenario": scenario, "budget": budget}
            )
    for score in RAN_SEED_BASES:
        effects[f"ran:{score}"] = relative_gain(
            ran_runs, {"score_definition": score}
        )
    for scenario in PACKET_SEED_BASES:
        effects[f"packet:{scenario}"] = relative_gain(
            packet_runs, {"scenario": scenario}
        )
    safety = bool(all(effect >= -0.02 for effect in effects.values()))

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
        "G1_integrity": {
            "pass": integrity,
            "observed_rows": {
                "controlled": len(controlled),
                "ran": len(ran_runs),
                "packet": len(packet_runs),
            },
            "expected_rows": expected,
            "unique_keys": unique,
        },
        "G2_no_alarm_identity": {
            "pass": no_alarm_identity,
            "checked_runs": len(no_alarm_pairs),
        },
        "G3_unreachable_abstention": {
            "pass": unreachable_abstention,
            "ran_identity": ran_identity,
        },
        "G4_useful_reachable_response": {
            "pass": useful,
            "controlled_shift_b4_relative_gain": control_gain,
            "packet_shift_relative_gain": packet_gain,
        },
        "G5_reachable_implementation_identity": {
            "pass": reachable_identity,
            "controlled_equals_egate": controlled_identity,
            "packet_equals_egate": packet_identity,
        },
        "G6_cross_task_safety": {
            "pass": safety,
            "relative_gains": effects,
        },
        "G7_witness_consistency": {
            "pass": witness,
            "violations": int(targets.causal_witness_violation.sum()),
        },
    }
    return {
        "promotion_pass": all(item["pass"] for item in gates.values()),
        "gates": gates,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_count = 1 if args.stage == "smoke" else 5
    out = ROOT / "results" / (
        "causal_reachability_smoke"
        if args.stage == "smoke"
        else "causal_reachability_dev"
    )
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(8, max(1, os.cpu_count() or 1))
    print(f"stage={args.stage}; workers={workers}", flush=True)

    control_seeds = CONTROL_SEEDS[:seed_count]
    controlled_tasks = [
        (scenario, budget, seed, method)
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
        for seed in control_seeds
        for method in METHODS
    ]
    controlled = pd.DataFrame(
        run_parallel(controlled_worker, controlled_tasks, workers)
    )
    controlled.to_csv(out / "runs_controlled.csv", index=False)

    ran_tasks = [
        (score, base + i, method)
        for score, base in RAN_SEED_BASES.items()
        for i in range(seed_count)
        for method in METHODS
    ]
    ran_runs = pd.DataFrame(run_parallel(ran_worker, ran_tasks, workers))
    ran_runs.to_csv(out / "runs_ran.csv", index=False)

    packet_tasks = [
        (scenario, base + i, method)
        for scenario, base in PACKET_SEED_BASES.items()
        for i in range(seed_count)
        for method in METHODS
    ]
    packet_runs = pd.DataFrame(
        run_parallel(packet_worker, packet_tasks, workers)
    )
    packet_runs.to_csv(out / "runs_packet.csv", index=False)

    summarize(
        controlled,
        ["scenario", "budget"],
        (
            "decision_regret",
            "post_shift_regret",
            "exact_action_agreement",
            "state_mse",
            "causal_response_enabled",
        ),
    ).to_csv(out / "summary_controlled.csv", index=False)
    summarize(
        ran_runs,
        ["score_definition"],
        (
            "decision_regret",
            "exact_action_agreement",
            "score_mse",
            "causal_response_enabled",
        ),
    ).to_csv(out / "summary_ran.csv", index=False)
    summarize(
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
    ).to_csv(out / "summary_packet.csv", index=False)
    paired_effects(
        controlled, ["scenario", "budget"]
    ).to_csv(out / "paired_controlled.csv", index=False)
    paired_effects(
        ran_runs, ["score_definition"]
    ).to_csv(out / "paired_ran.csv", index=False)
    paired_effects(
        packet_runs, ["scenario"]
    ).to_csv(out / "paired_packet.csv", index=False)

    decision = evaluate_gates(controlled, ran_runs, packet_runs, seed_count)
    (out / "gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment": "EpiTwin-CR structural causal-reachability development",
        "stage": args.stage,
        "evidence_boundary": (
            "seed-disjoint development; structural eligibility test; "
            "reachability is necessary, not claimed sufficient"
        ),
        "preregistration": str(PREREG.relative_to(ROOT)),
        "methods": list(METHODS),
        "causal_edges": CAUSAL_EDGES,
        "controlled_seeds": [control_seeds[0], control_seeds[-1]],
        "ran_seed_bases": RAN_SEED_BASES,
        "packet_seed_bases": PACKET_SEED_BASES,
        "expected_rows": {
            "controlled": len(controlled_tasks),
            "ran": len(ran_tasks),
            "packet": len(packet_tasks),
        },
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "preregistration": sha256(PREREG),
            "mismatch_gate": sha256(ROOT / "experiments" / "sequential_e_gate.py"),
            "controlled": sha256(ROOT / "experiments" / "pilot_active_sync.py"),
            "ran": sha256(ROOT / "experiments" / "run_ran_trace_replay.py"),
            "packet": sha256(
                ROOT / "experiments" / "run_trace_packet_emulator.py"
            ),
        },
        "promotion_pass": decision["promotion_pass"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"promotion_pass={decision['promotion_pass']}; outputs={out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

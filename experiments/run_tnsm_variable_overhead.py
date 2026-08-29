"""Variable-overhead TNSM telemetry baselines on the trace-driven queue task.

The TT-INT and AIDITA labels below denote objective-level common-task
adapters. They are not native reproductions of either paper's full system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import run_trace_packet_emulator as packet


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "tnsm_variable_overhead"
SEED_BASE = 12_500_000
BUNDLE_BYTES = 64
SCENARIOS = ("nominal", "load_interference_shift")
METHODS = (
    "round_robin",
    "max_uncertainty",
    "efe_proxy",
    "voi_only",
    "episync_egate",
    "ttint_tau2",
    "ttint_tau4",
    "ttint_tau8",
    "ttint_tau12",
    "periodic_2",
    "periodic_4",
    "periodic_8",
    "periodic_16",
    "periodic_32",
)
PRIMARY_METRICS = (
    "decision_regret",
    "mean_packet_delay_slots",
    "p95_packet_delay_slots",
    "head_delay_sla_violation",
    "drop_rate",
    "telemetry_reports_per_slot",
    "telemetry_bytes_per_slot",
)

ORIGINAL_SELECT = packet.select_queries
_CALL_SLOT = 0
_MEASURED_REPORTS = 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refresh_oldest(
    active: np.ndarray,
    ages: np.ndarray,
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    true_q: np.ndarray,
    true_c: np.ndarray,
    eligible: np.ndarray,
) -> list[int]:
    if len(eligible) == 0:
        return []
    ordered = sorted(
        (int(i) for i in eligible),
        key=lambda i: (-int(ages[i]), i),
    )
    queried = ordered[: min(packet.BUDGET, len(ordered))]
    for chosen in queried:
        mean_q[chosen] = true_q[chosen]
        mean_c[chosen] = true_c[chosen]
        var_q[chosen] = 0.25
        var_c[chosen] = 0.25
        ages[chosen] = 0
    return queried


def variable_select(
    method: str,
    active: np.ndarray,
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    ages: np.ndarray,
    true_q: np.ndarray,
    true_c: np.ndarray,
    predicted_arrivals: np.ndarray,
    policy_rng: np.random.Generator,
    exploration_active: bool = False,
) -> list[int]:
    global _CALL_SLOT, _MEASURED_REPORTS
    slot = _CALL_SLOT
    _CALL_SLOT += 1
    if method.startswith("ttint_tau"):
        threshold = int(method.removeprefix("ttint_tau"))
        eligible = active[ages[active] >= threshold]
        queried = _refresh_oldest(
            active,
            ages,
            mean_q,
            var_q,
            mean_c,
            var_c,
            true_q,
            true_c,
            eligible,
        )
    elif method.startswith("periodic_"):
        interval = int(method.removeprefix("periodic_"))
        eligible = active if slot % interval == 0 else np.asarray([], dtype=int)
        queried = _refresh_oldest(
            active,
            ages,
            mean_q,
            var_q,
            mean_c,
            var_c,
            true_q,
            true_c,
            eligible,
        )
    else:
        queried = ORIGINAL_SELECT(
            method,
            active,
            mean_q,
            var_q,
            mean_c,
            var_c,
            ages,
            true_q,
            true_c,
            predicted_arrivals,
            policy_rng,
            exploration_active=exploration_active,
        )
    if slot >= packet.BURN_IN:
        _MEASURED_REPORTS += len(queried)
    return queried


def worker(task: tuple[str, str, int, int]) -> dict[str, Any]:
    global _CALL_SLOT, _MEASURED_REPORTS
    scenario, method, seed, horizon = task
    arrivals, service, valid, _ = packet.build_trace_drivers()
    _CALL_SLOT = 0
    _MEASURED_REPORTS = 0
    packet.select_queries = variable_select
    try:
        row = packet.simulate(
            arrivals,
            service,
            valid,
            scenario,
            method,
            seed,
            horizon,
        )
    finally:
        packet.select_queries = ORIGINAL_SELECT
    measured_slots = max(horizon - packet.BURN_IN, 1)
    row["telemetry_reports"] = _MEASURED_REPORTS
    row["telemetry_reports_per_slot"] = _MEASURED_REPORTS / measured_slots
    row["telemetry_bytes_per_slot"] = (
        BUNDLE_BYTES * _MEASURED_REPORTS / measured_slots
    )
    row["adapter_family"] = (
        "TT-INT-style time threshold"
        if method.startswith("ttint_")
        else "AIDITA-style periodic timing"
        if method.startswith("periodic_")
        else "native common-task policy"
    )
    return row


def ci95(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean
    half = float(
        stats.t.ppf(0.975, len(values) - 1)
        * stats.sem(values)
    )
    return mean - half, mean + half


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metrics = (
        "decision_regret",
        "normalized_regret_pct",
        "exact_action_agreement",
        "mean_queue_packets",
        "mean_packet_delay_slots",
        "p95_packet_delay_slots",
        "head_delay_sla_violation",
        "goodput_packets_per_slot",
        "drop_rate",
        "telemetry_reports_per_slot",
        "telemetry_bytes_per_slot",
    )
    for (scenario, method), group in runs.groupby(["scenario", "method"]):
        for metric in metrics:
            values = group[metric].to_numpy(float)
            low, high = ci95(values)
            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": len(values),
                }
            )
    return pd.DataFrame(rows)


def pareto_flags(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        regret = summary[
            (summary.scenario == scenario)
            & (summary.metric == "decision_regret")
        ][["method", "mean"]].rename(columns={"mean": "decision_regret"})
        reports = summary[
            (summary.scenario == scenario)
            & (summary.metric == "telemetry_reports_per_slot")
        ][["method", "mean"]].rename(
            columns={"mean": "telemetry_reports_per_slot"}
        )
        merged = regret.merge(reports, on="method")
        for row in merged.itertuples(index=False):
            dominated = bool(
                (
                    (merged.telemetry_reports_per_slot <= row.telemetry_reports_per_slot)
                    & (merged.decision_regret <= row.decision_regret)
                    & (
                        (merged.telemetry_reports_per_slot < row.telemetry_reports_per_slot)
                        | (merged.decision_regret < row.decision_regret)
                    )
                ).any()
            )
            rows.append(
                {
                    "scenario": scenario,
                    "method": row.method,
                    "telemetry_reports_per_slot": row.telemetry_reports_per_slot,
                    "decision_regret": row.decision_regret,
                    "pareto_efficient": not dominated,
                }
            )
    return pd.DataFrame(rows)


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    target = "episync_egate"
    for scenario in SCENARIOS:
        for baseline in METHODS:
            if baseline == target:
                continue
            left = runs[
                (runs.scenario == scenario) & (runs.method == baseline)
            ]
            right = runs[
                (runs.scenario == scenario) & (runs.method == target)
            ]
            paired = left.merge(right, on="seed", suffixes=("_b", "_t"))
            for metric in PRIMARY_METRICS:
                delta = (
                    paired[f"{metric}_b"] - paired[f"{metric}_t"]
                ).to_numpy(float)
                low, high = ci95(delta)
                if np.allclose(delta, delta[0], rtol=0.0, atol=1e-12):
                    p_two_sided = 1.0 if abs(float(delta[0])) <= 1e-12 else 0.0
                else:
                    p_two_sided = float(
                        stats.ttest_rel(
                            paired[f"{metric}_b"],
                            paired[f"{metric}_t"],
                        ).pvalue
                    )
                rows.append(
                    {
                        "scenario": scenario,
                        "baseline": baseline,
                        "target": target,
                        "metric": metric,
                        "paired_seeds": len(delta),
                        "baseline_minus_target": float(np.mean(delta)),
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_two_sided": p_two_sided,
                    }
                )
    tests = pd.DataFrame(rows)
    p = tests.p_two_sided.to_numpy(float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    tests["holm_p_full_family"] = adjusted
    return tests


def write_report(
    out: Path,
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    pareto: pd.DataFrame,
    smoke: bool,
) -> None:
    shift = summary[
        (summary.scenario == "load_interference_shift")
        & summary.metric.isin(
            [
                "decision_regret",
                "mean_packet_delay_slots",
                "head_delay_sla_violation",
                "telemetry_reports_per_slot",
            ]
        )
    ].pivot(index="method", columns="metric", values="mean")
    frontier = pareto[
        (pareto.scenario == "load_interference_shift")
        & pareto.pareto_efficient
    ].sort_values("telemetry_reports_per_slot")
    text = [
        "# TNSM variable-overhead telemetry experiment",
        "",
        f"Stage: {'smoke' if smoke else 'full paired'}",
        f"Rows: {len(runs)}",
        "",
        "## Adapter boundary",
        "",
        "TT-INT and AIDITA names denote common-task timing adapters only. "
        "They do not reproduce the papers' complete telemetry protocols, "
        "learning stacks, or testbeds.",
        "",
        "## Shift scenario",
        "",
        shift.to_markdown(floatfmt=".6f"),
        "",
        "## Empirical regret/report Pareto set",
        "",
        frontier.to_markdown(index=False, floatfmt=".6f"),
        "",
        "All values were generated by the executable experiment; no paper "
        "numbers were transplanted.",
    ]
    (out / ("REPORT_smoke.md" if smoke else "REPORT.md")).write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    seeds = args.seeds or (3 if args.smoke else 20)
    horizon = args.horizon or (500 if args.smoke else packet.HORIZON)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            scenario,
            method,
            SEED_BASE + 10_000 * scenario_idx + seed_idx,
            horizon,
        )
        for scenario_idx, scenario in enumerate(SCENARIOS)
        for seed_idx in range(seeds)
        for method in METHODS
    ]
    with Pool(processes=max(1, args.workers)) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=1))
    runs = pd.DataFrame(rows).sort_values(
        ["scenario", "method", "seed"]
    ).reset_index(drop=True)
    summary = summarize(runs)
    tests = paired_tests(runs)
    pareto = pareto_flags(summary)
    suffix = "_smoke" if args.smoke else ""
    runs.to_csv(args.out / f"runs{suffix}.csv", index=False)
    summary.to_csv(args.out / f"summary{suffix}.csv", index=False)
    tests.to_csv(args.out / f"paired_tests{suffix}.csv", index=False)
    pareto.to_csv(args.out / f"pareto{suffix}.csv", index=False)
    expected = len(SCENARIOS) * len(METHODS) * seeds
    qa = {
        "status": "pass"
        if (
            len(runs) == expected
            and runs.groupby(["scenario", "method"]).seed.nunique().eq(seeds).all()
            and np.isfinite(runs[list(PRIMARY_METRICS)].to_numpy(float)).all()
        )
        else "fail",
        "rows": len(runs),
        "expected_rows": expected,
        "cells": int(runs.groupby(["scenario", "method"]).ngroups),
        "seeds_per_cell": sorted(
            runs.groupby(["scenario", "method"]).seed.nunique().unique().tolist()
        ),
        "nan_primary_metrics": int(
            runs[list(PRIMARY_METRICS)].isna().sum().sum()
        ),
    }
    (args.out / f"qa{suffix}.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment": "TNSM variable-overhead trace-driven queue benchmark",
        "smoke": args.smoke,
        "methods": list(METHODS),
        "scenarios": list(SCENARIOS),
        "seeds": seeds,
        "seed_base": SEED_BASE,
        "horizon": horizon,
        "burn_in": packet.BURN_IN,
        "bundle_bytes_accounting": BUNDLE_BYTES,
        "bundle_bytes_status": "common accounting assumption, not wire capture",
        "adapter_boundary": {
            "ttint": "deterministic age-threshold adapter, not native TT-INT",
            "periodic": "fixed update-timing adapter, not native AIDITA",
        },
        "source_script_sha256": sha256(Path(__file__)),
        "packet_emulator_sha256": sha256(
            ROOT / "experiments" / "run_trace_packet_emulator.py"
        ),
    }
    (args.out / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(args.out, runs, summary, pareto, args.smoke)
    print(json.dumps(qa), flush=True)
    return 0 if qa["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

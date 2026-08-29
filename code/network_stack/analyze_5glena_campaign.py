"""Aggregate real 5G-LENA outputs with paired CIs and Holm correction."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PROJECT = Path(__file__).resolve().parents[2]
METRICS = {
    "deadline_miss_rate": "lower",
    "task_goodput_per_s": "higher",
    "mean_decision_regret": "lower",
}
BASELINES = (
    "delivery_voi",
    "episync",
    "voi",
    "fixed",
    "rr",
    "aoi",
    "uncertainty",
    "efe",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=(
            "dev",
            "dev_shift",
            "dev_shift_long",
            "pilot",
            "pilot_v2",
            "joint_dev",
            "joint_dev_v1",
            "joint_pilot",
            "final",
        ),
        default="pilot",
    )
    return parser.parse_args()


def paired_test(epi: pd.Series, baseline: pd.Series) -> tuple[float, float, float, float]:
    joined = pd.concat([epi.rename("epi"), baseline.rename("base")], axis=1).dropna()
    delta = joined["epi"] - joined["base"]
    n = len(delta)
    mean = float(delta.mean()) if n else math.nan
    if n < 2:
        return mean, math.nan, math.nan, math.nan
    sem = float(stats.sem(delta))
    half_width = float(stats.t.ppf(0.975, n - 1) * sem) if sem > 0 else 0.0
    if sem == 0:
        p_value = 1.0 if mean == 0 else 0.0
    else:
        p_value = float(stats.ttest_rel(joined["epi"], joined["base"]).pvalue)
    return mean, mean - half_width, mean + half_width, p_value


def holm_adjust(p_values: pd.Series) -> pd.Series:
    valid = p_values.dropna().sort_values()
    adjusted: dict[int, float] = {}
    running = 0.0
    m = len(valid)
    for rank, (index, value) in enumerate(valid.items()):
        candidate = min(1.0, (m - rank) * float(value))
        running = max(running, candidate)
        adjusted[index] = running
    return pd.Series(adjusted).reindex(p_values.index)


def main() -> int:
    args = parse_args()
    run_dir = PROJECT / "baseline_runs" / "5glena_closed_loop" / args.phase
    files = sorted(run_dir.glob("summary_*.csv"))
    if not files:
        raise SystemExit(f"No summary CSV files under {run_dir}")
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    key = ["method", "workload", "query_budget"]
    aggregate = (
        frame.groupby(key, as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            deadline_miss_rate_mean=("deadline_miss_rate", "mean"),
            deadline_miss_rate_sd=("deadline_miss_rate", "std"),
            task_goodput_mean=("task_goodput_per_s", "mean"),
            task_goodput_sd=("task_goodput_per_s", "std"),
            decision_regret_mean=("mean_decision_regret", "mean"),
            decision_regret_sd=("mean_decision_regret", "std"),
            report_rtt_p95_mean=("p95_report_rtt_ms", "mean"),
            task_delay_p95_mean=("p95_task_delay_ms", "mean"),
            flow_loss_rate_mean=("flow_loss_rate", "mean"),
            control_bytes_mean=("control_tx_bytes", "mean"),
        )
        .sort_values(key)
    )
    aggregate.to_csv(run_dir / "aggregate_methods.csv", index=False)

    comparisons: list[dict[str, object]] = []
    indexed = frame.set_index(["workload", "query_budget", "method", "seed"]).sort_index()
    target_method = "episync_joint" if args.phase.startswith("joint_") else "episync"
    families = frame[["workload", "query_budget"]].drop_duplicates().itertuples(index=False)
    for workload, budget in families:
        for metric, direction in METRICS.items():
            try:
                epi = indexed.loc[(workload, budget, target_method)][metric]
            except KeyError:
                continue
            for baseline in BASELINES:
                try:
                    other = indexed.loc[(workload, budget, baseline)][metric]
                except KeyError:
                    continue
                delta, ci_low, ci_high, p_value = paired_test(epi, other)
                favorable = (
                    ci_high < 0 if direction == "lower" else ci_low > 0
                )
                comparisons.append(
                    {
                        "workload": workload,
                        "query_budget": budget,
                        "metric": metric,
                        "target_method": target_method,
                        "baseline": baseline,
                        "paired_seeds": len(epi.index.intersection(other.index)),
                        "target_minus_baseline": delta,
                        "episync_minus_baseline": delta,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "p_value": p_value,
                        "direction": direction,
                        "ci_favorable": favorable,
                    }
                )
    comparison_frame = pd.DataFrame(comparisons)
    if not comparison_frame.empty:
        comparison_frame["holm_p"] = comparison_frame.groupby(
            ["workload", "query_budget", "metric"], group_keys=False
        )["p_value"].apply(holm_adjust)
        comparison_frame["holm_significant_favorable"] = (
            comparison_frame["ci_favorable"] & (comparison_frame["holm_p"] < 0.05)
        )
    comparison_frame.to_csv(run_dir / "paired_comparisons.csv", index=False)

    expected_seeds = {
        "dev": 1,
        "dev_shift": 1,
        "dev_shift_long": 1,
        "pilot": 5,
        "pilot_v2": 5,
        "joint_dev": 3,
        "joint_dev_v1": 3,
        "joint_pilot": 5,
        "final": 20,
    }[args.phase]
    complete_cells = bool((aggregate["seeds"] == expected_seeds).all())
    report = [
        f"# 5G-LENA {args.phase} analysis",
        "",
        f"- Real summary files: {len(files)}",
        f"- Expected paired seeds per method/workload/budget: {expected_seeds}",
        f"- Complete cells: {'PASS' if complete_cells else 'FAIL'}",
        "- Inference: two-sided paired t intervals; Holm correction within each "
        "workload/budget/metric family.",
        "- Interpretation gate: this output validates integrity and effect direction "
        "only; it is not a final SOTA claim.",
        "",
        "See `aggregate_methods.csv` and `paired_comparisons.csv` for auditable numbers.",
    ]
    (run_dir / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0 if complete_cells else 1


if __name__ == "__main__":
    raise SystemExit(main())

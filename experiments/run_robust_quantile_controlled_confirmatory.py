"""Locked controlled-loop integration for EpiSync-Q confirmatory gates C7/C8."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from pilot_active_sync import Config, simulate_run


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "robust_quantile_gate_confirmatory"
METHODS = ("episync_voi", "episync_egate", "episync_qgate")
SCENARIOS = ("stationary", "shift")
BUDGETS = (2, 3, 4)
SEEDS = 30
SEED_BASE = 31_000_000
NONINFERIORITY_MARGIN = 0.005


def run_one(item: tuple[str, int, int, str]) -> dict[str, Any]:
    scenario, budget, replicate, method = item
    scenario_index = SCENARIOS.index(scenario)
    seed = SEED_BASE + scenario_index * 100_000 + replicate
    cfg = Config(
        seeds=SEEDS,
        budgets=BUDGETS,
        scenarios=SCENARIOS,
    )
    row = simulate_run(cfg, method, budget, scenario, seed)
    row["replicate"] = replicate
    return row


def paired_interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean, mean
    standard_error = float(stats.sem(values))
    radius = float(stats.t.ppf(0.975, len(values) - 1) * standard_error)
    return mean, mean - radius, mean + radius


def run_campaign() -> pd.DataFrame:
    items = [
        (scenario, budget, replicate, method)
        for scenario in SCENARIOS
        for budget in BUDGETS
        for replicate in range(SEEDS)
        for method in METHODS
    ]
    workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    print(f"running {len(items)} deterministic trajectories on {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(run_one, items, chunksize=3))
    return pd.DataFrame(rows)


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            cell = runs[
                (runs.scenario == scenario) & (runs.budget == budget)
            ]
            pivot = cell.pivot(
                index="seed", columns="method", values="decision_regret"
            )
            for comparator in ("episync_voi", "episync_egate"):
                difference = (
                    pivot["episync_qgate"] - pivot[comparator]
                ).to_numpy()
                mean, low, high = paired_interval(difference)
                rows.append(
                    {
                        "scenario": scenario,
                        "budget": budget,
                        "comparison": f"episync_qgate-minus-{comparator}",
                        "paired_seeds": len(difference),
                        "mean_difference": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    return pd.DataFrame(rows)


def update_decision(
    runs: pd.DataFrame, comparison: pd.DataFrame
) -> dict[str, Any]:
    decision_path = OUT / "gate_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    expected_rows = len(SCENARIOS) * len(BUDGETS) * SEEDS * len(METHODS)
    unique = not runs.duplicated(
        ["scenario", "budget", "method", "seed"]
    ).any()
    stationary = comparison[
        (comparison.scenario == "stationary")
        & (comparison.comparison == "episync_qgate-minus-episync_voi")
    ]
    c7_pass = bool(
        len(runs) == expected_rows
        and unique
        and (stationary.ci95_high <= NONINFERIORITY_MARGIN).all()
    )
    qualifying: list[int] = []
    shift = comparison[comparison.scenario == "shift"]
    for budget in BUDGETS:
        q_minus_voi = shift[
            (shift.budget == budget)
            & (shift.comparison == "episync_qgate-minus-episync_voi")
        ].iloc[0]
        q_minus_e = shift[
            (shift.budget == budget)
            & (shift.comparison == "episync_qgate-minus-episync_egate")
        ].iloc[0]
        if (
            q_minus_voi.ci95_high < 0.0
            and q_minus_e.ci95_high <= NONINFERIORITY_MARGIN
        ):
            qualifying.append(int(budget))
    decision["C7_stationary_control_safety"] = {
        "pass": c7_pass,
        "margin": NONINFERIORITY_MARGIN,
        "passing_budgets": int(
            (stationary.ci95_high <= NONINFERIORITY_MARGIN).sum()
        ),
        "required_budgets": len(BUDGETS),
        "integrity_rows": int(len(runs)),
        "expected_rows": expected_rows,
        "unique_keys": unique,
    }
    decision["C8_shifted_control_value"] = {
        "pass": len(qualifying) >= 2,
        "qualifying_budgets": qualifying,
        "required_budgets": 2,
        "noninferiority_margin_vs_episync_e": NONINFERIORITY_MARGIN,
    }
    all_pass = all(item["pass"] for item in decision.values())
    decision["promotion"] = {
        "pass": all_pass,
        "status": "promoted" if all_pass else "not_promoted",
    }
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


def write_report(
    runs: pd.DataFrame,
    comparison: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    gate_rows = runs[runs.method.isin(("episync_egate", "episync_qgate"))]
    gate_summary = (
        gate_rows.groupby(["scenario", "budget", "method"], as_index=False)
        .agg(
            regret=("decision_regret", "mean"),
            q_false_alarm=("q_gate_false_alarm", "mean"),
            q_detection_delay=(
                "q_gate_detection_delay",
                lambda values: float(
                    np.median(np.asarray(values)[np.asarray(values) >= 0])
                )
                if np.any(np.asarray(values) >= 0)
                else np.nan,
            ),
            e_false_alarm=("e_gate_false_alarm", "mean"),
            e_detection_delay=(
                "e_gate_detection_delay",
                lambda values: float(
                    np.median(np.asarray(values)[np.asarray(values) >= 0])
                )
                if np.any(np.asarray(values) >= 0)
                else np.nan,
            ),
        )
    )
    lines = [
        "# EpiSync-Q controlled confirmatory report",
        "",
        f"Promotion decision: **{'PASS' if decision['promotion']['pass'] else 'FAIL'}**",
        "",
        "## Locked decisions",
        "",
        "```json",
        json.dumps(decision, indent=2),
        "```",
        "",
        "## Paired regret differences",
        "",
        comparison.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Gate diagnostics",
        "",
        gate_summary.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "CONTROLLED_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    runs = run_campaign()
    comparison = comparisons(runs)
    runs.to_csv(OUT / "controlled_runs.csv", index=False)
    comparison.to_csv(OUT / "controlled_comparisons.csv", index=False)
    decision = update_decision(runs, comparison)
    write_report(runs, comparison, decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

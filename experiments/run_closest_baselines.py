"""Paired final evaluation of top-m KG and NOMS-style Quantile+KL."""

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

from pilot_active_sync import Config, simulate_run


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "closest_baselines"
METHODS = ("episync_voi", "topm_kg", "episync_egate", "qkl_gate")
SCENARIOS = ("stationary", "shift")
BUDGETS = (2, 3, 4)
SEEDS = tuple(range(9_200_000, 9_200_020))


def worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    scenario, budget, seed, method = task
    cfg = Config(horizon=1800, burn_in=200, budgets=BUDGETS)
    return simulate_run(cfg, method, budget, scenario, seed)


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget, method), group in runs.groupby(
        ["scenario", "budget", "method"]
    ):
        for metric in (
            "decision_regret",
            "post_shift_regret",
            "exact_action_agreement",
        ):
            mean, low, high = mean_ci(group[metric].to_numpy(float))
            rows.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "method": method,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": group.seed.nunique(),
                }
            )
    return pd.DataFrame(rows)


def paired(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        pivot = group.pivot(index="seed", columns="method", values="decision_regret")
        for method in ("topm_kg", "qkl_gate"):
            difference = (pivot[method] - pivot["episync_egate"]).to_numpy()
            mean, low, high = mean_ci(difference)
            rows.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "comparison": f"{method}-minus-episync_egate",
                    "paired_seeds": len(difference),
                    "mean_difference": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_two_sided": float(
                        stats.ttest_rel(pivot[method], pivot["episync_egate"]).pvalue
                    ),
                }
            )
    return pd.DataFrame(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [
        (scenario, budget, seed, method)
        for scenario in SCENARIOS
        for budget in BUDGETS
        for seed in SEEDS
        for method in METHODS
    ]
    workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, tasks, chunksize=2))
    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    tests = paired(runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    tests.to_csv(OUT / "paired_tests.csv", index=False)

    kg = runs.pivot_table(
        index=["scenario", "budget", "seed"],
        columns="method",
        values="decision_regret",
    )
    kg_max_error = float(np.max(np.abs(kg.topm_kg - kg.episync_voi)))
    gate = runs[runs.method == "qkl_gate"]
    diagnostics = (
        gate.groupby(["scenario", "budget"], as_index=False)
        .agg(
            alarm_rate=("qkl_alarm_slot", lambda x: float(np.mean(x >= 0))),
            false_alarm_rate=("qkl_false_alarm", "mean"),
            median_detection_delay=(
                "qkl_detection_delay",
                lambda x: float(np.median(x[x >= 0])) if np.any(x >= 0) else np.nan,
            ),
            mean_last_kl=("qkl_last_kl", "mean"),
            mean_last_coverage=("qkl_last_coverage", "mean"),
        )
    )
    diagnostics.to_csv(OUT / "qkl_diagnostics.csv", index=False)
    (OUT / "REPORT.md").write_text(
        "# Closest-baseline evaluation\n\n"
        f"Maximum paired top-m KG / closed-form trajectory error: {kg_max_error:.3g}.\n\n"
        "## Quantile+KL diagnostics\n\n"
        + diagnostics.to_markdown(index=False, floatfmt=".6f")
        + "\n\n## Paired tests\n\n"
        + tests.to_markdown(index=False, floatfmt=".6f")
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "protocol": "same task, observations, budgets, horizons, and paired seeds",
        "methods": list(METHODS),
        "seeds": [SEEDS[0], SEEDS[-1]],
        "qkl_adapter": {
            "kl_threshold": 7.5,
            "coverage_threshold": 0.75,
            "inspection_period_slots": 60,
            "response": "one max-uncertainty query from the next slot",
        },
        "topm_kg_max_paired_error": kg_max_error,
        "source_sha256": digest(Path(__file__).with_name("pilot_active_sync.py")),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(diagnostics.to_string(index=False))
    print(f"top-m KG max paired error={kg_max_error:.3g}")


if __name__ == "__main__":
    main()

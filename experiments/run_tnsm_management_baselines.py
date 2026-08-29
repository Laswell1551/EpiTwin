"""Paired TNSM management-baseline study for EpiTwin.

The experiment reuses the locked controlled world-model task.  TNSM methods
whose native action spaces differ are represented only by explicitly named
common-task adapters; no native-system reproduction claim is made.
"""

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

from pilot_active_sync import Config, simulate_run


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "tnsm_management_baselines"
METHODS = (
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "episync_voi",
    "periodic_refresh",
    "episync_adaptive",
    "qkl_gate",
    "episync_egate",
)
SCENARIOS = ("stationary", "shift")
BUDGETS = (2, 3, 4)
METRICS = (
    "decision_regret",
    "post_shift_regret",
    "state_mse",
    "score_mse",
    "exact_action_agreement",
    "adaptive_gate_fraction",
)
TARGET = "episync_egate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--seeds",
        type=int,
        help="paired seeds per cell (default: 2 with --smoke, otherwise 20)",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = 2 if args.smoke else 20
    return args


def worker(task: tuple[str, int, int, str, bool]) -> dict[str, Any]:
    scenario, budget, seed, method, smoke = task
    cfg = Config(
        horizon=500 if smoke else 1800,
        burn_in=80 if smoke else 200,
        budgets=BUDGETS,
    )
    return simulate_run(cfg, method, budget, scenario, seed)


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget, method), group in runs.groupby(
        ["scenario", "budget", "method"], sort=True
    ):
        for metric in METRICS:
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
                    "seeds": int(group.seed.nunique()),
                }
            )
    return pd.DataFrame(rows)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        for metric in ("decision_regret", "post_shift_regret"):
            pivot = group.pivot(index="seed", columns="method", values=metric)
            for baseline in METHODS:
                if baseline == TARGET:
                    continue
                diff = (pivot[baseline] - pivot[TARGET]).to_numpy(float)
                mean, low, high = mean_ci(diff)
                rows.append(
                    {
                        "scenario": scenario,
                        "budget": budget,
                        "metric": metric,
                        "baseline": baseline,
                        "target": TARGET,
                        "baseline_minus_target": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_two_sided": float(
                            stats.ttest_rel(pivot[baseline], pivot[TARGET]).pvalue
                        ),
                        "paired_seeds": len(diff),
                    }
                )
    adjusted = holm_adjust([row["p_two_sided"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_holm_all"] = value
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    args = parse_args()
    if args.seeds < 2:
        raise ValueError("at least two paired seeds are required")
    args.out.mkdir(parents=True, exist_ok=True)
    seed_base = 12_400_000 if not args.smoke else 12_300_000
    seeds = tuple(range(seed_base, seed_base + args.seeds))
    tasks = [
        (scenario, budget, seed, method, args.smoke)
        for scenario in SCENARIOS
        for budget in BUDGETS
        for seed in seeds
        for method in METHODS
    ]
    workers = args.workers or min(8, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(worker, tasks, chunksize=2))
    runs = pd.DataFrame(records)
    summary = summarize(runs)
    tests = paired_tests(runs)
    suffix = "_smoke" if args.smoke else ""
    runs_path = args.out / f"runs{suffix}.csv"
    summary_path = args.out / f"summary{suffix}.csv"
    tests_path = args.out / f"paired_tests{suffix}.csv"
    runs.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)
    tests.to_csv(tests_path, index=False)

    expected = len(SCENARIOS) * len(BUDGETS) * len(seeds) * len(METHODS)
    seed_counts = runs.groupby(["scenario", "budget", "method"]).seed.nunique()
    qa = {
        "status": "pass",
        "smoke": args.smoke,
        "rows": int(len(runs)),
        "expected_rows": expected,
        "cells": int(len(seed_counts)),
        "seeds_per_cell": sorted(seed_counts.unique().tolist()),
        "nan_primary_metrics": int(
            runs[["decision_regret", "post_shift_regret"]].isna().sum().sum()
        ),
        "methods": list(METHODS),
        "errors": [],
    }
    if len(runs) != expected:
        qa["status"] = "fail"
        qa["errors"].append("row-count mismatch")
    if qa["seeds_per_cell"] != [len(seeds)]:
        qa["status"] = "fail"
        qa["errors"].append("incomplete paired cells")
    if qa["nan_primary_metrics"]:
        qa["status"] = "fail"
        qa["errors"].append("NaN primary metric")
    (args.out / f"qa{suffix}.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    manifest = {
        "purpose": "TNSM-oriented paired common-task management baseline study",
        "adapter_boundaries": {
            "periodic_refresh": (
                "AIDITA-style update-timing adapter: every 60 slots after the "
                "calibration prefix, reserve one max-uncertainty query; this is "
                "not a reproduction of AIDITA model training or O-RAN testbed"
            ),
            "qkl_gate": "existing common-task Quantile+KL risk-gate adapter",
            "episync_adaptive": "one-step innovation trigger",
        },
        "scenarios": list(SCENARIOS),
        "budgets": list(BUDGETS),
        "seeds": [seeds[0], seeds[-1]],
        "workers": workers,
        "source_sha256": {
            "runner": sha256(Path(__file__)),
            "simulator": sha256(Path(__file__).with_name("pilot_active_sync.py")),
        },
    }
    (args.out / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    focus = summary[
        (summary.metric == "decision_regret")
        & (summary.budget == 3)
    ][["scenario", "method", "mean", "ci95_low", "ci95_high"]]
    report = (
        "# TNSM management-baseline experiment\n\n"
        "All methods share the same observations, budgets, actions, paired "
        "seeds, and world-model equations. Cross-task journal methods are "
        "explicit common-task adapters.\n\n"
        "## Budget-3 decision regret\n\n"
        + focus.to_markdown(index=False, floatfmt=".6f")
        + "\n\n## QA\n\n```json\n"
        + json.dumps(qa, indent=2)
        + "\n```\n"
    )
    (args.out / f"REPORT{suffix}.md").write_text(report, encoding="utf-8")
    print(focus.to_string(index=False))
    print(json.dumps(qa, indent=2))
    return 0 if qa["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
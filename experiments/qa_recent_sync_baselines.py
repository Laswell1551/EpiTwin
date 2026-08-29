"""Integrity checks for the TMC-2025 and SAC common-task extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "recent_sync_baselines"
METHODS = {"tmc2025_topk", "sac_common_task", "episync"}
SCENARIOS = {"stationary", "shift"}
BUDGETS = {1, 2, 3, 4}


def main() -> None:
    errors: list[str] = []
    required = [
        OUTPUT / "runs.csv",
        OUTPUT / "summary.csv",
        OUTPUT / "paired_tests.csv",
        OUTPUT / "manifest.json",
        OUTPUT / "sac_policy.pt",
        OUTPUT / "training_history.csv",
    ]
    for path in required:
        if not path.exists():
            errors.append(f"missing {path.name}")
    if errors:
        report = {"status": "fail", "errors": errors}
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    runs = pd.read_csv(OUTPUT / "runs.csv")
    summary = pd.read_csv(OUTPUT / "summary.csv")
    tests = pd.read_csv(OUTPUT / "paired_tests.csv")
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    if set(runs.method) != METHODS:
        errors.append(f"method set mismatch: {set(runs.method)}")
    if set(runs.scenario) != SCENARIOS:
        errors.append(f"scenario set mismatch: {set(runs.scenario)}")
    if set(runs.budget.astype(int)) != BUDGETS:
        errors.append(f"budget set mismatch: {set(runs.budget)}")
    groups = runs.groupby(["scenario", "budget", "method"])["seed"].nunique()
    if len(groups) != 24 or not (groups == 20).all():
        errors.append("not every scenario/budget/method cell has 20 distinct seeds")
    if len(runs) != 480:
        errors.append(f"expected 480 run rows, found {len(runs)}")
    numeric = runs.select_dtypes(include=[np.number]).to_numpy()
    if not np.isfinite(numeric).all():
        errors.append("runs contain non-finite numeric values")
    if len(summary) != 24 or set(summary.seeds.astype(int)) != {20}:
        errors.append("summary does not contain 24 complete twenty-seed cells")
    if len(tests) != 16 or set(tests.paired_seeds.astype(int)) != {20}:
        errors.append("paired tests do not contain 16 complete twenty-seed cells")

    # Eq. (10)'s triangular award is strictly monotonic in nonnegative age,
    # hence the fixed-cardinality TMC special case must match Top-K AoI order.
    rng = np.random.default_rng(991)
    for _ in range(100):
        ages = rng.permutation(np.arange(12))
        award = ages * (ages + 1) / 2
        if not np.array_equal(np.argsort(ages)[-4:], np.argsort(award)[-4:]):
            errors.append("TMC triangular award is not order-equivalent to age")
            break

    checkpoint = torch.load(OUTPUT / "sac_policy.pt", map_location="cpu", weights_only=True)
    if not all(torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
        errors.append("SAC checkpoint contains non-finite parameters")
    training_seed = int(manifest["sac_baseline"]["training_seed"])
    if training_seed in set(runs.seed.astype(int)):
        errors.append("SAC training seed overlaps an evaluation seed")
    if manifest["tmc_baseline"]["label"] != "exact Algorithm-1 special case":
        errors.append("TMC provenance label changed")
    if "not native" not in manifest["sac_baseline"]["label"]:
        errors.append("SAC adaptation boundary is missing")

    report = {
        "status": "pass" if not errors else "fail",
        "run_rows": len(runs),
        "complete_cells": int(len(groups)),
        "seeds_per_cell": sorted(groups.unique().tolist()),
        "paired_test_rows": len(tests),
        "tmc_topk_equivalence_trials": 100,
        "errors": errors,
    }
    (OUTPUT / "qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

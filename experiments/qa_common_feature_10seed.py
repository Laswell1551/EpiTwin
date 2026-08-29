"""Integrity QA for the locked ten-seed common-feature extension."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (8789, 17195, 25601, 34007, 42413, 50819, 59225, 67631, 76037, 84443)
BUDGETS = {0, 1, 2, 3, 4, 6, 8, 12}
SCENARIOS = {"overall", "stationary", "shift"}
WEIGHTS = np.asarray([1.0, 0.75, 1.3])
METHODS = {
    "EpiSync-feature": ("baseline_runs/episync_feature", "seed{}"),
    "AACO-kNN-L4": ("baseline_runs/aaco_worldsync", "aaco_seed{}"),
    "SEFA-C1": ("baseline_runs/sefa_worldsync", "c1_seed{}"),
    "SEFA-C9": ("baseline_runs/sefa_worldsync", "c9_seed{}"),
    "XAI-Rank-GxI": ("baseline_runs/xai_rank_worldsync", "gxi_seed{}"),
}
RUNNERS = (
    ROOT / "adapters" / "run_episync_feature_experiment.py",
    ROOT / "adapters" / "run_aaco_worldsync_experiment.py",
    ROOT / "adapters" / "run_sefa_experiment.py",
    ROOT / "adapters" / "run_xairank_gxi_experiment.py",
)


def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location(f"qa_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    errors: list[str] = []
    checked_runs = 0
    for method, (parent, template) in METHODS.items():
        for seed in SEEDS:
            run_dir = ROOT / parent / template.format(seed)
            curve_path = run_dir / "test_acquisition_curve.csv"
            config_path = run_dir / "run_config.json"
            stderr_path = run_dir / "stderr.log"
            if not curve_path.exists() or not config_path.exists():
                errors.append(f"{method}/{seed}: missing curve or config")
                continue
            checked_runs += 1
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if int(config.get("seed", -1)) != seed:
                errors.append(f"{method}/{seed}: config seed mismatch")
            if int(config.get("evaluation_rows", -1)) != 256:
                errors.append(f"{method}/{seed}: evaluation_rows != 256")
            weights = np.asarray(config.get("decision_utility_score_weights", []))
            if weights.shape != WEIGHTS.shape or not np.allclose(weights, WEIGHTS):
                errors.append(f"{method}/{seed}: decision weights mismatch")
            curve = pd.read_csv(curve_path)
            if len(curve) != 24:
                errors.append(f"{method}/{seed}: curve has {len(curve)} rows")
            if set(curve.get("scenario", [])) != SCENARIOS:
                errors.append(f"{method}/{seed}: scenario set mismatch")
            if set(curve.get("acquired_features", []).astype(int)) != BUDGETS:
                errors.append(f"{method}/{seed}: feature-budget set mismatch")
            cells = curve.groupby(["scenario", "acquired_features"]).size()
            if len(cells) != 24 or not (cells == 1).all():
                errors.append(f"{method}/{seed}: scenario/budget cells not unique")
            numeric = curve.select_dtypes(include=[np.number]).to_numpy()
            if not np.isfinite(numeric).all():
                errors.append(f"{method}/{seed}: non-finite curve value")
            if not stderr_path.exists():
                errors.append(f"{method}/{seed}: missing stderr log")
            elif stderr_path.stat().st_size:
                errors.append(f"{method}/{seed}: nonempty stderr log")

    raw = np.load(ROOT / "data" / "worldsync_feature_v1.npz")
    scenario_test = raw["scenario_test"]
    modules = [load_runner(path) for path in RUNNERS]
    for seed in SEEDS:
        subsets = [
            module.stratified_indices(scenario_test, 256, seed + 202)
            for module in modules
        ]
        if not all(np.array_equal(subsets[0], subset) for subset in subsets[1:]):
            errors.append(f"seed {seed}: evaluation-subset implementations diverge")
        if len(subsets[0]) != 256 or len(np.unique(subsets[0])) != 256:
            errors.append(f"seed {seed}: evaluation subset is not 256 unique rows")

    output = ROOT / "baseline_runs" / "common_feature_comparison"
    byte_runs_path = output / "byte_matched_runs.csv"
    byte_tests_path = output / "byte_matched_paired_tests.csv"
    if not byte_runs_path.exists() or not byte_tests_path.exists():
        errors.append("byte-matched analysis outputs are missing")
    else:
        byte_runs = pd.read_csv(byte_runs_path)
        byte_tests = pd.read_csv(byte_tests_path)
        if set(byte_runs["target_bytes"]) != {128.0, 256.0, 320.0}:
            errors.append("byte targets differ from the pre-registration")
        expected_byte_rows = len(METHODS) * len(SEEDS) * len(SCENARIOS) * 3
        if len(byte_runs) != expected_byte_rows:
            errors.append(
                f"byte-matched run rows {len(byte_runs)} != {expected_byte_rows}"
            )
        if set(byte_tests["paired_seeds"]) != {10}:
            errors.append("byte-matched paired tests do not all use ten seeds")
        if not np.isfinite(
            byte_runs.select_dtypes(include=[np.number]).to_numpy()
        ).all():
            errors.append("byte-matched run output contains non-finite values")

    report = {
        "status": "pass" if not errors else "fail",
        "checked_runs": checked_runs,
        "expected_runs": len(METHODS) * len(SEEDS),
        "paired_seed_count": len(SEEDS),
        "evaluation_rows_per_run": 256,
        "errors": errors,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "qa_10seed.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

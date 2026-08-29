"""Fresh-seed extension of the equal-budget EpiTwin baseline family.

Every method uses the same WorldSync task, entity-bundle action space, hard
per-slot budget, and paired seed family as the locked TNSM management study.
Cross-paper methods are explicitly common-task adapters, not native system
reproductions. No policy is trained on evaluation seeds.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import scipy
import torch

from pilot_active_sync import Config, choose_queries, simulate_run
from run_sac_tmc_common_task import Actor, evaluate_run


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "recent_main_baselines"
BASE_RESULTS = ROOT / "results" / "tnsm_management_baselines"
POLICY_PATH = ROOT / "results" / "recent_sync_baselines" / "sac_policy.pt"
NEW_METHODS = (
    "aif_efe_proxy",
    "decision_flip",
    "go_ra_marginal",
    "sac_common_task",
)
TARGET = "episync_egate"
EVAL_METHODS = NEW_METHODS + (TARGET,)
SCENARIOS = ("stationary", "shift")
BUDGETS = (2, 3, 4)
COMMON_METRICS = (
    "decision_regret",
    "post_shift_regret",
    "state_mse",
    "score_mse",
    "exact_action_agreement",
)
TEST_METRICS = ("decision_regret", "post_shift_regret")
_ACTOR: Actor | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--postprocess-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_actor() -> Actor:
    global _ACTOR
    if _ACTOR is None:
        torch.set_num_threads(1)
        checkpoint = torch.load(POLICY_PATH, map_location="cpu", weights_only=False)
        _ACTOR = Actor(
            int(checkpoint["state_dim"]),
            int(checkpoint["actions"]),
            int(checkpoint["hidden"]),
        )
        _ACTOR.load_state_dict(checkpoint["state_dict"])
        _ACTOR.eval()
    return _ACTOR


def worker(task: tuple[str, int, int, str, bool]) -> dict[str, Any]:
    scenario, budget, seed, method, smoke = task
    cfg = Config(
        horizon=400 if smoke else 1800,
        burn_in=80 if smoke else 200,
        budgets=BUDGETS,
    )
    if method == "sac_common_task":
        return evaluate_run(cfg, method, budget, scenario, seed, load_actor())
    return simulate_run(cfg, method, budget, scenario, seed)


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget, method), group in runs.groupby(
        ["scenario", "budget", "method"], sort=True
    ):
        for metric in COMMON_METRICS:
            mean, low, high = mean_ci(group[metric].to_numpy(float))
            rows.append(
                {
                    "scenario": scenario,
                    "budget": int(budget),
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


def paired_tests(runs: pd.DataFrame, methods: tuple[str, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        for metric in TEST_METRICS:
            pivot = group.pivot(index="seed", columns="method", values=metric)
            for baseline in methods:
                if baseline == TARGET:
                    continue
                diff = (pivot[baseline] - pivot[TARGET]).to_numpy(float)
                mean, low, high = mean_ci(diff)
                rows.append(
                    {
                        "scenario": scenario,
                        "budget": int(budget),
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
    for row, value in zip(
        rows, holm_adjust([float(row["p_two_sided"]) for row in rows])
    ):
        row["p_holm_all"] = value
    return pd.DataFrame(rows)


def adapter_invariants() -> dict[str, Any]:
    rng = np.random.default_rng(20260728)
    entities = 12
    mean = rng.normal(size=(entities, 3))
    var = rng.uniform(0.05, 0.4, size=(entities, 3))
    ages = np.arange(entities, dtype=int) % 5
    true_a = rng.normal(size=(entities, 3))
    true_b = rng.normal(size=(entities, 3)) * 100.0
    noise_a = rng.normal(size=(entities, 3))
    noise_b = rng.normal(size=(entities, 3)) * 50.0
    obs_var = np.asarray([0.05, 0.04, 0.03])
    weights = np.asarray([1.0, 0.75, 1.3])
    priority = np.arange(entities, dtype=float)

    def select(method: str, budget: int, truth: np.ndarray, noise: np.ndarray) -> np.ndarray:
        _, _, queried, _ = choose_queries(
            method,
            budget,
            mean.copy(),
            var.copy(),
            ages.copy(),
            0,
            truth.copy(),
            noise.copy(),
            priority.copy(),
            obs_var,
            weights,
            3,
        )
        return queried

    go_a = select("go_ra_marginal", 3, true_a, noise_a)
    go_b = select("go_ra_marginal", 3, true_b, noise_b)
    go_one = select("go_ra_marginal", 1, true_a, noise_a)
    voi_one = select("episync_voi", 1, true_a, noise_a)
    return {
        "go_ra_query_set_ignores_current_unseen_reports": bool(
            np.array_equal(go_a, go_b)
        ),
        "go_ra_budget_one_matches_one_item_marginal_voi": bool(
            np.array_equal(go_one, voi_one)
        ),
        "go_ra_unique_queries": bool(len(np.unique(go_a)) == len(go_a)),
        "go_ra_example_order": go_a.tolist(),
    }


def cross_runner_identity() -> dict[str, Any]:
    cfg = Config(horizon=80, burn_in=10, budgets=(2,))
    actor = load_actor()
    pilot = simulate_run(cfg, "episync", 2, "shift", 20260729)
    sac_harness = evaluate_run(cfg, "episync", 2, "shift", 20260729, actor)
    errors = {
        metric: abs(float(pilot[metric]) - float(sac_harness[metric]))
        for metric in COMMON_METRICS
    }
    return {
        "metrics": errors,
        "max_abs_error": max(errors.values()),
        "pass": max(errors.values()) == 0.0,
    }


def main() -> int:
    args = parse_args()
    if args.seeds < 2:
        raise ValueError("at least two paired seeds are required")
    if not POLICY_PATH.exists():
        raise FileNotFoundError(POLICY_PATH)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    seed_base = 12_300_000 if args.smoke else 12_400_000
    seeds = tuple(range(seed_base, seed_base + args.seeds))
    workers = args.workers or min(8, max(1, (os.cpu_count() or 2) - 1))
    started = time.time()
    runs_path = args.out / f"runs{suffix}.csv"
    if args.postprocess_only:
        if not runs_path.exists():
            raise FileNotFoundError(runs_path)
        extension = pd.read_csv(runs_path)
    else:
        tasks = [
            (scenario, budget, seed, method, args.smoke)
            for scenario in SCENARIOS
            for budget in BUDGETS
            for seed in seeds
            for method in EVAL_METHODS
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(worker, tasks, chunksize=1))
        extension = pd.DataFrame(records)
        extension.to_csv(runs_path, index=False)
    summarize(extension).to_csv(args.out / f"summary{suffix}.csv", index=False)
    paired_tests(extension, EVAL_METHODS).to_csv(
        args.out / f"paired_tests{suffix}.csv", index=False
    )

    combined = extension.copy()
    target_replay_error = 0.0
    combined_methods = EVAL_METHODS
    if not args.smoke:
        base = pd.read_csv(BASE_RESULTS / "runs.csv")
        base = base[base.seed.isin(seeds)].copy()
        replay = extension[extension.method == TARGET]
        reference = base[base.method == TARGET]
        check = replay.merge(
            reference,
            on=["scenario", "budget", "seed", "method"],
            suffixes=("_new", "_ref"),
            validate="one_to_one",
        )
        target_replay_error = max(
            float(np.max(np.abs(check[f"{metric}_new"] - check[f"{metric}_ref"])))
            for metric in COMMON_METRICS
        )
        combined = pd.concat(
            [base, extension[extension.method != TARGET]],
            ignore_index=True,
            sort=False,
        )
        combined_methods = tuple(sorted(combined.method.unique()))
        combined.to_csv(args.out / "combined_runs.csv", index=False)
        summarize(combined).to_csv(args.out / "combined_summary.csv", index=False)
        paired_tests(combined, combined_methods).to_csv(
            args.out / "combined_paired_tests.csv", index=False
        )

    invariants = adapter_invariants()
    runner_identity = cross_runner_identity()
    expected_extension = (
        len(SCENARIOS) * len(BUDGETS) * len(seeds) * len(EVAL_METHODS)
    )
    key_cols = ["scenario", "budget", "seed", "method"]
    seed_counts = extension.groupby(["scenario", "budget", "method"]).seed.nunique()
    finite = np.isfinite(extension[list(COMMON_METRICS)].to_numpy(float)).all()
    errors: list[str] = []
    if len(extension) != expected_extension:
        errors.append("extension row-count mismatch")
    if extension.duplicated(key_cols).any():
        errors.append("duplicate extension primary key")
    if sorted(seed_counts.unique().tolist()) != [len(seeds)]:
        errors.append("incomplete paired extension cells")
    if not finite:
        errors.append("non-finite primary metric")
    if not all(bool(v) for k, v in invariants.items() if k != "go_ra_example_order"):
        errors.append("GO-RA invariant failure")
    if not runner_identity["pass"]:
        errors.append("SAC harness and pilot environment mismatch")
    if not args.smoke and target_replay_error > 1e-12:
        errors.append("target replay differs from locked main result")
    if not args.smoke:
        expected_combined = len(SCENARIOS) * len(BUDGETS) * len(seeds) * 13
        if len(combined) != expected_combined:
            errors.append("combined row-count mismatch")
        if combined.duplicated(key_cols).any():
            errors.append("duplicate combined primary key")

    qa = {
        "status": "pass" if not errors else "fail",
        "smoke": args.smoke,
        "extension_rows": int(len(extension)),
        "expected_extension_rows": expected_extension,
        "combined_rows": int(len(combined)),
        "methods": list(combined_methods),
        "seeds_per_cell": sorted(seed_counts.unique().tolist()),
        "target_replay_max_abs_error": target_replay_error,
        "adapter_invariants": invariants,
        "cross_runner_identity": runner_identity,
        "errors": errors,
    }
    (args.out / f"qa{suffix}.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    postprocess_elapsed = time.time() - started
    formal_elapsed = postprocess_elapsed
    formal_log = args.out / "formal_stdout.log"
    if args.postprocess_only and formal_log.exists():
        stat = formal_log.stat()
        formal_elapsed = max(0.0, stat.st_mtime - stat.st_ctime)
    data_paths = [
        args.out / f"runs{suffix}.csv",
        args.out / f"summary{suffix}.csv",
        args.out / f"paired_tests{suffix}.csv",
        args.out / f"qa{suffix}.json",
    ]
    if not args.smoke:
        data_paths.extend(
            [
                args.out / "combined_runs.csv",
                args.out / "combined_summary.csv",
                args.out / "combined_paired_tests.csv",
            ]
        )
    manifest = {
        "purpose": "Recent common-task extension of the equal-budget baseline family",
        "formal_run_elapsed_seconds": formal_elapsed,
        "postprocess_elapsed_seconds": postprocess_elapsed if args.postprocess_only else 0.0,
        "scenarios": list(SCENARIOS),
        "budgets": list(BUDGETS),
        "seed_range": [seeds[0], seeds[-1]],
        "workers": workers,
        "postprocess_only": args.postprocess_only,
        "adapter_boundaries": {
            "go_ra_marginal": (
                "TWC 2024 small-payload expected marginal information-utility "
                "knapsack; equal unit costs reduce to one slot-start top-B order"
            ),
            "aif_efe_proxy": (
                "common-task equal-weight pragmatic/epistemic EFE proxy, not "
                "the native ActiveDT system"
            ),
            "decision_flip": (
                "SenseCFN-inspired objective-level decision-change probability; "
                "no source-side current deviation"
            ),
            "sac_common_task": (
                "frozen TVT 2025 mechanism adaptation; native semantic, power, "
                "and compute actions omitted; no evaluation-time training"
            ),
        },
        "sources": {
            "go_ra": "10.1109/TWC.2024.3432918",
            "sac": "10.1109/TVT.2025.3548844",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
        "data_sha256": {p.name: sha256(p) for p in data_paths},
        "sha256": {
            "runner": sha256(Path(__file__)),
            "simulator": sha256(Path(__file__).with_name("pilot_active_sync.py")),
            "sac_harness": sha256(Path(__file__).with_name("run_sac_tmc_common_task.py")),
            "sac_policy": sha256(POLICY_PATH),
            "locked_base_runs": sha256(BASE_RESULTS / "runs.csv"),
        },
    }
    (args.out / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(qa, indent=2))
    return 0 if qa["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
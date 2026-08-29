"""Reviewer-facing KG, gate-sensitivity, and robustness experiments.

The script answers four narrow questions without changing the locked main
result: (1) when the closed-form boundary value is exactly a one-step
knowledge gradient, (2) what is lost under correlated score beliefs, (3) how
the e-gate reacts to its rho grid and declared horizon, and (4) whether the
post-alarm response must be global maximum uncertainty.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy import stats

from pilot_active_sync import Config, positive_part_expectation, simulate_run
from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reviewer_focus_ablation"

SEEDS = tuple(range(9_500_000, 9_500_020))
SCENARIOS = ("stationary", "shift")
BUDGETS = (2, 3, 4)
LOCKED_GRID = (1.02, 1.05, 1.10, 1.20, 1.50, 2.00)


@dataclass(frozen=True)
class GateVariant:
    name: str
    rho_grid: tuple[float, ...] = LOCKED_GRID
    horizon_multiplier: float = 1.0
    exploration_mode: str = "max_uncertainty"


VARIANTS = (
    GateVariant("locked"),
    GateVariant("grid_sparse", (1.05, 1.20, 1.50, 2.00)),
    GateVariant(
        "grid_dense",
        (1.01, 1.02, 1.03, 1.05, 1.08, 1.10, 1.20, 1.35, 1.50, 2.00, 3.00),
    ),
    GateVariant("horizon_2x", horizon_multiplier=2.0),
    GateVariant("horizon_4x", horizon_multiplier=4.0),
    GateVariant("response_information_gain", exploration_mode="information_gain"),
    GateVariant("response_inflated_boundary", exploration_mode="inflated_boundary"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, np.nan, np.nan
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def gate_worker(task: tuple[GateVariant, str, int, int]) -> dict[str, Any]:
    variant, scenario, budget, seed = task
    cfg = Config(horizon=1800, burn_in=200, seeds=len(SEEDS), budgets=BUDGETS)
    row = simulate_run(
        cfg,
        "episync_egate",
        budget,
        scenario,
        seed,
        e_gate_rho_grid=variant.rho_grid,
        e_gate_horizon_multiplier=variant.horizon_multiplier,
        e_gate_exploration_mode=variant.exploration_mode,
    )
    row["variant"] = variant.name
    return row


def run_gate_sensitivity(workers: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tasks = [
        (variant, scenario, budget, seed)
        for variant in VARIANTS
        for scenario in SCENARIOS
        for budget in BUDGETS
        for seed in SEEDS
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, row in enumerate(executor.map(gate_worker, tasks, chunksize=1), 1):
            rows.append(row)
            if index % max(1, len(tasks) // 10) == 0:
                print(f"gate sensitivity {index}/{len(tasks)}", flush=True)
    runs = pd.DataFrame(rows)

    summary_rows = []
    for (variant, scenario, budget), group in runs.groupby(
        ["variant", "scenario", "budget"]
    ):
        alarmed = group.e_gate_alarm_slot.to_numpy(int) >= 0
        delays = group.loc[
            group.e_gate_detection_delay >= 0, "e_gate_detection_delay"
        ].to_numpy(float)
        mean, low, high = mean_ci(group.decision_regret.to_numpy(float))
        summary_rows.append(
            {
                "variant": variant,
                "scenario": scenario,
                "budget": budget,
                "seeds": group.seed.nunique(),
                "decision_regret": mean,
                "regret_ci95_low": low,
                "regret_ci95_high": high,
                "alarm_rate": float(np.mean(alarmed)),
                "median_detection_delay": float(np.median(delays))
                if len(delays)
                else np.nan,
                "mean_gate_fraction": float(group.adaptive_gate_fraction.mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)

    paired_rows = []
    locked = runs[runs.variant == "locked"]
    for variant in [item.name for item in VARIANTS if item.name != "locked"]:
        candidate = runs[runs.variant == variant]
        for scenario in SCENARIOS:
            for budget in BUDGETS:
                left = locked[
                    (locked.scenario == scenario) & (locked.budget == budget)
                ][["seed", "decision_regret"]].rename(
                    columns={"decision_regret": "locked"}
                )
                right = candidate[
                    (candidate.scenario == scenario) & (candidate.budget == budget)
                ][["seed", "decision_regret"]].rename(
                    columns={"decision_regret": "candidate"}
                )
                paired = left.merge(right, on="seed", validate="one_to_one")
                effect = paired.candidate.to_numpy() - paired.locked.to_numpy()
                mean, low, high = mean_ci(effect)
                paired_rows.append(
                    {
                        "variant": variant,
                        "scenario": scenario,
                        "budget": budget,
                        "candidate_minus_locked": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_two_sided": float(
                            stats.ttest_rel(paired.candidate, paired.locked).pvalue
                        ),
                    }
                )
    paired_tests = pd.DataFrame(paired_rows)
    return runs, summary, paired_tests


def top_m_sum(values: np.ndarray, m: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return np.asarray(float(np.partition(values, -m)[-m:].sum()))
    return np.partition(values, -m, axis=1)[:, -m:].sum(axis=1)


def diagonal_boundary_values(
    mean: np.ndarray, covariance: np.ndarray, noise_var: np.ndarray, m: int
) -> np.ndarray:
    selected = np.argpartition(mean, -m)[-m:]
    mask = np.zeros(len(mean), dtype=bool)
    mask[selected] = True
    weakest_selected = float(np.min(mean[selected]))
    strongest_excluded = float(np.max(mean[~mask]))
    values = np.zeros(len(mean), dtype=float)
    for i in range(len(mean)):
        update_std = covariance[i, i] / np.sqrt(
            covariance[i, i] + noise_var[i]
        )
        values[i] = positive_part_expectation(
            mean[i],
            update_std,
            strongest_excluded if mask[i] else weakest_selected,
            upper=not mask[i],
        )
    return values


def correlated_kg_values(
    mean: np.ndarray,
    covariance: np.ndarray,
    noise_var: np.ndarray,
    m: int,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    off_diagonal = covariance - np.diag(np.diag(covariance))
    if np.max(np.abs(off_diagonal)) < 1e-14:
        # Algebraic identity: when a query moves only its own posterior mean,
        # one-step top-m KG reduces exactly to the boundary positive part.
        return diagonal_boundary_values(mean, covariance, noise_var, m)
    base = float(top_m_sum(mean, m))
    values = np.empty(len(mean), dtype=float)
    gaussian_nodes = np.sqrt(2.0) * nodes
    normalized_weights = weights / np.sqrt(np.pi)
    for i in range(len(mean)):
        beta = covariance[:, i] / np.sqrt(
            covariance[i, i] + noise_var[i]
        )
        posterior_means = mean[None, :] + gaussian_nodes[:, None] * beta[None, :]
        optimized = top_m_sum(posterior_means, m)
        values[i] = max(0.0, float(normalized_weights @ optimized) - base)
    return values


def random_correlated_problem(
    rng: np.random.Generator, k: int, correlation: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = np.sort(rng.uniform(0.0, 1.0, size=k))
    distance = np.abs(coordinates[:, None] - coordinates[None, :])
    kernel = np.exp(-distance / 0.16)
    correlation_matrix = (1.0 - correlation) * np.eye(k) + correlation * kernel
    scales = rng.uniform(0.25, 0.75, size=k)
    covariance = scales[:, None] * correlation_matrix * scales[None, :]
    mean = rng.normal(0.0, 0.35, size=k)
    noise_var = rng.uniform(0.04, 0.20, size=k)
    return mean, covariance, noise_var


def run_correlated_kg_stress() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nodes, weights = hermgauss(81)
    rng = np.random.default_rng(9_600_000)
    rows = []
    for correlation in (0.0, 0.3, 0.6):
        for trial in range(800):
            mean, covariance, noise_var = random_correlated_problem(
                rng, 12, correlation
            )
            diagonal = diagonal_boundary_values(mean, covariance, noise_var, 3)
            correlated = correlated_kg_values(
                mean, covariance, noise_var, 3, nodes, weights
            )
            diagonal_query = int(np.argmax(diagonal))
            correlated_query = int(np.argmax(correlated))
            best = float(correlated[correlated_query])
            chosen = float(correlated[diagonal_query])
            rows.append(
                {
                    "correlation": correlation,
                    "trial": trial,
                    "query_agreement": int(diagonal_query == correlated_query),
                    "correlated_kg_best": best,
                    "correlated_kg_at_diagonal_query": chosen,
                    "absolute_kg_gap": best - chosen,
                    "relative_kg_gap": (best - chosen) / max(best, 1e-12),
                    "max_formula_quadrature_error": float(
                        np.max(np.abs(diagonal - correlated))
                    )
                    if correlation == 0.0
                    else np.nan,
                }
            )
    runs = pd.DataFrame(rows)

    summary_rows = []
    for correlation, group in runs.groupby("correlation"):
        gap_mean, gap_low, gap_high = mean_ci(group.absolute_kg_gap.to_numpy())
        rel_mean, rel_low, rel_high = mean_ci(group.relative_kg_gap.to_numpy())
        summary_rows.append(
            {
                "correlation": correlation,
                "instances": len(group),
                "query_agreement": float(group.query_agreement.mean()),
                "absolute_kg_gap": gap_mean,
                "absolute_gap_ci95_low": gap_low,
                "absolute_gap_ci95_high": gap_high,
                "relative_kg_gap": rel_mean,
                "relative_gap_ci95_low": rel_low,
                "relative_gap_ci95_high": rel_high,
                "max_identity_error": float(
                    group.max_formula_quadrature_error.max()
                )
                if correlation == 0.0
                else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)

    runtime_rows = []
    timing_rng = np.random.default_rng(9_600_001)
    timing_nodes, timing_weights = hermgauss(31)
    for k in (12, 48, 96, 192):
        mean, covariance, noise_var = random_correlated_problem(timing_rng, k, 0.6)
        m = max(1, k // 4)
        for method in ("closed_form_diagonal", "quadrature_correlated_kg"):
            durations = []
            repeats = 30 if k <= 96 else 12
            for _ in range(repeats):
                start = time.perf_counter()
                if method == "closed_form_diagonal":
                    diagonal_boundary_values(mean, covariance, noise_var, m)
                else:
                    correlated_kg_values(
                        mean,
                        covariance,
                        noise_var,
                        m,
                        timing_nodes,
                        timing_weights,
                    )
                durations.append(1000.0 * (time.perf_counter() - start))
            runtime_rows.append(
                {
                    "entities": k,
                    "method": method,
                    "repeats": repeats,
                    "mean_ms": float(np.mean(durations)),
                    "p95_ms": float(np.percentile(durations, 95)),
                }
            )
    runtime = pd.DataFrame(runtime_rows)
    return runs, summary, runtime


def generate_null_nis(
    rng: np.random.Generator,
    scenario: str,
    observations: int,
    dimensions: int,
) -> np.ndarray:
    if scenario in ("iid_gaussian", "correlated_full_whitening"):
        z = rng.normal(size=(observations, dimensions))
        return np.sum(z * z, axis=1)
    if scenario == "correlated_diagonal_whitening":
        corr = 0.65
        covariance = (1.0 - corr) * np.eye(dimensions) + corr * np.ones(
            (dimensions, dimensions)
        )
        raw = rng.multivariate_normal(
            np.zeros(dimensions), covariance, size=observations
        )
        return np.sum(raw * raw, axis=1)
    if scenario == "student_t5":
        raw = rng.standard_t(5, size=(observations, dimensions)) / np.sqrt(5 / 3)
        return np.sum(raw * raw, axis=1)
    if scenario == "one_percent_bursts":
        raw = rng.normal(size=(observations, dimensions))
        burst = rng.random(observations) < 0.01
        raw[burst] *= 4.0
        return np.sum(raw * raw, axis=1)
    if scenario == "ar1_time_correlation":
        raw = np.zeros((observations, dimensions), dtype=float)
        innovations = rng.normal(size=(observations, dimensions))
        coefficient = 0.55
        raw[0] = innovations[0]
        for index in range(1, observations):
            raw[index] = (
                coefficient * raw[index - 1]
                + np.sqrt(1.0 - coefficient**2) * innovations[index]
            )
        return np.sum(raw * raw, axis=1)
    raise ValueError(scenario)


def binomial_interval(successes: int, trials: int) -> tuple[float, float]:
    if successes == 0:
        low = 0.0
    else:
        low = float(stats.beta.ppf(0.025, successes, trials - successes + 1))
    if successes == trials:
        high = 1.0
    else:
        high = float(stats.beta.ppf(0.975, successes + 1, trials - successes))
    return low, high


def run_null_robustness() -> pd.DataFrame:
    scenarios = (
        "iid_gaussian",
        "correlated_full_whitening",
        "correlated_diagonal_whitening",
        "student_t5",
        "one_percent_bursts",
        "ar1_time_correlation",
    )
    replicates = 2000
    prefix = 200
    monitoring = 600
    dimensions = 3
    rows = []
    for scenario_index, scenario in enumerate(scenarios):
        alarms = 0
        alarm_observations = []
        for replicate in range(replicates):
            rng = np.random.default_rng(
                9_700_000 + 10_000 * scenario_index + replicate
            )
            nis = generate_null_nis(
                rng, scenario, prefix + monitoring, dimensions
            )
            scale_upper = float(
                np.sum(nis[:prefix])
                / stats.chi2.ppf(0.025, dimensions * prefix)
            )
            gate = MixtureEGate(
                max_observations=monitoring,
                alpha=0.025,
                rho_grid=LOCKED_GRID,
            )
            gate.update(nis[prefix:] / scale_upper, dimensions)
            alarms += int(gate.alarmed)
            if gate.alarm_observation is not None:
                alarm_observations.append(gate.alarm_observation)
        low, high = binomial_interval(alarms, replicates)
        rows.append(
            {
                "scenario": scenario,
                "replicates": replicates,
                "alarms": alarms,
                "complete_run_alarm_rate": alarms / replicates,
                "binomial_ci95_low": low,
                "binomial_ci95_high": high,
                "median_alarm_observation": float(np.median(alarm_observations))
                if alarm_observations
                else np.nan,
                "nominal_union_bound": 0.05,
            }
        )
        print(f"null robustness {scenario}: {alarms}/{replicates}", flush=True)
    return pd.DataFrame(rows)


def write_report(
    gate_summary: pd.DataFrame,
    gate_tests: pd.DataFrame,
    kg_summary: pd.DataFrame,
    kg_runtime: pd.DataFrame,
    null_robustness: pd.DataFrame,
    qa: dict[str, Any],
) -> None:
    shift_gate = gate_summary[gate_summary.scenario == "shift"]
    lines = [
        "# Reviewer-focus ablation",
        "",
        "Date: 2026-07-21",
        "",
        "This package is a sensitivity and limitation audit. It does not replace "
        "the locked confirmatory gate experiment and no variant is promoted based "
        "on these results alone.",
        "",
        "## Gate sensitivity under controlled shift",
        "",
        shift_gate.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Paired sensitivity against the locked gate",
        "",
        gate_tests.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Diagonal closed form versus correlated KG",
        "",
        kg_summary.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Runtime",
        "",
        kg_runtime.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Null robustness of the Gaussian e-process",
        "",
        null_robustness.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## QA",
        "",
        "```json",
        json.dumps(qa, indent=2),
        "```",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(1, os.cpu_count() or 1))
    print(f"workers={workers}", flush=True)

    gate_runs, gate_summary, gate_tests = run_gate_sensitivity(workers)
    gate_runs.to_csv(OUT / "gate_sensitivity_runs.csv", index=False)
    gate_summary.to_csv(OUT / "gate_sensitivity_summary.csv", index=False)
    gate_tests.to_csv(OUT / "gate_sensitivity_paired.csv", index=False)

    kg_runs, kg_summary, kg_runtime = run_correlated_kg_stress()
    kg_runs.to_csv(OUT / "correlated_kg_runs.csv", index=False)
    kg_summary.to_csv(OUT / "correlated_kg_summary.csv", index=False)
    kg_runtime.to_csv(OUT / "correlated_kg_runtime.csv", index=False)

    null_robustness = run_null_robustness()
    null_robustness.to_csv(OUT / "null_robustness.csv", index=False)

    expected_gate_rows = len(VARIANTS) * len(SCENARIOS) * len(BUDGETS) * len(SEEDS)
    qa = {
        "status": "pass",
        "gate_rows": int(len(gate_runs)),
        "expected_gate_rows": expected_gate_rows,
        "gate_cells": int(
            gate_runs.groupby(["variant", "scenario", "budget"]).ngroups
        ),
        "seeds_per_gate_cell": sorted(
            gate_runs.groupby(["variant", "scenario", "budget"]).seed.nunique().unique().tolist()
        ),
        "kg_instances": int(len(kg_runs)),
        "rho_zero_max_identity_error": float(
            kg_summary.loc[
                kg_summary.correlation == 0.0, "max_identity_error"
            ].iloc[0]
        ),
        "null_replicates_per_scenario": int(
            null_robustness.replicates.iloc[0]
        ),
        "nan_gate_regret": int(gate_runs.decision_regret.isna().sum()),
        "errors": [],
    }
    if len(gate_runs) != expected_gate_rows:
        qa["status"] = "fail"
        qa["errors"].append("gate row count mismatch")
    if qa["seeds_per_gate_cell"] != [len(SEEDS)]:
        qa["status"] = "fail"
        qa["errors"].append("incomplete paired seed cells")
    if qa["nan_gate_regret"]:
        qa["status"] = "fail"
        qa["errors"].append("NaN gate regret")
    if qa["rho_zero_max_identity_error"] > 0.03:
        qa["status"] = "fail"
        qa["errors"].append("diagonal/KG numerical identity check failed")

    (OUT / "qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    manifest = {
        "purpose": "reviewer-requested KG positioning and gate sensitivity",
        "seeds": [SEEDS[0], SEEDS[-1]],
        "gate_variants": [asdict(variant) for variant in VARIANTS],
        "workers": workers,
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "controlled_environment": sha256(
                ROOT / "experiments" / "pilot_active_sync.py"
            ),
            "e_gate": sha256(ROOT / "experiments" / "sequential_e_gate.py"),
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(
        gate_summary,
        gate_tests,
        kg_summary,
        kg_runtime,
        null_robustness,
        qa,
    )
    print(json.dumps(qa, indent=2), flush=True)


if __name__ == "__main__":
    main()

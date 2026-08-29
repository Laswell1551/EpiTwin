"""Run robustness, certificate, boundary, and scalability evidence.

This suite extends the controlled EpiSync simulator without claiming a native
reproduction of external methods. All methods share common random-number seeds
within each scenario and stress condition. Delayed observations are deliberately
used without delay compensation, exposing the failure mode of stale telemetry.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pilot_active_sync import (
    Config,
    choose_queries,
    env_params,
    model_params,
    top_set,
)


METHODS = ("max_uncertainty", "aif_efe_proxy", "episync_voi", "episync")
CONDITIONS = {
    "nominal": {"loss": 0.0, "delay": 0, "compression": 0.0},
    "loss-10pct": {"loss": 0.1, "delay": 0, "compression": 0.0},
    "delay-2slot": {"loss": 0.0, "delay": 2, "compression": 0.0},
    "compression-1x": {"loss": 0.0, "delay": 0, "compression": 1.0},
}
BETAS = (1.00, 1.64, 1.96, 2.58)


def simulate(
    cfg: Config,
    method: str,
    scenario: str,
    seed: int,
    condition: str,
    budget: int,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]]]:
    spec = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    k, m, d = cfg.entities, cfg.selected, 3
    weights = np.asarray(cfg.score_weights)
    obs_var = np.asarray(cfg.obs_var)
    heterogeneity = rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
    true_state = np.maximum(
        rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0
    )
    mean = true_state + rng.normal(0.0, 0.25, size=(k, d))
    var = np.full((k, d), [0.18, 0.13, 0.09])
    ages = np.arange(k, dtype=int) % 5
    rr_cursor = 0
    history = [true_state.copy()]
    regret_sum = overlap_sum = mse_sum = bytes_sum = 0.0
    count = 0
    trace: list[dict[str, float | int | str]] = []

    for t in range(cfg.horizon):
        observation_noise_var = obs_var * (1.0 + float(spec["compression"]))
        obs_noise = rng.normal(0.0, np.sqrt(observation_noise_var), size=(k, d))
        random_priority = rng.random(k)
        query_success = rng.random(k) >= float(spec["loss"])
        delay = int(spec["delay"])
        delayed_state = history[max(0, len(history) - 1 - delay)]
        mean, var, queried, rr_cursor = choose_queries(
            method,
            budget,
            mean,
            var,
            ages,
            rr_cursor,
            true_state,
            obs_noise,
            random_priority,
            obs_var,
            weights,
            m,
            observation_state=delayed_state,
            query_success=query_success,
            additional_obs_var=obs_var * float(spec["compression"]),
        )
        true_scores = true_state @ weights
        predicted_scores = mean @ weights
        action = top_set(predicted_scores, m)
        oracle_action = top_set(true_scores, m)
        regret = max(
            0.0,
            float(np.sum(true_scores[oracle_action]) - np.sum(true_scores[action])),
        )
        overlap = len(np.intersect1d(action, oracle_action)) / m
        sorted_scores = np.sort(true_scores)
        margin = float(sorted_scores[-m] - sorted_scores[-m - 1])
        score_var = np.maximum(var @ (weights * weights), cfg.variance_floor)
        score_std = np.sqrt(score_var)

        if t >= cfg.burn_in:
            regret_sum += regret
            overlap_sum += overlap
            mse_sum += float(np.mean((mean - true_state) ** 2))
            bytes_sum += 112.0 * len(queried)
            count += 1
            row: dict[str, float | int | str] = {
                "condition": condition,
                "scenario": scenario,
                "method": method,
                "seed": seed,
                "time": t,
                "margin": margin,
                "decision_regret": regret,
            }
            if method == "episync":
                selected_mask = np.zeros(k, dtype=bool)
                selected_mask[action] = True
                excluded = ~selected_mask
                for beta in BETAS:
                    lower = predicted_scores - beta * score_std
                    upper = predicted_scores + beta * score_std
                    certified = bool(
                        np.min(lower[selected_mask]) >= np.max(upper[excluded])
                    )
                    covered = bool(
                        np.all(
                            (true_scores >= lower - 1e-12)
                            & (true_scores <= upper + 1e-12)
                        )
                    )
                    row[f"certified_{beta:.2f}"] = int(certified)
                    row[f"covered_{beta:.2f}"] = int(covered)
                    row[f"violation_{beta:.2f}"] = int(
                        certified
                        and not np.array_equal(
                            np.sort(action), np.sort(oracle_action)
                        )
                    )
            trace.append(row)

        selected_mask = np.zeros(k)
        selected_mask[action] = 1.0
        a_env, b_env, q_env = env_params(scenario, t, cfg.horizon)
        a_model, b_model, q_model = model_params(scenario, t, cfg.horizon)
        process_noise = rng.normal(0.0, np.sqrt(q_env), size=(k, d))
        service = np.column_stack(
            [0.48 * selected_mask, np.zeros(k), 0.22 * selected_mask]
        )
        true_state = np.maximum(
            true_state * a_env
            + b_env
            + heterogeneity
            - service
            + process_noise,
            0.0,
        )
        mean = np.maximum(
            mean * a_model + b_model + heterogeneity - service, 0.0
        )
        var = var * (a_model * a_model) + q_model
        ages += 1
        history.append(true_state.copy())

    return (
        {
            "condition": condition,
            "scenario": scenario,
            "method": method,
            "budget": budget,
            "seed": seed,
            "decision_regret": regret_sum / count,
            "top_m_overlap": overlap_sum / count,
            "state_mse": mse_sum / count,
            "mean_bytes": bytes_sum / count,
        },
        trace,
    )


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = ("decision_regret", "top_m_overlap", "state_mse", "mean_bytes")
    rows = []
    for keys, group in runs.groupby(
        ["condition", "scenario", "method", "budget"], sort=True
    ):
        condition, scenario, method, budget = keys
        for metric in metrics:
            values = group[metric].to_numpy()
            sem = stats.sem(values)
            half = stats.t.ppf(0.975, len(values) - 1) * sem
            rows.append(
                {
                    "condition": condition,
                    "scenario": scenario,
                    "method": method,
                    "budget": budget,
                    "metric": metric,
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "ci95_low": values.mean() - half,
                    "ci95_high": values.mean() + half,
                    "seeds": len(values),
                }
            )
    return pd.DataFrame(rows)


def summarize_trace(trace: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    trace = trace.copy()
    trace["margin_stratum"] = trace.groupby(
        ["condition", "scenario", "method"]
    )["margin"].transform(
        lambda values: pd.qcut(
            values.rank(method="first"),
            4,
            labels=("hardest", "hard", "easy", "easiest"),
        )
    )
    boundary = (
        trace.groupby(
            ["condition", "scenario", "method", "margin_stratum"],
            observed=True,
            as_index=False,
        )
        .agg(
            decision_regret=("decision_regret", "mean"),
            margin=("margin", "mean"),
            samples=("decision_regret", "size"),
        )
    )
    epi = trace[trace["method"] == "episync"]
    certificate_rows = []
    for keys, group in epi.groupby(["condition", "scenario"], sort=True):
        for beta in BETAS:
            certified = group[f"certified_{beta:.2f}"].astype(bool)
            certificate_rows.append(
                {
                    "condition": keys[0],
                    "scenario": keys[1],
                    "beta": beta,
                    "certified_fraction": certified.mean(),
                    "joint_score_coverage": group[f"covered_{beta:.2f}"].mean(),
                    "certificate_violation_rate": (
                        group.loc[certified, f"violation_{beta:.2f}"].mean()
                        if certified.any()
                        else np.nan
                    ),
                    "certified_slots": int(certified.sum()),
                    "samples": len(group),
                }
            )
    return boundary, pd.DataFrame(certificate_rows)


def benchmark_scalability(seed: int = 20260719) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    obs_var = np.asarray(Config().obs_var)
    weights = np.asarray(Config().score_weights)
    for entities in (12, 24, 48, 96, 192):
        for method in ("max_uncertainty", "aif_efe_proxy", "episync"):
            timings = []
            for _ in range(60):
                mean = rng.normal(1.0, 0.5, size=(entities, 3))
                var = rng.uniform(0.05, 0.4, size=(entities, 3))
                ages = rng.integers(0, 20, size=entities)
                state = mean + rng.normal(0.0, 0.2, size=(entities, 3))
                noise = rng.normal(0.0, np.sqrt(obs_var), size=(entities, 3))
                priority = rng.random(entities)
                start = time.perf_counter()
                choose_queries(
                    method,
                    4,
                    mean,
                    var,
                    ages,
                    0,
                    state,
                    noise,
                    priority,
                    obs_var,
                    weights,
                    3,
                )
                timings.append(1e3 * (time.perf_counter() - start))
            rows.append(
                {
                    "entities": entities,
                    "method": method,
                    "budget": 4,
                    "mean_latency_ms": np.mean(timings),
                    "p95_latency_ms": np.percentile(timings, 95),
                    "repeats": len(timings),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "extended_evidence"
    output.mkdir(parents=True, exist_ok=True)
    cfg = Config(seeds=5, horizon=500, burn_in=80) if args.quick else replace(
        Config(), seeds=20, horizon=1000, burn_in=150
    )
    run_rows = []
    trace_rows = []
    for condition in CONDITIONS:
        for scenario_id, scenario in enumerate(cfg.scenarios):
            for seed_id in range(cfg.seeds):
                shared_seed = (
                    700_000
                    + 100_000 * list(CONDITIONS).index(condition)
                    + 10_000 * scenario_id
                    + seed_id
                )
                for method in METHODS:
                    run, trace = simulate(
                        cfg, method, scenario, shared_seed, condition, budget=3
                    )
                    run_rows.append(run)
                    trace_rows.extend(trace)
            print(
                f"complete condition={condition} scenario={scenario}",
                flush=True,
            )
    runs = pd.DataFrame(run_rows)
    trace = pd.DataFrame(trace_rows)
    summary = summarize_runs(runs)
    boundary, certificates = summarize_trace(trace)
    scalability = benchmark_scalability()
    runs.to_csv(output / "robustness_runs.csv", index=False)
    summary.to_csv(output / "robustness_summary.csv", index=False)
    boundary.to_csv(output / "boundary_strata.csv", index=False)
    certificates.to_csv(output / "certificate_summary.csv", index=False)
    scalability.to_csv(output / "scalability.csv", index=False)
    manifest = {
        "synthetic": True,
        "seeds": cfg.seeds,
        "horizon": cfg.horizon,
        "burn_in": cfg.burn_in,
        "budget": 3,
        "methods": list(METHODS),
        "conditions": CONDITIONS,
        "certificate_betas": list(BETAS),
        "delay_interpretation": "uncompensated stale telemetry stress test",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()

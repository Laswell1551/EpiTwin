"""Locked EpiSync-Q stress campaign from ROBUST_QUANTILE_GATE_PREREG.md."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import logsumexp

from robust_quantile_gate import (
    QuantileMixtureEGate,
    bernoulli_e_factor_expectation,
)
from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "robust_quantile_gate"

PREFIX = 200
MONITORING = 600
CHANGE = 300
DIMENSIONS = 3
NULL_REPLICATES = 2000
SHIFT_REPLICATES = 500
ALPHA = 0.05
TAIL_GRID = (0.20, 0.10, 0.05, 0.02)
INFLATION_GRID = (1.5, 2.0, 4.0)
GAUSSIAN_RHO_GRID = (1.02, 1.05, 1.10, 1.20, 1.50, 2.00)


@dataclass(frozen=True)
class Scenario:
    name: str
    generator: str
    threshold_kind: str
    correctly_specified: bool


SCENARIOS = (
    Scenario("iid_gaussian", "gaussian", "gaussian", True),
    Scenario("correlated_full_whitening", "correlated", "gaussian", True),
    Scenario("student_t5", "student_t5", "student_t5", True),
    Scenario("student_t3", "student_t3", "student_t3", True),
    Scenario("centered_lognormal", "lognormal", "lognormal", True),
    Scenario("one_percent_bursts", "bursts", "bursts", True),
    Scenario("ar1_conditioned", "ar1_conditioned", "gaussian", True),
    Scenario("garch_conditioned", "garch_conditioned", "gaussian", True),
    Scenario("ar1_unmodeled", "ar1_unmodeled", "gaussian", False),
    Scenario("student_t5_gaussian_threshold", "student_t5", "gaussian", False),
)


def max_absolute_thresholds(kind: str) -> np.ndarray:
    """Exact null quantiles for max absolute residual over DIMENSIONS."""

    thresholds = []
    for tail_probability in TAIL_GRID:
        target_cdf = 1.0 - tail_probability
        component_central = target_cdf ** (1.0 / DIMENSIONS)
        if kind == "gaussian":
            value = stats.norm.ppf((1.0 + component_central) / 2.0)
        elif kind in ("student_t3", "student_t5"):
            degrees = int(kind[-1])
            value = stats.t.ppf(
                (1.0 + component_central) / 2.0, degrees
            ) / np.sqrt(degrees / (degrees - 2.0))
        elif kind == "lognormal":
            sigma = 0.8
            mean = np.exp(0.5 * sigma * sigma)
            standard_deviation = np.sqrt(
                (np.exp(sigma * sigma) - 1.0) * np.exp(sigma * sigma)
            )

            def cdf_max(quantile: float) -> float:
                upper = mean + standard_deviation * quantile
                lower = max(0.0, mean - standard_deviation * quantile)
                component = stats.lognorm.cdf(
                    upper, s=sigma
                ) - stats.lognorm.cdf(lower, s=sigma)
                return component**DIMENSIONS

            value = optimize.brentq(
                lambda quantile: cdf_max(quantile) - target_cdf,
                0.0,
                100.0,
            )
        elif kind == "bursts":

            def cdf_max(quantile: float) -> float:
                nominal = (2.0 * stats.norm.cdf(quantile) - 1.0) ** DIMENSIONS
                burst = (2.0 * stats.norm.cdf(quantile / 4.0) - 1.0) ** DIMENSIONS
                return 0.99 * nominal + 0.01 * burst

            value = optimize.brentq(
                lambda quantile: cdf_max(quantile) - target_cdf,
                0.0,
                50.0,
            )
        else:
            raise ValueError(kind)
        thresholds.append(float(value))
    return np.asarray(thresholds, dtype=float)


def generate_residuals(
    rng: np.random.Generator,
    generator: str,
    condition: str,
) -> np.ndarray:
    total = PREFIX + MONITORING
    scale = np.ones(total)
    if condition == "shift":
        scale[PREFIX + CHANGE :] = 1.5
    elif condition != "null":
        raise ValueError(condition)

    if generator == "gaussian":
        return rng.normal(size=(total, DIMENSIONS)) * scale[:, None]
    if generator == "correlated":
        correlation = 0.65
        covariance = (1.0 - correlation) * np.eye(
            DIMENSIONS
        ) + correlation * np.ones((DIMENSIONS, DIMENSIONS))
        cholesky = np.linalg.cholesky(covariance)
        raw = rng.normal(size=(total, DIMENSIONS)) @ cholesky.T
        raw *= scale[:, None]
        return np.linalg.solve(cholesky, raw.T).T
    if generator in ("student_t3", "student_t5"):
        degrees = int(generator[-1])
        residual = rng.standard_t(degrees, size=(total, DIMENSIONS))
        residual /= np.sqrt(degrees / (degrees - 2.0))
        return residual * scale[:, None]
    if generator == "lognormal":
        sigma = 0.8
        mean = np.exp(0.5 * sigma * sigma)
        standard_deviation = np.sqrt(
            (np.exp(sigma * sigma) - 1.0) * np.exp(sigma * sigma)
        )
        residual = (rng.lognormal(0.0, sigma, (total, DIMENSIONS)) - mean)
        residual /= standard_deviation
        return residual * scale[:, None]
    if generator == "bursts":
        residual = rng.normal(size=(total, DIMENSIONS))
        residual[rng.random(total) < 0.01] *= 4.0
        return residual * scale[:, None]
    if generator in ("ar1_conditioned", "ar1_unmodeled"):
        coefficient = 0.55
        innovations = rng.normal(size=(total, DIMENSIONS)) * scale[:, None]
        raw = np.zeros_like(innovations)
        raw[0] = innovations[0]
        innovation_scale = np.sqrt(1.0 - coefficient * coefficient)
        for index in range(1, total):
            raw[index] = (
                coefficient * raw[index - 1]
                + innovation_scale * innovations[index]
            )
        if generator == "ar1_unmodeled":
            return raw
        conditioned = np.empty_like(raw)
        conditioned[0] = raw[0]
        conditioned[1:] = (
            raw[1:] - coefficient * raw[:-1]
        ) / innovation_scale
        return conditioned
    if generator == "garch_conditioned":
        omega = 0.05
        alpha = 0.10
        beta = 0.85
        innovations = rng.normal(size=(total, DIMENSIONS)) * scale[:, None]
        conditional_variance = np.ones((total, DIMENSIONS))
        raw = np.empty_like(innovations)
        raw[0] = np.sqrt(conditional_variance[0]) * innovations[0]
        for index in range(1, total):
            conditional_variance[index] = (
                omega
                + alpha * raw[index - 1] ** 2
                + beta * conditional_variance[index - 1]
            )
            raw[index] = np.sqrt(conditional_variance[index]) * innovations[index]
        return raw / np.sqrt(conditional_variance)
    raise ValueError(generator)


def generate_residual_batch(
    seed_start: int,
    replicates: int,
    generator: str,
    condition: str,
) -> np.ndarray:
    """Generate one independently seeded trajectory per batch row."""

    total = PREFIX + MONITORING
    rngs = [np.random.default_rng(seed_start + index) for index in range(replicates)]
    scale = np.ones(total)
    if condition == "shift":
        scale[PREFIX + CHANGE :] = 1.5
    elif condition != "null":
        raise ValueError(condition)

    if generator in ("gaussian", "correlated", "ar1_conditioned", "ar1_unmodeled", "garch_conditioned"):
        innovations = np.stack(
            [rng.normal(size=(total, DIMENSIONS)) for rng in rngs]
        )
        innovations *= scale[None, :, None]
        if generator == "gaussian":
            return innovations
        if generator == "correlated":
            # The campaign evaluates correctly full-whitened residuals. The
            # whitening map returns the independently generated innovations.
            return innovations
        if generator in ("ar1_conditioned", "ar1_unmodeled"):
            coefficient = 0.55
            innovation_scale = np.sqrt(1.0 - coefficient * coefficient)
            raw = np.zeros_like(innovations)
            raw[:, 0] = innovations[:, 0]
            for index in range(1, total):
                raw[:, index] = (
                    coefficient * raw[:, index - 1]
                    + innovation_scale * innovations[:, index]
                )
            if generator == "ar1_unmodeled":
                return raw
            conditioned = np.empty_like(raw)
            conditioned[:, 0] = raw[:, 0]
            conditioned[:, 1:] = (
                raw[:, 1:] - coefficient * raw[:, :-1]
            ) / innovation_scale
            return conditioned
        omega = 0.05
        garch_alpha = 0.10
        beta = 0.85
        conditional_variance = np.ones_like(innovations)
        raw = np.empty_like(innovations)
        raw[:, 0] = innovations[:, 0]
        for index in range(1, total):
            conditional_variance[:, index] = (
                omega
                + garch_alpha * raw[:, index - 1] ** 2
                + beta * conditional_variance[:, index - 1]
            )
            raw[:, index] = (
                np.sqrt(conditional_variance[:, index]) * innovations[:, index]
            )
        return raw / np.sqrt(conditional_variance)

    if generator in ("student_t3", "student_t5"):
        degrees = int(generator[-1])
        values = np.stack(
            [rng.standard_t(degrees, size=(total, DIMENSIONS)) for rng in rngs]
        )
        values /= np.sqrt(degrees / (degrees - 2.0))
        return values * scale[None, :, None]
    if generator == "lognormal":
        sigma = 0.8
        mean = np.exp(0.5 * sigma * sigma)
        standard_deviation = np.sqrt(
            (np.exp(sigma * sigma) - 1.0) * np.exp(sigma * sigma)
        )
        values = np.stack(
            [rng.lognormal(0.0, sigma, (total, DIMENSIONS)) for rng in rngs]
        )
        values = (values - mean) / standard_deviation
        return values * scale[None, :, None]
    if generator == "bursts":
        values = []
        for rng in rngs:
            residual = rng.normal(size=(total, DIMENSIONS))
            residual[rng.random(total) < 0.01] *= 4.0
            values.append(residual)
        return np.stack(values) * scale[None, :, None]
    raise ValueError(generator)


def binomial_interval(successes: int, trials: int) -> tuple[float, float]:
    low = 0.0 if successes == 0 else float(
        stats.beta.ppf(0.025, successes, trials - successes + 1)
    )
    high = 1.0 if successes == trials else float(
        stats.beta.ppf(0.975, successes + 1, trials - successes)
    )
    return low, high


def run_gate_pair(
    residuals: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, tuple[bool, int | None, float]]:
    scores = np.max(np.abs(residuals), axis=1)
    quantile = QuantileMixtureEGate(
        max_observations=MONITORING,
        alpha=ALPHA,
        tail_prob_grid=TAIL_GRID,
        inflation_grid=INFLATION_GRID,
    )
    quantile.update_scores(scores[PREFIX:], thresholds)

    nis = np.sum(residuals * residuals, axis=1)
    scale_upper = float(
        np.sum(nis[:PREFIX])
        / stats.chi2.ppf(0.025, DIMENSIONS * PREFIX)
    )
    gaussian = MixtureEGate(
        max_observations=MONITORING,
        alpha=ALPHA,
        rho_grid=GAUSSIAN_RHO_GRID,
    )
    gaussian.update(nis[PREFIX:] / scale_upper, DIMENSIONS)
    return {
        "quantile": (
            quantile.alarmed,
            quantile.alarm_observation,
            quantile.max_log_e,
        ),
        "gaussian": (
            gaussian.alarmed,
            gaussian.alarm_observation,
            gaussian.max_log_e,
        ),
    }


def batch_quantile_outcomes(
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized recurrence exactly matching QuantileMixtureEGate."""

    pairs = []
    for index, probability in enumerate(TAIL_GRID):
        for multiplier in INFLATION_GRID:
            alternative = probability * multiplier
            if alternative < 1.0:
                pairs.append((index, probability, alternative))
    pair_index = np.asarray([pair[0] for pair in pairs], dtype=int)
    probability = np.asarray([pair[1] for pair in pairs], dtype=float)
    alternative = np.asarray([pair[2] for pair in pairs], dtype=float)
    log_if_one = np.log(alternative / probability)
    log_if_zero = np.log((1.0 - alternative) / (1.0 - probability))

    replicates = scores.shape[0]
    components = np.full((replicates, len(pairs)), -np.inf, dtype=float)
    alarm_observation = np.full(replicates, -1, dtype=int)
    max_log_e = np.zeros(replicates, dtype=float)
    log_start_weight = -np.log(float(MONITORING * len(pairs)))
    log_threshold = np.log(1.0 / ALPHA)
    for index in range(MONITORING):
        exceedances = scores[:, index, None] > thresholds[None, :]
        selected = exceedances[:, pair_index]
        log_factor = np.where(selected, log_if_one[None, :], log_if_zero[None, :])
        components = log_factor + np.logaddexp(components, log_start_weight)
        active = logsumexp(components, axis=1)
        future_mass = max(0.0, 1.0 - (index + 1) / MONITORING)
        total = active if future_mass == 0.0 else np.logaddexp(active, np.log(future_mass))
        alive = alarm_observation < 0
        max_log_e[alive] = np.maximum(max_log_e[alive], total[alive])
        crossed = alive & (total >= log_threshold)
        alarm_observation[crossed] = index + 1
    return alarm_observation >= 0, alarm_observation, max_log_e


def batch_gaussian_outcomes(
    residuals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized recurrence exactly matching MixtureEGate."""

    nis = np.sum(residuals * residuals, axis=2)
    scale_upper = np.sum(nis[:, :PREFIX], axis=1) / stats.chi2.ppf(
        0.025, DIMENSIONS * PREFIX
    )
    monitored = nis[:, PREFIX:] / scale_upper[:, None]
    rho = np.asarray(GAUSSIAN_RHO_GRID, dtype=float)
    replicates = residuals.shape[0]
    components = np.full((replicates, len(rho)), -np.inf, dtype=float)
    alarm_observation = np.full(replicates, -1, dtype=int)
    max_log_e = np.zeros(replicates, dtype=float)
    log_start_weight = -np.log(float(MONITORING * len(rho)))
    log_threshold = np.log(1.0 / ALPHA)
    for index in range(MONITORING):
        log_factor = (
            -0.5 * DIMENSIONS * np.log(rho)[None, :]
            + 0.5 * (1.0 - 1.0 / rho)[None, :] * monitored[:, index, None]
        )
        components = log_factor + np.logaddexp(components, log_start_weight)
        active = logsumexp(components, axis=1)
        future_mass = max(0.0, 1.0 - (index + 1) / MONITORING)
        total = active if future_mass == 0.0 else np.logaddexp(active, np.log(future_mass))
        alive = alarm_observation < 0
        max_log_e[alive] = np.maximum(max_log_e[alive], total[alive])
        crossed = alive & (total >= log_threshold)
        alarm_observation[crossed] = index + 1
    return alarm_observation >= 0, alarm_observation, max_log_e


def run_campaign() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        thresholds = max_absolute_thresholds(scenario.threshold_kind)
        for condition_index, condition in enumerate(("null", "shift")):
            replicates = NULL_REPLICATES if condition == "null" else SHIFT_REPLICATES
            seed_start = (
                12_100_000
                + scenario_index * 100_000
                + condition_index * 20_000
            )
            residuals = generate_residual_batch(
                seed_start, replicates, scenario.generator, condition
            )
            scores = np.max(np.abs(residuals[:, PREFIX:]), axis=2)
            batch_outcomes = {
                "quantile": batch_quantile_outcomes(scores, thresholds),
                "gaussian": batch_gaussian_outcomes(residuals),
            }
            for gate_name, (alarmed_values, observation_values, max_values) in batch_outcomes.items():
                for replicate in range(replicates):
                    alarmed = bool(alarmed_values[replicate])
                    raw_observation = int(observation_values[replicate])
                    alarm_observation = raw_observation if raw_observation >= 0 else None
                    prechange = bool(
                        condition == "shift"
                        and alarm_observation is not None
                        and alarm_observation <= CHANGE
                    )
                    postchange = bool(
                        condition == "shift"
                        and alarm_observation is not None
                        and alarm_observation > CHANGE
                    )
                    rows.append(
                        {
                            "scenario": scenario.name,
                            "correctly_specified": scenario.correctly_specified,
                            "condition": condition,
                            "gate": gate_name,
                            "replicate": replicate,
                            "seed": seed_start + replicate,
                            "alarmed": int(alarmed),
                            "alarm_observation": alarm_observation,
                            "prechange_alarm": int(prechange),
                            "postchange_alarm": int(postchange),
                            "postchange_delay": (
                                alarm_observation - CHANGE if postchange else np.nan
                            ),
                            "max_log_e": float(max_values[replicate]),
                        }
                    )
            print(
                f"completed {scenario.name} {condition}: {replicates} paired runs",
                flush=True,
            )
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(
        ["scenario", "correctly_specified", "condition", "gate"],
        sort=False,
    ):
        scenario, correctly_specified, condition, gate_name = keys
        trials = len(group)
        alarms = int(group.alarmed.sum())
        low, high = binomial_interval(alarms, trials)
        postchange = int(group.postchange_alarm.sum())
        post_low, post_high = binomial_interval(postchange, trials)
        delays = group.postchange_delay.dropna().to_numpy(float)
        rows.append(
            {
                "scenario": scenario,
                "correctly_specified": bool(correctly_specified),
                "condition": condition,
                "gate": gate_name,
                "replicates": trials,
                "alarms": alarms,
                "complete_run_alarm_rate": alarms / trials,
                "alarm_ci95_low": low,
                "alarm_ci95_high": high,
                "prechange_alarm_rate": float(group.prechange_alarm.mean()),
                "postchange_alarm_rate": postchange / trials,
                "postchange_alarm_ci95_low": post_low,
                "postchange_alarm_ci95_high": post_high,
                "median_postchange_delay": (
                    float(np.median(delays)) if len(delays) else np.nan
                ),
                "mean_max_log_e": float(group.max_log_e.mean()),
            }
        )
    return pd.DataFrame(rows)


def evaluate_gates(summary: pd.DataFrame, runs: pd.DataFrame) -> dict[str, Any]:
    expected_rows = len(SCENARIOS) * (NULL_REPLICATES + SHIFT_REPLICATES) * 2
    robust_null = summary[
        (summary.condition == "null")
        & (summary.gate == "quantile")
        & summary.correctly_specified
    ]
    repair_names = {
        "student_t5",
        "student_t3",
        "one_percent_bursts",
        "ar1_conditioned",
        "garch_conditioned",
    }
    repair_passes = 0
    repair_details = {}
    for scenario in sorted(repair_names):
        cell = summary[(summary.scenario == scenario) & (summary.condition == "null")]
        quantile_rate = float(cell[cell.gate == "quantile"].complete_run_alarm_rate.iloc[0])
        gaussian_rate = float(cell[cell.gate == "gaussian"].complete_run_alarm_rate.iloc[0])
        reduction = (
            1.0 - quantile_rate / gaussian_rate if gaussian_rate > 0 else np.nan
        )
        passed = bool(np.isfinite(reduction) and reduction >= 0.80)
        repair_passes += int(passed)
        repair_details[scenario] = {
            "quantile_rate": quantile_rate,
            "gaussian_rate": gaussian_rate,
            "relative_reduction": reduction,
            "pass": passed,
        }

    robust_shift = summary[
        (summary.condition == "shift")
        & (summary.gate == "quantile")
        & summary.correctly_specified
    ]
    power_cells = robust_shift[robust_shift.postchange_alarm_rate >= 0.60]
    delay_cells = power_cells[power_cells.median_postchange_delay <= 200]

    expectation_errors = []
    for probability in TAIL_GRID:
        for multiplier in INFLATION_GRID:
            alternative = probability * multiplier
            if alternative >= 1.0:
                continue
            expectation_errors.append(
                abs(
                    bernoulli_e_factor_expectation(
                        probability, probability, alternative
                    )
                    - 1.0
                )
            )
    qa = {
        "status": "pass",
        "observed_rows": int(len(runs)),
        "expected_rows": int(expected_rows),
        "unique_run_keys": bool(
            not runs.duplicated(["scenario", "condition", "gate", "replicate"]).any()
        ),
        "nan_max_log_e": int(runs.max_log_e.isna().sum()),
        "max_e_factor_expectation_error": float(max(expectation_errors)),
    }
    if (
        qa["observed_rows"] != qa["expected_rows"]
        or not qa["unique_run_keys"]
        or qa["nan_max_log_e"] != 0
        or qa["max_e_factor_expectation_error"] > 1e-12
    ):
        qa["status"] = "fail"
    qa["pass"] = qa["status"] == "pass"

    return {
        "G1_integrity": qa,
        "G2_robust_null": {
            "pass": bool((robust_null.alarm_ci95_high <= 0.05).all()),
            "passing_cells": int((robust_null.alarm_ci95_high <= 0.05).sum()),
            "required_cells": int(len(robust_null)),
        },
        "G3_repair": {
            "pass": repair_passes >= 4,
            "passing_cells": repair_passes,
            "required_cells": 4,
            "details": repair_details,
        },
        "G4_power": {
            "pass": len(power_cells) >= 6,
            "passing_cells": int(len(power_cells)),
            "required_cells": 6,
        },
        "G5_delay": {
            "pass": len(delay_cells) >= 5,
            "passing_cells": int(len(delay_cells)),
            "required_cells": 5,
        },
        "G6_controlled_regret": {
            "pass": False,
            "status": "not_evaluated",
        },
    }


def write_report(summary: pd.DataFrame, decision: dict[str, Any]) -> None:
    null_table = summary[summary.condition == "null"]
    shift_table = summary[summary.condition == "shift"]
    promotable = all(
        decision[name]["pass"]
        for name in ("G1_integrity", "G2_robust_null", "G3_repair", "G4_power", "G5_delay")
    ) and decision["G6_controlled_regret"]["pass"]
    lines = [
        "# EpiSync-Q robust quantile-gate stress report",
        "",
        "Protocol: `research/ROBUST_QUANTILE_GATE_PREREG.md`",
        "",
        f"Promotion decision: **{'PASS' if promotable else 'NOT PROMOTED'}**",
        "",
        "Passing the stress gates alone is insufficient because G6 controlled-regret integration is mandatory.",
        "",
        "## Locked gate decisions",
        "",
        "```json",
        json.dumps(decision, indent=2),
        "```",
        "",
        "## Complete-run null alarms",
        "",
        null_table.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Locked 1.5x scale-shift power",
        "",
        shift_table.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Interpretation rule",
        "",
        "Correctly specified cells test the conditional-quantile theorem. The AR-unmodeled and Gaussian-threshold Student-t cells deliberately violate its conditional coverage assumption and delimit the claim.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    runs = run_campaign()
    summary = summarize(runs)
    decision = evaluate_gates(summary, runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    manifest = {
        "prefix": PREFIX,
        "monitoring": MONITORING,
        "change_observation": CHANGE,
        "dimensions": DIMENSIONS,
        "null_replicates": NULL_REPLICATES,
        "shift_replicates": SHIFT_REPLICATES,
        "alpha": ALPHA,
        "tail_grid": TAIL_GRID,
        "inflation_grid": INFLATION_GRID,
        "scenarios": [scenario.__dict__ for scenario in SCENARIOS],
        "elapsed_seconds": time.perf_counter() - start,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(summary, decision)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()

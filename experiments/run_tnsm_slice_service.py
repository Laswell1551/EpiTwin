"""Trace-driven multi-slice service-assurance benchmark for the TNSM extension.

PCLANSA and PRORL labels are objective-level common-task adapters.  This file
does not reproduce their full learning systems or deployment stacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

import run_trace_packet_emulator as packet
from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "tnsm_slice_service"
SCENARIOS = ("nominal", "joint_load_radio_shift")
BUDGETS = (1, 2)
METHODS = (
    "equal_quota",
    "static_peak",
    "reactive_kpi_full",
    "pclansa_full",
    "pclansa_budgeted",
    "prorl_mpc",
    "ols_exp3",
    "round_robin",
    "max_uncertainty",
    "voi_only",
    "episync_egate",
    "full_state_oracle",
)
SLICES = ("embb", "urllc", "mmtc", "voip")
CAPACITY = 100
BUNDLE_BYTES = 64
SEED_BASE = 12_600_000
HORIZON = 1_600
BURN_IN = 200
WEIGHTS = np.asarray([1.0, 2.2, 0.7, 1.4])
MIN_UNITS = np.asarray([6, 8, 4, 6])
PROCESS_VAR = np.asarray([16.0, 9.0, 12.0, 5.0])
OBS_VAR = np.asarray([4.0, 3.0, 4.0, 2.0])
BACKLOG_LIMIT = np.asarray([50.0, 8.0, 90.0, 12.0])
BUFFER_LIMIT = np.asarray([320.0, 90.0, 520.0, 120.0])
SLA_SERVICE_RATIO = np.asarray([0.90, 0.99, 0.82, 0.98])
PRIMARY_METRICS = (
    "decision_regret",
    "sla_violation",
    "resource_waste",
    "drop_fraction",
    "telemetry_reports_per_slot",
    "scaling_actions_per_slot",
)

_DRIVER_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def build_ols_actions() -> np.ndarray:
    rows: list[np.ndarray] = []
    for first in range(20):
        for second in range(20 - first):
            for third in range(20 - first - second):
                fourth = 19 - first - second - third
                rows.append(
                    MIN_UNITS + 4 * np.asarray(
                        [first, second, third, fourth], dtype=int
                    )
                )
    actions = np.asarray(rows, dtype=int)
    if actions.shape != (1540, 4):
        raise AssertionError("unexpected OLS action-set size")
    if not np.all(actions.sum(axis=1) == CAPACITY):
        raise AssertionError("OLS actions must use exact capacity")
    return actions


OLS_ACTIONS = build_ols_actions()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def drivers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _DRIVER_CACHE
    if _DRIVER_CACHE is None:
        arrivals, service, valid, _ = packet.build_trace_drivers()
        _DRIVER_CACHE = (arrivals, service, valid)
    return _DRIVER_CACHE


def positive_part(mu: np.ndarray, sigma: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, 1e-10)
    z = (mu - boundary) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return sigma * phi + (mu - boundary) * ndtr(z)


def build_environment(
    scenario: str,
    seed: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrival_driver, service_driver, valid_driver = drivers()
    rng = np.random.default_rng(seed)
    phase = int(rng.integers(0, len(arrival_driver)))
    burst_phase = int(rng.integers(0, 37))
    arrivals = np.zeros((horizon, len(SLICES)), dtype=float)
    efficiency = np.zeros_like(arrivals)
    observation_noise = rng.normal(
        0.0, np.sqrt(OBS_VAR), size=(horizon, len(SLICES))
    )
    for t in range(horizon):
        idx = (phase + t) % len(arrival_driver)
        a = arrival_driver[idx]
        s = np.maximum(service_driver[idx], 1.0)
        valid = valid_driver[idx]
        safe_a = np.where(valid, a, np.nanmedian(a[valid]))
        safe_s = np.where(valid, s, np.nanmedian(s[valid]))
        lam = np.asarray(
            [
                4.0 + 1.15 * safe_a[0] + 0.35 * safe_a[2],
                2.0 + 0.50 * safe_a[1] + (9.0 if (t + burst_phase) % 37 < 3 else 0.0),
                1.5 + 0.28 * safe_a[2] + (13.0 if (t + burst_phase) % 53 == 0 else 0.0),
                4.5 + 0.12 * safe_a[3],
            ]
        )
        eff = np.clip(
            np.asarray(
                [
                    0.45 + 0.045 * safe_s[0],
                    0.50 + 0.040 * safe_s[1],
                    0.55 + 0.035 * safe_s[2],
                    0.55 + 0.035 * safe_s[3],
                ]
            ),
            0.55,
            1.35,
        )
        if scenario == "joint_load_radio_shift" and t >= horizon // 2:
            lam[0] *= 1.25
            lam[1] *= 1.65
            lam[2] *= 1.15
            eff[0] *= 0.82
            eff[1] *= 0.88
        arrivals[t] = rng.poisson(np.maximum(lam, 0.0))
        efficiency[t] = eff
    return arrivals, efficiency, observation_noise


def integer_allocation(desired: np.ndarray) -> np.ndarray:
    desired = np.maximum(np.asarray(desired, dtype=float), MIN_UNITS)
    if desired.sum() <= CAPACITY:
        allocation = np.ceil(desired).astype(int)
        overflow = int(max(allocation.sum() - CAPACITY, 0))
        if overflow:
            for idx in np.argsort(desired - np.floor(desired)):
                if overflow <= 0:
                    break
                removable = min(overflow, allocation[idx] - MIN_UNITS[idx])
                allocation[idx] -= removable
                overflow -= removable
        return allocation
    allocation = MIN_UNITS.astype(int).copy()
    remaining = CAPACITY - int(allocation.sum())
    pressure = WEIGHTS * np.maximum(desired - allocation, 0.0)
    if pressure.sum() <= 0:
        return allocation
    raw = remaining * pressure / pressure.sum()
    addition = np.floor(raw).astype(int)
    allocation += addition
    remainder = CAPACITY - int(allocation.sum())
    if remainder:
        order = np.argsort(-(raw - addition))
        allocation[order[:remainder]] += 1
    return allocation


def common_forecast_allocation(mean_need: np.ndarray) -> np.ndarray:
    return integer_allocation(1.08 * mean_need)


def pclansa_allocation(
    mean_need: np.ndarray,
    previous: np.ndarray,
) -> np.ndarray:
    utilization = mean_need / np.maximum(previous, 1)
    desired = previous.astype(float).copy()
    scale_up = utilization > 0.80
    scale_down = utilization < 0.55
    desired[scale_up] = np.maximum(
        1.18 * mean_need[scale_up],
        1.10 * previous[scale_up],
    )
    desired[scale_down] = np.maximum(
        1.08 * mean_need[scale_down],
        MIN_UNITS[scale_down],
    )
    return integer_allocation(desired)


def prorl_allocation(
    mean_need: np.ndarray,
    var_need: np.ndarray,
    previous: np.ndarray,
) -> np.ndarray:
    allocation = MIN_UNITS.astype(int).copy()
    sigma = np.sqrt(np.maximum(var_need, 1e-9))
    for _ in range((CAPACITY - int(allocation.sum())) // 2):
        probability_short = ndtr((mean_need - allocation) / sigma)
        switching = 0.015 * np.sign(allocation - previous)
        marginal = 2.0 * WEIGHTS * probability_short - 0.035 - switching
        idx = int(np.argmax(marginal))
        if marginal[idx] <= 0:
            break
        allocation[idx] += 2
    return allocation


def query_values(
    mean_need: np.ndarray,
    var_need: np.ndarray,
    previous_allocation: np.ndarray,
) -> np.ndarray:
    sigma = np.sqrt(np.maximum(var_need, 1e-9))
    prior_short = positive_part(mean_need, sigma, previous_allocation)
    post_var = var_need * OBS_VAR / (var_need + OBS_VAR)
    post_sigma = np.sqrt(np.maximum(post_var, 1e-9))
    residual_short = positive_part(mean_need, post_sigma, previous_allocation)
    return WEIGHTS * np.maximum(prior_short - residual_short, 0.0)


def choose_queries(
    method: str,
    budget: int,
    mean_need: np.ndarray,
    var_need: np.ndarray,
    ages: np.ndarray,
    previous_allocation: np.ndarray,
    gate_active: bool,
) -> np.ndarray:
    if method in ("equal_quota", "static_peak"):
        return np.asarray([], dtype=int)
    if method in (
        "reactive_kpi_full",
        "pclansa_full",
        "full_state_oracle",
    ):
        return np.arange(len(SLICES), dtype=int)
    available = np.ones(len(SLICES), dtype=bool)
    queried: list[int] = []
    voi = query_values(mean_need, var_need, previous_allocation)
    risk = WEIGHTS * ndtr(
        (mean_need - previous_allocation)
        / np.sqrt(np.maximum(var_need, 1e-9))
    )
    effective_budget = max(budget - 1, 0) if method == "ols_exp3" else budget
    for rank in range(effective_budget):
        if method in ("round_robin", "ols_exp3"):
            value = ages.astype(float)
        elif method in ("max_uncertainty", "prorl_mpc"):
            value = np.sqrt(np.maximum(var_need, 0.0))
        elif method == "pclansa_budgeted":
            value = risk
        elif method in ("voi_only", "episync_egate"):
            value = (
                np.sqrt(np.maximum(var_need, 0.0))
                if method == "episync_egate" and gate_active and rank == 0
                else voi
            )
        else:
            raise ValueError(method)
        idx = int(np.argmax(np.where(available, value, -np.inf)))
        queried.append(idx)
        available[idx] = False
    return np.asarray(queried, dtype=int)


def action_loss(true_need: np.ndarray, allocation: np.ndarray) -> float:
    shortfall = np.maximum(true_need - allocation, 0.0)
    return float(np.sum(WEIGHTS * shortfall) + 0.02 * np.sum(allocation))


def simulate(
    scenario: str,
    budget: int,
    method: str,
    seed: int,
    horizon: int,
) -> dict[str, Any]:
    arrivals, efficiency, observation_noise = build_environment(
        scenario, seed, horizon
    )
    backlog = np.zeros(len(SLICES))
    mean_need = np.asarray([26.0, 18.0, 14.0, 12.0])
    var_need = np.asarray([36.0, 25.0, 25.0, 16.0])
    trend = np.zeros(len(SLICES))
    ages = np.arange(len(SLICES), dtype=int)
    previous = np.asarray([25, 25, 25, 25], dtype=int)
    e_gate: MixtureEGate | None = None
    calibration_sum = 0.0
    calibration_count = 0
    null_scale_upper = np.nan
    alarm_slot = -1
    gate_slots = 0
    ols_rng = np.random.default_rng(seed + 99_173)
    ols_weights = np.ones(len(OLS_ACTIONS), dtype=float)
    ols_gamma = min(
        1.0,
        float(
            np.sqrt(
                len(OLS_ACTIONS) * np.log(len(OLS_ACTIONS))
                / ((np.e - 1.0) * horizon)
            )
        ),
    )
    ols_arm = -1
    ols_probability = np.nan

    measured = 0
    report_count = 0
    scaling_actions = 0
    regret_sum = 0.0
    waste_sum = 0.0
    waste_by_slice = np.zeros(len(SLICES))
    allocation_sum = 0.0
    backlog_sum = 0.0
    dropped_sum = 0.0
    dropped_by_slice = np.zeros(len(SLICES))
    offered_sum = 0.0
    offered_by_slice = np.zeros(len(SLICES))
    served_sum = 0.0
    violations = np.zeros(len(SLICES))

    for t in range(horizon):
        backlog += arrivals[t]
        if t >= BURN_IN:
            offered_sum += float(np.sum(arrivals[t]))
            offered_by_slice += arrivals[t]
        overflow = np.maximum(backlog - BUFFER_LIMIT, 0.0)
        if t >= BURN_IN:
            dropped_sum += float(np.sum(overflow))
            dropped_by_slice += overflow
        backlog = np.minimum(backlog, BUFFER_LIMIT)
        true_need = backlog / np.maximum(efficiency[t], 1e-9)

        mean_need = np.maximum(mean_need + trend, 0.0)
        var_need += PROCESS_VAR
        gate_active = bool(e_gate is not None and e_gate.alarmed)
        gate_slots += int(gate_active)
        pre_mean = mean_need.copy()
        pre_var = var_need.copy()
        queried = choose_queries(
            method,
            budget,
            mean_need,
            var_need,
            ages,
            previous,
            gate_active,
        )
        nis: list[float] = []
        for idx in queried:
            observation = max(
                true_need[idx] + observation_noise[t, idx], 0.0
            )
            innovation = observation - pre_mean[idx]
            innovation_var = pre_var[idx] + OBS_VAR[idx]
            nis.append(float(innovation * innovation / innovation_var))
            gain = var_need[idx] / (var_need[idx] + OBS_VAR[idx])
            updated = mean_need[idx] + gain * (observation - mean_need[idx])
            trend[idx] = 0.80 * trend[idx] + 0.20 * (
                updated - mean_need[idx]
            )
            mean_need[idx] = updated
            var_need[idx] = max((1.0 - gain) * var_need[idx], 1e-8)
            ages[idx] = 0

        if method == "episync_egate" and len(nis):
            if t < BURN_IN:
                calibration_sum += float(np.sum(nis))
                calibration_count += len(nis)
                if t == BURN_IN - 1:
                    null_scale_upper = calibration_sum / stats.chi2.ppf(
                        0.025, calibration_count
                    )
                    e_gate = MixtureEGate(
                        max_observations=max(
                            1, (horizon - BURN_IN) * budget
                        ),
                        alpha=0.025,
                    )
            elif e_gate is not None:
                was_alarmed = e_gate.alarmed
                e_gate.update(
                    np.asarray(nis) / null_scale_upper,
                    degrees_of_freedom=1,
                )
                if e_gate.alarmed and not was_alarmed:
                    alarm_slot = t

        ages += 1
        if method == "equal_quota":
            allocation = np.asarray([25, 25, 25, 25], dtype=int)
        elif method == "static_peak":
            allocation = np.asarray([34, 28, 22, 16], dtype=int)
        elif method == "reactive_kpi_full":
            allocation = integer_allocation(mean_need)
        elif method in ("pclansa_full", "pclansa_budgeted"):
            allocation = pclansa_allocation(mean_need, previous)
        elif method == "prorl_mpc":
            allocation = prorl_allocation(mean_need, var_need, previous)
        elif method == "ols_exp3":
            normalized = ols_weights / np.sum(ols_weights)
            probabilities = (
                (1.0 - ols_gamma) * normalized
                + ols_gamma / len(OLS_ACTIONS)
            )
            ols_arm = int(ols_rng.choice(len(OLS_ACTIONS), p=probabilities))
            ols_probability = float(probabilities[ols_arm])
            allocation = OLS_ACTIONS[ols_arm].copy()
        elif method == "full_state_oracle":
            allocation = integer_allocation(true_need)
        else:
            allocation = common_forecast_allocation(mean_need)
        if np.any(allocation < 0) or int(np.sum(allocation)) > CAPACITY:
            raise AssertionError("invalid resource allocation")

        oracle_allocation = integer_allocation(true_need)
        served = np.minimum(backlog, allocation * efficiency[t])
        backlog_after = backlog - served
        violation = (
            (served + 1e-9 < SLA_SERVICE_RATIO * arrivals[t])
            | (backlog_after > BACKLOG_LIMIT)
            | (overflow > 0.0)
        )
        if method == "ols_exp3":
            weighted_backlog = float(
                np.sum(WEIGHTS * backlog_after / BUFFER_LIMIT)
                / np.sum(WEIGHTS)
            )
            weighted_violation = float(
                np.sum(WEIGHTS * violation) / np.sum(WEIGHTS)
            )
            slot_waste = float(
                np.sum(np.maximum(allocation - true_need, 0.0)) / CAPACITY
            )
            feedback_loss = float(
                np.clip(
                    0.55 * weighted_backlog
                    + 0.30 * weighted_violation
                    + 0.15 * slot_waste,
                    0.0,
                    1.0,
                )
            )
            reward_estimate = (1.0 - feedback_loss) / ols_probability
            ols_weights[ols_arm] *= np.exp(
                ols_gamma * reward_estimate / len(OLS_ACTIONS)
            )
            ols_weights /= np.max(ols_weights)
        if t >= BURN_IN:
            measured += 1
            report_count += len(queried) + int(method == "ols_exp3")
            scaling_actions += int(np.any(allocation != previous))
            regret_sum += max(
                action_loss(true_need, allocation)
                - action_loss(true_need, oracle_allocation),
                0.0,
            )
            waste_sum += float(
                np.sum(np.maximum(allocation - true_need, 0.0)) / CAPACITY
            )
            waste_by_slice += (
                np.maximum(allocation - true_need, 0.0) / CAPACITY
            )
            allocation_sum += float(np.sum(allocation))
            backlog_sum += float(np.sum(backlog_after))
            served_sum += float(np.sum(served))
            violations += violation.astype(float)
        backlog = backlog_after
        previous = allocation

    slice_violation = violations / max(measured, 1)
    weighted_sla = float(
        np.sum(WEIGHTS * slice_violation) / np.sum(WEIGHTS)
    )
    return {
        "scenario": scenario,
        "budget": budget,
        "method": method,
        "seed": seed,
        "horizon": horizon,
        "burn_in": BURN_IN,
        "decision_regret": regret_sum / max(measured, 1),
        "sla_violation": weighted_sla,
        **{
            f"sla_violation_{name}": float(value)
            for name, value in zip(SLICES, slice_violation)
        },
        "resource_waste": waste_sum / max(measured, 1),
        **{
            f"resource_waste_{name}": float(value / max(measured, 1))
            for name, value in zip(SLICES, waste_by_slice)
        },
        "drop_fraction": dropped_sum / max(offered_sum, 1.0),
        **{
            f"drop_fraction_{name}": float(dropped / max(offered, 1.0))
            for name, dropped, offered in zip(
                SLICES, dropped_by_slice, offered_by_slice
            )
        },
        "mean_allocated_units": allocation_sum / max(measured, 1),
        "mean_backlog": backlog_sum / max(measured, 1),
        "served_fraction": served_sum / max(offered_sum, 1.0),
        "scaling_actions_per_slot": scaling_actions / max(measured, 1),
        "telemetry_reports_per_slot": report_count / max(measured, 1),
        "telemetry_bytes_per_slot": (
            BUNDLE_BYTES * report_count / max(measured, 1)
        ),
        "e_gate_alarm_slot": alarm_slot,
        "e_gate_fraction": gate_slots / horizon,
        "e_gate_false_alarm": int(
            method == "episync_egate"
            and alarm_slot >= 0
            and (
                scenario == "nominal"
                or alarm_slot < horizon // 2
            )
        ),
    }


def ci95(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean
    half = float(
        stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    )
    return mean - half, mean + half


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "decision_regret",
        "sla_violation",
        "sla_violation_embb",
        "sla_violation_urllc",
        "sla_violation_mmtc",
        "sla_violation_voip",
        "resource_waste",
        "resource_waste_embb",
        "resource_waste_urllc",
        "resource_waste_mmtc",
        "resource_waste_voip",
        "drop_fraction",
        "drop_fraction_embb",
        "drop_fraction_urllc",
        "drop_fraction_mmtc",
        "drop_fraction_voip",
        "mean_allocated_units",
        "mean_backlog",
        "served_fraction",
        "scaling_actions_per_slot",
        "telemetry_reports_per_slot",
        "telemetry_bytes_per_slot",
        "e_gate_fraction",
    )
    rows: list[dict[str, Any]] = []
    for (scenario, budget, method), group in runs.groupby(
        ["scenario", "budget", "method"]
    ):
        for metric in metrics:
            values = group[metric].to_numpy(float)
            low, high = ci95(values)
            rows.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "method": method,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": len(values),
                }
            )
    return pd.DataFrame(rows)


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    target = "episync_egate"
    rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            target_rows = runs[
                (runs.scenario == scenario)
                & (runs.budget == budget)
                & (runs.method == target)
            ]
            for baseline in METHODS:
                if baseline == target:
                    continue
                base_rows = runs[
                    (runs.scenario == scenario)
                    & (runs.budget == budget)
                    & (runs.method == baseline)
                ]
                paired = base_rows.merge(
                    target_rows, on="seed", suffixes=("_b", "_t")
                )
                for metric in PRIMARY_METRICS:
                    delta = (
                        paired[f"{metric}_b"] - paired[f"{metric}_t"]
                    ).to_numpy(float)
                    low, high = ci95(delta)
                    if np.allclose(delta, delta[0], atol=1e-12, rtol=0):
                        p_value = (
                            1.0 if abs(float(delta[0])) <= 1e-12 else 0.0
                        )
                    else:
                        p_value = float(
                            stats.ttest_rel(
                                paired[f"{metric}_b"],
                                paired[f"{metric}_t"],
                            ).pvalue
                        )
                    rows.append(
                        {
                            "scenario": scenario,
                            "budget": budget,
                            "baseline": baseline,
                            "target": target,
                            "metric": metric,
                            "paired_seeds": len(delta),
                            "baseline_minus_target": float(np.mean(delta)),
                            "ci95_low": low,
                            "ci95_high": high,
                            "p_two_sided": p_value,
                        }
                    )
    tests = pd.DataFrame(rows)
    p = tests.p_two_sided.to_numpy(float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    tests["holm_p_full_family"] = adjusted
    return tests


def pareto_flags(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            cell = summary[
                (summary.scenario == scenario)
                & (summary.budget == budget)
                & summary.metric.isin(
                    [
                        "decision_regret",
                        "resource_waste",
                        "telemetry_reports_per_slot",
                    ]
                )
            ].pivot(index="method", columns="metric", values="mean")
            for method, point in cell.iterrows():
                dominated = bool(
                    (
                        (cell.decision_regret <= point.decision_regret)
                        & (cell.resource_waste <= point.resource_waste)
                        & (
                            cell.telemetry_reports_per_slot
                            <= point.telemetry_reports_per_slot
                        )
                        & (
                            (cell.decision_regret < point.decision_regret)
                            | (cell.resource_waste < point.resource_waste)
                            | (
                                cell.telemetry_reports_per_slot
                                < point.telemetry_reports_per_slot
                            )
                        )
                    ).any()
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "budget": budget,
                        "method": method,
                        **point.to_dict(),
                        "pareto_efficient": not dominated,
                    }
                )
    return pd.DataFrame(rows)


def worker(task: tuple[str, int, str, int, int]) -> dict[str, Any]:
    return simulate(*task)


def write_report(
    out: Path,
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    pareto: pd.DataFrame,
    smoke: bool,
) -> None:
    cell = summary[
        (summary.scenario == "joint_load_radio_shift")
        & (summary.budget == 2)
        & summary.metric.isin(
            [
                "decision_regret",
                "sla_violation",
                "resource_waste",
                "drop_fraction",
                "scaling_actions_per_slot",
                "telemetry_reports_per_slot",
            ]
        )
    ].pivot(index="method", columns="metric", values="mean")
    frontier = pareto[
        (pareto.scenario == "joint_load_radio_shift")
        & (pareto.budget == 2)
        & pareto.pareto_efficient
    ]
    text = [
        "# TNSM multi-slice service-assurance benchmark",
        "",
        f"Stage: {'smoke' if smoke else 'full paired'}",
        f"Rows: {len(runs)}",
        "",
        "## Evidence boundary",
        "",
        "Trace-driven counterfactual emulator; not native O-RAN. PCLANSA and "
        "PRORL are objective-level common-task adapters, not reproductions.",
        "",
        "## Shift scenario, telemetry budget 2",
        "",
        cell.to_markdown(floatfmt=".6f"),
        "",
        "## Empirical three-objective Pareto set",
        "",
        frontier.to_markdown(index=False, floatfmt=".6f"),
        "",
        "All values were generated by the executable benchmark.",
    ]
    (out / ("REPORT_smoke.md" if smoke else "REPORT.md")).write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    seeds = args.seeds or (3 if args.smoke else 20)
    horizon = args.horizon or (500 if args.smoke else HORIZON)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            scenario,
            budget,
            method,
            SEED_BASE + 10_000 * scenario_idx + seed_idx,
            horizon,
        )
        for scenario_idx, scenario in enumerate(SCENARIOS)
        for budget in BUDGETS
        for seed_idx in range(seeds)
        for method in METHODS
    ]
    with Pool(processes=max(1, args.workers)) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=1))
    runs = pd.DataFrame(rows).sort_values(
        ["scenario", "budget", "method", "seed"]
    ).reset_index(drop=True)
    summary = summarize(runs)
    tests = paired_tests(runs)
    pareto = pareto_flags(summary)
    suffix = "_smoke" if args.smoke else ""
    runs.to_csv(args.out / f"runs{suffix}.csv", index=False)
    summary.to_csv(args.out / f"summary{suffix}.csv", index=False)
    tests.to_csv(args.out / f"paired_tests{suffix}.csv", index=False)
    pareto.to_csv(args.out / f"pareto{suffix}.csv", index=False)
    expected = len(SCENARIOS) * len(BUDGETS) * len(METHODS) * seeds
    primary_values = runs[list(PRIMARY_METRICS)].to_numpy(float)
    allocation_valid = bool(
        (runs.mean_allocated_units >= 0).all()
        and (runs.mean_allocated_units <= CAPACITY).all()
    )
    report_boundary = bool(
        np.allclose(
            runs[runs.method.isin(["equal_quota", "static_peak"])]
            .telemetry_reports_per_slot,
            0.0,
        )
        and np.allclose(
            runs[
                runs.method.isin(
                    [
                        "reactive_kpi_full",
                        "pclansa_full",
                        "full_state_oracle",
                    ]
                )
            ].telemetry_reports_per_slot,
            4.0,
        )
        and (
            runs[
                runs.method.isin(
                    [
                        "pclansa_budgeted",
                        "prorl_mpc",
                        "ols_exp3",
                        "round_robin",
                        "max_uncertainty",
                        "voi_only",
                        "episync_egate",
                    ]
                )
            ].telemetry_reports_per_slot
            <= runs[
                runs.method.isin(
                    [
                        "pclansa_budgeted",
                        "prorl_mpc",
                        "ols_exp3",
                        "round_robin",
                        "max_uncertainty",
                        "voi_only",
                        "episync_egate",
                    ]
                )
            ].budget
            + 1e-12
        ).all()
    )
    ols_feedback_budget_valid = bool(
        np.allclose(
            runs[runs.method == "ols_exp3"].telemetry_reports_per_slot,
            runs[runs.method == "ols_exp3"].budget,
        )
    )
    qa = {
        "status": "pass"
        if (
            len(runs) == expected
            and runs.groupby(
                ["scenario", "budget", "method"]
            ).seed.nunique().eq(seeds).all()
            and np.isfinite(primary_values).all()
            and allocation_valid
            and report_boundary
            and ols_feedback_budget_valid
        )
        else "fail",
        "rows": len(runs),
        "expected_rows": expected,
        "cells": int(
            runs.groupby(["scenario", "budget", "method"]).ngroups
        ),
        "seeds_per_cell": sorted(
            runs.groupby(
                ["scenario", "budget", "method"]
            ).seed.nunique().unique().tolist()
        ),
        "nan_primary_metrics": int(
            runs[list(PRIMARY_METRICS)].isna().sum().sum()
        ),
        "allocation_valid": allocation_valid,
        "report_boundary_valid": report_boundary,
        "ols_feedback_budget_valid": ols_feedback_budget_valid,
    }
    (args.out / f"qa{suffix}.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment": "TNSM trace-driven multi-slice service assurance",
        "smoke": args.smoke,
        "methods": list(METHODS),
        "slices": list(SLICES),
        "scenarios": list(SCENARIOS),
        "budgets": list(BUDGETS),
        "seeds": seeds,
        "seed_base": SEED_BASE,
        "horizon": horizon,
        "burn_in": BURN_IN,
        "capacity_units": CAPACITY,
        "bundle_bytes_accounting": BUNDLE_BYTES,
        "source_trace_doi": "10.5281/zenodo.17092369",
        "source_trace_license": "CC BY 4.0",
        "baseline_sources": {
            "pclansa": "10.1109/TNSM.2025.3635028",
            "prorl": "10.1109/TNSM.2024.3373606",
            "ols_exp3": "10.1109/TNSM.2025.3603391",
        },
        "evidence_boundary": "counterfactual emulator, not native O-RAN",
        "adapter_boundary": {
            "pclansa": "forecast/KPI/scaling objective adapter, not reproduction",
            "prorl": "one-step multi-objective adapter, not trained PRORL agent",
            "ols_exp3": "finite-action EXP3 adapter with charged aggregate feedback",
        },
        "script_sha256": sha256(Path(__file__)),
        "trace_driver_sha256": sha256(
            ROOT / "experiments" / "run_trace_packet_emulator.py"
        ),
    }
    (args.out / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(args.out, runs, summary, pareto, args.smoke)
    print(json.dumps(qa), flush=True)
    return 0 if qa["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

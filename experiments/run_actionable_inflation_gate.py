"""Pre-registered development study for EpiSync-A.

EpiSync-A retains the locked sequential e-gate but replaces its post-alarm
maximum-uncertainty reservation with an action-boundary value computed under
the largest variance-inflation alternative already present in the e-process.

The existing simulators are imported without modification.  Their selection
functions are patched only inside each worker for the EpiSync-A row, preserving
the source hashes attached to all earlier result manifests.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import pilot_active_sync as control
import run_ran_trace_replay as ran
import run_trace_packet_emulator as packet


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "actionable_inflation_dev"
PREREG = ROOT / "research" / "ACTIONABLE_INFLATION_GATE_PREREG.md"
RHO_MAX = 2.0

CONTROL_SEEDS = tuple(range(10_500_000, 10_500_005))
RAN_SEED_BASES = {
    "throughput_opportunity": 10_600_000,
    "service_urgency": 10_610_000,
}
PACKET_SEED_BASES = {
    "nominal": 10_700_000,
    "load_interference_shift": 10_710_000,
}
METHODS = ("voi_only", "egate", "fixed", "efe", "round_robin", "actionable")

CONTROL_METHOD_MAP = {
    "voi_only": "episync_voi",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "aif_efe_proxy",
    "round_robin": "round_robin",
    "actionable": "episync_egate",
}
TRACE_METHOD_MAP = {
    "voi_only": "voi_only",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "efe_proxy",
    "round_robin": "round_robin",
    "actionable": "episync_egate",
}

ORIGINAL_CONTROL_CHOOSE = control.choose_queries
ORIGINAL_RAN_SELECT = ran.select_queries
ORIGINAL_PACKET_SELECT = packet.select_queries

CONTROL_DIAG: dict[str, int] = {}
RAN_DIAG: dict[str, int] = {}
PACKET_DIAG: dict[str, int] = {}

_RAN_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
_PACKET_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _topm_values_control(
    mean: np.ndarray,
    var: np.ndarray,
    available: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    selected_count: int,
    rho: float,
) -> np.ndarray:
    score_mu = mean @ weights
    selected = control.top_set(score_mu, selected_count)
    selected_mask = np.zeros(len(score_mu), dtype=bool)
    selected_mask[selected] = True
    excluded = np.flatnonzero(~selected_mask)
    weakest_selected = float(np.min(score_mu[selected]))
    strongest_excluded = float(np.max(score_mu[excluded]))
    stressed_var = rho * var
    values = np.full(len(score_mu), -np.inf)
    for i in np.flatnonzero(available):
        update_var = float(
            np.sum(
                (weights * weights)
                * (stressed_var[i] * stressed_var[i])
                / (stressed_var[i] + obs_var)
            )
        )
        update_std = np.sqrt(max(update_var, 1e-12))
        if selected_mask[i]:
            values[i] = control.positive_part_expectation(
                score_mu[i],
                update_std,
                strongest_excluded,
                upper=False,
            )
        else:
            values[i] = control.positive_part_expectation(
                score_mu[i],
                update_std,
                weakest_selected,
                upper=True,
            )
    return values


def actionable_control_choose(
    method: str,
    budget: int,
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    rr_cursor: int,
    true_state: np.ndarray,
    obs_noise: np.ndarray,
    random_priority: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    m: int,
    observation_state: np.ndarray | None = None,
    query_success: np.ndarray | None = None,
    additional_obs_var: np.ndarray | None = None,
    exploration_queries: int = 1,
    rollout_model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    rollout_discount: float = 0.95,
    rollout_candidate_limit: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if method != "episync_egate" or exploration_queries <= 0:
        return ORIGINAL_CONTROL_CHOOSE(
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
            observation_state=observation_state,
            query_success=query_success,
            additional_obs_var=additional_obs_var,
            exploration_queries=exploration_queries,
            rollout_model=rollout_model,
            rollout_discount=rollout_discount,
            rollout_candidate_limit=rollout_candidate_limit,
        )

    CONTROL_DIAG["post_alarm_slots"] += 1
    if observation_state is None:
        observation_state = true_state
    if query_success is None:
        query_success = np.ones(mean.shape[0], dtype=bool)
    if additional_obs_var is None:
        additional_obs_var = np.zeros_like(obs_var)
    effective_obs_var = obs_var + additional_obs_var
    available = np.ones(mean.shape[0], dtype=bool)
    queried: list[int] = []

    for _ in range(budget):
        nominal = _topm_values_control(
            mean, var, available, effective_obs_var, weights, m, 1.0
        )
        robust = _topm_values_control(
            mean, var, available, effective_obs_var, weights, m, RHO_MAX
        )
        nominal_idx = int(np.argmax(nominal))
        idx = int(np.argmax(robust))
        CONTROL_DIAG["post_alarm_decisions"] += 1
        CONTROL_DIAG["robust_switches"] += int(idx != nominal_idx)

        if query_success[idx]:
            gain = var[idx] / (var[idx] + effective_obs_var)
            observation = observation_state[idx] + obs_noise[idx]
            mean[idx] = mean[idx] + gain * (observation - mean[idx])
            var[idx] = np.maximum((1.0 - gain) * var[idx], 1e-10)
        queried.append(idx)
        available[idx] = False
        ages[idx] = 0

    rr_cursor = (rr_cursor + budget) % mean.shape[0]
    return mean, var, np.asarray(queried, dtype=int), rr_cursor


def _top1_values_ran(
    active_idx: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    weights: np.ndarray,
    obs_var: np.ndarray,
    rho: float,
) -> np.ndarray:
    score_mu = mean @ weights
    winner = int(active_idx[np.argmax(score_mu[active_idx])])
    rivals = active_idx[active_idx != winner]
    rival_boundary = float(np.max(score_mu[rivals]))
    stressed_var = rho * var
    posterior_mean_var = np.sum(
        (weights * weights)
        * (stressed_var * stressed_var)
        / (stressed_var + obs_var),
        axis=1,
    )
    values = np.full(ran.UE_COUNT, -np.inf)
    for i in active_idx:
        sigma = np.sqrt(max(float(posterior_mean_var[i]), 1e-12))
        if i == winner:
            values[i] = ran.positive_part(
                score_mu[i], sigma, rival_boundary, upper=False
            )
        else:
            values[i] = ran.positive_part(
                score_mu[i], sigma, score_mu[winner], upper=True
            )
    return values


def actionable_ran_select(
    method: str,
    active_idx: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
    obs_var: np.ndarray,
    process_var: np.ndarray,
    exploration_active: bool = False,
) -> list[int]:
    if method != "episync_egate" or not exploration_active:
        return ORIGINAL_RAN_SELECT(
            method,
            active_idx,
            mean,
            var,
            ages,
            weights,
            rng,
            obs_var,
            process_var,
            exploration_active=exploration_active,
        )

    RAN_DIAG["post_alarm_slots"] += 1
    available = set(int(i) for i in active_idx)
    queried: list[int] = []
    nominal = _top1_values_ran(
        active_idx, mean, var, weights, obs_var, 1.0
    )
    robust = _top1_values_ran(
        active_idx, mean, var, weights, obs_var, RHO_MAX
    )
    for _ in range(min(ran.BUDGET, len(available))):
        idxs = np.asarray(sorted(available), dtype=int)
        nominal_idx = int(idxs[np.argmax(nominal[idxs])])
        idx = int(idxs[np.argmax(robust[idxs])])
        RAN_DIAG["post_alarm_decisions"] += 1
        RAN_DIAG["robust_switches"] += int(idx != nominal_idx)
        queried.append(idx)
        available.remove(idx)
    return queried


def _topm_values_packet(
    active: np.ndarray,
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    rho: float,
) -> np.ndarray:
    stressed_q = rho * var_q
    stressed_c = rho * var_c
    score_mean, score_var = packet.score_moments(
        mean_q, stressed_q, mean_c, stressed_c
    )
    selected = active[np.argsort(score_mean[active])[-packet.SCHEDULED :]]
    selected_mask = np.zeros(packet.UE_COUNT, dtype=bool)
    selected_mask[selected] = True
    excluded = active[~selected_mask[active]]
    weakest_selected = float(np.min(score_mean[selected]))
    strongest_excluded = float(np.max(score_mean[excluded]))
    post_q = stressed_q * 0.25 / (stressed_q + 0.25)
    post_c = stressed_c * 0.25 / (stressed_c + 0.25)
    _, post_score_var = packet.score_moments(
        mean_q, post_q, mean_c, post_c
    )
    update_std = np.sqrt(np.maximum(score_var - post_score_var, 1e-9))
    values = np.full(packet.UE_COUNT, -np.inf)
    for i in active:
        if selected_mask[i]:
            values[i] = packet.positive_part(
                score_mean[i],
                update_std[i],
                strongest_excluded,
                upper=False,
            )
        else:
            values[i] = packet.positive_part(
                score_mean[i],
                update_std[i],
                weakest_selected,
                upper=True,
            )
    return values


def actionable_packet_select(
    method: str,
    active: np.ndarray,
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    ages: np.ndarray,
    true_q: np.ndarray,
    true_c: np.ndarray,
    predicted_arrivals: np.ndarray,
    policy_rng: np.random.Generator,
    exploration_active: bool = False,
) -> list[int]:
    if method != "episync_egate" or not exploration_active:
        return ORIGINAL_PACKET_SELECT(
            method,
            active,
            mean_q,
            var_q,
            mean_c,
            var_c,
            ages,
            true_q,
            true_c,
            predicted_arrivals,
            policy_rng,
            exploration_active=exploration_active,
        )

    PACKET_DIAG["post_alarm_slots"] += 1
    available = set(int(i) for i in active)
    queried: list[int] = []
    for _ in range(min(packet.BUDGET, len(available))):
        idxs = np.asarray(sorted(available), dtype=int)
        nominal = _topm_values_packet(
            active, mean_q, var_q, mean_c, var_c, 1.0
        )
        robust = _topm_values_packet(
            active, mean_q, var_q, mean_c, var_c, RHO_MAX
        )
        nominal_idx = int(idxs[np.argmax(nominal[idxs])])
        idx = int(idxs[np.argmax(robust[idxs])])
        PACKET_DIAG["post_alarm_decisions"] += 1
        PACKET_DIAG["robust_switches"] += int(idx != nominal_idx)

        mean_q[idx] = true_q[idx]
        mean_c[idx] = true_c[idx]
        var_q[idx] = 0.25
        var_c[idx] = 0.25
        ages[idx] = 0
        queried.append(idx)
        available.remove(idx)
    return queried


def _diag_reset(target: dict[str, int]) -> None:
    target.clear()
    target.update(
        {
            "post_alarm_slots": 0,
            "post_alarm_decisions": 0,
            "robust_switches": 0,
        }
    )


def _attach_diag(row: dict[str, Any], diag: dict[str, int]) -> dict[str, Any]:
    row.update(diag)
    decisions = diag["post_alarm_decisions"]
    row["robust_switch_fraction"] = (
        diag["robust_switches"] / decisions if decisions else 0.0
    )
    return row


def controlled_worker(
    task: tuple[str, int, int, str]
) -> dict[str, Any]:
    scenario, budget, seed, label = task
    internal = CONTROL_METHOD_MAP[label]
    _diag_reset(CONTROL_DIAG)
    control.choose_queries = (
        actionable_control_choose
        if label == "actionable"
        else ORIGINAL_CONTROL_CHOOSE
    )
    try:
        cfg = control.Config(
            horizon=1800,
            burn_in=200,
            seeds=len(CONTROL_SEEDS),
            budgets=(2, 3, 4),
        )
        row = control.simulate_run(cfg, internal, budget, scenario, seed)
    finally:
        control.choose_queries = ORIGINAL_CONTROL_CHOOSE
    row["method"] = label
    return _attach_diag(row, CONTROL_DIAG)


def ran_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _RAN_CACHE
    score_name, seed, label = task
    internal = TRACE_METHOD_MAP[label]
    _diag_reset(RAN_DIAG)
    ran.select_queries = (
        actionable_ran_select if label == "actionable" else ORIGINAL_RAN_SELECT
    )
    try:
        if _RAN_CACHE is None:
            _RAN_CACHE = ran.build_panel()
        panel, active, _, metadata = _RAN_CACHE
        row = ran.simulate(
            panel,
            active,
            ran.SCORE_WEIGHTS[score_name],
            np.asarray(metadata["process_var"]),
            np.asarray(metadata["obs_var"]),
            internal,
            seed,
        )
    finally:
        ran.select_queries = ORIGINAL_RAN_SELECT
    row["method"] = label
    row["score_definition"] = score_name
    return _attach_diag(row, RAN_DIAG)


def packet_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _PACKET_CACHE
    scenario, seed, label = task
    internal = TRACE_METHOD_MAP[label]
    _diag_reset(PACKET_DIAG)
    packet.select_queries = (
        actionable_packet_select
        if label == "actionable"
        else ORIGINAL_PACKET_SELECT
    )
    try:
        if _PACKET_CACHE is None:
            _PACKET_CACHE = packet.build_trace_drivers()
        arrivals, service, valid, _ = _PACKET_CACHE
        row = packet.simulate(
            arrivals,
            service,
            valid,
            scenario,
            internal,
            seed,
            packet.HORIZON,
        )
    finally:
        packet.select_queries = ORIGINAL_PACKET_SELECT
    row["method"] = label
    return _attach_diag(row, PACKET_DIAG)


def run_parallel(
    worker: Any, tasks: list[Any], workers: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, row in enumerate(executor.map(worker, tasks, chunksize=1), 1):
            rows.append(row)
            if index % max(1, len(tasks) // 10) == 0:
                print(f"progress {index}/{len(tasks)}", flush=True)
    return rows


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, np.nan, np.nan
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def summarize(
    runs: pd.DataFrame,
    group_cols: list[str],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in runs.groupby(group_cols + ["method"], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols + ["method"], keys))
        for metric in metrics:
            mean, low, high = mean_ci(group[metric].to_numpy(float))
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": group.seed.nunique(),
                }
            )
    return pd.DataFrame(rows)


def paired_effects(
    runs: pd.DataFrame,
    group_cols: list[str],
    metric: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in runs.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        target = group[group.method == "actionable"][["seed", metric]].rename(
            columns={metric: "target"}
        )
        for baseline in METHODS[:-1]:
            base = group[group.method == baseline][["seed", metric]].rename(
                columns={metric: "baseline"}
            )
            paired = target.merge(base, on="seed", validate="one_to_one")
            effect = paired.baseline.to_numpy() - paired.target.to_numpy()
            mean, low, high = mean_ci(effect)
            rows.append(
                {
                    **dict(zip(group_cols, keys)),
                    "metric": metric,
                    "baseline": baseline,
                    "paired_seeds": len(effect),
                    "baseline_minus_actionable": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_two_sided": float(
                        stats.ttest_rel(paired.baseline, paired.target).pvalue
                    ),
                }
            )
    return pd.DataFrame(rows)


def paired_mean(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    baseline: str,
    target: str = "actionable",
    metric: str = "decision_regret",
) -> float:
    work = runs.copy()
    for column, value in filters.items():
        work = work[work[column] == value]
    left = work[work.method == baseline][["seed", metric]].rename(
        columns={metric: "baseline"}
    )
    right = work[work.method == target][["seed", metric]].rename(
        columns={metric: "target"}
    )
    paired = left.merge(right, on="seed", validate="one_to_one")
    return float((paired.baseline - paired.target).mean())


def evaluate_gates(
    controlled: pd.DataFrame,
    ran_runs: pd.DataFrame,
    packet_runs: pd.DataFrame,
) -> dict[str, Any]:
    expected = {
        "controlled": 2 * 3 * len(CONTROL_SEEDS) * len(METHODS),
        "ran": 2 * 5 * len(METHODS),
        "packet": 2 * 5 * len(METHODS),
    }
    integrity = (
        len(controlled) == expected["controlled"]
        and len(ran_runs) == expected["ran"]
        and len(packet_runs) == expected["packet"]
        and np.isfinite(controlled.decision_regret).all()
        and np.isfinite(ran_runs.decision_regret).all()
        and np.isfinite(packet_runs.decision_regret).all()
    )

    stationary = controlled[controlled.scenario == "stationary"]
    no_alarm_actionable = stationary[
        (stationary.method == "actionable")
        & (stationary.e_gate_alarm_slot < 0)
    ][["seed", "budget", "decision_regret"]]
    pure = stationary[stationary.method == "voi_only"][
        ["seed", "budget", "decision_regret"]
    ]
    null_pair = no_alarm_actionable.merge(
        pure,
        on=["seed", "budget"],
        suffixes=("_actionable", "_pure"),
        validate="one_to_one",
    )
    null_identity = bool(
        len(null_pair) == len(no_alarm_actionable)
        and np.array_equal(
            null_pair.decision_regret_actionable.to_numpy(),
            null_pair.decision_regret_pure.to_numpy(),
        )
    )

    controlled_voi_effects = {
        str(budget): paired_mean(
            controlled,
            {"scenario": "shift", "budget": budget},
            "voi_only",
        )
        for budget in (2, 3, 4)
    }
    controlled_egate_effects = {
        str(budget): paired_mean(
            controlled,
            {"scenario": "shift", "budget": budget},
            "egate",
        )
        for budget in (2, 3, 4)
    }
    controlled_usefulness = (
        sum(value > 0.0 for value in controlled_voi_effects.values()) >= 2
        and np.mean(list(controlled_egate_effects.values())) >= 0.0
    )

    ran_effects = {
        score_name: paired_mean(
            ran_runs,
            {"score_definition": score_name},
            "voi_only",
        )
        for score_name in RAN_SEED_BASES
    }
    ran_harm_avoidance = all(value >= 0.0 for value in ran_effects.values())

    packet_filter = {"scenario": "load_interference_shift"}
    packet_action_gain = paired_mean(
        packet_runs, packet_filter, "voi_only", target="actionable"
    )
    packet_egate_gain = paired_mean(
        packet_runs, packet_filter, "voi_only", target="egate"
    )
    actionable_mean = float(
        packet_runs[
            (packet_runs.scenario == "load_interference_shift")
            & (packet_runs.method == "actionable")
        ].decision_regret.mean()
    )
    egate_mean = float(
        packet_runs[
            (packet_runs.scenario == "load_interference_shift")
            & (packet_runs.method == "egate")
        ].decision_regret.mean()
    )
    packet_retention = bool(
        packet_egate_gain > 0.0
        and packet_action_gain >= 0.5 * packet_egate_gain
        and actionable_mean <= 1.10 * egate_mean
    )

    total_switches = int(
        controlled[
            controlled.method == "actionable"
        ].robust_switches.sum()
        + packet_runs[
            packet_runs.method == "actionable"
        ].robust_switches.sum()
    )
    nontrivial = total_switches > 0

    gates = {
        "G1_integrity": {
            "pass": bool(integrity),
            "observed_rows": {
                "controlled": len(controlled),
                "ran": len(ran_runs),
                "packet": len(packet_runs),
            },
            "expected_rows": expected,
        },
        "G2_null_identity": {
            "pass": null_identity,
            "no_alarm_pairs": len(null_pair),
        },
        "G3_controlled_usefulness": {
            "pass": bool(controlled_usefulness),
            "voi_minus_actionable": controlled_voi_effects,
            "egate_minus_actionable": controlled_egate_effects,
        },
        "G4_ran_harm_avoidance": {
            "pass": bool(ran_harm_avoidance),
            "voi_minus_actionable": ran_effects,
        },
        "G5_packet_benefit_retention": {
            "pass": packet_retention,
            "pure_minus_actionable": packet_action_gain,
            "pure_minus_egate": packet_egate_gain,
            "actionable_mean": actionable_mean,
            "egate_mean": egate_mean,
        },
        "G6_nontrivial_mechanism": {
            "pass": nontrivial,
            "robust_switches": total_switches,
        },
    }
    return {
        "promotion_pass": all(item["pass"] for item in gates.values()),
        "gates": gates,
    }


def write_findings(
    decision: dict[str, Any],
    controlled_tests: pd.DataFrame,
    ran_tests: pd.DataFrame,
    packet_tests: pd.DataFrame,
) -> None:
    lines = [
        "# EpiSync-A Actionable-Inflation Development Findings",
        "",
        "Date: 2026-07-20",
        "",
        f"Promotion decision: **{'PASS' if decision['promotion_pass'] else 'FAIL'}**",
        "",
        "## Locked development gates",
        "",
    ]
    for name, result in decision["gates"].items():
        lines.append(
            f"- **{name}: {'PASS' if result['pass'] else 'FAIL'}** — "
            f"`{json.dumps({k: v for k, v in result.items() if k != 'pass'}, ensure_ascii=False)}`"
        )
    lines.extend(
        [
            "",
            "## Controlled paired effects",
            "",
            controlled_tests.to_markdown(index=False, floatfmt=".6f"),
            "",
            "## RAN paired effects",
            "",
            ran_tests.to_markdown(index=False, floatfmt=".6f"),
            "",
            "## Packet paired effects",
            "",
            packet_tests.to_markdown(index=False, floatfmt=".6f"),
            "",
            "Positive baseline-minus-actionable effects favor EpiSync-A.  This "
            "five-seed screen is developmental; its confidence intervals are "
            "descriptive and do not support a confirmatory significance claim.",
            "",
        ]
    )
    (ROOT / "research" / "ACTIONABLE_INFLATION_GATE_FINDINGS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(1, os.cpu_count() or 1))
    print(f"workers={workers}", flush=True)

    controlled_tasks = [
        (scenario, budget, seed, method)
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
        for seed in CONTROL_SEEDS
        for method in METHODS
    ]
    controlled_runs = pd.DataFrame(
        run_parallel(controlled_worker, controlled_tasks, workers)
    )
    controlled_runs.to_csv(OUT / "runs_controlled.csv", index=False)
    controlled_summary = summarize(
        controlled_runs,
        ["scenario", "budget"],
        (
            "decision_regret",
            "post_shift_regret",
            "exact_action_agreement",
            "state_mse",
            "robust_switch_fraction",
        ),
    )
    controlled_summary.to_csv(OUT / "summary_controlled.csv", index=False)
    controlled_tests = paired_effects(
        controlled_runs, ["scenario", "budget"], "decision_regret"
    )
    controlled_tests.to_csv(OUT / "paired_controlled.csv", index=False)

    ran_tasks = [
        (score_name, base + seed_index, method)
        for score_name, base in RAN_SEED_BASES.items()
        for seed_index in range(5)
        for method in METHODS
    ]
    ran_runs = pd.DataFrame(run_parallel(ran_worker, ran_tasks, workers))
    ran_runs.to_csv(OUT / "runs_ran.csv", index=False)
    ran_summary = summarize(
        ran_runs,
        ["score_definition"],
        (
            "decision_regret",
            "exact_action_agreement",
            "score_mse",
            "robust_switch_fraction",
        ),
    )
    ran_summary.to_csv(OUT / "summary_ran.csv", index=False)
    ran_tests = paired_effects(
        ran_runs, ["score_definition"], "decision_regret"
    )
    ran_tests.to_csv(OUT / "paired_ran.csv", index=False)

    packet_tasks = [
        (scenario, base + seed_index, method)
        for scenario, base in PACKET_SEED_BASES.items()
        for seed_index in range(5)
        for method in METHODS
    ]
    packet_runs = pd.DataFrame(
        run_parallel(packet_worker, packet_tasks, workers)
    )
    packet_runs.to_csv(OUT / "runs_packet.csv", index=False)
    packet_summary = summarize(
        packet_runs,
        ["scenario"],
        (
            "decision_regret",
            "mean_packet_delay_slots",
            "p95_packet_delay_slots",
            "goodput_packets_per_slot",
            "drop_rate",
            "robust_switch_fraction",
        ),
    )
    packet_summary.to_csv(OUT / "summary_packet.csv", index=False)
    packet_tests = paired_effects(
        packet_runs, ["scenario"], "decision_regret"
    )
    packet_tests.to_csv(OUT / "paired_packet.csv", index=False)

    decision = evaluate_gates(controlled_runs, ran_runs, packet_runs)
    (OUT / "gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    write_findings(decision, controlled_tests, ran_tests, packet_tests)

    manifest = {
        "experiment": "EpiSync-A actionable variance-inflation development",
        "preregistration": str(PREREG.relative_to(ROOT)),
        "rho_max": RHO_MAX,
        "methods": list(METHODS),
        "controlled_seeds": [CONTROL_SEEDS[0], CONTROL_SEEDS[-1]],
        "ran_seed_bases": RAN_SEED_BASES,
        "packet_seed_bases": PACKET_SEED_BASES,
        "expected_rows": {
            "controlled": len(controlled_tasks),
            "ran": len(ran_tasks),
            "packet": len(packet_tasks),
        },
        "config": asdict(
            control.Config(
                horizon=1800,
                burn_in=200,
                seeds=len(CONTROL_SEEDS),
                budgets=(2, 3, 4),
            )
        ),
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "preregistration": sha256(PREREG),
            "gate": sha256(ROOT / "experiments" / "sequential_e_gate.py"),
            "controlled": sha256(
                ROOT / "experiments" / "pilot_active_sync.py"
            ),
            "ran": sha256(
                ROOT / "experiments" / "run_ran_trace_replay.py"
            ),
            "packet": sha256(
                ROOT / "experiments" / "run_trace_packet_emulator.py"
            ),
        },
        "promotion_pass": decision["promotion_pass"],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"promotion_pass={decision['promotion_pass']}; outputs={OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()

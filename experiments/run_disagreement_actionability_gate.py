"""Locked development study for the EpiTwin-S disagreement-conditioned shadow gate.

The mismatch e-process is unchanged.  Once it alarms, a delayed complete-state
audit compares pure decision VoI (V) with reserve-one exploration (X).  The
current slot always uses the mode selected before that slot's audit is revealed.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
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
from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "disagreement_actionability_dev"
PREREG = ROOT / "research" / "DISAGREEMENT_ACTIONABILITY_PREREG.md"

CONTROL_SEEDS = tuple(range(11_200_000, 11_200_005))
RAN_SEED_BASES = {
    "throughput_opportunity": 11_300_000,
    "service_urgency": 11_310_000,
}
PACKET_SEED_BASES = {
    "nominal": 11_400_000,
    "load_interference_shift": 11_410_000,
}
METHODS = ("voi_only", "egate", "fixed", "efe", "round_robin", "shadow")
CONTROL_METHOD_MAP = {
    "voi_only": "episync_voi",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "aif_efe_proxy",
    "round_robin": "round_robin",
    "shadow": "episync_egate",
}
TRACE_METHOD_MAP = {
    "voi_only": "voi_only",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "efe_proxy",
    "round_robin": "round_robin",
    "shadow": "episync_egate",
}

ORIGINAL_CONTROL_CHOOSE = control.choose_queries
ORIGINAL_RAN_SELECT = ran.select_queries
ORIGINAL_PACKET_SELECT = packet.select_queries
_RAN_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
_PACKET_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None


@dataclass
class ActionabilityGate:
    beta: float = 0.025
    lambdas: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
    audits: int = 0
    d_sum: float = 0.0
    alarmed: bool = False
    alarm_audit: int = -1
    max_log_e: float = 0.0
    _log_components: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._log_components = np.zeros(len(self.lambdas), dtype=float)

    def update(self, difference: float) -> bool:
        if self.alarmed:
            return True
        if not np.isfinite(difference) or not -1.0 <= difference <= 1.0:
            raise ValueError(f"invalid paired relative difference: {difference}")
        lam = np.asarray(self.lambdas)
        self.audits += 1
        self.d_sum += float(difference)
        self._log_components += -lam * difference - 0.5 * lam * lam
        log_e = float(
            np.logaddexp.reduce(self._log_components) - np.log(len(lam))
        )
        self.max_log_e = max(self.max_log_e, log_e)
        if log_e >= np.log(1.0 / self.beta):
            self.alarmed = True
            self.alarm_audit = self.audits
        return self.alarmed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_difference(loss_x: float, loss_v: float) -> float:
    denominator = max(loss_x, loss_v)
    if denominator <= 0.0:
        return 0.0
    return float(np.clip((loss_x - loss_v) / denominator, -1.0, 1.0))



def update_if_disagreement(
    state: dict[str, Any],
    gate: ActionabilityGate,
    queries_v: Any,
    queries_x: Any,
    loss_x: float,
    loss_v: float,
) -> bool:
    """Advance the evidence clock only when modes predictably disagree."""
    q_v = tuple(sorted(int(i) for i in queries_v))
    q_x = tuple(sorted(int(i) for i in queries_x))
    if q_v == q_x:
        state["skipped_agreements"] += 1
        return gate.alarmed
    state["eligible_disagreements"] += 1
    return gate.update(relative_difference(loss_x, loss_v))
def topm_regret(
    true_scores: np.ndarray,
    predicted_scores: np.ndarray,
    active: np.ndarray,
    selected_count: int,
) -> float:
    oracle = active[np.argsort(true_scores[active])[-selected_count:]]
    action = active[np.argsort(predicted_scores[active])[-selected_count:]]
    return max(
        0.0,
        float(np.sum(true_scores[oracle]) - np.sum(true_scores[action])),
    )


def new_state() -> dict[str, Any]:
    return {
        "slot": -1,
        "mismatch_slots": 0,
        "reserve_slots": 0,
        "audit_delay_violations": 0,
        "eligible_disagreements": 0,
        "skipped_agreements": 0,
        "action_alarm_slot": -1,
        "gate": ActionabilityGate(),
    }


CONTROL_STATE: dict[str, Any] = new_state()
PACKET_STATE: dict[str, Any] = new_state()


def attach_diag(row: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    gate: ActionabilityGate = state["gate"]
    horizon = int(row.get("horizon", 1))
    row.update(
        {
            "actionability_alarm": int(gate.alarmed),
            "actionability_alarm_slot": int(state["action_alarm_slot"]),
            "actionability_alarm_audit": int(gate.alarm_audit),
            "actionability_audits": int(gate.audits),
            "actionability_mean_d": (
                gate.d_sum / gate.audits if gate.audits else 0.0
            ),
            "actionability_max_log_e": float(gate.max_log_e),
            "reserve_slots": int(state["reserve_slots"]),
            "reserve_fraction": state["reserve_slots"] / max(horizon, 1),
            "audit_delay_violations": int(state["audit_delay_violations"]),
            "eligible_disagreements": int(state["eligible_disagreements"]),
            "skipped_agreements": int(state["skipped_agreements"]),
        }
    )
    return row


def dual_control_choose(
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
    exploration_mode: str = "max_uncertainty",
    exploration_inflation: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    CONTROL_STATE["slot"] += 1
    common = dict(
        observation_state=observation_state,
        query_success=query_success,
        additional_obs_var=additional_obs_var,
        rollout_model=rollout_model,
        rollout_discount=rollout_discount,
        rollout_candidate_limit=rollout_candidate_limit,
        exploration_mode=exploration_mode,
        exploration_inflation=exploration_inflation,
    )
    if method != "episync_egate" or exploration_queries <= 0:
        return ORIGINAL_CONTROL_CHOOSE(
            method, budget, mean, var, ages, rr_cursor, true_state, obs_noise,
            random_priority, obs_var, weights, m,
            exploration_queries=exploration_queries, **common,
        )

    CONTROL_STATE["mismatch_slots"] += 1
    action_gate: ActionabilityGate = CONTROL_STATE["gate"]
    if action_gate.alarmed:
        CONTROL_STATE["reserve_slots"] += 1
        return ORIGINAL_CONTROL_CHOOSE(
            "episync", budget, mean, var, ages, rr_cursor, true_state,
            obs_noise, random_priority, obs_var, weights, m,
            exploration_queries=1, **common,
        )

    outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]] = {}
    for label, internal, reserve in (
        ("v", "episync_voi", 0),
        ("x", "episync", 1),
    ):
        mean_copy, var_copy, ages_copy = mean.copy(), var.copy(), ages.copy()
        result = ORIGINAL_CONTROL_CHOOSE(
            internal, budget, mean_copy, var_copy, ages_copy, rr_cursor,
            true_state, obs_noise, random_priority, obs_var, weights, m,
            exploration_queries=reserve, **common,
        )
        outputs[label] = (*result, ages_copy)

    true_scores = true_state @ weights
    active = np.arange(len(true_scores))
    loss_v = topm_regret(true_scores, outputs["v"][0] @ weights, active, m)
    loss_x = topm_regret(true_scores, outputs["x"][0] @ weights, active, m)
    chosen = outputs["v"]  # The audit below can only affect the next slot.
    ages[:] = chosen[4]
    was_alarmed = action_gate.alarmed
    update_if_disagreement(
        CONTROL_STATE, action_gate, outputs["v"][2], outputs["x"][2],
        loss_x, loss_v,
    )
    if action_gate.alarmed and not was_alarmed:
        CONTROL_STATE["action_alarm_slot"] = CONTROL_STATE["slot"]
    return chosen[0], chosen[1], chosen[2], chosen[3]


def dual_packet_select(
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
    PACKET_STATE["slot"] += 1
    if method != "episync_egate" or not exploration_active:
        return ORIGINAL_PACKET_SELECT(
            method, active, mean_q, var_q, mean_c, var_c, ages, true_q,
            true_c, predicted_arrivals, policy_rng,
            exploration_active=exploration_active,
        )

    PACKET_STATE["mismatch_slots"] += 1
    action_gate: ActionabilityGate = PACKET_STATE["gate"]
    if action_gate.alarmed:
        PACKET_STATE["reserve_slots"] += 1
        return ORIGINAL_PACKET_SELECT(
            "episync", active, mean_q, var_q, mean_c, var_c, ages, true_q,
            true_c, predicted_arrivals, policy_rng, exploration_active=True,
        )

    outputs: dict[str, tuple[list[int], tuple[np.ndarray, ...]]] = {}
    for label, internal in (("v", "voi_only"), ("x", "episync")):
        copies = (
            mean_q.copy(), var_q.copy(), mean_c.copy(), var_c.copy(), ages.copy()
        )
        queries = ORIGINAL_PACKET_SELECT(
            internal, active, copies[0], copies[1], copies[2], copies[3],
            copies[4], true_q, true_c, predicted_arrivals, policy_rng,
            exploration_active=(label == "x"),
        )
        outputs[label] = (queries, copies)

    true_scores = true_q * true_c
    score_v, _ = packet.score_moments(*outputs["v"][1][:4])
    score_x, _ = packet.score_moments(*outputs["x"][1][:4])
    loss_v = topm_regret(
        true_scores, score_v, active, packet.SCHEDULED
    )
    loss_x = topm_regret(
        true_scores, score_x, active, packet.SCHEDULED
    )
    chosen_queries, chosen = outputs["v"]
    mean_q[:], var_q[:], mean_c[:], var_c[:], ages[:] = chosen
    was_alarmed = action_gate.alarmed
    update_if_disagreement(
        PACKET_STATE, action_gate, outputs["v"][0], outputs["x"][0],
        loss_x, loss_v,
    )
    if action_gate.alarmed and not was_alarmed:
        PACKET_STATE["action_alarm_slot"] = PACKET_STATE["slot"]
    return chosen_queries


def apply_ran_queries(
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    queries: list[int],
    truth: np.ndarray,
    noise: np.ndarray,
    obs_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = mean.copy()
    var = var.copy()
    ages = ages.copy()
    for i in queries:
        observation = truth[i] + noise[i]
        gain = var[i] / (var[i] + obs_var)
        mean[i] += gain * (observation - mean[i])
        var[i] = np.maximum((1.0 - gain) * var[i], 1e-8)
        ages[i] = 0
    return mean, var, ages


def simulate_ran_common_noise(
    panel: np.ndarray,
    active: np.ndarray,
    weights: np.ndarray,
    process_var: np.ndarray,
    obs_var: np.ndarray,
    label: str,
    seed: int,
) -> dict[str, Any]:
    """RAN replay with per-UE common random numbers for every method."""
    rng = np.random.default_rng(seed)
    noise_all = rng.normal(0.0, np.sqrt(obs_var), size=panel.shape)
    d = panel.shape[2]
    mean = np.zeros((ran.UE_COUNT, d))
    var = np.tile(2.0 * process_var, (ran.UE_COUNT, 1))
    ages = np.zeros(ran.UE_COUNT, dtype=int)
    initialized = np.zeros(ran.UE_COUNT, dtype=bool)

    regrets: list[float] = []
    agreements: list[float] = []
    score_errors: list[float] = []
    selected_queries = 0
    burn_in = 30
    mismatch_gate: MixtureEGate | None = None
    calibration_sum = 0.0
    calibration_count = 0
    null_scale_upper = np.nan
    mismatch_alarm_slot = -1
    mismatch_active_slots = 0
    state = new_state()
    internal = TRACE_METHOD_MAP[label]

    for t in range(len(panel)):
        state["slot"] = t
        active_idx = np.flatnonzero(active[t])
        for i in active_idx:
            if not initialized[i]:
                mean[i] = panel[t, i]
                initialized[i] = True
                var[i] = obs_var
        if len(active_idx) < ran.MIN_ACTIVE:
            continue

        var[active_idx] += process_var
        mismatch_active = bool(
            mismatch_gate is not None and mismatch_gate.alarmed
        )
        mismatch_active_slots += int(mismatch_active)
        pre_mean, pre_var = mean.copy(), var.copy()

        if label == "shadow" and mismatch_active:
            state["mismatch_slots"] += 1
            action_gate: ActionabilityGate = state["gate"]
            if action_gate.alarmed:
                state["reserve_slots"] += 1
                queries = ORIGINAL_RAN_SELECT(
                    "episync", active_idx, mean, var, ages, weights, rng,
                    obs_var, process_var, exploration_active=True,
                )
                mean, var, ages = apply_ran_queries(
                    mean, var, ages, queries, panel[t], noise_all[t], obs_var
                )
            else:
                q_v = ORIGINAL_RAN_SELECT(
                    "voi_only", active_idx, mean.copy(), var.copy(),
                    ages.copy(), weights, rng, obs_var, process_var,
                    exploration_active=False,
                )
                q_x = ORIGINAL_RAN_SELECT(
                    "episync", active_idx, mean.copy(), var.copy(),
                    ages.copy(), weights, rng, obs_var, process_var,
                    exploration_active=True,
                )
                out_v = apply_ran_queries(
                    mean, var, ages, q_v, panel[t], noise_all[t], obs_var
                )
                out_x = apply_ran_queries(
                    mean, var, ages, q_x, panel[t], noise_all[t], obs_var
                )
                true_scores = panel[t] @ weights
                loss_v = topm_regret(
                    true_scores, out_v[0] @ weights, active_idx, 1
                )
                loss_x = topm_regret(
                    true_scores, out_x[0] @ weights, active_idx, 1
                )
                queries = q_v
                mean, var, ages = out_v
                was_alarmed = action_gate.alarmed
                update_if_disagreement(
                    state, action_gate, q_v, q_x, loss_x, loss_v
                )
                if action_gate.alarmed and not was_alarmed:
                    state["action_alarm_slot"] = t
        else:
            queries = ORIGINAL_RAN_SELECT(
                internal, active_idx, mean, var, ages, weights, rng, obs_var,
                process_var, exploration_active=mismatch_active,
            )
            mean, var, ages = apply_ran_queries(
                mean, var, ages, queries, panel[t], noise_all[t], obs_var
            )

        if internal == "episync_egate" and queries:
            nis_values = []
            for i in queries:
                innovation = panel[t, i] + noise_all[t, i] - pre_mean[i]
                innovation_var = pre_var[i] + obs_var
                nis_values.append(
                    float(np.sum((innovation * innovation) / innovation_var))
                )
            if t < burn_in:
                calibration_sum += float(np.sum(nis_values))
                calibration_count += len(nis_values)
                if t == burn_in - 1:
                    calibration_df = d * calibration_count
                    null_scale_upper = calibration_sum / stats.chi2.ppf(
                        0.025, calibration_df
                    )
                    mismatch_gate = MixtureEGate(
                        max_observations=max(
                            1, (len(panel) - burn_in) * ran.BUDGET
                        ),
                        alpha=0.025,
                    )
            elif mismatch_gate is not None:
                was_alarmed = mismatch_gate.alarmed
                mismatch_gate.update(
                    np.asarray(nis_values) / null_scale_upper,
                    degrees_of_freedom=d,
                )
                if mismatch_gate.alarmed and not was_alarmed:
                    mismatch_alarm_slot = t

        ages[active_idx] += 1
        selected_queries += len(queries)
        true_scores = panel[t] @ weights
        predicted_scores = mean @ weights
        oracle = int(active_idx[np.argmax(true_scores[active_idx])])
        chosen = int(active_idx[np.argmax(predicted_scores[active_idx])])
        if t >= burn_in:
            regrets.append(
                max(0.0, true_scores[oracle] - true_scores[chosen])
            )
            agreements.append(float(oracle == chosen))
            score_errors.append(
                float(
                    np.mean(
                        (
                            predicted_scores[active_idx]
                            - true_scores[active_idx]
                        )
                        ** 2
                    )
                )
            )

    row: dict[str, Any] = {
        "method": label,
        "seed": seed,
        "budget": ran.BUDGET,
        "horizon": len(panel),
        "samples": len(regrets),
        "decision_regret": float(np.mean(regrets)),
        "exact_action_agreement": float(np.mean(agreements)),
        "score_mse": float(np.mean(score_errors)),
        "queries_per_slot": selected_queries / len(panel),
        "e_gate_alarm_slot": mismatch_alarm_slot,
        "e_gate_fraction": mismatch_active_slots / len(panel),
        "e_gate_null_scale_upper": null_scale_upper,
        "e_gate_max_log_e": (
            mismatch_gate.max_log_e if mismatch_gate is not None else 0.0
        ),
    }
    return attach_diag(row, state)


def controlled_worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    global CONTROL_STATE
    scenario, budget, seed, label = task
    CONTROL_STATE = new_state()
    control.choose_queries = (
        dual_control_choose if label == "shadow" else ORIGINAL_CONTROL_CHOOSE
    )
    try:
        cfg = control.Config(
            horizon=1800,
            burn_in=200,
            seeds=len(CONTROL_SEEDS),
            budgets=(2, 3, 4),
        )
        row = control.simulate_run(
            cfg, CONTROL_METHOD_MAP[label], budget, scenario, seed
        )
    finally:
        control.choose_queries = ORIGINAL_CONTROL_CHOOSE
    row["method"] = label
    return attach_diag(row, CONTROL_STATE)


def ran_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _RAN_CACHE
    score_name, seed, label = task
    if _RAN_CACHE is None:
        _RAN_CACHE = ran.build_panel()
    panel, active, _, metadata = _RAN_CACHE
    row = simulate_ran_common_noise(
        panel,
        active,
        ran.SCORE_WEIGHTS[score_name],
        np.asarray(metadata["process_var"]),
        np.asarray(metadata["obs_var"]),
        label,
        seed,
    )
    row["score_definition"] = score_name
    return row


def packet_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _PACKET_CACHE, PACKET_STATE
    scenario, seed, label = task
    PACKET_STATE = new_state()
    packet.select_queries = (
        dual_packet_select if label == "shadow" else ORIGINAL_PACKET_SELECT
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
            TRACE_METHOD_MAP[label],
            seed,
            packet.HORIZON,
        )
    finally:
        packet.select_queries = ORIGINAL_PACKET_SELECT
    row["method"] = label
    return attach_diag(row, PACKET_STATE)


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
        target = group[group.method == "shadow"][["seed", metric]].rename(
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
                    "baseline_minus_shadow": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_two_sided": float(
                        stats.ttest_rel(
                            paired.baseline, paired.target
                        ).pvalue
                    ),
                }
            )
    return pd.DataFrame(rows)


def paired_mean(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    baseline: str,
    target: str = "shadow",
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
    unique = (
        not controlled.duplicated(
            ["scenario", "budget", "seed", "method"]
        ).any()
        and not ran_runs.duplicated(
            ["score_definition", "seed", "method"]
        ).any()
        and not packet_runs.duplicated(
            ["scenario", "seed", "method"]
        ).any()
    )
    integrity = bool(
        len(controlled) == expected["controlled"]
        and len(ran_runs) == expected["ran"]
        and len(packet_runs) == expected["packet"]
        and unique
        and np.isfinite(controlled.decision_regret).all()
        and np.isfinite(ran_runs.decision_regret).all()
        and np.isfinite(packet_runs.decision_regret).all()
        and controlled.audit_delay_violations.sum() == 0
        and ran_runs.audit_delay_violations.sum() == 0
        and packet_runs.audit_delay_violations.sum() == 0
    )

    stationary_dual = controlled[
        (controlled.scenario == "stationary")
        & (controlled.method == "shadow")
        & (controlled.e_gate_alarm_slot < 0)
    ][["seed", "budget", "decision_regret"]]
    stationary_pure = controlled[
        (controlled.scenario == "stationary")
        & (controlled.method == "voi_only")
    ][["seed", "budget", "decision_regret"]]
    null_pairs = stationary_dual.merge(
        stationary_pure,
        on=["seed", "budget"],
        suffixes=("_dual", "_pure"),
        validate="one_to_one",
    )
    null_identity = bool(
        len(null_pairs) == len(stationary_dual)
        and np.array_equal(
            null_pairs.decision_regret_dual.to_numpy(),
            null_pairs.decision_regret_pure.to_numpy(),
        )
    )

    eligible_shift = int(
        controlled[(controlled.scenario == "shift") & (controlled.method == "shadow")].eligible_disagreements.sum()
        + packet_runs[(packet_runs.scenario == "load_interference_shift") & (packet_runs.method == "shadow")].eligible_disagreements.sum()
    )
    skipped_total = int(
        controlled[controlled.method == "shadow"].skipped_agreements.sum()
        + ran_runs[ran_runs.method == "shadow"].skipped_agreements.sum()
        + packet_runs[packet_runs.method == "shadow"].skipped_agreements.sum()
    )
    eligible_clock = bool(eligible_shift > 0 and skipped_total > 0)

    controlled_voi = {
        str(budget): paired_mean(
            controlled,
            {"scenario": "shift", "budget": budget},
            "voi_only",
        )
        for budget in (2, 3, 4)
    }
    controlled_egate = {
        str(budget): paired_mean(
            controlled,
            {"scenario": "shift", "budget": budget},
            "egate",
        )
        for budget in (2, 3, 4)
    }
    controlled_useful = bool(
        sum(value > 0.0 for value in controlled_voi.values()) >= 2
        and np.mean(list(controlled_egate.values())) >= 0.0
    )

    ran_effects = {
        score_name: paired_mean(
            ran_runs, {"score_definition": score_name}, "voi_only"
        )
        for score_name in RAN_SEED_BASES
    }
    ran_action_alarms = int(
        ran_runs[ran_runs.method == "shadow"].actionability_alarm.sum()
    )
    ran_safe = bool(
        all(value >= 0.0 for value in ran_effects.values())
        and ran_action_alarms == 0
    )

    packet_filter = {"scenario": "load_interference_shift"}
    packet_dual_gain = paired_mean(
        packet_runs, packet_filter, "voi_only", target="shadow"
    )
    packet_egate_gain = paired_mean(
        packet_runs, packet_filter, "voi_only", target="egate"
    )
    dual_packet_mean = float(
        packet_runs[
            (packet_runs.scenario == "load_interference_shift")
            & (packet_runs.method == "shadow")
        ].decision_regret.mean()
    )
    egate_packet_mean = float(
        packet_runs[
            (packet_runs.scenario == "load_interference_shift")
            & (packet_runs.method == "egate")
        ].decision_regret.mean()
    )
    packet_retention = bool(
        packet_egate_gain > 0.0
        and packet_dual_gain >= 0.5 * packet_egate_gain
        and dual_packet_mean <= 1.10 * egate_packet_mean
    )

    controlled_shift_alarms = int(
        controlled[
            (controlled.scenario == "shift")
            & (controlled.method == "shadow")
        ].actionability_alarm.sum()
    )
    packet_shift_alarms = int(
        packet_runs[
            (packet_runs.scenario == "load_interference_shift")
            & (packet_runs.method == "shadow")
        ].actionability_alarm.sum()
    )
    separation = bool(
        controlled_shift_alarms + packet_shift_alarms > 0
        and ran_action_alarms == 0
    )

    gates = {
        "G1_integrity": {
            "pass": integrity,
            "observed_rows": {
                "controlled": len(controlled),
                "ran": len(ran_runs),
                "packet": len(packet_runs),
            },
            "expected_rows": expected,
            "unique_keys": unique,
            "audit_delay_violations": int(
                controlled.audit_delay_violations.sum()
                + ran_runs.audit_delay_violations.sum()
                + packet_runs.audit_delay_violations.sum()
            ),
        },
        "G2_null_identity": {
            "pass": null_identity,
            "eligible_no_mismatch_alarm_pairs": len(null_pairs),
        },
        "G3_nontrivial_eligible_clock": {
            "pass": eligible_clock,
            "eligible_shift_disagreements": eligible_shift,
            "skipped_agreements": skipped_total,
        },
        "G4_controlled_usefulness": {
            "pass": controlled_useful,
            "voi_minus_shadow": controlled_voi,
            "egate_minus_shadow": controlled_egate,
        },
        "G5_ran_harm_avoidance": {
            "pass": ran_safe,
            "voi_minus_shadow": ran_effects,
            "actionability_alarms": ran_action_alarms,
        },
        "G6_packet_benefit_retention": {
            "pass": packet_retention,
            "pure_minus_shadow": packet_dual_gain,
            "pure_minus_egate": packet_egate_gain,
            "dual_mean": dual_packet_mean,
            "egate_mean": egate_packet_mean,
        },
        "G7_actionability_separation": {
            "pass": separation,
            "controlled_shift_alarms": controlled_shift_alarms,
            "packet_shift_alarms": packet_shift_alarms,
            "ran_alarms": ran_action_alarms,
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
        "# EpiTwin-S Disagreement-Conditioned Shadow Evaluation Findings",
        "",
        "Date: 2026-07-25",
        "",
        f"Promotion decision: **{'PASS' if decision['promotion_pass'] else 'FAIL'}**",
        "",
        "The protocol, seed ranges, thresholds, and promotion gates were locked "
        "before implementation results were opened.",
        "",
        "## Locked development gates",
        "",
    ]
    for name, result in decision["gates"].items():
        payload = {key: value for key, value in result.items() if key != "pass"}
        lines.append(
            f"- **{name}: {'PASS' if result['pass'] else 'FAIL'}** — "
            f"`{json.dumps(payload, ensure_ascii=False)}`"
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
            "Positive baseline-minus-shadow effects favor EpiTwin-S. These "
            "five-seed results are developmental; intervals and p-values are "
            "descriptive and are not confirmatory evidence.",
            "",
        ]
    )
    (ROOT / "research" / "DISAGREEMENT_ACTIONABILITY_FINDINGS.md").write_text(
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
            "actionability_mean_d",
            "actionability_max_log_e",
            "eligible_disagreements",
            "skipped_agreements",
            "reserve_fraction",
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
            "actionability_mean_d",
            "actionability_max_log_e",
            "eligible_disagreements",
            "skipped_agreements",
            "reserve_fraction",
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
            "actionability_mean_d",
            "actionability_max_log_e",
            "eligible_disagreements",
            "skipped_agreements",
            "reserve_fraction",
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
        "experiment": "EpiTwin-S disagreement-conditioned shadow evaluation development",
        "preregistration": str(PREREG.relative_to(ROOT)),
        "methods": list(METHODS),
        "actionability_beta": 0.025,
        "actionability_lambda_grid": list(ActionabilityGate().lambdas),
        "audit_delay_slots": 1,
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
        "ran_common_random_numbers": (
            "one pre-generated observation-noise vector per UE and slot, "
            "shared by methods and counterfactual modes"
        ),
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "preregistration": sha256(PREREG),
            "mismatch_gate": sha256(
                ROOT / "experiments" / "sequential_e_gate.py"
            ),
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

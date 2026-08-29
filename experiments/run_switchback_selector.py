"""Locked development study for delayed net-benefit switchback actionability.

EpiTwin-SB changes the evidence unit from a same-slot counterfactual to a
randomized pair of actually deployed policy blocks. Only delayed realized
management loss from the selected mode updates the switchback estimator.
"""

from __future__ import annotations

import argparse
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
PREREG = ROOT / "research" / "EpiTwin_SWITCHBACK_SELECTOR_PREREG.md"

CONTROL_SEEDS = tuple(range(12_200_000, 12_200_005))
RAN_SEED_BASES = {
    "throughput_opportunity": 12_300_000,
    "service_urgency": 12_310_000,
}
PACKET_SEED_BASES = {
    "nominal": 12_400_000,
    "load_interference_shift": 12_410_000,
}
METHODS = ("voi_only", "egate", "fixed", "efe", "round_robin", "switchback")
CONTROL_METHOD_MAP = {
    "voi_only": "episync_voi",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "aif_efe_proxy",
    "round_robin": "round_robin",
    "switchback": "episync_egate",
}
TRACE_METHOD_MAP = {
    "voi_only": "voi_only",
    "egate": "episync_egate",
    "fixed": "episync",
    "efe": "efe_proxy",
    "round_robin": "round_robin",
    "switchback": "episync_egate",
}

ORIGINAL_CONTROL_CHOOSE = control.choose_queries
ORIGINAL_RAN_SELECT = ran.select_queries
ORIGINAL_PACKET_SELECT = packet.select_queries
_RAN_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
_PACKET_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


@dataclass
class SwitchbackSelector:
    """Randomized block-pair estimator with conservative periodic deployment."""

    seed: int
    block_len: int = 16
    min_pairs: int = 6
    max_pairs: int = 12
    deploy_blocks: int = 8
    min_relevant_benefit: float = 0.01
    confidence: float = 0.95
    enabled: bool = False
    phase: str = "idle"
    current_mode: str = "v"
    block_slots: int = 0
    block_loss_sum: float = 0.0
    block_loss_count: int = 0
    audit_queue: list[str] = field(default_factory=list)
    pair_blocks: dict[str, float] = field(default_factory=dict)
    paired_differences: list[float] = field(default_factory=list)
    deployment_blocks_left: int = 0
    deployed_mode: str = "v"
    slot: int = -1
    post_alarm_slots: int = 0
    audit_slots: int = 0
    deploy_x_slots: int = 0
    completed_blocks: int = 0
    completed_pairs: int = 0
    activations: int = 0
    reversions: int = 0
    first_activation_slot: int = -1
    transitions: int = 0
    rule_violations: int = 0
    decision_made: bool = False
    post_decision_slots: int = 0
    post_decision_audit_slots: int = 0
    last_mean_d: float = 0.0
    last_se_d: float = np.inf
    last_upper_d: float = np.inf
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _set_mode(self, mode: str) -> None:
        if mode not in {"v", "x"}:
            raise ValueError(f"invalid mode {mode}")
        if mode != self.current_mode:
            self.transitions += 1
        self.current_mode = mode
        self.block_slots = 0
        self.block_loss_sum = 0.0
        self.block_loss_count = 0

    def _start_audit_pair(self) -> None:
        order = ["v", "x"]
        self._rng.shuffle(order)
        self.phase = "audit"
        self.audit_queue = order[1:]
        self.pair_blocks = {}
        self._set_mode(order[0])

    def begin_slot(self, mismatch_active: bool) -> str:
        self.slot += 1
        if not mismatch_active:
            if self.enabled:
                raise RuntimeError("mismatch gate cannot deactivate after alarm")
            return "v"
        if not self.enabled:
            self.enabled = True
            self._start_audit_pair()
        return self.current_mode

    def _bounds(self) -> tuple[float, float, float]:
        values = np.asarray(self.paired_differences[-self.max_pairs :], dtype=float)
        mean = float(np.mean(values))
        if len(values) < 2:
            return mean, np.inf, np.inf
        se = float(stats.sem(values))
        if se == 0.0:
            return mean, 0.0, mean
        critical = float(stats.t.ppf(self.confidence, len(values) - 1))
        return mean, se, mean + critical * se

    def _decide_and_deploy(self) -> None:
        mean, se, upper = self._bounds()
        self.last_mean_d = mean
        self.last_se_d = se
        self.last_upper_d = upper
        new_mode = (
            "x"
            if len(self.paired_differences) >= self.min_pairs
            and upper < -self.min_relevant_benefit
            else "v"
        )
        if new_mode == "x" and not upper < -self.min_relevant_benefit:
            self.rule_violations += 1
        if new_mode == "x" and self.deployed_mode != "x":
            self.activations += 1
            if self.first_activation_slot < 0:
                self.first_activation_slot = self.slot + 1
        if new_mode == "v" and self.deployed_mode == "x":
            self.reversions += 1
        self.deployed_mode = new_mode
        self.phase = "deploy"
        self.deployment_blocks_left = self.deploy_blocks
        self.decision_made = True
        self._set_mode(new_mode)

    def _finish_block(self) -> None:
        if self.block_loss_count != self.block_len:
            raise RuntimeError("incomplete block reached finish")
        block_loss = self.block_loss_sum / self.block_loss_count
        self.completed_blocks += 1
        if self.phase == "audit":
            self.pair_blocks[self.current_mode] = block_loss
            if self.audit_queue:
                self._set_mode(self.audit_queue.pop(0))
                return
            if set(self.pair_blocks) != {"v", "x"}:
                raise RuntimeError("audit pair missing a mode")
            loss_v = self.pair_blocks["v"]
            loss_x = self.pair_blocks["x"]
            denominator = max(loss_v, loss_x, 1e-12)
            difference = float(np.clip((loss_x - loss_v) / denominator, -1, 1))
            self.paired_differences.append(difference)
            self.completed_pairs += 1
            if self.completed_pairs < self.min_pairs:
                self._start_audit_pair()
            else:
                self._decide_and_deploy()
            return

        if self.phase != "deploy":
            raise RuntimeError(f"invalid completed phase {self.phase}")
        self.deployment_blocks_left -= 1
        if self.deployment_blocks_left <= 0:
            self._start_audit_pair()
        else:
            self._set_mode(self.deployed_mode)

    def observe(self, loss: float) -> None:
        if not self.enabled:
            return
        if not np.isfinite(loss) or loss < 0.0:
            raise ValueError(f"invalid realized loss {loss}")
        self.post_alarm_slots += 1
        if self.phase == "audit":
            self.audit_slots += 1
        elif self.phase == "deploy" and self.current_mode == "x":
            self.deploy_x_slots += 1
        if self.decision_made:
            self.post_decision_slots += 1
            if self.phase == "audit":
                self.post_decision_audit_slots += 1
        self.block_slots += 1
        self.block_loss_sum += float(loss)
        self.block_loss_count += 1
        if self.block_slots == self.block_len:
            self._finish_block()

    def diagnostics(self, horizon: int) -> dict[str, Any]:
        return {
            "sb_enabled": int(self.enabled),
            "sb_post_alarm_slots": self.post_alarm_slots,
            "sb_audit_slots": self.audit_slots,
            "sb_audit_fraction": self.audit_slots / max(self.post_alarm_slots, 1),
            "sb_deploy_x_slots": self.deploy_x_slots,
            "sb_deploy_x_fraction": self.deploy_x_slots
            / max(self.post_alarm_slots, 1),
            "sb_completed_blocks": self.completed_blocks,
            "sb_completed_pairs": self.completed_pairs,
            "sb_activations": self.activations,
            "sb_reversions": self.reversions,
            "sb_first_activation_slot": self.first_activation_slot,
            "sb_transitions": self.transitions,
            "sb_rule_violations": self.rule_violations,
            "sb_last_mean_d": self.last_mean_d,
            "sb_last_se_d": self.last_se_d,
            "sb_last_upper_d": self.last_upper_d,
            "sb_recent_pairs": min(len(self.paired_differences), self.max_pairs),
            "sb_post_decision_slots": self.post_decision_slots,
            "sb_post_decision_audit_fraction": self.post_decision_audit_slots
            / max(self.post_decision_slots, 1),
            "sb_horizon_fraction_x": self.deploy_x_slots / max(horizon, 1),
        }


CONTROL_SB = SwitchbackSelector(1)
PACKET_SB = SwitchbackSelector(2)


def attach_diag(
    row: dict[str, Any],
    selector: SwitchbackSelector | None,
) -> dict[str, Any]:
    empty = SwitchbackSelector(0)
    row.update(
        (selector if selector is not None else empty).diagnostics(
            int(row.get("horizon", 1))
        )
    )
    return row


def switchback_control_choose(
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
    if method != "episync_egate":
        return ORIGINAL_CONTROL_CHOOSE(
            method, budget, mean, var, ages, rr_cursor, true_state, obs_noise,
            random_priority, obs_var, weights, m,
            observation_state=observation_state,
            query_success=query_success,
            additional_obs_var=additional_obs_var,
            exploration_queries=exploration_queries,
            rollout_model=rollout_model,
            rollout_discount=rollout_discount,
            rollout_candidate_limit=rollout_candidate_limit,
            exploration_mode=exploration_mode,
            exploration_inflation=exploration_inflation,
        )
    mode = CONTROL_SB.begin_slot(exploration_queries > 0)
    internal = "episync" if mode == "x" else "episync_voi"
    result = ORIGINAL_CONTROL_CHOOSE(
        internal, budget, mean, var, ages, rr_cursor, true_state, obs_noise,
        random_priority, obs_var, weights, m,
        observation_state=observation_state,
        query_success=query_success,
        additional_obs_var=additional_obs_var,
        exploration_queries=1 if mode == "x" else 0,
        rollout_model=rollout_model,
        rollout_discount=rollout_discount,
        rollout_candidate_limit=rollout_candidate_limit,
        exploration_mode=exploration_mode,
        exploration_inflation=exploration_inflation,
    )
    CONTROL_SB.observe(
        topm_regret(
            true_state @ weights,
            result[0] @ weights,
            np.arange(len(true_state)),
            m,
        )
    )
    return result


def switchback_packet_select(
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
    if method != "episync_egate":
        return ORIGINAL_PACKET_SELECT(
            method, active, mean_q, var_q, mean_c, var_c, ages, true_q, true_c,
            predicted_arrivals, policy_rng, exploration_active=exploration_active,
        )
    mode = PACKET_SB.begin_slot(exploration_active)
    internal = "episync" if mode == "x" else "voi_only"
    queries = ORIGINAL_PACKET_SELECT(
        internal, active, mean_q, var_q, mean_c, var_c, ages, true_q, true_c,
        predicted_arrivals, policy_rng, exploration_active=(mode == "x"),
    )
    predicted_score, _ = packet.score_moments(mean_q, var_q, mean_c, var_c)
    PACKET_SB.observe(
        topm_regret(
            true_q * true_c,
            predicted_score,
            active,
            packet.SCHEDULED,
        )
    )
    return queries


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
    rng = np.random.default_rng(seed)
    noise_all = rng.normal(0.0, np.sqrt(obs_var), size=panel.shape)
    d = panel.shape[2]
    mean = np.zeros((ran.UE_COUNT, d))
    var = np.tile(2.0 * process_var, (ran.UE_COUNT, 1))
    ages = np.zeros(ran.UE_COUNT, dtype=int)
    initialized = np.zeros(ran.UE_COUNT, dtype=bool)
    selector = (
        SwitchbackSelector(seed + 71_000_000)
        if label == "switchback"
        else None
    )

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
    internal = TRACE_METHOD_MAP[label]

    for t in range(len(panel)):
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

        if selector is not None:
            mode = selector.begin_slot(mismatch_active)
            selected_internal = "episync" if mode == "x" else "voi_only"
            queries = ORIGINAL_RAN_SELECT(
                selected_internal, active_idx, mean, var, ages, weights, rng,
                obs_var, process_var, exploration_active=(mode == "x"),
            )
        else:
            queries = ORIGINAL_RAN_SELECT(
                internal, active_idx, mean, var, ages, weights, rng, obs_var,
                process_var, exploration_active=mismatch_active,
            )

        mean, var, ages = apply_ran_queries(
            mean, var, ages, queries, panel[t], noise_all[t], obs_var
        )

        if label in {"egate", "switchback"} and queries:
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
        loss = topm_regret(true_scores, predicted_scores, active_idx, 1)
        if selector is not None:
            selector.observe(loss)
        oracle = int(active_idx[np.argmax(true_scores[active_idx])])
        chosen = int(active_idx[np.argmax(predicted_scores[active_idx])])
        if t >= burn_in:
            regrets.append(loss)
            agreements.append(float(oracle == chosen))
            score_errors.append(
                float(np.mean(
                    (predicted_scores[active_idx] - true_scores[active_idx]) ** 2
                ))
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
    return attach_diag(row, selector)


def controlled_worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    global CONTROL_SB
    scenario, budget, seed, label = task
    selector = None
    control.choose_queries = ORIGINAL_CONTROL_CHOOSE
    if label == "switchback":
        CONTROL_SB = SwitchbackSelector(seed + budget * 100_000 + 61_000_000)
        selector = CONTROL_SB
        control.choose_queries = switchback_control_choose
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
    return attach_diag(row, selector)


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
    global _PACKET_CACHE, PACKET_SB
    scenario, seed, label = task
    selector = None
    packet.select_queries = ORIGINAL_PACKET_SELECT
    if label == "switchback":
        PACKET_SB = SwitchbackSelector(seed + 81_000_000)
        selector = PACKET_SB
        packet.select_queries = switchback_packet_select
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
    return attach_diag(row, selector)


def run_parallel(
    worker: Any,
    tasks: list[Any],
    workers: int,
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
            rows.append({
                **base,
                "metric": metric,
                "mean": mean,
                "ci95_low": low,
                "ci95_high": high,
                "seeds": group.seed.nunique(),
            })
    return pd.DataFrame(rows)


def paired_effects(
    runs: pd.DataFrame,
    group_cols: list[str],
    metric: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in runs.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        target = group[group.method == "switchback"][["seed", metric]].rename(
            columns={metric: "target"}
        )
        for baseline in METHODS[:-1]:
            base = group[group.method == baseline][["seed", metric]].rename(
                columns={metric: "baseline"}
            )
            paired = target.merge(base, on="seed", validate="one_to_one")
            effect = paired.baseline.to_numpy() - paired.target.to_numpy()
            mean, low, high = mean_ci(effect)
            p = (
                float(stats.ttest_rel(paired.baseline, paired.target).pvalue)
                if len(paired) > 1
                else np.nan
            )
            rows.append({
                **dict(zip(group_cols, keys)),
                "metric": metric,
                "baseline": baseline,
                "paired_seeds": len(effect),
                "baseline_minus_switchback": mean,
                "ci95_low": low,
                "ci95_high": high,
                "p_two_sided": p,
            })
    return pd.DataFrame(rows)


def task_relative_effect(
    runs: pd.DataFrame,
    filters: dict[str, Any],
    baseline: str = "voi_only",
    target: str = "switchback",
) -> float:
    work = runs.copy()
    for column, value in filters.items():
        work = work[work[column] == value]
    base = work[work.method == baseline][["seed", "decision_regret"]].rename(
        columns={"decision_regret": "baseline"}
    )
    selected = work[work.method == target][["seed", "decision_regret"]].rename(
        columns={"decision_regret": "target"}
    )
    paired = base.merge(selected, on="seed", validate="one_to_one")
    denominator = np.maximum(paired.baseline.to_numpy(float), 1e-12)
    return float(np.mean(
        (paired.baseline.to_numpy(float) - paired.target.to_numpy(float))
        / denominator
    ))


def evaluate_gates(
    controlled: pd.DataFrame,
    ran_runs: pd.DataFrame,
    packet_runs: pd.DataFrame,
    seed_count: int,
) -> dict[str, Any]:
    expected = {
        "controlled": 2 * 3 * seed_count * len(METHODS),
        "ran": 2 * seed_count * len(METHODS),
        "packet": 2 * seed_count * len(METHODS),
    }
    unique = (
        not controlled.duplicated(["scenario", "budget", "seed", "method"]).any()
        and not ran_runs.duplicated(["score_definition", "seed", "method"]).any()
        and not packet_runs.duplicated(["scenario", "seed", "method"]).any()
    )
    integrity = bool(
        len(controlled) == expected["controlled"]
        and len(ran_runs) == expected["ran"]
        and len(packet_runs) == expected["packet"]
        and unique
        and np.isfinite(controlled.decision_regret).all()
        and np.isfinite(ran_runs.decision_regret).all()
        and np.isfinite(packet_runs.decision_regret).all()
        and controlled.sb_rule_violations.sum() == 0
        and ran_runs.sb_rule_violations.sum() == 0
        and packet_runs.sb_rule_violations.sum() == 0
    )

    target_stationary = controlled[
        (controlled.scenario == "stationary")
        & (controlled.method == "switchback")
        & (controlled.e_gate_alarm_slot < 0)
    ][["budget", "seed", "decision_regret"]]
    pure_stationary = controlled[
        (controlled.scenario == "stationary")
        & (controlled.method == "voi_only")
    ][["budget", "seed", "decision_regret"]]
    null_pairs = target_stationary.merge(
        pure_stationary,
        on=["budget", "seed"],
        suffixes=("_target", "_pure"),
    )
    null_identity = bool(
        len(null_pairs) == len(target_stationary)
        and np.array_equal(
            null_pairs.decision_regret_target.to_numpy(),
            null_pairs.decision_regret_pure.to_numpy(),
        )
    )

    target_control = controlled[
        (controlled.scenario == "shift")
        & (controlled.method == "switchback")
    ]
    target_ran = ran_runs[ran_runs.method == "switchback"]
    target_packet = packet_runs[
        (packet_runs.scenario == "load_interference_shift")
        & (packet_runs.method == "switchback")
    ]
    nontrivial_audit = bool(
        (target_control.sb_completed_pairs >= 3).all()
        and (target_ran.sb_completed_pairs >= 3).all()
        and (target_packet.sb_completed_pairs >= 3).all()
    )

    control_b4 = target_control[target_control.budget == 4]
    control_effect = task_relative_effect(
        controlled, {"scenario": "shift", "budget": 4}
    )
    packet_effect = task_relative_effect(
        packet_runs, {"scenario": "load_interference_shift"}
    )
    useful_activation = bool(
        control_b4.sb_deploy_x_fraction.mean() >= 0.10
        and target_packet.sb_deploy_x_fraction.mean() >= 0.10
        and control_effect >= 0.02
        and packet_effect >= 0.02
    )

    ran_effects = {
        score: task_relative_effect(
            ran_runs, {"score_definition": score}
        )
        for score in RAN_SEED_BASES
    }
    ran_safe = bool(
        all(effect >= -0.01 for effect in ran_effects.values())
        and target_ran.sb_rule_violations.sum() == 0
    )

    displayed_effects: dict[str, float] = {}
    for scenario in ("stationary", "shift"):
        for budget in (2, 3, 4):
            displayed_effects[f"controlled:{scenario}:b{budget}"] = (
                task_relative_effect(
                    controlled, {"scenario": scenario, "budget": budget}
                )
            )
    for score in RAN_SEED_BASES:
        displayed_effects[f"ran:{score}"] = ran_effects[score]
    for scenario in PACKET_SEED_BASES:
        displayed_effects[f"packet:{scenario}"] = task_relative_effect(
            packet_runs, {"scenario": scenario}
        )
    cross_task_safe = bool(
        all(effect >= -0.02 for effect in displayed_effects.values())
    )

    target_all = pd.concat(
        [
            controlled[controlled.method == "switchback"],
            target_ran,
            packet_runs[packet_runs.method == "switchback"],
        ],
        ignore_index=True,
        sort=False,
    )
    decided = target_all[target_all.sb_post_decision_slots > 0]
    restraint = bool(
        len(decided) > 0
        and (decided.sb_post_decision_audit_fraction <= 0.40 + 1e-12).all()
        and target_all.sb_rule_violations.sum() == 0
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
            "rule_violations": int(target_all.sb_rule_violations.sum()),
        },
        "G2_null_identity": {
            "pass": null_identity,
            "eligible_no_alarm_pairs": len(null_pairs),
        },
        "G3_nontrivial_audit": {
            "pass": nontrivial_audit,
            "controlled_min_pairs": int(target_control.sb_completed_pairs.min()),
            "ran_min_pairs": int(target_ran.sb_completed_pairs.min()),
            "packet_min_pairs": int(target_packet.sb_completed_pairs.min()),
        },
        "G4_useful_activation": {
            "pass": useful_activation,
            "controlled_b4_deploy_x_fraction": float(
                control_b4.sb_deploy_x_fraction.mean()
            ),
            "packet_shift_deploy_x_fraction": float(
                target_packet.sb_deploy_x_fraction.mean()
            ),
            "controlled_b4_relative_gain": control_effect,
            "packet_shift_relative_gain": packet_effect,
        },
        "G5_ran_safety": {
            "pass": ran_safe,
            "relative_gains": ran_effects,
        },
        "G6_cross_task_safety": {
            "pass": cross_task_safe,
            "relative_gains": displayed_effects,
        },
        "G7_operational_restraint": {
            "pass": restraint,
            "max_post_decision_audit_fraction": (
                float(decided.sb_post_decision_audit_fraction.max())
                if len(decided)
                else np.nan
            ),
        },
    }
    return {
        "promotion_pass": all(item["pass"] for item in gates.values()),
        "gates": gates,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_count = 1 if args.stage == "smoke" else 5
    out = ROOT / "results" / (
        "switchback_selector_smoke"
        if args.stage == "smoke"
        else "switchback_selector_dev"
    )
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(8, max(1, os.cpu_count() or 1))
    print(f"stage={args.stage}; workers={workers}", flush=True)

    control_seeds = CONTROL_SEEDS[:seed_count]
    controlled_tasks = [
        (scenario, budget, seed, method)
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
        for seed in control_seeds
        for method in METHODS
    ]
    controlled = pd.DataFrame(
        run_parallel(controlled_worker, controlled_tasks, workers)
    )
    controlled.to_csv(out / "runs_controlled.csv", index=False)

    ran_tasks = [
        (score, base + i, method)
        for score, base in RAN_SEED_BASES.items()
        for i in range(seed_count)
        for method in METHODS
    ]
    ran_runs = pd.DataFrame(run_parallel(ran_worker, ran_tasks, workers))
    ran_runs.to_csv(out / "runs_ran.csv", index=False)

    packet_tasks = [
        (scenario, base + i, method)
        for scenario, base in PACKET_SEED_BASES.items()
        for i in range(seed_count)
        for method in METHODS
    ]
    packet_runs = pd.DataFrame(
        run_parallel(packet_worker, packet_tasks, workers)
    )
    packet_runs.to_csv(out / "runs_packet.csv", index=False)

    mechanism_metrics = (
        "decision_regret",
        "sb_completed_pairs",
        "sb_deploy_x_fraction",
        "sb_audit_fraction",
        "sb_last_mean_d",
        "sb_last_upper_d",
        "sb_post_decision_audit_fraction",
    )
    summarize(
        controlled, ["scenario", "budget"], mechanism_metrics
    ).to_csv(out / "summary_controlled.csv", index=False)
    summarize(
        ran_runs, ["score_definition"], mechanism_metrics
    ).to_csv(out / "summary_ran.csv", index=False)
    summarize(
        packet_runs,
        ["scenario"],
        mechanism_metrics
        + (
            "mean_packet_delay_slots",
            "p95_packet_delay_slots",
            "goodput_packets_per_slot",
            "drop_rate",
        ),
    ).to_csv(out / "summary_packet.csv", index=False)

    paired_effects(
        controlled, ["scenario", "budget"], "decision_regret"
    ).to_csv(out / "paired_controlled.csv", index=False)
    paired_effects(
        ran_runs, ["score_definition"], "decision_regret"
    ).to_csv(out / "paired_ran.csv", index=False)
    paired_effects(
        packet_runs, ["scenario"], "decision_regret"
    ).to_csv(out / "paired_packet.csv", index=False)

    decision = evaluate_gates(controlled, ran_runs, packet_runs, seed_count)
    (out / "gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment": "EpiTwin-SB delayed net-benefit switchback development",
        "stage": args.stage,
        "evidence_boundary": (
            "seed-disjoint development; delayed oracle-regret audit; "
            "not confirmatory or deployment-ready"
        ),
        "preregistration": str(PREREG.relative_to(ROOT)),
        "methods": list(METHODS),
        "selector": {
            key: value
            for key, value in asdict(SwitchbackSelector(0)).items()
            if key in {
                "block_len",
                "min_pairs",
                "max_pairs",
                "deploy_blocks",
                "min_relevant_benefit",
                "confidence",
            }
        },
        "controlled_seeds": [control_seeds[0], control_seeds[-1]],
        "ran_seed_bases": RAN_SEED_BASES,
        "packet_seed_bases": PACKET_SEED_BASES,
        "expected_rows": {
            "controlled": len(controlled_tasks),
            "ran": len(ran_tasks),
            "packet": len(packet_tasks),
        },
        "source_hashes": {
            "runner": sha256(Path(__file__)),
            "preregistration": sha256(PREREG),
            "mismatch_gate": sha256(ROOT / "experiments" / "sequential_e_gate.py"),
            "controlled": sha256(ROOT / "experiments" / "pilot_active_sync.py"),
            "ran": sha256(ROOT / "experiments" / "run_ran_trace_replay.py"),
            "packet": sha256(
                ROOT / "experiments" / "run_trace_packet_emulator.py"
            ),
        },
        "promotion_pass": decision["promotion_pass"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"promotion_pass={decision['promotion_pass']}; outputs={out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

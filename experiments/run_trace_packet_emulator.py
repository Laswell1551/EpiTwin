"""Counterfactual packet-queue emulator calibrated by the public 6G-PATH trace.

The recorded RAN measurements drive exogenous arrivals and radio service
opportunities. Scheduling actions serve packets and therefore change future
queues and delays. This is a discrete-time packet emulator, not ns-3 or a
radio-stack reproduction.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "external" / "ran_traces" / "6gpath_ran_kafka.csv"
OUT = ROOT / "results" / "trace_packet_emulator"

UE_COUNT = 4
SCHEDULED = 2
BUDGET = 2
HORIZON = 2_000
BURN_IN = 200
BUFFER_PACKETS = 300
PACKET_BYTES = 1_200
SEEDS = 20
METHODS = (
    "random",
    "round_robin",
    "max_uncertainty",
    "efe_proxy",
    "voi_only",
    "episync",
    "episync_rollout",
)
SCENARIOS = ("nominal", "load_interference_shift")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def positive_part(mu: float, sigma: float, boundary: float, upper: bool) -> float:
    sigma = max(float(sigma), 1e-10)
    z = (mu - boundary) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    if upper:
        return sigma * phi + (mu - boundary) * ndtr(z)
    return sigma * phi + (boundary - mu) * ndtr(-z)


def flip_probability(mu: float, sigma: float, boundary: float, upper: bool) -> float:
    """Probability that the posterior-mean update crosses the action boundary."""
    sigma = max(float(sigma), 1e-10)
    z = (mu - boundary) / sigma
    return float(ndtr(z) if upper else ndtr(-z))


def robust_unit(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = x[valid]
    lo, hi = np.nanpercentile(values, [10, 90])
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def build_trace_drivers() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    raw = pd.read_csv(SOURCE)
    ue_ids = sorted(
        {
            int(v)
            for slot in range(UE_COUNT)
            for v in raw[f"ue_list_{slot}_ue_container_imsi"].dropna()
        }
    )
    if len(ue_ids) != UE_COUNT:
        raise RuntimeError(f"expected four stable UEs, found {ue_ids}")
    ue_index = {ue_id: i for i, ue_id in enumerate(ue_ids)}

    shape = (len(raw), UE_COUNT)
    bitrate = np.full(shape, np.nan)
    cqi = np.full(shape, np.nan)
    mcs = np.full(shape, np.nan)
    snr = np.full(shape, np.nan)
    for t, row in raw.iterrows():
        for slot in range(UE_COUNT):
            prefix = f"ue_list_{slot}_ue_container_"
            imsi = row[prefix + "imsi"]
            if pd.isna(imsi):
                continue
            i = ue_index[int(imsi)]
            bitrate[t, i] = max(float(row[prefix + "dl_brate"]), 0.0)
            cqi[t, i] = float(row[prefix + "cqi"])
            mcs[t, i] = float(row[prefix + "dl_mcs"])
            snr[t, i] = float(row[prefix + "pusch_snr_db"])

    valid = np.isfinite(bitrate + cqi + mcs + snr)
    keep = valid.sum(axis=1) >= 3
    bitrate, cqi, mcs, snr, valid = (
        x[keep] for x in (bitrate, cqi, mcs, snr, valid)
    )

    # Missing UEs are inactive for that trace row. Active arrival intensity is
    # based on rank-preserving log bitrate; service is based on radio quality.
    log_rate = np.log1p(bitrate)
    rate_unit = robust_unit(log_rate, valid)
    quality = (
        0.40 * robust_unit(cqi, valid)
        + 0.40 * robust_unit(mcs, valid)
        + 0.20 * robust_unit(snr, valid)
    )
    # The multiplier is fixed from a method-agnostic utilization calibration:
    # the initial 2.5+5.0 mapping produced only 44.2% oracle utilization and
    # zero drops for every policy. Scaling by 1.8 targets 79.6% nominal
    # utilization and 119.4% utilization after the declared load/interference
    # shift, making queue stability rather than method preference the stressor.
    arrival_lambda = np.where(valid, 4.5 + 9.0 * rate_unit, 0.0)
    service_packets = np.where(valid, np.rint(8.0 + 12.0 * quality), 0.0)
    service_packets = service_packets.astype(int)
    metadata = {
        "source_rows": int(len(raw)),
        "retained_rows": int(len(arrival_lambda)),
        "ue_ids": ue_ids,
        "active_ue_counts": {
            str(k): int(np.sum(valid.sum(axis=1) == k)) for k in range(3, 5)
        },
        "arrival_mapping_packets_per_slot": "4.5 + 9.0 * robust_log_bitrate",
        "utilization_calibration": {
            "initial_mapping_oracle_utilization": 0.442,
            "target_nominal_oracle_utilization": 0.796,
            "target_shift_oracle_utilization": 1.194,
            "criterion": "method-agnostic offered load / top-2 trace service",
        },
        "service_mapping_packets_per_slot": "round(8 + 12 * robust_radio_quality)",
        "radio_quality_weights": {"cqi": 0.4, "dl_mcs": 0.4, "pusch_snr": 0.2},
    }
    return arrival_lambda, service_packets, valid, metadata


def score_moments(
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = mean_q * mean_c
    var = np.maximum(
        mean_c * mean_c * var_q
        + mean_q * mean_q * var_c
        + var_q * var_c,
        1e-9,
    )
    return mean, var


def topm_boundary_risk(
    score_mean: np.ndarray,
    score_var: np.ndarray,
    active: np.ndarray,
) -> float:
    selected = active[np.argsort(score_mean[active])[-SCHEDULED:]]
    selected_mask = np.zeros(UE_COUNT, dtype=bool)
    selected_mask[selected] = True
    excluded = active[~selected_mask[active]]
    weakest_selected = float(np.min(score_mean[selected]))
    strongest_excluded = float(np.max(score_mean[excluded]))
    risk = 0.0
    for i in active:
        risk += positive_part(
            score_mean[i],
            np.sqrt(max(score_var[i], 1e-9)),
            strongest_excluded if selected_mask[i] else weakest_selected,
            upper=not selected_mask[i],
        )
    return float(risk)


def packet_rollout_values(
    active: np.ndarray,
    mean_q: np.ndarray,
    var_q: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    predicted_arrivals: np.ndarray,
    immediate_voi: np.ndarray,
) -> np.ndarray:
    """Action-conditioned one-step queue rollout with four sigma points."""
    obs_q_var, obs_c_var = 0.25, 0.25

    def terminal_risk(
        q: np.ndarray,
        qv: np.ndarray,
        c: np.ndarray,
        cv: np.ndarray,
    ) -> float:
        score, _ = score_moments(q, qv, c, cv)
        action = active[np.argsort(score[active])[-SCHEDULED:]]
        predicted_service = np.zeros(UE_COUNT)
        predicted_service[action] = np.minimum(
            q[action], np.maximum(c[action], 0.0)
        )
        next_q = np.maximum(q + predicted_arrivals - predicted_service, 0.0)
        next_c = 0.90 * c + 0.10 * 14.0
        next_qv = qv + 4.0 + 0.40 * predicted_arrivals
        next_cv = cv + 1.5
        next_score, next_score_var = score_moments(
            next_q, next_qv, next_c, next_cv
        )
        return topm_boundary_risk(next_score, next_score_var, active)

    base_risk = terminal_risk(mean_q, var_q, mean_c, var_c)
    values = np.full(UE_COUNT, -np.inf)
    for i in active:
        post_qv = var_q.copy()
        post_cv = var_c.copy()
        post_qv[i] = var_q[i] * obs_q_var / (var_q[i] + obs_q_var)
        post_cv[i] = var_c[i] * obs_c_var / (var_c[i] + obs_c_var)
        update_qv = var_q[i] * var_q[i] / (var_q[i] + obs_q_var)
        update_cv = var_c[i] * var_c[i] / (var_c[i] + obs_c_var)
        expected = 0.0
        for field, radius in (
            ("queue", np.sqrt(max(2.0 * update_qv, 0.0))),
            ("capacity", np.sqrt(max(2.0 * update_cv, 0.0))),
        ):
            for sign in (-1.0, 1.0):
                q = mean_q.copy()
                c = mean_c.copy()
                if field == "queue":
                    q[i] = max(q[i] + sign * radius, 0.0)
                else:
                    c[i] = max(c[i] + sign * radius, 0.0)
                expected += 0.25 * terminal_risk(q, post_qv, c, post_cv)
        values[i] = immediate_voi[i] + 0.95 * (base_risk - expected)
    return values


def select_queries(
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
    available = set(int(i) for i in active)
    queried: list[int] = []
    obs_q_var, obs_c_var = 0.25, 0.25
    for rank in range(min(BUDGET, len(available))):
        idxs = np.asarray(sorted(available), dtype=int)
        score_mean, score_var = score_moments(mean_q, var_q, mean_c, var_c)
        score_std = np.sqrt(score_var)
        selected = active[np.argsort(score_mean[active])[-SCHEDULED:]]
        selected_mask = np.zeros(UE_COUNT, dtype=bool)
        selected_mask[selected] = True
        excluded = active[~selected_mask[active]]
        weakest_selected = float(np.min(score_mean[selected]))
        strongest_excluded = float(np.max(score_mean[excluded]))

        post_var_q = var_q * obs_q_var / (var_q + obs_q_var)
        post_var_c = var_c * obs_c_var / (var_c + obs_c_var)
        _, post_score_var = score_moments(mean_q, post_var_q, mean_c, post_var_c)
        update_std = np.sqrt(np.maximum(score_var - post_score_var, 1e-9))
        voi = np.zeros(UE_COUNT)
        decision_flip = np.zeros(UE_COUNT)
        for i in active:
            if selected_mask[i]:
                voi[i] = positive_part(
                    score_mean[i], update_std[i], strongest_excluded, upper=False
                )
                decision_flip[i] = flip_probability(
                    score_mean[i],
                    update_std[i],
                    strongest_excluded,
                    upper=False,
                )
            else:
                voi[i] = positive_part(
                    score_mean[i], update_std[i], weakest_selected, upper=True
                )
                decision_flip[i] = flip_probability(
                    score_mean[i],
                    update_std[i],
                    weakest_selected,
                    upper=True,
                )
        information = 0.5 * (
            np.log1p(var_q / obs_q_var) + np.log1p(var_c / obs_c_var)
        )

        if method == "random":
            chosen = int(policy_rng.choice(idxs))
        elif method == "round_robin":
            chosen = int(idxs[np.argmax(ages[idxs])])
        elif method == "max_uncertainty":
            chosen = int(idxs[np.argmax(score_std[idxs])])
        elif method == "decision_flip":
            chosen = int(idxs[np.argmax(decision_flip[idxs])])
        elif method == "voi_only":
            chosen = int(idxs[np.argmax(voi[idxs])])
        elif method == "episync":
            chosen = (
                int(idxs[np.argmax(score_std[idxs])])
                if rank == 0
                else int(idxs[np.argmax(voi[idxs])])
            )
        elif method == "episync_egate":
            chosen = (
                int(idxs[np.argmax(score_std[idxs])])
                if exploration_active and rank == 0
                else int(idxs[np.argmax(voi[idxs])])
            )
        elif method == "episync_rollout":
            if rank == 0:
                chosen = int(idxs[np.argmax(score_std[idxs])])
            else:
                value = packet_rollout_values(
                    active,
                    mean_q,
                    var_q,
                    mean_c,
                    var_c,
                    predicted_arrivals,
                    voi,
                )
                chosen = int(idxs[np.argmax(value[idxs])])
        elif method == "efe_proxy":
            v = voi[idxs] / max(float(np.max(voi[idxs])), 1e-12)
            e = information[idxs] / max(float(np.max(information[idxs])), 1e-12)
            chosen = int(idxs[np.argmax(v + e)])
        else:
            raise ValueError(method)

        # Reports reveal the current packet queue and service opportunity.
        mean_q[chosen] = true_q[chosen]
        mean_c[chosen] = true_c[chosen]
        var_q[chosen] = obs_q_var
        var_c[chosen] = obs_c_var
        ages[chosen] = 0
        queried.append(chosen)
        available.remove(chosen)
    return queried


def simulate(
    arrival_driver: np.ndarray,
    service_driver: np.ndarray,
    valid_driver: np.ndarray,
    scenario: str,
    method: str,
    seed: int,
    horizon: int,
) -> dict:
    env_rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(seed + 10_000_000)
    phase = int(env_rng.integers(0, len(arrival_driver)))
    queues = [deque() for _ in range(UE_COUNT)]
    mean_q = np.zeros(UE_COUNT)
    mean_c = np.full(UE_COUNT, 14.0)
    var_q = np.full(UE_COUNT, 16.0)
    var_c = np.full(UE_COUNT, 9.0)
    ages = np.arange(UE_COUNT, dtype=int)
    predicted_arrivals = np.full(UE_COUNT, 5.0)
    last_predicted_service = np.zeros(UE_COUNT)

    delay_samples: list[int] = []
    queue_sum = 0.0
    head_sla_sum = 0.0
    regret_sum = 0.0
    normalized_regret_den = 0.0
    agreement_sum = 0.0
    served_sum = 0
    arrival_sum = 0
    drop_sum = 0
    measured_slots = 0
    e_gate = None
    calibration_sum = 0.0
    calibration_count = 0
    null_scale_upper = np.nan
    alarm_slot = -1
    active_gate_slots = 0

    for t in range(horizon):
        trace_idx = (phase + t) % len(arrival_driver)
        active = np.flatnonzero(valid_driver[trace_idx])
        load_multiplier = 1.0
        interference_multiplier = 1.0
        if scenario == "load_interference_shift" and t >= horizon // 2:
            load_multiplier = 1.35
            interference_multiplier = 0.90

        arrival_lambda = arrival_driver[trace_idx] * load_multiplier
        true_capacity = np.floor(
            service_driver[trace_idx] * interference_multiplier
        ).astype(int)
        arrivals = env_rng.poisson(arrival_lambda)

        for i in active:
            admitted = min(int(arrivals[i]), BUFFER_PACKETS - len(queues[i]))
            dropped = int(arrivals[i]) - admitted
            queues[i].extend([t] * admitted)
            if t >= BURN_IN:
                arrival_sum += int(arrivals[i])
                drop_sum += dropped

        # The remote queue model propagates expected arrivals and its own
        # predicted service, so scheduling decisions alter future beliefs.
        mean_q = np.maximum(mean_q + predicted_arrivals - last_predicted_service, 0)
        mean_c = 0.90 * mean_c + 0.10 * 14.0
        var_q += 4.0 + 0.40 * predicted_arrivals
        var_c += 1.5
        ages += 1

        true_q = np.asarray([len(q) for q in queues], dtype=float)
        exploration_active = bool(e_gate is not None and e_gate.alarmed)
        active_gate_slots += int(exploration_active)
        pre_query_q = mean_q.copy()
        pre_query_q_var = var_q.copy()
        pre_query_c = mean_c.copy()
        pre_query_c_var = var_c.copy()
        queries = select_queries(
            method,
            active,
            mean_q,
            var_q,
            mean_c,
            var_c,
            ages,
            true_q,
            true_capacity.astype(float),
            predicted_arrivals,
            policy_rng,
            exploration_active=exploration_active,
        )
        if method == "episync_egate" and queries:
            nis_values = []
            for i in queries:
                q_innovation = true_q[i] - pre_query_q[i]
                c_innovation = float(true_capacity[i]) - pre_query_c[i]
                nis_values.append(
                    q_innovation * q_innovation / (pre_query_q_var[i] + 0.25)
                    + c_innovation * c_innovation / (pre_query_c_var[i] + 0.25)
                )
            if t < BURN_IN:
                calibration_sum += float(np.sum(nis_values))
                calibration_count += len(nis_values)
                if t == BURN_IN - 1:
                    calibration_df = 2 * calibration_count
                    null_scale_upper = calibration_sum / stats.chi2.ppf(
                        0.025, calibration_df
                    )
                    e_gate = MixtureEGate(
                        max_observations=max(
                            1, (horizon - BURN_IN) * BUDGET
                        ),
                        alpha=0.025,
                    )
            elif e_gate is not None:
                was_alarmed = e_gate.alarmed
                e_gate.update(
                    np.asarray(nis_values) / null_scale_upper,
                    degrees_of_freedom=2,
                )
                if e_gate.alarmed and not was_alarmed:
                    alarm_slot = t
        predicted_score, _ = score_moments(mean_q, var_q, mean_c, var_c)
        action = active[np.argsort(predicted_score[active])[-SCHEDULED:]]
        true_score = true_q * true_capacity
        oracle = active[np.argsort(true_score[active])[-SCHEDULED:]]

        if t >= BURN_IN:
            oracle_utility = float(np.sum(true_score[oracle]))
            regret_sum += max(
                0.0, oracle_utility - float(np.sum(true_score[action]))
            )
            normalized_regret_den += oracle_utility
            agreement_sum += float(np.array_equal(np.sort(action), np.sort(oracle)))
            queue_sum += float(np.sum(true_q))
            head_delays = [
                t - queues[i][0] if len(queues[i]) else 0 for i in active
            ]
            head_sla_sum += float(np.mean(np.asarray(head_delays) > 20))
            measured_slots += 1

        served_this_slot = np.zeros(UE_COUNT)
        for i in action:
            served = min(int(true_capacity[i]), len(queues[i]))
            served_this_slot[i] = served
            for _ in range(served):
                born = queues[i].popleft()
                if t >= BURN_IN:
                    delay_samples.append(t - born + 1)
                    served_sum += 1

        # The controller knows the chosen action but estimates its realized
        # service using the synchronized capacity belief.
        last_predicted_service = np.zeros(UE_COUNT)
        last_predicted_service[action] = np.minimum(
            mean_q[action], np.maximum(mean_c[action], 0.0)
        )
        predicted_arrivals = 0.95 * predicted_arrivals + 0.05 * arrival_lambda

    delays = np.asarray(delay_samples, dtype=float)
    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "horizon": horizon,
        "burn_in": BURN_IN,
        "decision_regret": regret_sum / max(measured_slots, 1),
        "normalized_regret_pct": 100.0 * regret_sum
        / max(normalized_regret_den, 1e-12),
        "exact_action_agreement": agreement_sum / max(measured_slots, 1),
        "mean_queue_packets": queue_sum / max(measured_slots, 1),
        "mean_packet_delay_slots": float(np.mean(delays)) if len(delays) else np.nan,
        "p95_packet_delay_slots": float(np.percentile(delays, 95))
        if len(delays)
        else np.nan,
        "head_delay_sla_violation": head_sla_sum / max(measured_slots, 1),
        "goodput_packets_per_slot": served_sum / max(measured_slots, 1),
        "drop_rate": drop_sum / max(arrival_sum, 1),
        "served_packets": served_sum,
        "arriving_packets": arrival_sum,
        "e_gate_alarm_slot": alarm_slot,
        "e_gate_fraction": active_gate_slots / horizon,
        "e_gate_null_scale_upper": null_scale_upper,
        "e_gate_max_log_e": e_gate.max_log_e if e_gate is not None else 0.0,
    }


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def summarize(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = (
        "decision_regret",
        "normalized_regret_pct",
        "exact_action_agreement",
        "mean_queue_packets",
        "mean_packet_delay_slots",
        "p95_packet_delay_slots",
        "head_delay_sla_violation",
        "goodput_packets_per_slot",
        "drop_rate",
    )
    rows = []
    for (scenario, method), g in runs.groupby(["scenario", "method"]):
        for metric in metrics:
            x = g[metric].to_numpy(float)
            sem = stats.sem(x)
            tcrit = stats.t.ppf(0.975, len(x) - 1)
            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "metric": metric,
                    "mean": float(np.mean(x)),
                    "ci95_low": float(np.mean(x) - tcrit * sem),
                    "ci95_high": float(np.mean(x) + tcrit * sem),
                    "seeds": len(x),
                }
            )
    summary = pd.DataFrame(rows)

    tests = []
    for scenario, g in runs.groupby("scenario"):
        for target_name in ("episync", "episync_rollout"):
            target = g[g.method == target_name][
                ["seed", "mean_packet_delay_slots", "decision_regret"]
            ].rename(
                columns={
                    "mean_packet_delay_slots": "target_delay",
                    "decision_regret": "target_regret",
                }
            )
            start = len(tests)
            for baseline in METHODS:
                if baseline == target_name:
                    continue
                base = g[g.method == baseline][
                    ["seed", "mean_packet_delay_slots", "decision_regret"]
                ].rename(
                    columns={
                        "mean_packet_delay_slots": "baseline_delay",
                        "decision_regret": "baseline_regret",
                    }
                )
                paired = target.merge(base, on="seed")
                delay_delta = paired.baseline_delay - paired.target_delay
                regret_delta = paired.baseline_regret - paired.target_regret
                tcrit = stats.t.ppf(0.975, len(paired) - 1)
                delay_ci = tcrit * stats.sem(delay_delta)
                regret_ci = tcrit * stats.sem(regret_delta)
                tests.append(
                    {
                        "scenario": scenario,
                        "target": target_name,
                        "baseline": baseline,
                        "paired_seeds": len(paired),
                        "baseline_minus_target_delay": delay_delta.mean(),
                        "delay_ci95_low": delay_delta.mean() - delay_ci,
                        "delay_ci95_high": delay_delta.mean() + delay_ci,
                        "p_target_delay_lower_one_sided": stats.ttest_rel(
                            paired.target_delay,
                            paired.baseline_delay,
                            alternative="less",
                        ).pvalue,
                        "baseline_minus_target_regret": regret_delta.mean(),
                        "regret_ci95_low": regret_delta.mean() - regret_ci,
                        "regret_ci95_high": regret_delta.mean() + regret_ci,
                    }
                )
            p = np.asarray(
                [r["p_target_delay_lower_one_sided"] for r in tests[start:]]
            )
            for row, adjusted in zip(tests[start:], holm(p)):
                row["holm_p_delay_within_scenario_target"] = adjusted
    return summary, pd.DataFrame(tests)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    arrivals, service, valid, metadata = build_trace_drivers()
    rows = []
    for scenario_idx, scenario in enumerate(SCENARIOS):
        for seed_idx in range(args.seeds):
            seed = 3_200_000 + 10_000 * scenario_idx + seed_idx
            for method in METHODS:
                rows.append(
                    simulate(
                        arrivals,
                        service,
                        valid,
                        scenario,
                        method,
                        seed,
                        args.horizon,
                    )
                )
        print(f"completed scenario={scenario}", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "runs.csv", index=False)
    summary, tests = summarize(runs)
    summary.to_csv(args.out / "summary.csv", index=False)
    tests.to_csv(args.out / "paired_tests.csv", index=False)
    manifest = {
        "experiment": "trace-calibrated counterfactual packet-queue emulator",
        "not_claimed": ["ns-3", "5G-LENA", "radio-stack reproduction", "HIL"],
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE),
        "source_doi": "10.5281/zenodo.17092369",
        "trace_metadata": metadata,
        "methods": list(METHODS),
        "scenarios": list(SCENARIOS),
        "seeds": args.seeds,
        "horizon": args.horizon,
        "burn_in": BURN_IN,
        "budget": BUDGET,
        "scheduled_ues": SCHEDULED,
        "packet_bytes": PACKET_BYTES,
        "buffer_packets": BUFFER_PACKETS,
        "expected_rows": len(METHODS) * len(SCENARIOS) * args.seeds,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(runs)} runs to {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""Trace-replay active synchronization on the public 6G-PATH RAN dataset.

This experiment tests whether telemetry-selection rankings survive contact
with real multi-UE RAN measurements.  It is deliberately called trace replay:
the recorded outcomes are exogenous, so it does not claim counterfactual
closed-loop effects of a new scheduler.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from sequential_e_gate import MixtureEGate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "external" / "ran_traces" / "6gpath_ran_kafka.csv"
OUT = ROOT / "results" / "ran_trace_replay"

UE_COUNT = 4
BUDGET = 2
MIN_ACTIVE = 3
SEEDS = 20
METHODS = [
    "random",
    "round_robin",
    "max_uncertainty",
    "efe_proxy",
    "voi_only",
    "episync",
    "episync_rollout",
]
METRICS = [
    "cqi",
    "dl_brate",
    "dl_mcs",
    "pusch_snr_db",
    "ul_brate",
    "ul_mcs",
    "error_rate",
]
SCORE_WEIGHTS = {
    # High achievable rate and radio quality: an opportunity-oriented action.
    "throughput_opportunity": np.array([0.15, 0.35, 0.15, 0.05, 0.20, 0.10, 0.0]),
    # High demand/retransmission pressure and weak radio quality: an urgency action.
    "service_urgency": np.array([-0.15, 0.05, 0.0, -0.10, 0.40, 0.0, 0.50]),
}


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


def build_panel() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    raw = pd.read_csv(SOURCE)
    ue_ids = sorted(
        {
            int(v)
            for i in range(UE_COUNT)
            for v in raw[f"ue_list_{i}_ue_container_imsi"].dropna().tolist()
        }
    )
    if len(ue_ids) != UE_COUNT:
        raise RuntimeError(f"expected four stable IMSIs, found {ue_ids}")
    index = {ue_id: j for j, ue_id in enumerate(ue_ids)}
    panel = np.full((len(raw), UE_COUNT, len(METRICS)), np.nan)

    for t, row in raw.iterrows():
        for slot in range(UE_COUNT):
            prefix = f"ue_list_{slot}_ue_container_"
            imsi = row[prefix + "imsi"]
            if pd.isna(imsi):
                continue
            j = index[int(imsi)]
            ok = float(row[prefix + "dl_nof_ok"])
            nok = float(row[prefix + "dl_nof_nok"])
            values = [
                row[prefix + "cqi"],
                np.log1p(row[prefix + "dl_brate"]),
                row[prefix + "dl_mcs"],
                row[prefix + "pusch_snr_db"],
                np.log1p(row[prefix + "ul_brate"]),
                row[prefix + "ul_mcs"],
                nok / max(ok + nok, 1.0),
            ]
            panel[t, j] = np.asarray(values, dtype=float)

    active = np.isfinite(panel).all(axis=2)
    keep = active.sum(axis=1) >= MIN_ACTIVE
    panel = panel[keep]
    active = active[keep]
    times = raw.loc[keep, "time"].to_numpy(np.int64)

    flat = panel[active]
    median = np.nanmedian(flat, axis=0)
    q25 = np.nanpercentile(flat, 25, axis=0)
    q75 = np.nanpercentile(flat, 75, axis=0)
    scale = np.maximum(q75 - q25, 1e-3)
    normalized = (panel - median) / scale
    normalized = np.clip(normalized, -8.0, 8.0)

    # Per-feature process scale from consecutive observations of the same UE.
    diffs = []
    for j in range(UE_COUNT):
        x = normalized[:, j]
        valid_pair = np.isfinite(x[1:]).all(axis=1) & np.isfinite(x[:-1]).all(axis=1)
        if valid_pair.any():
            diffs.append(x[1:][valid_pair] - x[:-1][valid_pair])
    diff = np.vstack(diffs)
    process_var = np.maximum(np.nanvar(diff, axis=0), 0.02)
    obs_var = np.maximum(0.05 * process_var, 0.005)
    metadata = {
        "source_rows": len(raw),
        "replay_rows": len(normalized),
        "ue_ids": ue_ids,
        "minimum_active_ues": MIN_ACTIVE,
        "median": median.tolist(),
        "iqr": scale.tolist(),
        "process_var": process_var.tolist(),
        "obs_var": obs_var.tolist(),
    }
    return normalized, active, times, metadata


def top1_boundary_risk(
    mean: np.ndarray,
    var: np.ndarray,
    active_idx: np.ndarray,
    weights: np.ndarray,
) -> float:
    score_mu = mean @ weights
    score_std = np.sqrt(np.maximum(var @ (weights * weights), 1e-12))
    winner = int(active_idx[np.argmax(score_mu[active_idx])])
    rivals = active_idx[active_idx != winner]
    boundary = float(np.max(score_mu[rivals]))
    risk = positive_part(score_mu[winner], score_std[winner], boundary, upper=False)
    for i in rivals:
        risk += positive_part(
            score_mu[i], score_std[i], score_mu[winner], upper=True
        )
    return float(risk)


def ran_rollout_values(
    active_idx: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    weights: np.ndarray,
    obs_var: np.ndarray,
    process_var: np.ndarray,
    immediate_voi: np.ndarray,
) -> np.ndarray:
    """Exogenous random-walk rollout; no counterfactual control claim."""
    base_risk = top1_boundary_risk(
        mean, var + process_var, active_idx, weights
    )
    values = np.full(UE_COUNT, -np.inf)
    for i in active_idx:
        post_var = var.copy()
        post_var[i] = var[i] * obs_var / (var[i] + obs_var)
        update_var = var[i] * var[i] / (var[i] + obs_var)
        score_update_std = np.sqrt(
            max(float(np.sum(weights * weights * update_var)), 1e-12)
        )
        direction = update_var * weights / score_update_std
        expected = 0.0
        for sign in (-1.0, 1.0):
            sigma_mean = mean.copy()
            sigma_mean[i] += sign * direction
            expected += 0.5 * top1_boundary_risk(
                sigma_mean,
                post_var + process_var,
                active_idx,
                weights,
            )
        values[i] = immediate_voi[i] + 0.95 * (base_risk - expected)
    return values


def select_queries(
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
    queried: list[int] = []
    available = set(int(i) for i in active_idx)
    for rank in range(min(BUDGET, len(available))):
        idxs = np.asarray(sorted(available), dtype=int)
        score_mu = mean @ weights
        score_var = np.maximum(var @ (weights * weights), 1e-12)
        score_std = np.sqrt(score_var)
        winner = int(active_idx[np.argmax(score_mu[active_idx])])
        rivals = active_idx[active_idx != winner]
        boundary = float(np.max(score_mu[rivals]))

        posterior_mean_var = np.sum(
            (weights * weights) * (var * var) / (var + obs_var), axis=1
        )
        voi = np.zeros(UE_COUNT)
        decision_flip = np.zeros(UE_COUNT)
        for i in active_idx:
            sigma = np.sqrt(max(posterior_mean_var[i], 1e-12))
            if i == winner:
                voi[i] = positive_part(score_mu[i], sigma, boundary, upper=False)
                decision_flip[i] = flip_probability(
                    score_mu[i], sigma, boundary, upper=False
                )
            else:
                voi[i] = positive_part(
                    score_mu[i], sigma, score_mu[winner], upper=True
                )
                decision_flip[i] = flip_probability(
                    score_mu[i], sigma, score_mu[winner], upper=True
                )
        information = 0.5 * np.sum(np.log1p(var / obs_var), axis=1)

        if method == "random":
            chosen = int(rng.choice(idxs))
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
                value = ran_rollout_values(
                    active_idx,
                    mean,
                    var,
                    weights,
                    obs_var,
                    process_var,
                    voi,
                )
                chosen = int(idxs[np.argmax(value[idxs])])
        elif method == "efe_proxy":
            v = voi[idxs] / max(float(np.max(voi[idxs])), 1e-12)
            e = information[idxs] / max(float(np.max(information[idxs])), 1e-12)
            chosen = int(idxs[np.argmax(v + e)])
        else:
            raise ValueError(method)
        queried.append(chosen)
        available.remove(chosen)
    return queried


def simulate(
    panel: np.ndarray,
    active: np.ndarray,
    weights: np.ndarray,
    process_var: np.ndarray,
    obs_var: np.ndarray,
    method: str,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    d = panel.shape[2]
    mean = np.zeros((UE_COUNT, d))
    var = np.tile(2.0 * process_var, (UE_COUNT, 1))
    ages = np.zeros(UE_COUNT, dtype=int)
    initialized = np.zeros(UE_COUNT, dtype=bool)

    regret = []
    agreement = []
    score_error = []
    selected_queries = 0
    burn_in = 30
    e_gate = None
    calibration_sum = 0.0
    calibration_count = 0
    null_scale_upper = np.nan
    alarm_slot = -1
    active_gate_slots = 0

    for t in range(len(panel)):
        active_idx = np.flatnonzero(active[t])
        for i in active_idx:
            if not initialized[i]:
                mean[i] = panel[t, i]
                initialized[i] = True
                var[i] = obs_var
        if len(active_idx) < MIN_ACTIVE:
            continue

        # Remote belief ages between received reports.
        var[active_idx] += process_var
        exploration_active = bool(e_gate is not None and e_gate.alarmed)
        active_gate_slots += int(exploration_active)
        pre_query_mean = mean.copy()
        pre_query_var = var.copy()
        queries = select_queries(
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
        nis_values = []
        for i in queries:
            noise = rng.normal(0.0, np.sqrt(obs_var))
            observation = panel[t, i] + noise
            innovation = observation - pre_query_mean[i]
            innovation_var = pre_query_var[i] + obs_var
            nis_values.append(
                float(np.sum((innovation * innovation) / innovation_var))
            )
            gain = var[i] / (var[i] + obs_var)
            mean[i] += gain * (observation - mean[i])
            var[i] = np.maximum((1.0 - gain) * var[i], 1e-8)
            ages[i] = 0
        if method == "episync_egate" and nis_values:
            if t < burn_in:
                calibration_sum += float(np.sum(nis_values))
                calibration_count += len(nis_values)
                if t == burn_in - 1:
                    calibration_df = d * calibration_count
                    null_scale_upper = calibration_sum / stats.chi2.ppf(
                        0.025, calibration_df
                    )
                    e_gate = MixtureEGate(
                        max_observations=max(
                            1, (len(panel) - burn_in) * BUDGET
                        ),
                        alpha=0.025,
                    )
            elif e_gate is not None:
                was_alarmed = e_gate.alarmed
                e_gate.update(
                    np.asarray(nis_values) / null_scale_upper,
                    degrees_of_freedom=d,
                )
                if e_gate.alarmed and not was_alarmed:
                    alarm_slot = t
        ages[active_idx] += 1
        selected_queries += len(queries)

        true_scores = panel[t] @ weights
        pred_scores = mean @ weights
        oracle = int(active_idx[np.argmax(true_scores[active_idx])])
        chosen = int(active_idx[np.argmax(pred_scores[active_idx])])
        if t >= burn_in:
            regret.append(max(0.0, true_scores[oracle] - true_scores[chosen]))
            agreement.append(float(oracle == chosen))
            score_error.append(
                float(np.mean((pred_scores[active_idx] - true_scores[active_idx]) ** 2))
            )

    return {
        "method": method,
        "seed": seed,
        "budget": BUDGET,
        "samples": len(regret),
        "decision_regret": float(np.mean(regret)),
        "exact_action_agreement": float(np.mean(agreement)),
        "score_mse": float(np.mean(score_error)),
        "queries_per_slot": selected_queries / len(panel),
        "e_gate_alarm_slot": alarm_slot,
        "e_gate_fraction": active_gate_slots / len(panel),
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, active, times, metadata = build_panel()
    rows = []
    for score_name, weights in SCORE_WEIGHTS.items():
        for seed_idx in range(SEEDS):
            seed = 1_200_000 + 10_000 * list(SCORE_WEIGHTS).index(score_name) + seed_idx
            for method in METHODS:
                row = simulate(
                    panel,
                    active,
                    weights,
                    np.asarray(metadata["process_var"]),
                    np.asarray(metadata["obs_var"]),
                    method,
                    seed,
                )
                row["score_definition"] = score_name
                rows.append(row)
        print(f"completed score={score_name}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "runs.csv", index=False)

    summary_rows = []
    for (score_name, method), g in runs.groupby(["score_definition", "method"]):
        for metric in ["decision_regret", "exact_action_agreement", "score_mse"]:
            x = g[metric].to_numpy(float)
            sem = stats.sem(x)
            tcrit = stats.t.ppf(0.975, len(x) - 1)
            summary_rows.append(
                {
                    "score_definition": score_name,
                    "method": method,
                    "metric": metric,
                    "mean": x.mean(),
                    "ci95_low": x.mean() - tcrit * sem,
                    "ci95_high": x.mean() + tcrit * sem,
                    "seeds": len(x),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    tests = []
    for score_name, g in runs.groupby("score_definition"):
        for target_name in ("episync", "episync_rollout"):
            target = g[g.method == target_name][
                ["seed", "decision_regret"]
            ].rename(columns={"decision_regret": "target_regret"})
            start = len(tests)
            for baseline in [m for m in METHODS if m != target_name]:
                base = g[g.method == baseline][
                    ["seed", "decision_regret"]
                ].rename(columns={"decision_regret": "baseline_regret"})
                paired = target.merge(base, on="seed", validate="one_to_one")
                gain = (
                    paired.baseline_regret.to_numpy()
                    - paired.target_regret.to_numpy()
                )
                sem = stats.sem(gain)
                tcrit = stats.t.ppf(0.975, len(gain) - 1)
                p = stats.ttest_rel(
                    paired.baseline_regret,
                    paired.target_regret,
                    alternative="greater",
                ).pvalue
                tests.append(
                    {
                        "score_definition": score_name,
                        "target": target_name,
                        "baseline": baseline,
                        "paired_seeds": len(gain),
                        "baseline_minus_target": gain.mean(),
                        "relative_gain_pct": 100
                        * gain.mean()
                        / paired.baseline_regret.mean(),
                        "ci95_low": gain.mean() - tcrit * sem,
                        "ci95_high": gain.mean() + tcrit * sem,
                        "p_target_lower_one_sided": p,
                    }
                )
            family = tests[start:]
            adjusted = holm(
                np.asarray([row["p_target_lower_one_sided"] for row in family])
            )
            for row, p_adj in zip(family, adjusted):
                row["holm_p_within_score_target"] = p_adj
    paired = pd.DataFrame(tests)
    paired.to_csv(OUT / "paired_tests.csv", index=False)

    import json

    metadata.update(
        {
            "dataset_doi": "10.5281/zenodo.17092369",
            "license": "CC BY 4.0",
            "trace_replay": True,
            "closed_loop_counterfactual_claim": False,
            "time_min": int(times.min()),
            "time_max": int(times.max()),
            "methods": METHODS,
            "score_weights": {k: v.tolist() for k, v in SCORE_WEIGHTS.items()},
            "seeds": SEEDS,
            "budget": BUDGET,
        }
    )
    (OUT / "manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    report = [
        "# 6G-PATH RAN Trace Replay",
        "",
        "This is a read-only real-trace replay, not a counterfactual closed-loop scheduler evaluation.",
        "",
        "## Decision-regret summary",
        "",
        summary.query("metric == 'decision_regret'").to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Paired tests",
        "",
        paired.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {len(runs)} runs from {len(panel)} replay rows", flush=True)


if __name__ == "__main__":
    main()

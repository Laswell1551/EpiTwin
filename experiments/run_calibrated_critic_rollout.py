"""CalEpi-R: calibrated terminal critic for scalable telemetry rollout.

The script enforces seed-level train/scale/calibration/validation/final splits.
The final split is evaluated only by the explicit ``final`` or ``all`` stage.
Targets use latent simulator state, but critic features and online policies use
only controller-observable quantities.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pilot_active_sync import (
    Config,
    choose_queries,
    env_params,
    gaussian_topm_boundary_risk,
    model_params,
    positive_part_expectation,
    simulate_run,
    top_set,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "calibrated_critic"
DATASET = OUT / "dataset.csv.gz"
PACKAGE = OUT / "critic_models.joblib"
LOCK = OUT / "locked_config.json"

SPLIT_SEEDS = {
    "train": {
        "stationary": list(range(30_000, 30_024)),
        "shift": list(range(33_000, 33_024)),
    },
    "scale": {
        "stationary": list(range(36_000, 36_008)),
        "shift": list(range(39_000, 39_008)),
    },
    "calibration": {
        "stationary": list(range(42_000, 42_012)),
        "shift": list(range(45_000, 45_012)),
    },
    "validation": {
        "stationary": list(range(50_000, 50_010)),
        "shift": list(range(53_000, 53_010)),
    },
    "final": {
        # The 60k/63k ranges were consumed by the end-to-end smoke test and are
        # deliberately retired. These ranges remain unopened for the full run.
        "stationary": list(range(72_000, 72_020)),
        "shift": list(range(75_000, 75_020)),
    },
}

BASELINE_METHODS = (
    "max_uncertainty",
    "aif_efe_proxy",
    "episync",
    "episync_rollout",
)
CAL_METHODS = ("calepi_point", "calepi_ucb", "calepi_safe")


@dataclass(frozen=True)
class StudyConfig:
    entities: int = 12
    selected: int = 3
    budget: int = 2
    data_horizon: int = 600
    data_burn_in: int = 100
    snapshot_stride: int = 50
    target_horizon: int = 8
    target_rollouts: int = 4
    discount: float = 0.95
    alpha: float = 0.10
    obs_var: tuple[float, ...] = (0.05, 0.04, 0.03)
    score_weights: tuple[float, ...] = (1.00, 0.75, 1.30)
    nis_decay: float = 0.95


def initial_state(
    cfg: StudyConfig, seed: int
) -> tuple[
    np.random.Generator,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    rng = np.random.default_rng(seed)
    k, d = cfg.entities, 3
    heterogeneity = rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
    true_state = np.maximum(
        rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0
    )
    mean = true_state + rng.normal(0.0, 0.25, size=(k, d))
    var = np.full((k, d), [0.18, 0.13, 0.09])
    ages = np.arange(k, dtype=int) % 5
    return rng, heterogeneity, true_state, mean, var, ages


def immediate_voi(
    mean: np.ndarray,
    var: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    m: int,
) -> np.ndarray:
    score_mu = mean @ weights
    selected = top_set(score_mu, m)
    selected_mask = np.zeros(len(score_mu), dtype=bool)
    selected_mask[selected] = True
    excluded = np.flatnonzero(~selected_mask)
    weakest_selected = float(np.min(score_mu[selected]))
    strongest_excluded = float(np.max(score_mu[excluded]))
    values = np.zeros(len(score_mu))
    for i in range(len(score_mu)):
        update_var = float(
            np.sum((weights * weights) * (var[i] * var[i]) / (var[i] + obs_var))
        )
        update_std = math.sqrt(max(update_var, 1e-12))
        if selected_mask[i]:
            values[i] = positive_part_expectation(
                score_mu[i], update_std, strongest_excluded, upper=False
            )
        else:
            values[i] = positive_part_expectation(
                score_mu[i], update_std, weakest_selected, upper=True
            )
    return values


def flip_probability(
    score_mu: np.ndarray,
    update_std: np.ndarray,
    selected_mask: np.ndarray,
    m: int,
) -> np.ndarray:
    selected = np.flatnonzero(selected_mask)
    excluded = np.flatnonzero(~selected_mask)
    weak = float(np.min(score_mu[selected]))
    strong = float(np.max(score_mu[excluded]))
    out = np.zeros(len(score_mu))
    for i in range(len(score_mu)):
        sigma = max(float(update_std[i]), 1e-10)
        if selected_mask[i]:
            out[i] = float(ndtr((strong - score_mu[i]) / sigma))
        else:
            out[i] = float(ndtr((score_mu[i] - weak) / sigma))
    return out


def query_update(
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    idx: int,
    true_state: np.ndarray,
    noise: np.ndarray,
    obs_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gain = var[idx] / (var[idx] + obs_var)
    mean[idx] = mean[idx] + gain * (true_state[idx] + noise[idx] - mean[idx])
    var[idx] = np.maximum((1.0 - gain) * var[idx], 1e-10)
    ages[idx] = 0
    return mean, var, ages


def candidate_features(
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    candidate: int,
    available: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    m: int,
    t: int,
    horizon: int,
    nis_ema: float,
    heterogeneity: np.ndarray,
    cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    if cache is None:
        cache = {}
    if not cache:
        score_mu = mean @ weights
        score_var = np.maximum(var @ (weights * weights), 1e-12)
        score_std = np.sqrt(score_var)
        selected = top_set(score_mu, m)
        selected_mask = np.zeros(len(score_mu), dtype=bool)
        selected_mask[selected] = True
        excluded = np.flatnonzero(~selected_mask)
        weak = float(np.min(score_mu[selected]))
        strong = float(np.max(score_mu[excluded]))
        vois = immediate_voi(mean, var, obs_var, weights, m)
        update_var = np.sum(
            (weights * weights) * (var * var) / (var + obs_var), axis=1
        )
        update_std = np.sqrt(np.maximum(update_var, 1e-12))
        flips = flip_probability(score_mu, update_std, selected_mask, m)
        info = 0.5 * np.sum(np.log1p(var / obs_var), axis=1)
        state_reduction = np.sum((var * var) / (var + obs_var), axis=1)
        posterior_score_std = np.sqrt(
            np.maximum(
                (var * obs_var / (var + obs_var)) @ (weights * weights),
                1e-12,
            )
        )
        def desc_rank(values: np.ndarray) -> np.ndarray:
            order = np.argsort(-values, kind="mergesort")
            ranks = np.empty(len(values), dtype=float)
            ranks[order] = np.arange(len(values), dtype=float)
            return ranks / max(len(values) - 1, 1)

        cache.update(
            {
                "score_mu": score_mu,
                "score_std": score_std,
                "selected_mask": selected_mask,
                "weak": weak,
                "strong": strong,
                "margin": weak - strong,
                "vois": vois,
                "flips": flips,
                "info": info,
                "state_reduction": state_reduction,
                "posterior_score_std": posterior_score_std,
                "score_rank": desc_rank(score_mu),
                "uncertainty_rank": desc_rank(score_std),
                "voi_rank": desc_rank(vois),
                "boundary_risk": gaussian_topm_boundary_risk(
                    mean, var, weights, m
                ),
                "available_count": int(np.sum(available)),
            }
        )
    score_mu = cache["score_mu"]
    score_std = cache["score_std"]
    selected_mask = cache["selected_mask"]
    weak = cache["weak"]
    strong = cache["strong"]
    margin = cache["margin"]
    vois = cache["vois"]
    flips = cache["flips"]
    info = cache["info"]
    state_reduction = cache["state_reduction"]
    posterior_score_std = cache["posterior_score_std"]

    if selected_mask[candidate]:
        signed_boundary = score_mu[candidate] - strong
    else:
        signed_boundary = weak - score_mu[candidate]
    return {
        "f_score_mu": float(score_mu[candidate]),
        "f_score_std": float(score_std[candidate]),
        "f_selected": float(selected_mask[candidate]),
        "f_signed_boundary": float(signed_boundary),
        "f_abs_boundary_z": float(
            abs(signed_boundary) / max(score_std[candidate], 1e-10)
        ),
        "f_immediate_voi": float(vois[candidate]),
        "f_flip_probability": float(flips[candidate]),
        "f_information_gain": float(info[candidate]),
        "f_state_var_reduction": float(state_reduction[candidate]),
        "f_posterior_score_std": float(posterior_score_std[candidate]),
        "f_age": float(ages[candidate]),
        "f_age_log1p": float(np.log1p(ages[candidate])),
        "f_score_rank": float(cache["score_rank"][candidate]),
        "f_uncertainty_rank": float(cache["uncertainty_rank"][candidate]),
        "f_voi_rank": float(cache["voi_rank"][candidate]),
        "f_mean_dim0": float(mean[candidate, 0]),
        "f_mean_dim1": float(mean[candidate, 1]),
        "f_mean_dim2": float(mean[candidate, 2]),
        "f_var_dim0": float(var[candidate, 0]),
        "f_var_dim1": float(var[candidate, 1]),
        "f_var_dim2": float(var[candidate, 2]),
        "f_heterogeneity_dim0": float(heterogeneity[candidate, 0]),
        "f_heterogeneity_dim1": float(heterogeneity[candidate, 1]),
        "f_heterogeneity_dim2": float(heterogeneity[candidate, 2]),
        "f_selection_margin": float(margin),
        "f_weakest_selected": weak,
        "f_strongest_excluded": strong,
        "f_boundary_risk": float(cache["boundary_risk"]),
        "f_global_score_mean": float(np.mean(score_mu)),
        "f_global_score_std": float(np.std(score_mu)),
        "f_global_unc_mean": float(np.mean(score_std)),
        "f_global_unc_max": float(np.max(score_std)),
        "f_global_unc_q75": float(np.quantile(score_std, 0.75)),
        "f_global_var_sum": float(np.sum(var)),
        "f_available_count": float(cache["available_count"]),
        "f_time_fraction": float(t / max(horizon - 1, 1)),
        "f_time_after_half": float(t >= horizon // 2),
        "f_nis_ema": float(nis_ema),
    }


def discounted_regret(
    true_state: np.ndarray, mean: np.ndarray, weights: np.ndarray, m: int
) -> float:
    true_scores = true_state @ weights
    action = top_set(mean @ weights, m)
    oracle = top_set(true_scores, m)
    return max(
        0.0, float(np.sum(true_scores[oracle]) - np.sum(true_scores[action]))
    )


def advance_state(
    scenario: str,
    t: int,
    horizon: int,
    true_state: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    heterogeneity: np.ndarray,
    action: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = len(true_state)
    selected_mask = np.zeros(k)
    selected_mask[action] = 1.0
    service = np.column_stack(
        [0.48 * selected_mask, np.zeros(k), 0.22 * selected_mask]
    )
    a_env, b_env, q_env = env_params(scenario, t, horizon)
    a_model, b_model, q_model = model_params(scenario, t, horizon)
    process_noise = rng.normal(0.0, np.sqrt(q_env), size=true_state.shape)
    true_state = np.maximum(
        true_state * a_env + b_env + heterogeneity - service + process_noise,
        0.0,
    )
    mean = np.maximum(
        mean * a_model + b_model + heterogeneity - service,
        0.0,
    )
    var = var * (a_model * a_model) + q_model
    ages = ages + 1
    return true_state, mean, var, ages


def counterfactual_target(
    cfg: StudyConfig,
    scenario: str,
    seed: int,
    t0: int,
    candidate: int,
    true_state0: np.ndarray,
    mean0: np.ndarray,
    var0: np.ndarray,
    ages0: np.ndarray,
    heterogeneity: np.ndarray,
    nis_ema: float,
) -> float:
    weights = np.asarray(cfg.score_weights)
    obs_var = np.asarray(cfg.obs_var)
    values = []
    for rep in range(cfg.target_rollouts):
        # Common random numbers across candidate queries make target
        # differences reflect the action, not unrelated Monte Carlo shocks.
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, t0, rep, 991_337])
        )
        mean = mean0.copy()
        var = var0.copy()
        ages = ages0.copy()
        # The acquisition value is conditional on the controller belief, not
        # on hidden simulator truth. Innovation inflation retains observable
        # evidence of misspecification while integrating latent uncertainty.
        latent_inflation = math.sqrt(max(nis_ema, 0.5))
        true_state = np.maximum(
            mean
            + rng.normal(0.0, np.sqrt(np.maximum(var, 1e-12)), size=mean.shape)
            * latent_inflation,
            0.0,
        )
        noise = rng.normal(0.0, np.sqrt(obs_var), size=true_state.shape)
        mean, var, ages = query_update(
            mean, var, ages, candidate, true_state, noise, obs_var
        )
        cumulative = 0.0
        for h in range(cfg.target_horizon):
            t = min(t0 + h, cfg.data_horizon - 1)
            if h > 0:
                obs_noise = rng.normal(
                    0.0, np.sqrt(obs_var), size=true_state.shape
                )
                random_priority = rng.random(cfg.entities)
                a_model, b_model, q_model = model_params(
                    scenario, t, cfg.data_horizon
                )
                mean, var, _, _ = choose_queries(
                    "episync",
                    cfg.budget,
                    mean,
                    var,
                    ages,
                    0,
                    true_state,
                    obs_noise,
                    random_priority,
                    obs_var,
                    weights,
                    cfg.selected,
                    exploration_queries=1,
                    rollout_model=(a_model, b_model, q_model, heterogeneity),
                )
            cumulative += (cfg.discount**h) * discounted_regret(
                true_state, mean, weights, cfg.selected
            )
            action = top_set(mean @ weights, cfg.selected)
            true_state, mean, var, ages = advance_state(
                scenario,
                t,
                cfg.data_horizon,
                true_state,
                mean,
                var,
                ages,
                heterogeneity,
                action,
                rng,
            )
        values.append(cumulative)
    return float(np.mean(values))


def collect_seed_rows(
    task: tuple[StudyConfig, str, str, int]
) -> list[dict[str, Any]]:
    cfg, split, scenario, seed = task
    weights = np.asarray(cfg.score_weights)
    obs_var = np.asarray(cfg.obs_var)
    rng, heterogeneity, true_state, mean, var, ages = initial_state(cfg, seed)
    rr_cursor = 0
    nis_ema = 1.0
    rows: list[dict[str, Any]] = []

    for t in range(cfg.data_horizon):
        obs_noise = rng.normal(0.0, np.sqrt(obs_var), size=true_state.shape)
        random_priority = rng.random(cfg.entities)
        pre_mean = mean.copy()
        pre_var = var.copy()

        if (
            t >= cfg.data_burn_in
            and (t - cfg.data_burn_in) % cfg.snapshot_stride == 0
        ):
            first = int(np.argmax(np.sqrt(np.maximum(var @ (weights * weights), 1e-12))))
            snap_mean = mean.copy()
            snap_var = var.copy()
            snap_ages = ages.copy()
            snap_mean, snap_var, snap_ages = query_update(
                snap_mean,
                snap_var,
                snap_ages,
                first,
                true_state,
                obs_noise,
                obs_var,
            )
            available = np.ones(cfg.entities, dtype=bool)
            available[first] = False
            snapshot_id = f"{split}:{scenario}:{seed}:{t}"
            feature_cache: dict[str, Any] = {}
            for candidate in np.flatnonzero(available):
                row: dict[str, Any] = {
                    "split": split,
                    "scenario": scenario,
                    "seed": seed,
                    "t": t,
                    "snapshot_id": snapshot_id,
                    "candidate": int(candidate),
                    "first_query": first,
                }
                row.update(
                    candidate_features(
                        snap_mean,
                        snap_var,
                        snap_ages,
                        int(candidate),
                        available,
                        obs_var,
                        weights,
                        cfg.selected,
                        t,
                        cfg.data_horizon,
                        nis_ema,
                        heterogeneity,
                        feature_cache,
                    )
                )
                row["target_cost"] = counterfactual_target(
                    cfg,
                    scenario,
                    seed,
                    t,
                    int(candidate),
                    true_state,
                    snap_mean,
                    snap_var,
                    snap_ages,
                    heterogeneity,
                    nis_ema,
                )
                rows.append(row)

        a_model, b_model, q_model = model_params(
            scenario, t, cfg.data_horizon
        )
        mean, var, queried, rr_cursor = choose_queries(
            "episync",
            cfg.budget,
            mean,
            var,
            ages,
            rr_cursor,
            true_state,
            obs_noise,
            random_priority,
            obs_var,
            weights,
            cfg.selected,
            exploration_queries=1,
            rollout_model=(a_model, b_model, q_model, heterogeneity),
        )
        if len(queried):
            innovation = true_state[queried] + obs_noise[queried] - pre_mean[queried]
            innovation_var = pre_var[queried] + obs_var
            normalized_nis = float(
                np.mean(np.sum(innovation * innovation / innovation_var, axis=1) / 3.0)
            )
            nis_ema = (
                cfg.nis_decay * nis_ema
                + (1.0 - cfg.nis_decay) * normalized_nis
            )
        action = top_set(mean @ weights, cfg.selected)
        true_state, mean, var, ages = advance_state(
            scenario,
            t,
            cfg.data_horizon,
            true_state,
            mean,
            var,
            ages,
            heterogeneity,
            action,
            rng,
        )
    return rows


def build_dataset(cfg: StudyConfig, workers: int) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split in ("train", "scale", "calibration", "validation"):
        for scenario, seeds in SPLIT_SEEDS[split].items():
            tasks.extend((cfg, split, scenario, seed) for seed in seeds)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for done, part in enumerate(executor.map(collect_seed_rows, tasks), start=1):
            rows.extend(part)
            print(
                f"dataset seed {done}/{len(tasks)}; rows={len(rows)}",
                flush=True,
            )
    data = pd.DataFrame(rows)
    data.to_csv(DATASET, index=False, compression="gzip")
    manifest = {
        "study": "CalEpi-R calibrated terminal critic",
        "config": asdict(cfg),
        "split_seeds": {
            split: {
                scenario: [min(seeds), max(seeds), len(seeds)]
                for scenario, seeds in by_scenario.items()
            }
            for split, by_scenario in SPLIT_SEEDS.items()
        },
        "rows": len(data),
        "snapshots": int(data.snapshot_id.nunique()),
        "feature_count": sum(c.startswith("f_") for c in data.columns),
        "latent_state_in_features": False,
    }
    (OUT / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return data


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = int(math.ceil((len(ordered) + 1) * (1.0 - alpha)))
    return float(ordered[min(rank, len(ordered)) - 1])


def fit_scale_model(
    x: pd.DataFrame, residual: np.ndarray
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=0.2,
        random_state=19,
    )
    model.fit(x, np.log(np.abs(residual) + 1e-4))
    return model


def predict_scale(model: HistGradientBoostingRegressor, x: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.exp(model.predict(x)), 1e-4)


def group_metrics(
    frame: pd.DataFrame,
    pred: np.ndarray,
    scale: np.ndarray,
    q: float,
) -> dict[str, float]:
    work = frame[
        ["snapshot_id", "target_cost", "critic_target", "f_immediate_voi"]
    ].copy()
    work["pred"] = pred
    work["scale"] = scale
    work["radius"] = q * scale
    # One-sided coverage is sufficient because a negative upper bound on the
    # candidate-minus-EpiSync advantage certifies an improving switch.
    work["covered"] = work.critic_target <= work.pred + work.radius
    excess = {"point": [], "ucb": [], "safe": [], "voi": []}
    simultaneous = []
    for _, group in work.groupby("snapshot_id", sort=False):
        optimum = float(group.target_cost.min())
        point_row = group.loc[group.pred.idxmin()]
        ucb_row = group.loc[(group.pred + group.radius).idxmin()]
        voi_row = group.loc[group.f_immediate_voi.idxmax()]
        safe_row = voi_row
        if float(ucb_row.pred + ucb_row.radius) < 0.0:
            safe_row = ucb_row
        excess["point"].append(float(point_row.target_cost - optimum))
        excess["ucb"].append(float(ucb_row.target_cost - optimum))
        excess["safe"].append(float(safe_row.target_cost - optimum))
        excess["voi"].append(float(voi_row.target_cost - optimum))
        simultaneous.append(bool(group.covered.all()))
    return {
        "marginal_coverage": float(work.covered.mean()),
        "simultaneous_coverage": float(np.mean(simultaneous)),
        "mean_radius": float(work.radius.mean()),
        "median_radius": float(work.radius.median()),
        "point_selection_excess": float(np.mean(excess["point"])),
        "ucb_selection_excess": float(np.mean(excess["ucb"])),
        "safe_selection_excess": float(np.mean(excess["safe"])),
        "voi_selection_excess": float(np.mean(excess["voi"])),
    }


def prepare_pairwise_frame(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = data.copy()
    raw_features = sorted(c for c in data.columns if c.startswith("f_"))
    baseline_indices = data.groupby("snapshot_id").f_immediate_voi.idxmax()
    baseline = data.loc[
        baseline_indices, ["snapshot_id", "target_cost"] + raw_features
    ].copy()
    rename = {"target_cost": "baseline_target"}
    rename.update({column: f"b_{column[2:]}" for column in raw_features})
    baseline = baseline.rename(columns=rename)
    data = data.merge(baseline, on="snapshot_id", validate="many_to_one")
    data["critic_target"] = data.target_cost - data.baseline_target

    # Candidate-local contrasts tell the critic what differs from the EpiSync
    # fallback. Snapshot-global features remain in their original form.
    local_features = [
        column
        for column in raw_features
        if not any(
            token in column
            for token in (
                "global_",
                "selection_margin",
                "weakest_selected",
                "strongest_excluded",
                "boundary_risk",
                "available_count",
                "time_",
                "nis_ema",
            )
        )
    ]
    contrast_features = []
    for column in local_features:
        stem = column[2:]
        baseline_column = f"b_{stem}"
        difference_column = f"d_{stem}"
        data[difference_column] = data[column] - data[baseline_column]
        contrast_features.extend((baseline_column, difference_column))
    return data, sorted(raw_features + contrast_features)


def fit_critics(cfg: StudyConfig, data: pd.DataFrame) -> dict[str, Any]:
    data, feature_cols = prepare_pairwise_frame(data)
    train = data[data.split == "train"]
    scale_frame = data[data.split == "scale"]
    calibration = data[data.split == "calibration"]
    validation = data[data.split == "validation"]
    x_train, y_train = train[feature_cols], train.critic_target

    mean_models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "hist_gbr": HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_iter=240,
            max_leaf_nodes=21,
            min_samples_leaf=25,
            l2_regularization=0.2,
            random_state=7,
        ),
    }
    packages: dict[str, Any] = {}
    report_rows = []
    for name, mean_model in mean_models.items():
        mean_model.fit(x_train, y_train)
        scale_pred_mean = mean_model.predict(scale_frame[feature_cols])
        scale_model = fit_scale_model(
            scale_frame[feature_cols],
            scale_frame.critic_target.to_numpy() - scale_pred_mean,
        )
        cal_pred = mean_model.predict(calibration[feature_cols])
        cal_scale = predict_scale(scale_model, calibration[feature_cols])
        cal_work = calibration[["snapshot_id", "critic_target"]].copy()
        # One-sided normalized residual for simultaneous upper coverage.
        cal_work["score"] = (
            calibration.critic_target.to_numpy() - cal_pred
        ) / cal_scale
        group_scores = cal_work.groupby("snapshot_id").score.max().to_numpy()
        q = conformal_quantile(group_scores, cfg.alpha)

        val_pred = mean_model.predict(validation[feature_cols])
        val_scale = predict_scale(scale_model, validation[feature_cols])
        metrics = group_metrics(validation, val_pred, val_scale, q)
        metrics.update(
            {
                "model": name,
                "rmse": float(
                    mean_squared_error(
                        validation.critic_target, val_pred, squared=False
                    )
                ),
                "mae": float(
                    mean_absolute_error(validation.critic_target, val_pred)
                ),
                "r2": float(r2_score(validation.critic_target, val_pred)),
                "conformal_q": q,
                "calibration_snapshots": int(
                    calibration.snapshot_id.nunique()
                ),
            }
        )
        report_rows.append(metrics)
        packages[name] = {
            "mean_model": mean_model,
            "scale_model": scale_model,
            "q": q,
        }

    report = pd.DataFrame(report_rows).sort_values(
        ["safe_selection_excess", "rmse"], kind="mergesort"
    )
    report.to_csv(OUT / "critic_validation.csv", index=False)
    eligible = report[report.simultaneous_coverage >= 0.87]
    if eligible.empty:
        selected_name = str(report.iloc[0].model)
        calibration_gate = False
    else:
        selected_name = str(
            eligible.sort_values(
                ["safe_selection_excess", "rmse"], kind="mergesort"
            ).iloc[0].model
        )
        calibration_gate = True
    package = {
        "selected_model": selected_name,
        "models": packages,
        "feature_cols": feature_cols,
        "study_config": asdict(cfg),
        "calibration_gate": calibration_gate,
        "validation_report": report.to_dict(orient="records"),
    }
    joblib.dump(package, PACKAGE)
    selected = report[report.model == selected_name].iloc[0].to_dict()
    calibration_report = {
        "selected_model": selected_name,
        "nominal_simultaneous_coverage": 1.0 - cfg.alpha,
        "empirical_validation": selected,
        "calibration_gate_passed": calibration_gate,
        "selection_rule": (
            "lowest validation UCB candidate-selection excess among models "
            "with simultaneous coverage >= 0.87; deployed selection uses "
            "certified safe switching to the EpiSync candidate"
        ),
    }
    (OUT / "calibration_report.json").write_text(
        json.dumps(calibration_report, indent=2), encoding="utf-8"
    )
    return package


@lru_cache(maxsize=2)
def load_package(path: str) -> dict[str, Any]:
    return joblib.load(path)


def critic_choice(
    package: dict[str, Any],
    mode: str,
    feature_rows: list[dict[str, float]],
) -> tuple[int, np.ndarray, np.ndarray, bool]:
    name = package["selected_model"]
    bundle = package["models"][name]
    columns = package["feature_cols"]
    raw = pd.DataFrame(feature_rows)
    baseline = int(np.argmax(raw["f_immediate_voi"].to_numpy()))
    for column in list(raw.columns):
        stem = column[2:]
        baseline_column = f"b_{stem}"
        difference_column = f"d_{stem}"
        if baseline_column in columns:
            raw[baseline_column] = float(raw.iloc[baseline][column])
            raw[difference_column] = raw[column] - raw[baseline_column]
    x = raw[columns]
    pred = bundle["mean_model"].predict(x)
    scale = predict_scale(bundle["scale_model"], x)
    radius = bundle["q"] * scale
    if mode == "point":
        return int(np.argmin(pred)), pred, scale, True
    if mode == "ucb":
        return int(np.argmin(pred + radius)), pred, scale, True
    if mode != "safe":
        raise ValueError(f"Unknown critic mode: {mode}")
    challenger = int(np.argmin(pred + radius))
    certified = bool(
        challenger != baseline
        and pred[challenger] + radius[challenger] < 0.0
    )
    return (challenger if certified else baseline), pred, scale, certified


def simulate_calepi(
    cfg: Config,
    study: StudyConfig,
    method: str,
    budget: int,
    scenario: str,
    seed: int,
    package_path: str,
) -> dict[str, float | int | str]:
    if budget < 2:
        raise ValueError("CalEpi-R currently requires budget >= 2")
    package = load_package(package_path)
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
    nis_ema = 1.0

    sums = {
        "regret": 0.0,
        "oracle": 0.0,
        "agreement": 0.0,
        "overlap": 0.0,
        "state_mse": 0.0,
        "score_mse": 0.0,
        "margin": 0.0,
        "pre": 0.0,
        "post": 0.0,
    }
    count = pre_count = post_count = 0
    radius_sum = selection_count = certified_switch_count = 0.0

    for t in range(cfg.horizon):
        obs_noise = rng.normal(0.0, np.sqrt(obs_var), size=(k, d))
        _ = rng.random(k)  # preserve the baseline RNG stream
        pre_mean = mean.copy()
        pre_var = var.copy()
        available = np.ones(k, dtype=bool)
        queried: list[int] = []
        for rank in range(budget):
            score_std = np.sqrt(
                np.maximum(var @ (weights * weights), 1e-12)
            )
            if rank == 0:
                values = np.where(available, score_std, -np.inf)
                idx = int(np.argmax(values))
            else:
                candidates = np.flatnonzero(available)
                feature_cache: dict[str, Any] = {}
                feature_rows = [
                    candidate_features(
                        mean,
                        var,
                        ages,
                        int(candidate),
                        available,
                        obs_var,
                        weights,
                        m,
                        t,
                        cfg.horizon,
                        nis_ema,
                        heterogeneity,
                        feature_cache,
                    )
                    for candidate in candidates
                ]
                mode = {
                    "calepi_point": "point",
                    "calepi_ucb": "ucb",
                    "calepi_safe": "safe",
                }[method]
                local, _, scales, certified = critic_choice(
                    package,
                    mode,
                    feature_rows,
                )
                idx = int(candidates[local])
                if method in ("calepi_ucb", "calepi_safe"):
                    bundle = package["models"][package["selected_model"]]
                    radius_sum += float(bundle["q"] * scales[local])
                    selection_count += 1.0
                if method == "calepi_safe":
                    certified_switch_count += float(certified)
            mean, var, ages = query_update(
                mean, var, ages, idx, true_state, obs_noise, obs_var
            )
            available[idx] = False
            queried.append(idx)

        queried_array = np.asarray(queried, dtype=int)
        innovation = (
            true_state[queried_array]
            + obs_noise[queried_array]
            - pre_mean[queried_array]
        )
        innovation_var = pre_var[queried_array] + obs_var
        normalized_nis = float(
            np.mean(np.sum(innovation * innovation / innovation_var, axis=1) / d)
        )
        nis_ema = (
            study.nis_decay * nis_ema
            + (1.0 - study.nis_decay) * normalized_nis
        )

        true_scores = true_state @ weights
        predicted_scores = mean @ weights
        action = top_set(predicted_scores, m)
        oracle_action = top_set(true_scores, m)
        reward = float(np.sum(true_scores[action]))
        oracle_reward = float(np.sum(true_scores[oracle_action]))
        regret = max(0.0, oracle_reward - reward)
        agreement = float(
            np.array_equal(np.sort(action), np.sort(oracle_action))
        )
        overlap = len(
            np.intersect1d(action, oracle_action, assume_unique=True)
        ) / m
        sorted_scores = np.sort(true_scores)
        margin = float(sorted_scores[-m] - sorted_scores[-m - 1])

        if t >= cfg.burn_in:
            sums["regret"] += regret
            sums["oracle"] += oracle_reward
            sums["agreement"] += agreement
            sums["overlap"] += overlap
            sums["state_mse"] += float(np.mean((mean - true_state) ** 2))
            sums["score_mse"] += float(
                np.mean((predicted_scores - true_scores) ** 2)
            )
            sums["margin"] += margin
            count += 1
            if t < cfg.horizon // 2:
                sums["pre"] += regret
                pre_count += 1
            else:
                sums["post"] += regret
                post_count += 1

        true_state, mean, var, ages = advance_state(
            scenario,
            t,
            cfg.horizon,
            true_state,
            mean,
            var,
            ages,
            heterogeneity,
            action,
            rng,
        )

    return {
        "scenario": scenario,
        "method": method,
        "budget": budget,
        "seed": seed,
        "decision_regret": sums["regret"] / count,
        "normalized_regret_pct": 100.0
        * sums["regret"]
        / max(sums["oracle"], 1e-12),
        "exact_action_agreement": sums["agreement"] / count,
        "top_m_overlap": sums["overlap"] / count,
        "state_mse": sums["state_mse"] / count,
        "score_mse": sums["score_mse"] / count,
        "oracle_margin": sums["margin"] / count,
        "telemetry_bundles_per_slot": budget,
        "exploration_queries": 1,
        "adaptive_gate_fraction": 0.0,
        "pre_shift_regret": sums["pre"] / max(pre_count, 1),
        "post_shift_regret": sums["post"] / max(post_count, 1),
        "selected_radius": radius_sum / max(selection_count, 1.0),
        "certified_switch_fraction": certified_switch_count
        / max(selection_count, 1.0),
    }


def evaluation_task(
    task: tuple[Config, StudyConfig, str, int, str, int, str]
) -> dict[str, Any]:
    cfg, study, method, budget, scenario, seed, package_path = task
    if method in CAL_METHODS:
        return simulate_calepi(
            cfg, study, method, budget, scenario, seed, package_path
        )
    row = simulate_run(cfg, method, budget, scenario, seed)
    row["selected_radius"] = 0.0
    row["certified_switch_fraction"] = 0.0
    return row


def paired_tests(
    runs: pd.DataFrame, target: str = "calepi_ucb"
) -> pd.DataFrame:
    rows = []
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        target_frame = group[group.method == target][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target_regret"})
        for baseline in sorted(set(group.method) - {target}):
            base = group[group.method == baseline][
                ["seed", "decision_regret"]
            ].rename(columns={"decision_regret": "baseline_regret"})
            paired = target_frame.merge(base, on="seed", validate="one_to_one")
            delta = paired.baseline_regret - paired.target_regret
            half = stats.t.ppf(0.975, len(delta) - 1) * stats.sem(delta)
            rows.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "target": target,
                    "baseline": baseline,
                    "paired_seeds": len(delta),
                    "baseline_minus_target": float(delta.mean()),
                    "ci95_low": float(delta.mean() - half),
                    "ci95_high": float(delta.mean() + half),
                    "two_sided_p": float(
                        stats.ttest_rel(
                            paired.baseline_regret, paired.target_regret
                        ).pvalue
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_evaluation(
    study: StudyConfig,
    split: str,
    workers: int,
    quick: bool,
) -> pd.DataFrame:
    if not PACKAGE.exists():
        raise FileNotFoundError("Fit critics before policy evaluation.")
    if split == "final" and not LOCK.exists():
        raise FileNotFoundError("Development configuration must be locked first.")
    horizon = 800 if quick else (1_000 if split == "validation" else 1_800)
    burn_in = 100 if horizon <= 1_000 else 200
    cfg = Config(
        horizon=horizon,
        burn_in=burn_in,
        seeds=len(SPLIT_SEEDS[split]["stationary"]),
        budgets=(study.budget,),
    )
    # The confirmatory split evaluates only the locked CalEpi-UCB target.
    # Point and strict-safe variants are development ablations; excluding them
    # here prevents two unnecessary full test passes without changing a gate.
    methods = (
        BASELINE_METHODS + ("calepi_ucb",)
        if split == "final"
        else BASELINE_METHODS + CAL_METHODS
    )
    tasks = []
    for scenario, seeds in SPLIT_SEEDS[split].items():
        for seed in seeds:
            for method in methods:
                tasks.append(
                    (
                        cfg,
                        study,
                        method,
                        study.budget,
                        scenario,
                        seed,
                        str(PACKAGE),
                    )
                )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for done, row in enumerate(executor.map(evaluation_task, tasks), start=1):
            rows.append(row)
            if done % len(methods) == 0:
                print(
                    f"{split} policies {done}/{len(tasks)}",
                    flush=True,
                )
    runs = pd.DataFrame(rows)
    prefix = "development" if split == "validation" else "final"
    runs.to_csv(OUT / f"{prefix}_runs.csv", index=False)
    tests = paired_tests(runs)
    tests.to_csv(OUT / f"{prefix}_paired_tests.csv", index=False)
    return runs


def lock_development(
    cfg: StudyConfig, package: dict[str, Any], runs: pd.DataFrame
) -> dict[str, Any]:
    calibration = json.loads(
        (OUT / "calibration_report.json").read_text(encoding="utf-8")
    )
    summary = (
        runs.groupby(["scenario", "method"], as_index=False)
        .decision_regret.mean()
        .sort_values(["scenario", "decision_regret"])
    )
    summary.to_csv(OUT / "development_summary.csv", index=False)
    point_mean = float(
        runs[runs.method == "calepi_point"].decision_regret.mean()
    )
    ucb_mean = float(
        runs[runs.method == "calepi_ucb"].decision_regret.mean()
    )
    safe_mean = float(
        runs[runs.method == "calepi_safe"].decision_regret.mean()
    )
    epi_stationary = float(
        runs[
            (runs.method == "episync") & (runs.scenario == "stationary")
        ].decision_regret.mean()
    )
    ucb_stationary = float(
        runs[
            (runs.method == "calepi_ucb") & (runs.scenario == "stationary")
        ].decision_regret.mean()
    )
    safe_stationary = float(
        runs[
            (runs.method == "calepi_safe") & (runs.scenario == "stationary")
        ].decision_regret.mean()
    )
    lock = {
        "locked_at": "2026-07-19",
        "method": "calepi_ucb",
        "selected_model": package["selected_model"],
        "alpha": cfg.alpha,
        "critic_target_horizon": cfg.target_horizon,
        "critic_target_rollouts": cfg.target_rollouts,
        "validation_mean_regret": {
            "calepi_point": point_mean,
            "calepi_ucb": ucb_mean,
            "calepi_safe": safe_mean,
        },
        "validation_stationary_regret": {
            "episync": epi_stationary,
            "calepi_ucb": ucb_stationary,
            "calepi_safe": safe_stationary,
        },
        "calibration_gate_passed": calibration["calibration_gate_passed"],
        "development_only": True,
        "final_seed_ranges": {
            scenario: [min(seeds), max(seeds), len(seeds)]
            for scenario, seeds in SPLIT_SEEDS["final"].items()
        },
        "final_opened": False,
    }
    canonical = json.dumps(lock, sort_keys=True).encode("utf-8")
    lock["lock_sha256"] = hashlib.sha256(canonical).hexdigest()
    LOCK.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def mark_final_opened() -> None:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    lock["final_opened"] = True
    canonical = {
        key: value for key, value in lock.items() if key != "lock_sha256"
    }
    lock["lock_sha256"] = hashlib.sha256(
        json.dumps(canonical, sort_keys=True).encode("utf-8")
    ).hexdigest()
    LOCK.write_text(json.dumps(lock, indent=2), encoding="utf-8")


def write_final_gate(runs: pd.DataFrame) -> dict[str, Any]:
    tests = paired_tests(runs)
    versus_epi = tests[tests.baseline == "episync"].set_index("scenario")
    stationary = versus_epi.loc["stationary"]
    shift = versus_epi.loc["shift"]
    gate = {
        "target": "calepi_ucb",
        "stationary_baseline_minus_target": float(
            stationary.baseline_minus_target
        ),
        "stationary_ci95": [
            float(stationary.ci95_low),
            float(stationary.ci95_high),
        ],
        "no_stationary_regression_passed": bool(stationary.ci95_high >= 0.0),
        "shift_baseline_minus_target": float(shift.baseline_minus_target),
        "shift_ci95": [float(shift.ci95_low), float(shift.ci95_high)],
        "shift_mean_improvement_passed": bool(
            shift.baseline_minus_target > 0.0
        ),
        "strict_shift_significance": bool(shift.ci95_low > 0.0),
    }
    (OUT / "final_gate_report.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    return gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("data", "fit", "develop", "final", "all"),
        default="all",
    )
    parser.add_argument(
        "--workers", type=int, default=min(8, os.cpu_count() or 1)
    )
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = StudyConfig(
        data_horizon=400 if args.quick else 600,
        data_burn_in=80 if args.quick else 100,
        snapshot_stride=80 if args.quick else 50,
        target_horizon=4 if args.quick else 8,
        target_rollouts=2 if args.quick else 4,
    )
    OUT.mkdir(parents=True, exist_ok=True)

    if args.stage in ("data", "all"):
        data = build_dataset(cfg, args.workers)
        if args.stage == "data":
            print(f"CalEpi-R dataset: {DATASET}", flush=True)
            return
    elif DATASET.exists():
        data = pd.read_csv(DATASET)
    else:
        raise FileNotFoundError(f"Missing {DATASET}")

    if args.stage in ("fit", "develop", "all"):
        package = fit_critics(cfg, data)
        if args.stage == "fit":
            print(f"CalEpi-R critic package: {PACKAGE}", flush=True)
            return
    elif PACKAGE.exists():
        package = joblib.load(PACKAGE)
    else:
        raise FileNotFoundError(f"Missing {PACKAGE}")

    if args.stage in ("develop", "all"):
        development = run_evaluation(
            cfg, "validation", args.workers, args.quick
        )
        lock = lock_development(cfg, package, development)
        print(json.dumps(lock, indent=2), flush=True)

    if args.stage in ("final", "all"):
        final_runs = run_evaluation(cfg, "final", args.workers, args.quick)
        gate = write_final_gate(final_runs)
        mark_final_opened()
        print(json.dumps(gate, indent=2), flush=True)

    print(f"CalEpi-R outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()

"""P0 falsification pilot for decision-centric active twin synchronization.

This is a controlled synthetic experiment, not a claim of network SOTA.
All policies share the same world-model equations, observation model,
telemetry budget, and seed. They differ only in which entity bundle is queried.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
from scipy.stats import chi2, norm

from robust_quantile_gate import QuantileMixtureEGate
from sequential_e_gate import MixtureEGate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "results" / "generated" / "pilot"


METHODS = (
    "random",
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "aif_efe_proxy",
    "go_ra_marginal",
    "episync_voi",
    "episync",
    "episync_egate",
    "topm_kg",
    "qkl_gate",
    "episync_rollout",
)
METHOD_LABELS = {
    "random": "Random",
    "round_robin": "Round-robin / AoI",
    "max_twin_deviation": "Max twin-deviation reduction",
    "information_gain": "Information gain / CMI",
    "max_uncertainty": "Max uncertainty",
    "aif_efe_proxy": "Active-inference EFE proxy",
    "go_ra_marginal": "GO-RA marginal utility (adapted)",
    "episync_voi": "EpiSync (pure expected VoI)",
    "episync": "EpiSync (robust VoI)",
    "episync_egate": "EpiSync-E (sequential e-gate)",
    "periodic_refresh": "Periodic refresh (AIDITA-style adapter)",
    "topm_kg": "Sequential top-m KG",
    "qkl_gate": "Quantile+KL gate (adapted)",
    "episync_rollout": "EpiSync-R (action-conditioned rollout)",
}
COLORS = {
    "random": "#999999",
    "round_robin": "#4C78A8",
    "max_twin_deviation": "#54A24B",
    "information_gain": "#ECA82C",
    "max_uncertainty": "#F58518",
    "aif_efe_proxy": "#B279A2",
    "go_ra_marginal": "#2A788E",
    "episync_voi": "#72B7B2",
    "episync": "#B22222",
    "episync_egate": "#CC79A7",
    "periodic_refresh": "#009E73",
    "topm_kg": "#0072B2",
    "qkl_gate": "#D55E00",
    "episync_rollout": "#7A3E9D",
}


@dataclass(frozen=True)
class Config:
    entities: int = 12
    selected: int = 3
    horizon: int = 1800
    burn_in: int = 200
    seeds: int = 20
    budgets: tuple[int, ...] = (0, 1, 2, 3, 4)
    scenarios: tuple[str, ...] = ("stationary", "shift")
    obs_var: tuple[float, ...] = (0.05, 0.04, 0.03)
    score_weights: tuple[float, ...] = (1.00, 0.75, 1.30)
    variance_floor: float = 1e-8


def env_params(scenario: str, t: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return diagonal dynamics A, intercept, and process variance."""
    shifted = scenario == "shift" and t >= horizon // 2
    if shifted:
        a = np.array([0.89, 0.78, 0.74])
        b = np.array([0.30, 0.20, 0.10])
        q = np.array([0.22, 0.15, 0.12])
    else:
        a = np.array([0.92, 0.84, 0.80])
        b = np.array([0.20, 0.12, 0.06])
        q = np.array([0.11, 0.08, 0.055])
    return a, b, q


def model_params(scenario: str, t: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Controller model: mildly misspecified after the controlled shift."""
    a = np.array([0.92, 0.84, 0.80])
    b = np.array([0.20, 0.12, 0.06])
    q = np.array([0.11, 0.08, 0.055])
    if scenario == "shift" and t >= horizon // 2:
        # All methods receive the same conservative covariance inflation.
        q = q * 1.65
    return a, b, q


def top_set(scores: np.ndarray, m: int) -> np.ndarray:
    return np.argpartition(scores, -m)[-m:]


def positive_part_expectation(mu: float, sigma: float, boundary: float, upper: bool) -> float:
    """E[(X-b)+] if upper, otherwise E[(b-X)+] for Gaussian X."""
    sigma = max(float(sigma), 1e-10)
    z = (mu - boundary) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    if upper:
        return sigma * phi + (mu - boundary) * ndtr(z)
    return sigma * phi + (boundary - mu) * ndtr(-z)


def boundary_flip_probability(
    mu: float, sigma: float, boundary: float, upper: bool
) -> float:
    """Probability that a Gaussian posterior-mean update crosses a boundary."""
    sigma = max(float(sigma), 1e-10)
    z = (mu - boundary) / sigma
    return float(ndtr(z) if upper else ndtr(-z))


def discrete_kde_kl(
    reference: np.ndarray,
    recent: np.ndarray,
    grid_low: float,
    grid_high: float,
    bins: int = 64,
) -> float:
    """Fast discretized Gaussian-KDE KL for the NOMS-style adapter."""
    edges = np.linspace(grid_low, grid_high, bins + 1)
    ref_hist = np.histogram(reference, bins=edges)[0].astype(float)
    cur_hist = np.histogram(recent, bins=edges)[0].astype(float)
    width = max((grid_high - grid_low) / bins, 1e-12)

    def smooth(hist: np.ndarray, samples: np.ndarray) -> np.ndarray:
        sample_std = max(float(np.std(samples, ddof=1)), width)
        bandwidth = 1.06 * sample_std * max(len(samples), 2) ** (-0.2)
        density = gaussian_filter1d(
            hist, sigma=max(bandwidth / width, 0.5), mode="nearest"
        )
        density += 1e-12
        return density / density.sum()

    p = smooth(ref_hist, reference)
    q = smooth(cur_hist, recent)
    return float(np.sum(p * np.log(p / q)))

def gaussian_topm_boundary_risk(
    mean: np.ndarray,
    var: np.ndarray,
    weights: np.ndarray,
    m: int,
) -> float:
    """Sum of Gaussian top-m boundary-loss certificates.

    This is used only as the terminal critic for the shallow rollout.  It is
    evaluated with the same diagonal belief used by every acquisition policy.
    """
    score_mu = mean @ weights
    score_std = np.sqrt(np.maximum(var @ (weights * weights), 1e-12))
    selected = top_set(score_mu, m)
    selected_mask = np.zeros(len(score_mu), dtype=bool)
    selected_mask[selected] = True
    excluded = np.flatnonzero(~selected_mask)
    weakest_selected = float(np.min(score_mu[selected]))
    strongest_excluded = float(np.max(score_mu[excluded]))
    selected_mu = score_mu[selected_mask]
    selected_std = score_std[selected_mask]
    z_selected = (selected_mu - strongest_excluded) / selected_std
    selected_risk = (
        selected_std
        * np.exp(-0.5 * z_selected * z_selected)
        / np.sqrt(2.0 * np.pi)
        + (strongest_excluded - selected_mu) * ndtr(-z_selected)
    )
    excluded_mu = score_mu[~selected_mask]
    excluded_std = score_std[~selected_mask]
    z_excluded = (excluded_mu - weakest_selected) / excluded_std
    excluded_risk = (
        excluded_std
        * np.exp(-0.5 * z_excluded * z_excluded)
        / np.sqrt(2.0 * np.pi)
        + (excluded_mu - weakest_selected) * ndtr(z_excluded)
    )
    return float(np.sum(selected_risk) + np.sum(excluded_risk))


def rollout_query_values(
    mean: np.ndarray,
    var: np.ndarray,
    available: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    m: int,
    model_a: np.ndarray,
    model_b: np.ndarray,
    model_q: np.ndarray,
    heterogeneity: np.ndarray,
    discount: float,
    candidate_limit: int,
) -> np.ndarray:
    """One-step acquisition VoI plus an action-conditioned terminal critic.

    Candidate observations are integrated with two antithetic score sigma
    points along the conditional-mean direction.  They exactly match the
    variance of the scalar decision score update; candidate pruning is based
    only on the analytic immediate VoI.
    """
    k, d = mean.shape
    score_mu = mean @ weights
    selected = top_set(score_mu, m)
    selected_mask = np.zeros(k, dtype=bool)
    selected_mask[selected] = True
    excluded = np.flatnonzero(~selected_mask)
    weakest_selected = float(np.min(score_mu[selected]))
    strongest_excluded = float(np.max(score_mu[excluded]))

    immediate = np.full(k, -np.inf)
    for i in np.flatnonzero(available):
        update_var = float(
            np.sum((weights * weights) * (var[i] * var[i]) / (var[i] + obs_var))
        )
        update_std = np.sqrt(max(update_var, 1e-12))
        if selected_mask[i]:
            immediate[i] = positive_part_expectation(
                score_mu[i], update_std, strongest_excluded, upper=False
            )
        else:
            immediate[i] = positive_part_expectation(
                score_mu[i], update_std, weakest_selected, upper=True
            )

    finite = np.flatnonzero(available)
    shortlist = finite[np.argsort(immediate[finite])[-min(candidate_limit, len(finite)):]]

    base_action = top_set(score_mu, m)
    base_service = np.zeros_like(mean)
    base_service[base_action, 0] = 0.48
    base_service[base_action, 2] = 0.22
    base_mean = np.maximum(
        mean * model_a + model_b + heterogeneity - base_service, 0.0
    )
    base_var = var * (model_a * model_a) + model_q
    base_risk = gaussian_topm_boundary_risk(base_mean, base_var, weights, m)

    value = np.full(k, -np.inf)
    for i in shortlist:
        posterior_var_i = var[i] * obs_var / (var[i] + obs_var)
        mean_update_var = (var[i] * var[i]) / (var[i] + obs_var)
        score_update_std = np.sqrt(
            max(float(np.sum(weights * weights * mean_update_var)), 1e-12)
        )
        direction = mean_update_var * weights / score_update_std
        expected_terminal_risk = 0.0
        for sign in (-1.0, 1.0):
            sigma_mean = mean.copy()
            sigma_var = var.copy()
            sigma_mean[i] += sign * direction
            sigma_var[i] = posterior_var_i
            sigma_action = top_set(sigma_mean @ weights, m)
            service = np.zeros_like(mean)
            service[sigma_action, 0] = 0.48
            service[sigma_action, 2] = 0.22
            next_mean = np.maximum(
                sigma_mean * model_a
                + model_b
                + heterogeneity
                - service,
                0.0,
            )
            next_var = sigma_var * (model_a * model_a) + model_q
            expected_terminal_risk += 0.5 * gaussian_topm_boundary_risk(
                next_mean, next_var, weights, m
            )
        value[i] = immediate[i] + discount * (
            base_risk - expected_terminal_risk
        )
    return value


def choose_queries(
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
    """Sequentially query bundles and update the diagonal Gaussian belief."""
    queried: list[int] = []
    available = np.ones(mean.shape[0], dtype=bool)
    if observation_state is None:
        observation_state = true_state
    if query_success is None:
        query_success = np.ones(mean.shape[0], dtype=bool)
    if additional_obs_var is None:
        additional_obs_var = np.zeros_like(obs_var)
    effective_obs_var = obs_var + additional_obs_var

    go_ra_order: np.ndarray | None = None
    if method == "go_ra_marginal":
        # Common-task small-payload adaptation of the goal-oriented resource
        # allocation rule in Chen et al., IEEE TWC 2024. The source method
        # independently predicts each device's marginal information utility,
        # divides it by resource cost, sorts once, and fills the knapsack.
        # Here every entity bundle has unit cost, so the exact equal-cost
        # special case is a slot-start top-B ordering. Crucially, priorities
        # are frozen before any current-slot report is observed: unlike
        # sequential EpiSync, this baseline receives no within-slot feedback.
        initial_score_mu = mean @ weights
        initial_selected = top_set(initial_score_mu, m)
        initial_selected_mask = np.zeros(mean.shape[0], dtype=bool)
        initial_selected_mask[initial_selected] = True
        initial_excluded = np.flatnonzero(~initial_selected_mask)
        initial_weakest_selected = float(
            np.min(initial_score_mu[initial_selected])
        )
        initial_strongest_excluded = float(
            np.max(initial_score_mu[initial_excluded])
        )
        marginal_utility = np.empty(mean.shape[0], dtype=float)
        for i in range(mean.shape[0]):
            posterior_mean_var = float(
                np.sum(
                    (weights * weights)
                    * (var[i] * var[i])
                    / (var[i] + effective_obs_var)
                )
            )
            sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
            if initial_selected_mask[i]:
                marginal_utility[i] = positive_part_expectation(
                    initial_score_mu[i],
                    sigma_update,
                    initial_strongest_excluded,
                    upper=False,
                )
            else:
                marginal_utility[i] = positive_part_expectation(
                    initial_score_mu[i],
                    sigma_update,
                    initial_weakest_selected,
                    upper=True,
                )
        # Lexicographic index tie-break keeps paired trajectories deterministic.
        go_ra_order = np.lexsort(
            (np.arange(mean.shape[0], dtype=int), -marginal_utility)
        )

    for query_rank in range(budget):
        score_mu = mean @ weights
        score_std = np.sqrt(np.maximum(var @ (weights * weights), 1e-12))
        selected = top_set(score_mu, m)
        selected_mask = np.zeros(mean.shape[0], dtype=bool)
        selected_mask[selected] = True

        if method == "go_ra_marginal":
            if go_ra_order is None:
                raise RuntimeError("GO-RA ordering was not initialized")
            idx = int(go_ra_order[query_rank])
        elif method == "random":
            candidates = np.flatnonzero(available)
            idx = int(candidates[np.argmin(random_priority[candidates])])
        elif method == "round_robin":
            candidates = np.flatnonzero(available)
            candidate_ages = ages[candidates]
            max_age = np.max(candidate_ages)
            ties = candidates[candidate_ages == max_age]
            idx = int(ties[np.argmin((ties - rr_cursor) % mean.shape[0])])
        elif method == "max_uncertainty":
            value = np.where(available, score_std, -np.inf)
            idx = int(np.argmax(value))
        elif method == "max_twin_deviation":
            # Expected reduction in total posterior state variance. This is a
            # controlled adaptation of fidelity/deviation-driven DT sync, not
            # an implementation of the full MEAN mobility/resource algorithm.
            value = np.sum((var * var) / (var + effective_obs_var), axis=1)
            value = np.where(available, value, -np.inf)
            idx = int(np.argmax(value))
        elif method == "information_gain":
            # Gaussian mutual information I(X;Y) for the complete entity
            # telemetry bundle: the epistemic-only objective used across
            # active inference and conditional-information AFA families.
            value = 0.5 * np.sum(np.log1p(var / effective_obs_var), axis=1)
            value = np.where(available, value, -np.inf)
            idx = int(np.argmax(value))
        elif method == "aif_efe_proxy":
            # Problem-specific expected-free-energy proxy: equal, normalized
            # pragmatic (decision VoI) and epistemic (information gain) terms.
            # It is explicitly not the official ActiveDT implementation.
            excluded = np.flatnonzero(~selected_mask)
            weakest_selected = float(np.min(score_mu[selected]))
            strongest_excluded = float(np.max(score_mu[excluded]))
            pragmatic = np.full(mean.shape[0], -np.inf)
            epistemic = 0.5 * np.sum(
                np.log1p(var / effective_obs_var), axis=1
            )
            for i in np.flatnonzero(available):
                posterior_mean_var = float(
                    np.sum(
                        (weights * weights)
                        * (var[i] * var[i])
                        / (var[i] + effective_obs_var)
                    )
                )
                sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
                if selected_mask[i]:
                    pragmatic[i] = positive_part_expectation(
                        score_mu[i], sigma_update, strongest_excluded, upper=False
                    )
                else:
                    pragmatic[i] = positive_part_expectation(
                        score_mu[i], sigma_update, weakest_selected, upper=True
                    )
            finite = np.flatnonzero(available)
            pragmatic_scale = max(float(np.max(pragmatic[finite])), 1e-12)
            epistemic_scale = max(float(np.max(epistemic[finite])), 1e-12)
            value = np.full(mean.shape[0], -np.inf)
            value[finite] = (
                pragmatic[finite] / pragmatic_scale
                + epistemic[finite] / epistemic_scale
            )
            idx = int(np.argmax(value))
        elif method == "topm_kg":
            # Under the shared diagonal Gaussian belief, one-step top-m KG
            # reduces algebraically to the same boundary positive-part value.
            # We keep the explicit alias so paired trajectories can verify the
            # equivalence end to end, rather than drawing a duplicate curve.
            excluded = np.flatnonzero(~selected_mask)
            weakest_selected = float(np.min(score_mu[selected]))
            strongest_excluded = float(np.max(score_mu[excluded]))
            value = np.full(mean.shape[0], -np.inf)
            for i in np.flatnonzero(available):
                posterior_mean_var = float(
                    np.sum(
                        (weights * weights)
                        * (var[i] * var[i])
                        / (var[i] + effective_obs_var)
                    )
                )
                sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
                if selected_mask[i]:
                    value[i] = positive_part_expectation(
                        score_mu[i], sigma_update, strongest_excluded, upper=False
                    )
                else:
                    value[i] = positive_part_expectation(
                        score_mu[i], sigma_update, weakest_selected, upper=True
                    )
            idx = int(np.argmax(value))
        elif method == "decision_flip":
            # Objective-level adaptation of decision-change-triggered semantic
            # synchronization. It uses only the probability that the query's
            # posterior-mean update changes top-m membership, deliberately
            # omitting the magnitude of the resulting boundary loss.
            excluded = np.flatnonzero(~selected_mask)
            weakest_selected = float(np.min(score_mu[selected]))
            strongest_excluded = float(np.max(score_mu[excluded]))
            value = np.full(mean.shape[0], -np.inf)
            for i in np.flatnonzero(available):
                posterior_mean_var = float(
                    np.sum(
                        (weights * weights)
                        * (var[i] * var[i])
                        / (var[i] + effective_obs_var)
                    )
                )
                sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
                if selected_mask[i]:
                    value[i] = boundary_flip_probability(
                        score_mu[i],
                        sigma_update,
                        strongest_excluded,
                        upper=False,
                    )
                else:
                    value[i] = boundary_flip_probability(
                        score_mu[i],
                        sigma_update,
                        weakest_selected,
                        upper=True,
                    )
            idx = int(np.argmax(value))
        elif method == "episync_local":
            excluded = np.flatnonzero(~selected_mask)
            weakest_selected = float(np.min(score_mu[selected]))
            strongest_excluded = float(np.max(score_mu[excluded]))
            value = np.full(mean.shape[0], -np.inf)
            for i in np.flatnonzero(available):
                if selected_mask[i]:
                    value[i] = positive_part_expectation(
                        score_mu[i], score_std[i], strongest_excluded, upper=False
                    )
                else:
                    value[i] = positive_part_expectation(
                        score_mu[i], score_std[i], weakest_selected, upper=True
                    )
            idx = int(np.argmax(value))
        elif method in (
            "episync",
            "episync_adaptive",
            "episync_egate",
            "periodic_refresh",
            "episync_qgate",
            "qkl_gate",
            "episync_oracle_gate",
        ) and query_rank < exploration_queries:
            # The locked response is global max uncertainty. Reviewer-facing
            # sensitivity runs may replace only this post-alarm response while
            # leaving the detector, budget, observations, and decision rule
            # unchanged.
            if exploration_mode == "max_uncertainty":
                value = np.where(available, score_std, -np.inf)
            elif exploration_mode == "information_gain":
                value = 0.5 * np.sum(
                    np.log1p(var / effective_obs_var), axis=1
                )
                value = np.where(available, value, -np.inf)
            elif exploration_mode == "inflated_boundary":
                excluded = np.flatnonzero(~selected_mask)
                weakest_selected = float(np.min(score_mu[selected]))
                strongest_excluded = float(np.max(score_mu[excluded]))
                stressed_var = exploration_inflation * var
                value = np.full(mean.shape[0], -np.inf)
                for i in np.flatnonzero(available):
                    posterior_mean_var = float(
                        np.sum(
                            (weights * weights)
                            * (stressed_var[i] * stressed_var[i])
                            / (stressed_var[i] + effective_obs_var)
                        )
                    )
                    sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
                    if selected_mask[i]:
                        value[i] = positive_part_expectation(
                            score_mu[i],
                            sigma_update,
                            strongest_excluded,
                            upper=False,
                        )
                    else:
                        value[i] = positive_part_expectation(
                            score_mu[i],
                            sigma_update,
                            weakest_selected,
                            upper=True,
                        )
            else:
                raise ValueError(f"Unknown exploration mode: {exploration_mode}")
            idx = int(np.argmax(value))
        elif method == "episync_rollout" and query_rank < exploration_queries:
            value = np.where(available, score_std, -np.inf)
            idx = int(np.argmax(value))
        elif method == "episync_rollout":
            if rollout_model is None:
                raise ValueError("episync_rollout requires rollout_model")
            model_a, model_b, model_q, heterogeneity = rollout_model
            value = rollout_query_values(
                mean,
                var,
                available,
                effective_obs_var,
                weights,
                m,
                model_a,
                model_b,
                model_q,
                heterogeneity,
                rollout_discount,
                rollout_candidate_limit,
            )
            idx = int(np.argmax(value))
        elif method in (
            "episync_voi",
            "episync",
            "episync_adaptive",
            "episync_egate",
            "periodic_refresh",
            "episync_qgate",
            "qkl_gate",
            "episync_oracle_gate",
        ):
            # Exact pre-posterior expected value of information for a one-item
            # Gaussian update. Only candidate i's posterior mean changes, so
            # global top-m re-optimization reduces to crossing the strongest
            # excluded or weakest selected score. Unlike episync_local, the
            # standard deviation below is that of the posterior *mean update*,
            # correctly accounting for observation noise.
            excluded = np.flatnonzero(~selected_mask)
            weakest_selected = float(np.min(score_mu[selected]))
            strongest_excluded = float(np.max(score_mu[excluded]))
            value = np.full(mean.shape[0], -np.inf)
            for i in np.flatnonzero(available):
                posterior_mean_var = float(
                    np.sum(
                        (weights * weights)
                        * (var[i] * var[i])
                        / (var[i] + effective_obs_var)
                    )
                )
                sigma_update = np.sqrt(max(posterior_mean_var, 1e-12))
                if selected_mask[i]:
                    value[i] = positive_part_expectation(
                        score_mu[i], sigma_update, strongest_excluded, upper=False
                    )
                else:
                    value[i] = positive_part_expectation(
                        score_mu[i], sigma_update, weakest_selected, upper=True
                    )
            idx = int(np.argmax(value))
        else:
            raise ValueError(f"Unknown method: {method}")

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


def simulate_run(
    cfg: Config,
    method: str,
    budget: int,
    scenario: str,
    seed: int,
    exploration_queries: int = 1,
    e_gate_rho_grid: tuple[float, ...] | None = None,
    e_gate_horizon_multiplier: float = 1.0,
    e_gate_exploration_mode: str = "max_uncertainty",
    e_gate_exploration_inflation: float = 2.0,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    k, m, d = cfg.entities, cfg.selected, 3
    weights = np.asarray(cfg.score_weights)
    obs_var = np.asarray(cfg.obs_var)

    heterogeneity = rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
    true_state = np.maximum(rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0)
    mean = true_state + rng.normal(0.0, 0.25, size=(k, d))
    var = np.full((k, d), [0.18, 0.13, 0.09])
    ages = np.arange(k, dtype=int) % 5
    rr_cursor = 0

    regret_sum = 0.0
    oracle_reward_sum = 0.0
    agreement_sum = 0.0
    overlap_sum = 0.0
    state_mse_sum = 0.0
    score_mse_sum = 0.0
    margin_sum = 0.0
    count = 0
    pre_regret = 0.0
    post_regret = 0.0
    pre_count = 0
    post_count = 0
    adaptive_gate = False
    adaptive_gate_count = 0
    e_gate = None
    q_gate = None
    e_gate_calibration_slots = min(cfg.burn_in, cfg.horizon // 4)
    e_gate_calibration_delta = 0.025
    e_gate_test_alpha = 0.025
    e_gate_calibration_sum = 0.0
    e_gate_calibration_count = 0
    e_gate_null_scale_upper = np.nan
    e_gate_alarm_slot = -1
    q_gate_alarm_slot = -1
    qkl_alarm = False
    qkl_alarm_slot = -1
    qkl_alarm_cause = "none"
    qkl_last_kl = 0.0
    qkl_last_coverage = 1.0
    qkl_period = 60
    qkl_reference: list[float] = []
    qkl_recent: list[float] = []
    qkl_coverage: list[bool] = []
    q_gate_tail_probabilities = (0.20, 0.10, 0.05, 0.02)
    q_gate_thresholds = np.asarray(
        [
            norm.ppf(
                (
                    1.0
                    + (1.0 - probability) ** (1.0 / d)
                )
                / 2.0
            )
            for probability in q_gate_tail_probabilities
        ],
        dtype=float,
    )
    pre_nis_sum = 0.0
    pre_nis_count = 0
    post_nis_sum = 0.0
    post_nis_count = 0

    for t in range(cfg.horizon):
        # Common latent shocks within a run. Matching seed gives common random numbers
        # across methods, while actions legitimately alter later state.
        obs_noise = rng.normal(0.0, np.sqrt(obs_var), size=(k, d))
        random_priority = rng.random(k)
        pre_query_mean = mean.copy()
        pre_query_var = var.copy()
        a_model, b_model, q_model = model_params(scenario, t, cfg.horizon)
        slot_exploration = (
            int(adaptive_gate)
            if method == "episync_adaptive"
            else int(
                t >= e_gate_calibration_slots
                and (t - e_gate_calibration_slots) % 60 == 0
            )
            if method == "periodic_refresh"
            else int(e_gate.alarmed) if method == "episync_egate" and e_gate is not None
            else 0
            if method == "episync_egate"
            else int(q_gate.alarmed) if method == "episync_qgate" and q_gate is not None
            else 0
            if method == "episync_qgate"
            else int(qkl_alarm)
            if method == "qkl_gate"
            else int(scenario == "shift" and t >= cfg.horizon // 2)
            if method == "episync_oracle_gate"
            else exploration_queries
        )
        if method in (
            "episync_egate",
            "episync_qgate",
            "qkl_gate",
            "periodic_refresh",
        ):
            adaptive_gate_count += int(slot_exploration)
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
            exploration_queries=slot_exploration,
            rollout_model=(a_model, b_model, q_model, heterogeneity),
            exploration_mode=e_gate_exploration_mode,
            exploration_inflation=e_gate_exploration_inflation,
        )
        if method == "episync_adaptive" and len(queried):
            innovation = (
                true_state[queried] + obs_noise[queried] - pre_query_mean[queried]
            )
            innovation_var = pre_query_var[queried] + obs_var
            nis = np.sum((innovation * innovation) / innovation_var, axis=1)
            threshold = chi2.ppf(1.0 - 0.01 / len(queried), df=d)
            adaptive_gate = bool(np.max(nis) > threshold)
            adaptive_gate_count += int(adaptive_gate)
        elif method == "episync_egate" and len(queried):
            innovation = (
                true_state[queried] + obs_noise[queried] - pre_query_mean[queried]
            )
            innovation_var = pre_query_var[queried] + obs_var
            nis = np.sum((innovation * innovation) / innovation_var, axis=1)
            if t < cfg.horizon // 2:
                pre_nis_sum += float(np.sum(nis))
                pre_nis_count += len(nis)
            else:
                post_nis_sum += float(np.sum(nis))
                post_nis_count += len(nis)
            if t < e_gate_calibration_slots:
                e_gate_calibration_sum += float(np.sum(nis))
                e_gate_calibration_count += len(nis)
                if t == e_gate_calibration_slots - 1:
                    calibration_df = d * e_gate_calibration_count
                    e_gate_null_scale_upper = (
                        e_gate_calibration_sum
                        / chi2.ppf(e_gate_calibration_delta, calibration_df)
                    )
                    e_gate = MixtureEGate(
                        max_observations=max(
                            1,
                            int(
                                np.ceil(
                                    (cfg.horizon - e_gate_calibration_slots)
                                    * budget
                                    * e_gate_horizon_multiplier
                                )
                            ),
                        ),
                        alpha=e_gate_test_alpha,
                        rho_grid=(
                            e_gate_rho_grid
                            if e_gate_rho_grid is not None
                            else MixtureEGate.__dataclass_fields__["rho_grid"].default
                        ),
                    )
            elif e_gate is not None:
                was_alarmed = e_gate.alarmed
                e_gate.update(
                    nis / e_gate_null_scale_upper,
                    degrees_of_freedom=d,
                )
                if e_gate.alarmed and not was_alarmed:
                    e_gate_alarm_slot = t
        elif method == "episync_qgate" and len(queried):
            innovation = (
                true_state[queried] + obs_noise[queried] - pre_query_mean[queried]
            )
            innovation_var = pre_query_var[queried] + obs_var
            standardized = innovation / np.sqrt(innovation_var)
            scores = np.max(np.abs(standardized), axis=1)
            if t == e_gate_calibration_slots - 1:
                q_gate = QuantileMixtureEGate(
                    max_observations=max(
                        1,
                        (cfg.horizon - e_gate_calibration_slots) * budget,
                    ),
                    alpha=0.05,
                    tail_prob_grid=q_gate_tail_probabilities,
                    inflation_grid=(1.5, 2.0, 4.0),
                )
            elif t >= e_gate_calibration_slots and q_gate is not None:
                was_alarmed = q_gate.alarmed
                q_gate.update_scores(scores, q_gate_thresholds)
                if q_gate.alarmed and not was_alarmed:
                    q_gate_alarm_slot = t

        elif method == "qkl_gate" and len(queried):
            # Common-task adaptation of the NOMS 2026 quantile+KL risk gate.
            # It uses the same Gaussian world-model forecasts and telemetry
            # budget as every method.  The published thresholds (D_KL=7.5,
            # coverage=75%, 60-slot inspection) are retained; an alarm reserves
            # one exploration query from the *next* slot onward.
            forecast_scores = pre_query_mean @ weights
            innovation = (
                true_state[queried] + obs_noise[queried]
                - pre_query_mean[queried]
            )
            innovation_var = pre_query_var[queried] + obs_var
            standardized = innovation / np.sqrt(innovation_var)
            covered = np.abs(standardized) <= norm.ppf(0.90)
            if t < e_gate_calibration_slots:
                qkl_reference.extend(forecast_scores.tolist())
            else:
                qkl_recent.extend(forecast_scores.tolist())
                qkl_coverage.extend(covered.reshape(-1).tolist())
                qkl_recent = qkl_recent[-qkl_period * k :]
                qkl_coverage = qkl_coverage[-qkl_period * budget * d :]
                elapsed = t + 1 - e_gate_calibration_slots
                if (
                    not qkl_alarm
                    and elapsed >= qkl_period
                    and elapsed % qkl_period == 0
                ):
                    reference = np.asarray(qkl_reference, dtype=float)
                    recent = np.asarray(qkl_recent, dtype=float)
                    combined = np.concatenate((reference, recent))
                    spread = max(float(np.std(combined, ddof=1)), 1e-6)
                    qkl_last_kl = discrete_kde_kl(
                        reference,
                        recent,
                        float(np.min(combined) - 0.25 * spread),
                        float(np.max(combined) + 0.25 * spread),
                    )
                    qkl_last_coverage = float(np.mean(qkl_coverage))
                    if qkl_last_kl > 7.5 or qkl_last_coverage < 0.75:
                        qkl_alarm = True
                        qkl_alarm_slot = t
                        qkl_alarm_cause = (
                            "kl" if qkl_last_kl > 7.5 else "coverage"
                        )
        true_scores = true_state @ weights
        predicted_scores = mean @ weights
        action = top_set(predicted_scores, m)
        oracle_action = top_set(true_scores, m)
        reward = float(np.sum(true_scores[action]))
        oracle_reward = float(np.sum(true_scores[oracle_action]))
        regret = max(0.0, oracle_reward - reward)
        overlap = len(np.intersect1d(action, oracle_action, assume_unique=True)) / m
        agreement = float(np.array_equal(np.sort(action), np.sort(oracle_action)))

        sorted_scores = np.sort(true_scores)
        margin = float(sorted_scores[-m] - sorted_scores[-m - 1])

        if t >= cfg.burn_in:
            regret_sum += regret
            oracle_reward_sum += oracle_reward
            agreement_sum += agreement
            overlap_sum += overlap
            state_mse_sum += float(np.mean((mean - true_state) ** 2))
            score_mse_sum += float(np.mean((predicted_scores - true_scores) ** 2))
            margin_sum += margin
            count += 1
            if t < cfg.horizon // 2:
                pre_regret += regret
                pre_count += 1
            else:
                post_regret += regret
                post_count += 1

        selected_mask = np.zeros(k)
        selected_mask[action] = 1.0
        a_env, b_env, q_env = env_params(scenario, t, cfg.horizon)

        process_noise = rng.normal(0.0, np.sqrt(q_env), size=(k, d))
        service_effect = np.column_stack(
            [0.48 * selected_mask, np.zeros(k), 0.22 * selected_mask]
        )
        true_state = (
            true_state * a_env
            + b_env
            + heterogeneity
            - service_effect
            + process_noise
        )
        true_state = np.maximum(true_state, 0.0)

        model_service_effect = service_effect
        mean = np.maximum(mean * a_model + b_model + heterogeneity - model_service_effect, 0.0)
        var = var * (a_model * a_model) + q_model
        ages += 1

    return {
        "scenario": scenario,
        "method": method,
        "budget": budget,
        "seed": seed,
        "decision_regret": regret_sum / count,
        "normalized_regret_pct": 100.0 * regret_sum / max(oracle_reward_sum, 1e-12),
        "exact_action_agreement": agreement_sum / count,
        "top_m_overlap": overlap_sum / count,
        "state_mse": state_mse_sum / count,
        "score_mse": score_mse_sum / count,
        "oracle_margin": margin_sum / count,
        "telemetry_bundles_per_slot": budget,
        "exploration_queries": exploration_queries if method == "episync" else 0,
        "adaptive_gate_fraction": adaptive_gate_count / cfg.horizon,
        "e_gate_alarm_slot": e_gate_alarm_slot,
        "e_gate_alarm_observation": (
            e_gate.alarm_observation
            if e_gate is not None and e_gate.alarm_observation is not None
            else -1
        ),
        "e_gate_max_log_e": e_gate.max_log_e if e_gate is not None else 0.0,
        "e_gate_null_scale_upper": e_gate_null_scale_upper,
        "e_gate_calibration_slots": e_gate_calibration_slots,
        "e_gate_rho_grid": ",".join(
            str(value)
            for value in (
                e_gate_rho_grid
                if e_gate_rho_grid is not None
                else MixtureEGate.__dataclass_fields__["rho_grid"].default
            )
        ),
        "e_gate_horizon_multiplier": e_gate_horizon_multiplier,
        "e_gate_exploration_mode": e_gate_exploration_mode,
        "e_gate_false_alarm": int(
            method == "episync_egate"
            and e_gate_alarm_slot >= 0
            and (
                scenario == "stationary"
                or e_gate_alarm_slot < cfg.horizon // 2
            )
        ),
        "e_gate_detection_delay": (
            e_gate_alarm_slot - cfg.horizon // 2
            if method == "episync_egate"
            and scenario == "shift"
            and e_gate_alarm_slot >= cfg.horizon // 2
            else -1
        ),
        "q_gate_alarm_slot": q_gate_alarm_slot,
        "q_gate_alarm_observation": (
            q_gate.alarm_observation
            if q_gate is not None and q_gate.alarm_observation is not None
            else -1
        ),
        "q_gate_max_log_e": q_gate.max_log_e if q_gate is not None else 0.0,
        "q_gate_false_alarm": int(
            method == "episync_qgate"
            and q_gate_alarm_slot >= 0
            and (
                scenario == "stationary"
                or q_gate_alarm_slot < cfg.horizon // 2
            )
        ),
        "q_gate_detection_delay": (
            q_gate_alarm_slot - cfg.horizon // 2
            if method == "episync_qgate"
            and scenario == "shift"
            and q_gate_alarm_slot >= cfg.horizon // 2
            else -1
        ),
        "qkl_alarm_slot": qkl_alarm_slot,
        "qkl_alarm_cause": qkl_alarm_cause,
        "qkl_last_kl": qkl_last_kl,
        "qkl_last_coverage": qkl_last_coverage,
        "qkl_false_alarm": int(
            method == "qkl_gate"
            and qkl_alarm_slot >= 0
            and (
                scenario == "stationary"
                or qkl_alarm_slot < cfg.horizon // 2
            )
        ),
        "qkl_detection_delay": (
            qkl_alarm_slot - cfg.horizon // 2
            if method == "qkl_gate"
            and scenario == "shift"
            and qkl_alarm_slot >= cfg.horizon // 2
            else -1
        ),
        "pre_nis_mean": pre_nis_sum / max(pre_nis_count, 1),
        "post_nis_mean": post_nis_sum / max(post_nis_count, 1),
        "pre_shift_regret": pre_regret / max(pre_count, 1),
        "post_shift_regret": post_regret / max(post_count, 1),
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "decision_regret",
        "normalized_regret_pct",
        "exact_action_agreement",
        "top_m_overlap",
        "state_mse",
        "score_mse",
        "pre_shift_regret",
        "post_shift_regret",
    ]
    grouped = df.groupby(["scenario", "method", "budget"], as_index=False)
    mean = grouped[metrics].mean()
    sem = grouped[metrics].sem().rename(columns={metric: f"{metric}_sem" for metric in metrics})
    return mean.merge(sem, on=["scenario", "method", "budget"])


def make_figure(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), constrained_layout=True)
    metric_specs = [
        ("decision_regret", "Decision regret ↓"),
        ("exact_action_agreement", "Exact action agreement ↑"),
    ]
    scenarios = ("stationary", "shift")
    for row, scenario in enumerate(scenarios):
        for col, (metric, ylabel) in enumerate(metric_specs):
            ax = axes[row, col]
            for method in METHODS:
                part = summary[(summary["scenario"] == scenario) & (summary["method"] == method)]
                ax.errorbar(
                    part["budget"],
                    part[metric],
                    yerr=1.96 * part[f"{metric}_sem"],
                    marker="o",
                    linewidth=2.0,
                    capsize=2.5,
                    color=COLORS[method],
                    label=METHOD_LABELS[method],
                )
            ax.set_xlabel("Telemetry bundles per slot")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{scenario.capitalize()} dynamics")
            ax.grid(alpha=0.25)
            ax.set_xticks(sorted(summary["budget"].unique()))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"pilot_budget_tradeoff.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def print_gate_report(summary: pd.DataFrame) -> None:
    positive = summary[summary["budget"] > 0]
    epi = positive[positive["method"] == "episync"]
    comparisons = []
    for _, row in epi.iterrows():
        rivals = positive[
            (positive["scenario"] == row["scenario"])
            & (positive["budget"] == row["budget"])
            & (positive["method"] != "episync")
        ]
        comparisons.append(
            {
                "scenario": row["scenario"],
                "budget": int(row["budget"]),
                "episync_regret": row["decision_regret"],
                "best_rival_regret": rivals["decision_regret"].min(),
                "episync_wins": row["decision_regret"] < rivals["decision_regret"].min(),
            }
        )
    gate = pd.DataFrame(comparisons)
    print("\nP0 gate report")
    print(gate.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nEpiSync wins {int(gate['episync_wins'].sum())}/{len(gate)} matched settings.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run 5 seeds and 800 slots.")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="output root for CSV files and the figures/ subdirectory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(seeds=5, horizon=800, burn_in=100) if args.quick else Config()
    results_dir = args.out_root.expanduser()
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(cfg.scenarios) * len(METHODS) * len(cfg.budgets) * cfg.seeds
    done = 0
    for scenario in cfg.scenarios:
        for budget in cfg.budgets:
            for seed in range(cfg.seeds):
                shared_seed = 10_000 * (1 + cfg.scenarios.index(scenario)) + seed
                for method in METHODS:
                    rows.append(simulate_run(cfg, method, budget, scenario, shared_seed))
                    done += 1
            print(f"completed {done}/{total}: scenario={scenario}, budget={budget}")

    runs = pd.DataFrame(rows)
    summary = aggregate(runs)
    runs.to_csv(results_dir / "pilot_runs.csv", index=False)
    summary.to_csv(results_dir / "pilot_summary.csv", index=False)
    make_figure(summary, figures_dir)
    print_gate_report(summary)
    print(f"\nWrote: {results_dir / 'pilot_runs.csv'}")
    print(f"Wrote: {results_dir / 'pilot_summary.csv'}")
    print(f"Wrote: {figures_dir / 'pilot_budget_tradeoff.png'}")


if __name__ == "__main__":
    main()

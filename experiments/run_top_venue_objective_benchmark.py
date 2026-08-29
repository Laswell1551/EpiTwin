"""Finite-state shared-budget benchmark for recent goal-oriented objectives.

This experiment fills an information-structure gap in the original continuous
pilot.  It uses finite-state controlled Markov sources, perfect on-demand
updates, a receiver belief, and continuing control, following the task family
studied by recent JSAC/TCOM pragmatic and goal-oriented communication papers.

Important reproducibility label:
    uoi_proxy, goe_proxy, got_local_proxy, and pragmatic_pull_2step are
    common-task objective adaptations.  They are not native implementations
    of the corresponding external algorithms.  exact_discrete_voi is the
    exact one-step acquisition oracle for this shared task.  EpiSync uses its
    Gaussian action-boundary approximation.

No result from this script should be described as a native-paper reproduction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t as student_t
from scipy.stats import ttest_rel


METHODS = (
    "random",
    "aoi",
    "aoii",
    "uoi_proxy",
    "goe_proxy",
    "got_local_proxy",
    "exact_discrete_voi",
    "pragmatic_pull_2step",
    "episync_gaussian",
)


@dataclass(frozen=True)
class Config:
    sources: int = 12
    selected: int = 3
    horizon: int = 1_200
    burn_in: int = 200
    seeds: int = 20
    budgets: tuple[int, ...] = (1, 2, 3)
    scenarios: tuple[str, ...] = ("stationary", "shift")
    gamma: float = 0.92


def transition_parameters(
    scenario: str, t: int, horizon: int, model: bool
) -> tuple[float, float, float, float]:
    """Return p(urgent next | current, served/unserved).

    The controller retains the stationary model after a shift.  Every method
    receives this same misspecified model.
    """
    shifted = scenario == "shift" and t >= horizon // 2 and not model
    if shifted:
        # More persistent and more frequent urgent states; service is weaker.
        return 0.63, 0.20, 0.95, 0.36
    return 0.46, 0.10, 0.88, 0.22


def top_set(scores: np.ndarray, m: int) -> np.ndarray:
    return np.argpartition(scores, -m)[-m:]


def expected_optimal_reward(
    belief: np.ndarray, severity: np.ndarray, m: int
) -> float:
    scores = belief * severity
    return float(np.sum(scores[top_set(scores, m)]))


def propagate_belief(
    belief: np.ndarray,
    action: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    p11_s, p01_s, p11_u, p01_u = params
    served = np.zeros(len(belief), dtype=bool)
    served[action] = True
    p11 = np.where(served, p11_s, p11_u)
    p01 = np.where(served, p01_s, p01_u)
    return belief * p11 + (1.0 - belief) * p01


def exact_query_value(
    belief: np.ndarray, severity: np.ndarray, i: int, m: int
) -> float:
    """Exact one-step value of revealing Bernoulli source i."""
    current = expected_optimal_reward(belief, severity, m)
    p = float(belief[i])
    posterior_zero = belief.copy()
    posterior_one = belief.copy()
    posterior_zero[i] = 0.0
    posterior_one[i] = 1.0
    after = (1.0 - p) * expected_optimal_reward(
        posterior_zero, severity, m
    ) + p * expected_optimal_reward(posterior_one, severity, m)
    return after - current


def pragmatic_two_step_value(
    belief: np.ndarray,
    severity: np.ndarray,
    i: int,
    m: int,
    gamma: float,
    model_params: tuple[float, float, float, float],
) -> float:
    """Two-step receiver-side pull rollout on the common finite-state task."""
    baseline_action = top_set(belief * severity, m)
    baseline_now = float(np.sum((belief * severity)[baseline_action]))
    baseline_next_belief = propagate_belief(
        belief, baseline_action, model_params
    )
    baseline_next = expected_optimal_reward(
        baseline_next_belief, severity, m
    )

    p = float(belief[i])
    value = 0.0
    for outcome, probability in ((0.0, 1.0 - p), (1.0, p)):
        posterior = belief.copy()
        posterior[i] = outcome
        action = top_set(posterior * severity, m)
        now = float(np.sum((posterior * severity)[action]))
        next_belief = propagate_belief(posterior, action, model_params)
        nxt = expected_optimal_reward(next_belief, severity, m)
        value += probability * (now + gamma * nxt)
    return value - (baseline_now + gamma * baseline_next)


def positive_part_expectation(
    mu: float, sigma: float, boundary: float, upper: bool
) -> float:
    sigma = max(float(sigma), 1e-12)
    z = (mu - boundary) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    if upper:
        return sigma * phi + (mu - boundary) * ndtr(z)
    return sigma * phi + (boundary - mu) * ndtr(-z)


def acquisition_scores(
    method: str,
    belief: np.ndarray,
    severity: np.ndarray,
    ages: np.ndarray,
    available: np.ndarray,
    random_priority: np.ndarray,
    m: int,
    gamma: float,
    model_params: tuple[float, float, float, float],
) -> np.ndarray:
    scores = belief * severity
    selected = top_set(scores, m)
    selected_mask = np.zeros(len(belief), dtype=bool)
    selected_mask[selected] = True
    values = np.full(len(belief), -np.inf)
    candidates = np.flatnonzero(available)

    if method == "random":
        values[candidates] = -random_priority[candidates]
    elif method == "aoi":
        values[candidates] = ages[candidates]
    elif method == "aoii":
        # Expected incorrect-state duration: age times Bayes error.
        values[candidates] = ages[candidates] * np.minimum(
            belief[candidates], 1.0 - belief[candidates]
        )
    elif method == "uoi_proxy":
        # Common-task UoI adaptation: mismatch duration times severity.
        mismatch = 2.0 * belief * (1.0 - belief)
        values[candidates] = (
            (ages[candidates] + 1.0)
            * mismatch[candidates]
            * severity[candidates]
        )
    elif method == "goe_proxy":
        # Common-task GoE adaptation: freshness, usefulness, and immediate
        # action timeliness.  This is deliberately source-local.
        freshness_deficit = 1.0 - np.exp(-(ages + 1.0) / 3.0)
        action_timeliness = np.where(selected_mask, 1.0, 0.65)
        values[candidates] = (
            freshness_deficit[candidates]
            * severity[candidates]
            * belief[candidates]
            * action_timeliness[candidates]
        )
    elif method == "got_local_proxy":
        # Local GoT mismatch/actuation cost.  It knows current membership but
        # not the global replacement gain from re-optimizing top-m.
        local_loss = np.where(
            selected_mask,
            (1.0 - belief) * severity,
            belief * severity,
        )
        values[candidates] = local_loss[candidates]
    elif method == "exact_discrete_voi":
        for i in candidates:
            values[i] = exact_query_value(belief, severity, int(i), m)
    elif method == "pragmatic_pull_2step":
        for i in candidates:
            values[i] = pragmatic_two_step_value(
                belief,
                severity,
                int(i),
                m,
                gamma,
                model_params,
            )
    elif method == "episync_gaussian":
        excluded = np.flatnonzero(~selected_mask)
        weakest_selected = float(np.min(scores[selected]))
        strongest_excluded = float(np.max(scores[excluded]))
        for i in candidates:
            # Perfect observation of a Bernoulli state gives posterior-mean
            # update variance severity^2 p(1-p).  EpiSync approximates that
            # two-point update distribution as Gaussian.
            sigma_update = severity[i] * np.sqrt(
                max(belief[i] * (1.0 - belief[i]), 1e-12)
            )
            if selected_mask[i]:
                values[i] = positive_part_expectation(
                    scores[i],
                    sigma_update,
                    strongest_excluded,
                    upper=False,
                )
            else:
                values[i] = positive_part_expectation(
                    scores[i],
                    sigma_update,
                    weakest_selected,
                    upper=True,
                )
    else:
        raise ValueError(f"unknown method: {method}")
    return values


def simulate_run(
    cfg: Config,
    method: str,
    budget: int,
    scenario: str,
    seed: int,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    k, m = cfg.sources, cfg.selected
    severity = rng.uniform(0.75, 2.25, size=k)
    true_state = (rng.random(k) < rng.uniform(0.25, 0.65, size=k)).astype(int)
    belief = np.clip(true_state * 0.55 + 0.225, 0.05, 0.95)
    ages = np.arange(k, dtype=float) % 6

    regret_sum = 0.0
    reward_sum = 0.0
    oracle_reward_sum = 0.0
    agreement_sum = 0.0
    belief_brier_sum = 0.0
    count = 0

    for t in range(cfg.horizon):
        available = np.ones(k, dtype=bool)
        random_priority = rng.random((budget, k))
        model_params = transition_parameters(
            scenario, t, cfg.horizon, model=True
        )

        for query_rank in range(budget):
            values = acquisition_scores(
                method,
                belief,
                severity,
                ages,
                available,
                random_priority[query_rank],
                m,
                cfg.gamma,
                model_params,
            )
            idx = int(np.argmax(values))
            belief[idx] = float(true_state[idx])
            ages[idx] = 0.0
            available[idx] = False

        action = top_set(belief * severity, m)
        oracle_action = top_set(true_state * severity, m)
        reward = float(np.sum((true_state * severity)[action]))
        oracle_reward = float(np.sum((true_state * severity)[oracle_action]))
        regret = max(0.0, oracle_reward - reward)

        if t >= cfg.burn_in:
            regret_sum += regret
            reward_sum += reward
            oracle_reward_sum += oracle_reward
            agreement_sum += float(
                np.array_equal(np.sort(action), np.sort(oracle_action))
            )
            belief_brier_sum += float(np.mean((belief - true_state) ** 2))
            count += 1

        env_params = transition_parameters(
            scenario, t, cfg.horizon, model=False
        )
        p11_s, p01_s, p11_u, p01_u = env_params
        served = np.zeros(k, dtype=bool)
        served[action] = True
        p_next = np.where(
            served,
            np.where(true_state == 1, p11_s, p01_s),
            np.where(true_state == 1, p11_u, p01_u),
        )
        true_state = (rng.random(k) < p_next).astype(int)
        belief = propagate_belief(belief, action, model_params)
        ages += 1.0

    return {
        "scenario": scenario,
        "method": method,
        "budget": budget,
        "seed": seed,
        "decision_regret": regret_sum / count,
        "control_reward": reward_sum / count,
        "oracle_reward": oracle_reward_sum / count,
        "normalized_regret_pct": 100.0 * regret_sum / oracle_reward_sum,
        "exact_action_agreement": agreement_sum / count,
        "belief_brier": belief_brier_sum / count,
        "queries_per_slot": budget,
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "decision_regret",
        "control_reward",
        "normalized_regret_pct",
        "exact_action_agreement",
        "belief_brier",
    )
    group = runs.groupby(["scenario", "method", "budget"], as_index=False)
    means = group[list(metrics)].mean()
    sems = group[list(metrics)].sem().rename(
        columns={metric: f"{metric}_sem" for metric in metrics}
    )
    return means.merge(sems, on=["scenario", "method", "budget"])


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 0.0
    n = len(p_values)
    for rank, idx in enumerate(order):
        value = min(1.0, (n - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    target_name = "episync_gaussian"
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        target = group[group.method == target_name][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target"})
        family_rows = []
        for baseline in METHODS:
            if baseline == target_name:
                continue
            base = group[group.method == baseline][
                ["seed", "decision_regret"]
            ].rename(columns={"decision_regret": "baseline"})
            paired = base.merge(target, on="seed", validate="one_to_one")
            diff = paired.baseline.to_numpy() - paired.target.to_numpy()
            ci_half = (
                student_t.ppf(0.975, df=len(diff) - 1)
                * np.std(diff, ddof=1) / np.sqrt(len(diff))
            )
            _, p_two = ttest_rel(paired.baseline, paired.target)
            # Confirmatory family uses the protocol-wide two-sided paired test.
            family_rows.append(
                {
                    "scenario": scenario,
                    "budget": int(budget),
                    "baseline": baseline,
                    "baseline_minus_episync": float(np.mean(diff)),
                    "ci_low": float(np.mean(diff) - ci_half),
                    "ci_high": float(np.mean(diff) + ci_half),
                    "two_sided_p": float(p_two),
                }
            )
        adjusted = holm_adjust(
            np.asarray([row["two_sided_p"] for row in family_rows])
        )
        for row, p_adj in zip(family_rows, adjusted):
            row["holm_p"] = float(p_adj)
            rows.append(row)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 5 seeds and 500 slots for a smoke run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = (
        Config(seeds=5, horizon=500, burn_in=80)
        if args.quick
        else Config()
    )
    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "top_venue_objective_benchmark"
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    total = (
        len(cfg.scenarios)
        * len(cfg.budgets)
        * cfg.seeds
        * len(METHODS)
    )
    completed = 0
    for scenario in cfg.scenarios:
        for budget in cfg.budgets:
            for seed in range(cfg.seeds):
                shared_seed = (
                    100_000 * (1 + cfg.scenarios.index(scenario)) + seed
                )
                for method in METHODS:
                    rows.append(
                        simulate_run(
                            cfg, method, budget, scenario, shared_seed
                        )
                    )
                    completed += 1
            print(
                f"completed {completed}/{total}: "
                f"scenario={scenario}, budget={budget}"
            )

    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    tests = paired_tests(runs)
    suffix = "_quick" if args.quick else ""
    runs.to_csv(output / f"runs{suffix}.csv", index=False)
    summary.to_csv(output / f"summary{suffix}.csv", index=False)
    tests.to_csv(output / f"paired_tests{suffix}.csv", index=False)

    print("\nDecision-regret summary")
    print(
        summary[
            ["scenario", "budget", "method", "decision_regret"]
        ].to_string(index=False, float_format=lambda value: f"{value:.5f}")
    )
    print(f"\nWrote results to {output}")


if __name__ == "__main__":
    main()

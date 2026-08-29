"""Evaluate a feature-level EpiSync adapter on the WorldSync task.

The adapter uses a training-only Gaussian belief over the 36 telemetry
features. At test time it sequentially acquires exact feature values. The
first query is a parameter-free global score-uncertainty safeguard; subsequent
queries maximize exact one-step Gaussian pre-posterior top-m value of
information per byte. This is a common-task adaptation of EpiSync, not the
full trajectory controller used by the closed-loop simulator.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from sklearn.covariance import LedoitWolf


SCORE_WEIGHTS = np.asarray([1.00, 0.75, 1.30], dtype=np.float64)
BUDGETS = (0, 1, 2, 3, 4, 6, 8, 12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=8789)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--max-acquisitions", type=int, default=12)
    parser.add_argument("--quadrature-points", type=int, default=24)
    parser.add_argument(
        "--raw-data",
        type=Path,
        default=Path("data/worldsync_feature_v1.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("baseline_runs/episync_feature/seed8789"),
    )
    return parser.parse_args()


def stratified_indices(
    scenarios: np.ndarray, limit: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique = np.unique(scenarios)
    per_group = limit // len(unique)
    selected: list[np.ndarray] = []
    for value in unique:
        candidates = np.flatnonzero(scenarios == value)
        selected.append(
            rng.choice(candidates, size=min(per_group, len(candidates)), replace=False)
        )
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices


def score_map(entities: int, features_per_entity: int) -> np.ndarray:
    mapping = np.zeros((entities, entities * features_per_entity), dtype=np.float64)
    for entity in range(entities):
        start = entity * features_per_entity
        mapping[entity, start : start + features_per_entity] = SCORE_WEIGHTS
    return mapping


def top_m(scores: np.ndarray, m: int) -> np.ndarray:
    return np.sort(np.argpartition(scores, -m)[-m:])


def acquisition_value(
    mean: np.ndarray,
    covariance: np.ndarray,
    available: np.ndarray,
    mapping: np.ndarray,
    feature_costs: np.ndarray,
    query_rank: int,
    m: int,
    nodes: np.ndarray,
    quadrature_weights: np.ndarray,
) -> np.ndarray:
    score_mean = mapping @ mean
    values = np.full(len(mean), -np.inf, dtype=np.float64)
    candidates = np.flatnonzero(available)
    if query_rank == 0:
        # Parameter-free global coverage safeguard: expected reduction in
        # total decision-score variance per telemetry byte.
        for feature in candidates:
            variance = max(float(covariance[feature, feature]), 1e-12)
            score_covariance = mapping @ covariance[:, feature]
            values[feature] = (
                float(np.dot(score_covariance, score_covariance))
                / variance
                / feature_costs[feature]
            )
        return values

    current_value = float(np.partition(score_mean, -m)[-m:].sum())
    for feature in candidates:
        variance = max(float(covariance[feature, feature]), 1e-12)
        score_shift = (mapping @ covariance[:, feature]) / np.sqrt(variance)
        posterior_scores = score_mean[:, None] + score_shift[:, None] * nodes[None, :]
        posterior_top_m = np.partition(posterior_scores, -m, axis=0)[-m:, :]
        expected_value = float(
            np.dot(quadrature_weights, posterior_top_m.sum(axis=0))
        )
        values[feature] = max(expected_value - current_value, 0.0) / feature_costs[
            feature
        ]
    return values


def condition_on_feature(
    mean: np.ndarray,
    covariance: np.ndarray,
    feature: int,
    observation: float,
) -> tuple[np.ndarray, np.ndarray]:
    variance = max(float(covariance[feature, feature]), 1e-12)
    cross_covariance = covariance[:, feature].copy()
    gain = cross_covariance / variance
    updated_mean = mean + gain * (observation - mean[feature])
    updated_covariance = covariance - np.outer(cross_covariance, cross_covariance) / variance
    updated_covariance = 0.5 * (updated_covariance + updated_covariance.T)
    updated_covariance[feature, :] = 0.0
    updated_covariance[:, feature] = 0.0
    return updated_mean, updated_covariance


def evaluate(
    x_test: np.ndarray,
    y_test: np.ndarray,
    scenario_labels: np.ndarray,
    action_table: np.ndarray,
    feature_costs: np.ndarray,
    prior_mean: np.ndarray,
    prior_covariance: np.ndarray,
    max_acquisitions: int,
    quadrature_points: int,
) -> list[dict[str, float | int | str]]:
    features_per_entity = len(SCORE_WEIGHTS)
    entities = x_test.shape[1] // features_per_entity
    mapping = score_map(entities, features_per_entity)
    raw_nodes, raw_weights = hermgauss(quadrature_points)
    nodes = np.sqrt(2.0) * raw_nodes
    quadrature_weights = raw_weights / np.sqrt(np.pi)
    budgets = {b for b in BUDGETS if b <= max_acquisitions}

    predictions = {budget: [] for budget in budgets}
    costs = {budget: [] for budget in budgets}
    for sample in x_test:
        mean = prior_mean.copy()
        covariance = prior_covariance.copy()
        available = np.ones(len(mean), dtype=bool)
        cumulative_cost = 0.0
        for step in range(max_acquisitions + 1):
            if step in budgets:
                predictions[step].append(top_m(mapping @ mean, action_table.shape[1]))
                costs[step].append(cumulative_cost)
            if step == max_acquisitions:
                break
            values = acquisition_value(
                mean,
                covariance,
                available,
                mapping,
                feature_costs,
                step,
                action_table.shape[1],
                nodes,
                quadrature_weights,
            )
            feature = int(np.argmax(values))
            mean, covariance = condition_on_feature(
                mean, covariance, feature, float(sample[feature])
            )
            available[feature] = False
            cumulative_cost += float(feature_costs[feature])

    truth_actions = action_table[y_test]
    true_scores = x_test.reshape(len(x_test), entities, features_per_entity) @ SCORE_WEIGHTS
    records: list[dict[str, float | int | str]] = []
    for budget in sorted(budgets):
        predicted_actions = np.asarray(predictions[budget], dtype=np.int64)
        budget_costs = np.asarray(costs[budget], dtype=np.float64)
        for scenario_name, scenario_mask in (
            ("overall", np.ones(len(x_test), dtype=bool)),
            ("stationary", scenario_labels == 0),
            ("shift", scenario_labels == 1),
        ):
            pred = predicted_actions[scenario_mask]
            truth = truth_actions[scenario_mask]
            scores = true_scores[scenario_mask]
            local_rows = np.arange(len(pred))[:, None]
            exact = np.all(pred == truth, axis=1)
            overlap = np.asarray(
                [
                    len(set(p.tolist()).intersection(t.tolist())) / len(t)
                    for p, t in zip(pred, truth)
                ]
            )
            oracle_utility = scores[local_rows, truth].sum(axis=1)
            predicted_utility = scores[local_rows, pred].sum(axis=1)
            records.append(
                {
                    "scenario": scenario_name,
                    "acquired_features": budget,
                    "mean_bytes": float(np.mean(budget_costs[scenario_mask])),
                    "exact_action_accuracy": float(np.mean(exact)),
                    "mean_action_overlap": float(np.mean(overlap)),
                    "decision_regret": float(
                        np.mean(oracle_utility - predicted_utility)
                    ),
                }
            )
    return records


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    raw_path = (root / args.raw_data).resolve()
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = np.load(raw_path)

    estimator = LedoitWolf(assume_centered=False).fit(raw["X_train"])
    prior_mean = estimator.location_.astype(np.float64)
    prior_covariance = estimator.covariance_.astype(np.float64)
    indices = stratified_indices(
        raw["scenario_test"],
        min(args.eval_limit, len(raw["y_test"])),
        args.seed + 202,
    )
    records = evaluate(
        raw["X_test"][indices].astype(np.float64),
        raw["y_test"][indices],
        raw["scenario_test"][indices],
        raw["action_table"],
        raw["feature_cost_bytes"].astype(np.float64),
        prior_mean,
        prior_covariance,
        args.max_acquisitions,
        args.quadrature_points,
    )
    disclosure = {
        "status": "common-task EpiSync adaptation; not the full dynamic controller",
        "seed": args.seed,
        "evaluation_rows": len(indices),
        "training_rows_for_gaussian_prior": len(raw["X_train"]),
        "covariance_estimator": "LedoitWolf",
        "first_query": "global decision-score variance reduction per byte",
        "later_queries": "Gaussian pre-posterior top-m value of information per byte",
        "quadrature_points": args.quadrature_points,
        "decision_utility_score_weights": SCORE_WEIGHTS.tolist(),
        "budgets": sorted({b for b in BUDGETS if b <= args.max_acquisitions}),
    }
    (output / "run_config.json").write_text(
        json.dumps(disclosure, indent=2), encoding="utf-8"
    )
    result_path = output / "test_acquisition_curve.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(disclosure, indent=2), flush=True)
    print(f"Wrote {result_path}", flush=True)
    for record in records:
        print(record, flush=True)


if __name__ == "__main__":
    main()

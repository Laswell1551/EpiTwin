"""Budgeted AACO adaptation for the common WorldSync feature task.

This adapter follows the public ICML 2024 AACO implementation's essential
inference logic: estimate the conditional distribution with k nearest
neighbors, search over *sets* of future acquisitions, then order the next
feature within the best set using one-feature expected loss.  The downstream
loss is WorldSync decision regret rather than classification cross entropy.

Reproducibility label
---------------------
This is a common-task adaptation using the official public AACO source at
``external_baselines/aaco``.  It is not a native-dataset reproduction.  No
test label or unobserved test feature is used by the acquisition policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


SCORE_WEIGHTS = np.asarray([1.00, 0.75, 1.30], dtype=np.float64)
BUDGETS = (0, 1, 2, 3, 4, 6, 8, 12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=8789)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--max-acquisitions", type=int, default=12)
    parser.add_argument("--knn-pool", type=int, default=8192)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--candidate-masks", type=int, default=128)
    parser.add_argument("--lookahead", type=int, default=4)
    parser.add_argument("--cost-weight", type=float, default=0.0025)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument(
        "--raw-data", type=Path, default=Path("data/worldsync_feature_v1.npz")
    )
    parser.add_argument(
        "--predictor",
        type=Path,
        default=Path("baseline_runs/xai_rank_worldsync/gxi_seed8789/predictor.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("baseline_runs/aaco_worldsync/aaco_seed8789"),
    )
    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unknown"


def stratified_indices(scenarios: np.ndarray, limit: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    unique = np.unique(scenarios)
    per_group = limit // len(unique)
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


def decision_regret(
    full_x: np.ndarray,
    predicted_classes: np.ndarray,
    action_table: np.ndarray,
    mapping: np.ndarray,
) -> np.ndarray:
    scores = full_x @ mapping.T
    predicted_actions = action_table[predicted_classes]
    oracle_actions = np.argpartition(scores, -action_table.shape[1], axis=1)[
        :, -action_table.shape[1] :
    ]
    rows = np.arange(len(scores))[:, None]
    return scores[rows, oracle_actions].sum(axis=1) - scores[
        rows, predicted_actions
    ].sum(axis=1)


@torch.no_grad()
def masked_predictions(
    model: torch.nn.Module,
    normalized_x: np.ndarray,
    masks: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    if len(normalized_x) != len(masks):
        raise ValueError("normalized_x and masks must have equal row counts")
    predictions: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(normalized_x), batch_size):
        stop = min(start + batch_size, len(normalized_x))
        x_batch = torch.from_numpy(normalized_x[start:stop]).float()
        m_batch = torch.from_numpy(masks[start:stop]).float()
        logits, _ = model(x_batch, m_batch)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def neighbor_indices(
    pool_x: np.ndarray,
    query_x: np.ndarray,
    observed: np.ndarray,
    neighbors: int,
) -> np.ndarray:
    indices = np.flatnonzero(observed)
    if not len(indices):
        raise ValueError("AACO requires the training-only initial feature first")
    distance = np.sum((pool_x[:, indices] - query_x[indices]) ** 2, axis=1)
    return np.argpartition(distance, neighbors - 1)[:neighbors]


def candidate_additions(
    available: np.ndarray,
    width: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    candidates = np.flatnonzero(available)
    width = min(width, len(candidates))
    if width <= 0:
        return np.zeros((0, len(available)), dtype=bool)
    rows: list[np.ndarray] = []
    # All singletons protect the ordering stage and make low-dimensional
    # behavior deterministic.  Joint candidates provide the nongreedy search.
    if width == 1:
        for feature in candidates:
            row = np.zeros(len(available), dtype=bool)
            row[feature] = True
            rows.append(row)
    else:
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        while len(rows) < count and attempts < 20 * count:
            subset = tuple(sorted(rng.choice(candidates, width, replace=False).tolist()))
            attempts += 1
            if subset in seen:
                continue
            seen.add(subset)
            row = np.zeros(len(available), dtype=bool)
            row[list(subset)] = True
            rows.append(row)
    return np.asarray(rows, dtype=bool)


def expected_objective(
    model: torch.nn.Module,
    neighbor_x_raw: np.ndarray,
    neighbor_x_norm: np.ndarray,
    combined_masks: np.ndarray,
    action_table: np.ndarray,
    mapping: np.ndarray,
    feature_costs: np.ndarray,
    current_mask: np.ndarray,
    cost_weight: float,
    batch_size: int,
) -> np.ndarray:
    n_masks, n_neighbors = len(combined_masks), len(neighbor_x_raw)
    x_raw = np.tile(neighbor_x_raw, (n_masks, 1))
    x_norm = np.tile(neighbor_x_norm, (n_masks, 1))
    masks = np.repeat(combined_masks.astype(np.float32), n_neighbors, axis=0)
    predictions = masked_predictions(model, x_norm, masks, batch_size)
    regrets = decision_regret(x_raw, predictions, action_table, mapping).reshape(
        n_masks, n_neighbors
    )
    added = combined_masks & ~current_mask[None, :]
    normalized_cost = (added * feature_costs[None, :]).sum(axis=1) / float(
        np.median(feature_costs)
    )
    return regrets.mean(axis=1) + cost_weight * normalized_cost


def training_only_initial_feature(
    model: torch.nn.Module,
    pool_raw: np.ndarray,
    pool_norm: np.ndarray,
    action_table: np.ndarray,
    mapping: np.ndarray,
    feature_costs: np.ndarray,
    cost_weight: float,
    batch_size: int,
) -> int:
    d = pool_raw.shape[1]
    masks = np.eye(d, dtype=np.float32)
    objectives = expected_objective(
        model,
        pool_raw,
        pool_norm,
        masks.astype(bool),
        action_table,
        mapping,
        feature_costs,
        np.zeros(d, dtype=bool),
        cost_weight,
        batch_size,
    )
    return int(np.argmin(objectives))


def acquisition_order(
    model: torch.nn.Module,
    query_raw: np.ndarray,
    query_norm: np.ndarray,
    pool_raw: np.ndarray,
    pool_norm: np.ndarray,
    action_table: np.ndarray,
    mapping: np.ndarray,
    feature_costs: np.ndarray,
    initial_feature: int,
    max_acquisitions: int,
    neighbors: int,
    candidate_masks: int,
    lookahead: int,
    cost_weight: float,
    batch_size: int,
    rng: np.random.Generator,
) -> list[int]:
    d = len(query_raw)
    observed = np.zeros(d, dtype=bool)
    order: list[int] = []
    for step in range(max_acquisitions):
        if step == 0:
            feature = initial_feature
        else:
            neighbor_ids = neighbor_indices(pool_norm, query_norm, observed, neighbors)
            neighbor_raw = pool_raw[neighbor_ids]
            neighbor_norm = pool_norm[neighbor_ids]
            available = ~observed
            width = min(lookahead, max_acquisitions - step, int(available.sum()))
            additions = candidate_additions(available, width, candidate_masks, rng)
            combined = additions | observed[None, :]
            joint_objective = expected_objective(
                model,
                neighbor_raw,
                neighbor_norm,
                combined,
                action_table,
                mapping,
                feature_costs,
                observed,
                cost_weight,
                batch_size,
            )
            best_joint = additions[int(np.argmin(joint_objective))]
            members = np.flatnonzero(best_joint)
            ordering_masks = np.repeat(observed[None, :], len(members), axis=0)
            ordering_masks[np.arange(len(members)), members] = True
            ordering_objective = expected_objective(
                model,
                neighbor_raw,
                neighbor_norm,
                ordering_masks,
                action_table,
                mapping,
                feature_costs,
                observed,
                cost_weight,
                batch_size,
            )
            feature = int(members[int(np.argmin(ordering_objective))])
        observed[feature] = True
        order.append(feature)
    return order


def evaluate(args: argparse.Namespace) -> tuple[list[dict[str, float | int | str]], dict]:
    root = Path(__file__).resolve().parents[2]
    raw_path = (root / args.raw_data).resolve()
    predictor_path = (root / args.predictor).resolve()
    raw = np.load(raw_path)

    sys.path.insert(0, str(root / "adapters"))
    from run_xairank_gxi_experiment import MaskedPredictor

    checkpoint = torch.load(predictor_path, map_location="cpu", weights_only=True)
    n_features = raw["X_train"].shape[1]
    n_classes = len(raw["action_table"])
    model = MaskedPredictor(n_features, n_classes, embedding_dim=64)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean = checkpoint["mean"].cpu().numpy().astype(np.float32)
    std = checkpoint["std"].cpu().numpy().astype(np.float32)

    rng = np.random.default_rng(args.seed + 407)
    pool_size = min(args.knn_pool, len(raw["X_train"]))
    pool_ids = rng.choice(len(raw["X_train"]), pool_size, replace=False)
    pool_raw = raw["X_train"][pool_ids].astype(np.float32)
    pool_norm = ((pool_raw - mean) / std).astype(np.float32)
    mapping = score_map(12, 3)
    feature_costs = raw["feature_cost_bytes"].astype(np.float64)

    # The public AACO code uses a training-only fixed initial feature because
    # kNN conditioning is undefined when no feature has been observed.
    calibration_count = min(1024, pool_size)
    initial_feature = training_only_initial_feature(
        model,
        pool_raw[:calibration_count],
        pool_norm[:calibration_count],
        raw["action_table"],
        mapping,
        feature_costs,
        args.cost_weight,
        args.batch_size,
    )

    test_ids = stratified_indices(
        raw["scenario_test"], min(args.eval_limit, len(raw["X_test"])), args.seed + 202
    )
    x_test_raw = raw["X_test"][test_ids].astype(np.float32)
    x_test_norm = ((x_test_raw - mean) / std).astype(np.float32)
    scenario_test = raw["scenario_test"][test_ids]
    truth_actions = raw["action_table"][raw["y_test"][test_ids]]
    budgets = tuple(b for b in BUDGETS if b <= args.max_acquisitions)
    predictions = {budget: [] for budget in budgets}
    costs = {budget: [] for budget in budgets}

    started = time.time()
    for row, (query_raw, query_norm) in enumerate(zip(x_test_raw, x_test_norm)):
        local_rng = np.random.default_rng(args.seed * 1_000_003 + row)
        order = acquisition_order(
            model,
            query_raw,
            query_norm,
            pool_raw,
            pool_norm,
            raw["action_table"],
            mapping,
            feature_costs,
            initial_feature,
            args.max_acquisitions,
            args.neighbors,
            args.candidate_masks,
            args.lookahead,
            args.cost_weight,
            args.batch_size,
            local_rng,
        )
        for budget in budgets:
            mask = np.zeros(n_features, dtype=np.float32)
            if budget:
                mask[np.asarray(order[:budget], dtype=int)] = 1.0
            pred = masked_predictions(
                model, query_norm[None, :], mask[None, :], args.batch_size
            )[0]
            predictions[budget].append(int(pred))
            costs[budget].append(float(feature_costs[order[:budget]].sum()))
        if (row + 1) % 32 == 0:
            print(f"AACO evaluated {row + 1}/{len(x_test_raw)}", flush=True)

    scores = x_test_raw @ mapping.T
    records: list[dict[str, float | int | str]] = []
    for budget in budgets:
        predicted_classes = np.asarray(predictions[budget], dtype=int)
        predicted_actions = raw["action_table"][predicted_classes]
        for scenario_name, scenario_mask in (
            ("overall", np.ones(len(x_test_raw), dtype=bool)),
            ("stationary", scenario_test == 0),
            ("shift", scenario_test == 1),
        ):
            pred = predicted_actions[scenario_mask]
            truth = truth_actions[scenario_mask]
            local_scores = scores[scenario_mask]
            rows = np.arange(len(pred))[:, None]
            exact = np.all(np.sort(pred, axis=1) == np.sort(truth, axis=1), axis=1)
            overlap = np.asarray(
                [len(set(p.tolist()) & set(t.tolist())) / len(t) for p, t in zip(pred, truth)]
            )
            oracle_utility = local_scores[rows, truth].sum(axis=1)
            predicted_utility = local_scores[rows, pred].sum(axis=1)
            records.append(
                {
                    "scenario": scenario_name,
                    "acquired_features": budget,
                    "mean_bytes": float(np.mean(np.asarray(costs[budget])[scenario_mask])),
                    "exact_action_accuracy": float(np.mean(exact)),
                    "mean_action_overlap": float(np.mean(overlap)),
                    "decision_regret": float(np.mean(oracle_utility - predicted_utility)),
                }
            )

    disclosure = {
        "status": "official-logic common-task AACO adaptation; not native reproduction",
        "official_repository": "https://github.com/lupalab/aaco",
        "official_revision": git_revision(root / "external_baselines" / "aaco"),
        "seed": args.seed,
        "evaluation_rows": len(test_ids),
        "evaluation_subset_seed": args.seed + 202,
        "predictor_checkpoint": str(predictor_path.relative_to(root)),
        "predictor_sha256": sha256(predictor_path),
        "conditional_estimator": f"kNN, k={args.neighbors}",
        "knn_training_pool": pool_size,
        "candidate_masks_per_step": args.candidate_masks,
        "nongreedy_lookahead_features": args.lookahead,
        "training_only_initial_feature": initial_feature,
        "subset_objective": "mean downstream decision regret plus normalized byte cost",
        "cost_weight": args.cost_weight,
        "decision_utility_score_weights": SCORE_WEIGHTS.tolist(),
        "budgets": list(budgets),
        "elapsed_seconds": time.time() - started,
        "test_information_policy_can_access": "observed feature values and indices only",
    }
    return records, disclosure


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    root = Path(__file__).resolve().parents[2]
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, disclosure = evaluate(args)
    (output / "run_config.json").write_text(
        json.dumps(disclosure, indent=2), encoding="utf-8"
    )
    with (output / "test_acquisition_curve.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(disclosure, indent=2), flush=True)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()

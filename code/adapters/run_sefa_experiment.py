"""Train and evaluate SEFA on the common WorldSync feature task.

This harness keeps the official SEFA architecture, loss, stochastic encoders,
and acquisition rule. It adds resumable checkpoints and uses a fixed
random-mask validation subset during training because the upstream validation
routine performs a complete acquisition curve at every epoch, which is
prohibitively expensive for 36 features and 220 action classes. A sequential
SEFA acquisition curve is evaluated after training.

Outputs from one candidate configuration are development evidence, not a final
paper baseline. Final reporting requires a validation-only configuration
selection and multiple independent training seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset


OFFICIAL_CONFIGS = {
    "c1": {
        "latent_dim": 4,
        "num_hidden_predictor": 2,
        "hidden_dim_predictor": 100,
        "num_hidden_encoder": 2,
        "hidden_dim_encoder": 20,
        "num_samples_train": 100,
        "num_samples_predict": 200,
        "num_samples_acquire": 200,
        "beta": 5e-4,
        "epochs": 120,
        "lr": 1e-3,
        "batchsize": 128,
        "patience": 5,
    },
    "c9": {
        "latent_dim": 8,
        "num_hidden_predictor": 2,
        "hidden_dim_predictor": 250,
        "num_hidden_encoder": 2,
        "hidden_dim_encoder": 100,
        "num_samples_train": 100,
        "num_samples_predict": 200,
        "num_samples_acquire": 200,
        "beta": 5e-3,
        "epochs": 120,
        "lr": 5e-4,
        "batchsize": 128,
        "patience": 5,
    },
}

SCORE_WEIGHTS = np.asarray([1.00, 0.75, 1.30], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(OFFICIAL_CONFIGS), default="c1")
    parser.add_argument("--seed", type=int, default=8789)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples-train", type=int, default=16)
    parser.add_argument("--num-samples-predict", type=int, default=32)
    parser.add_argument("--num-samples-acquire", type=int, default=16)
    parser.add_argument("--val-limit", type=int, default=4096)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--max-acquisitions", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/adapters/sefa/worldsync_feature_v1"),
    )
    parser.add_argument(
        "--raw-data",
        type=Path,
        default=Path("data/worldsync_feature_v1.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("baseline_runs/sefa_worldsync/c1_seed8789"),
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tensor(path: Path) -> torch.Tensor:
    return torch.load(path, weights_only=False)


def accuracy(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    return float((probabilities.argmax(dim=-1) == labels).float().mean().item())


def deterministic_mask(
    data_mask: torch.Tensor, seed: int, max_observed: int
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    random_scores = torch.rand(data_mask.shape, generator=generator)
    budgets = torch.randint(
        low=0,
        high=max_observed + 1,
        size=(data_mask.shape[0],),
        generator=generator,
    )
    ranks = random_scores.argsort(dim=1).argsort(dim=1)
    return (ranks < budgets[:, None]).float() * data_mask


@torch.no_grad()
def masked_validation_accuracy(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        xb = x[start:stop].to(model.device)
        yb = y[start:stop].to(model.device)
        mb = mask[start:stop].to(model.device)
        predictions = model.predict(xb, mb).argmax(dim=-1)
        correct += int((predictions == yb).sum().item())
        total += len(yb)
    return correct / total


def append_history(path: Path, row: dict[str, Any]) -> None:
    for attempt in range(20):
        try:
            write_header = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    fallback = path.with_name(
        f"{path.stem}.epoch_{int(row['epoch']):04d}.json"
    )
    fallback.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"warning: sync lock persisted for {path}; wrote {fallback.name}",
        flush=True,
    )


def save_torch_with_retry(payload: Any, path: Path) -> None:
    """Save through a unique temporary file to tolerate sync-client locks."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    fallback = path.with_name(
        f"{path.stem}.recovery_{int(time.time())}{path.suffix}"
    )
    os.replace(temporary, fallback)
    print(
        f"warning: sync lock persisted for {path}; wrote {fallback.name}",
        flush=True,
    )


def source_revision(sefa_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(sefa_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(
    model: torch.nn.Module,
    train_data: TensorDataset,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    val_mask: torch.Tensor,
    args: argparse.Namespace,
) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = Adam(model.parameters(), lr=model.lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.2, patience=model.patience, min_lr=1e-7
    )
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=model.batchsize,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        pin_memory=model.device.type == "cuda",
    )
    checkpoint_path = args.output / "last_checkpoint.pt"
    best_path = args.output / "best_model.pt"
    history_path = args.output / "training_history.csv"
    start_epoch = 1
    best_metric = -np.inf

    if checkpoint_path.exists() and not args.no_resume:
        checkpoint = torch.load(
            checkpoint_path, map_location=model.device, weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        print(f"Resuming from epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        examples = 0
        for x_batch, y_batch, data_mask in train_loader:
            x_batch = x_batch.to(model.device, non_blocking=True)
            y_batch = y_batch.to(model.device, non_blocking=True)
            data_mask = data_mask.to(model.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            observed_mask = model.subsample_mask(data_mask)
            loss = model.loss_func(x_batch, y_batch, observed_mask, data_mask)
            loss.backward()
            optimizer.step()
            batch_n = len(y_batch)
            loss_sum += float(loss.item()) * batch_n
            examples += batch_n

        val_metric = masked_validation_accuracy(
            model, x_val, y_val, val_mask, args.batch_size
        )
        scheduler.step(val_metric)
        if val_metric > best_metric:
            best_metric = val_metric
            save_torch_with_retry(model.state_dict(), best_path)

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / examples,
            "val_random_mask_accuracy": val_metric,
            "best_val_random_mask_accuracy": best_metric,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        append_history(history_path, row)
        save_torch_with_retry(
            {
                "epoch": epoch,
                "best_metric": best_metric,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            checkpoint_path,
        )
        print(
            "epoch={epoch}/{total} loss={loss:.5f} val_mask_acc={val:.5f} "
            "best={best:.5f} lr={lr:.2e} sec={sec:.1f}".format(
                epoch=epoch,
                total=args.epochs,
                loss=row["train_loss"],
                val=val_metric,
                best=best_metric,
                lr=row["lr"],
                sec=row["epoch_seconds"],
            ),
            flush=True,
        )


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


def prediction_metrics(
    predicted: np.ndarray,
    truth: np.ndarray,
    action_table: np.ndarray,
    raw_features: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    predicted_actions = action_table[predicted]
    true_actions = action_table[truth]
    overlap = np.array(
        [
            len(set(pred.tolist()).intersection(true.tolist())) / len(true)
            for pred, true in zip(predicted_actions, true_actions)
        ]
    )
    entity_scores = raw_features.reshape(-1, 12, 3) @ weights
    rows = np.arange(len(predicted_actions))[:, None]
    oracle_utility = entity_scores[rows, true_actions].sum(axis=1)
    predicted_utility = entity_scores[rows, predicted_actions].sum(axis=1)
    return {
        "exact_action_accuracy": float(np.mean(predicted == truth)),
        "mean_action_overlap": float(np.mean(overlap)),
        "decision_regret": float(np.mean(oracle_utility - predicted_utility)),
    }


@torch.no_grad()
def evaluate_sequential(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    data_mask: torch.Tensor,
    raw_features: np.ndarray,
    scenario_labels: np.ndarray,
    action_table: np.ndarray,
    feature_costs: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, float]]:
    model.eval()
    records: list[dict[str, float]] = []
    # These are the exact weights used by build_feature_telemetry_dataset.py
    # to generate the oracle top-m labels. Keeping the utility definition
    # aligned with the labels is required for decision regret to be valid.
    weights = SCORE_WEIGHTS
    budgets_to_record = {
        budget
        for budget in (0, 1, 2, 3, 4, 6, 8, args.max_acquisitions)
        if budget <= args.max_acquisitions
    }
    all_predictions: dict[int, list[np.ndarray]] = {
        budget: [] for budget in budgets_to_record
    }
    all_costs: dict[int, list[np.ndarray]] = {
        budget: [] for budget in budgets_to_record
    }

    for start in range(0, len(x_test), args.eval_batch_size):
        stop = min(start + args.eval_batch_size, len(x_test))
        x_batch = x_test[start:stop].to(model.device)
        available = data_mask[start:stop].to(model.device)
        acquired = torch.zeros_like(available)
        cumulative_cost = np.zeros(stop - start, dtype=np.float64)
        for step in range(args.max_acquisitions + 1):
            if step in budgets_to_record:
                probabilities = model.predict(x_batch, acquired * available)
                all_predictions[step].append(
                    probabilities.argmax(dim=-1).cpu().numpy()
                )
                all_costs[step].append(cumulative_cost.copy())
            if step == args.max_acquisitions:
                break
            acquired, selected = model.acquire(
                x=x_batch,
                mask_acq=acquired,
                mask_data=available,
                return_features=True,
            )
            cumulative_cost += feature_costs[selected.cpu().numpy()]

    truth = y_test.cpu().numpy()
    for budget in sorted(budgets_to_record):
        predicted = np.concatenate(all_predictions[budget])
        costs = np.concatenate(all_costs[budget])
        for scenario_name, scenario_mask in (
            ("overall", np.ones(len(truth), dtype=bool)),
            ("stationary", scenario_labels == 0),
            ("shift", scenario_labels == 1),
        ):
            metrics = prediction_metrics(
                predicted[scenario_mask],
                truth[scenario_mask],
                action_table,
                raw_features[scenario_mask],
                weights,
            )
            records.append(
                {
                    "scenario": scenario_name,
                    "acquired_features": budget,
                    "mean_bytes": float(np.mean(costs[scenario_mask])),
                    **metrics,
                }
            )
    return records


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    args.data_dir = (root / args.data_dir).resolve()
    args.raw_data = (root / args.raw_data).resolve()
    args.output = (root / args.output).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this environment.")
    device = torch.device(args.device)
    sefa_root = root / "external_baselines" / "SEFA"
    sys.path.insert(0, str(sefa_root))
    from models.sefa import SEFA

    info = load_tensor(args.data_dir / "dataset_dict.pt")
    x_train = load_tensor(args.data_dir / "X_train_cdf.pt")
    y_train = load_tensor(args.data_dir / "y_train.pt")
    m_train = load_tensor(args.data_dir / "M_train.pt")
    x_val = load_tensor(args.data_dir / "X_val_cdf.pt")
    y_val = load_tensor(args.data_dir / "y_val.pt")
    m_val = load_tensor(args.data_dir / "M_val.pt")

    base_config = OFFICIAL_CONFIGS[args.config].copy()
    config = {
        **base_config,
        **info,
        "epochs": args.epochs,
        "batchsize": args.batch_size,
        "num_samples_train": args.num_samples_train,
        "num_samples_predict": args.num_samples_predict,
        "num_samples_acquire": args.num_samples_acquire,
    }
    model = SEFA(config).to(device)
    train_data = TensorDataset(x_train, y_train, m_train)
    val_n = min(args.val_limit, len(x_val))
    validation_mask = deterministic_mask(
        m_val[:val_n], args.seed + 101, args.max_acquisitions
    )

    disclosure = {
        "status": "development candidate; not final paper result",
        "official_model": "SEFA",
        "official_revision": source_revision(sefa_root),
        "local_compatibility_patch": "external_baselines/patches/SEFA-pytorch-reshape.patch",
        "official_config_family": args.config,
        "official_config_before_overrides": base_config,
        "effective_config": {
            key: value
            for key, value in config.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        },
        "training_validation_adaptation": (
            "fixed random-mask accuracy on a validation-only subset; upstream "
            "full acquisition AUC is deferred to post-training evaluation"
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "train_rows": len(train_data),
        "validation_rows": val_n,
        "evaluation_rows": min(args.eval_limit, 24_000),
        "decision_utility_score_weights": SCORE_WEIGHTS.tolist(),
    }
    (args.output / "run_config.json").write_text(
        json.dumps(disclosure, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(disclosure, indent=2, ensure_ascii=False), flush=True)

    train(
        model,
        train_data,
        x_val[:val_n],
        y_val[:val_n],
        validation_mask,
        args,
    )

    best_state = torch.load(
        args.output / "best_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(best_state)
    model.eval()
    raw = np.load(args.raw_data)
    indices = stratified_indices(
        raw["scenario_test"], min(args.eval_limit, len(raw["y_test"])), args.seed + 202
    )
    x_test = load_tensor(args.data_dir / "X_test_cdf.pt")[indices]
    y_test = load_tensor(args.data_dir / "y_test.pt")[indices]
    m_test = load_tensor(args.data_dir / "M_test.pt")[indices]
    records = evaluate_sequential(
        model,
        x_test,
        y_test,
        m_test,
        raw["X_test"][indices],
        raw["scenario_test"][indices],
        raw["action_table"],
        raw["feature_cost_bytes"],
        args,
    )
    results_path = args.output / "test_acquisition_curve.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {results_path}", flush=True)
    for row in records:
        print(row, flush=True)


if __name__ == "__main__":
    main()

"""Common-task XAI-Rank adapter for the WorldSync feature benchmark.

This adapter preserves the official ICML 2025 decision-transformer model and
two-stage idea, while replacing the native tabular datasets with WorldSync.
A masked predictor is trained first.  Local gradient-times-input explanations
of its true-class logit then define a per-instance feature ranking, and the
official transformer learns to imitate the next ranked unobserved feature.

The output is deliberately named XAI-Rank-GxI: it is an adaptation, not a
claim that the upstream authors evaluated this task or this explainer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


SCORE_WEIGHTS = np.asarray([1.00, 0.75, 1.30], dtype=np.float64)
BUDGETS = (0, 1, 2, 3, 4, 6, 8, 12)
SEEDS = (
    8789,
    17195,
    25601,
    34007,
    42413,
    50819,
    59225,
    67631,
    76037,
    84443,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=8789)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--max-acquisitions", type=int, default=12)
    parser.add_argument("--predictor-epochs", type=int, default=12)
    parser.add_argument("--policy-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--policy-batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--policy-learning-rate", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=12000)
    parser.add_argument("--teacher-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--raw-data", type=Path, default=Path("data/worldsync_feature_v1.npz")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("baseline_runs/xai_rank_worldsync/gxi_seed8789"),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=path,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MaskedPredictor(nn.Module):
    def __init__(self, n_features: int, n_classes: int, embedding_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2 * n_features, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.10),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, embedding_dim),
            nn.Tanh(),
        )
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(
        self, normalized_x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(torch.cat((normalized_x * mask, mask), dim=-1))
        return self.classifier(embedding), embedding


def random_masks(
    rows: int, features: int, max_sparse: int, device: torch.device
) -> torch.Tensor:
    # Three quarters of examples match the evaluated 0--12 acquisition range;
    # one quarter are fully observed so that explanation targets are calibrated.
    mask = torch.zeros((rows, features), device=device)
    full = torch.rand(rows, device=device) < 0.25
    counts = torch.randint(
        0, max_sparse + 1, (rows,), device=device, dtype=torch.long
    )
    counts[full] = features
    order = torch.rand((rows, features), device=device).argsort(dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(
        1,
        order,
        torch.arange(features, device=device).expand(rows, -1),
    )
    return (ranks < counts[:, None]).float()


@torch.no_grad()
def validation_loss(
    model: MaskedPredictor,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    max_sparse: int,
    device: torch.device,
    seed: int,
) -> tuple[float, float]:
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    masks = torch.zeros_like(x)
    counts = torch.randint(
        0, max_sparse + 1, (len(x),), generator=generator
    )
    order = torch.rand(x.shape, generator=generator).argsort(dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(x.shape[1]).expand(len(x), -1))
    masks[ranks < counts[:, None]] = 1.0
    total_loss = 0.0
    correct = 0
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        logits, _ = model(x[start:stop].to(device), masks[start:stop].to(device))
        target = y[start:stop].to(device)
        total_loss += F.cross_entropy(logits, target, reduction="sum").item()
        correct += int((logits.argmax(-1) == target).sum())
    return total_loss / len(x), correct / len(x)


def train_predictor(
    model: MaskedPredictor,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float]]:
    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed + 11),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history = []
    for epoch in range(1, args.predictor_epochs + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            mask = random_masks(
                len(x_batch), x_batch.shape[1], args.max_acquisitions, device
            )
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x_batch, mask)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * len(x_batch)
            count += len(x_batch)
        val_loss, val_accuracy = validation_loss(
            model,
            x_val,
            y_val,
            args.batch_size,
            args.max_acquisitions,
            device,
            args.seed + 101,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        print({"predictor": row}, flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Predictor training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    return history


def gradient_input_rankings(
    model: MaskedPredictor,
    x: torch.Tensor,
    y: torch.Tensor,
    max_acquisitions: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    rankings = []
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        batch = x[start:stop].to(device).detach().requires_grad_(True)
        target = y[start:stop].to(device)
        full_mask = torch.ones_like(batch)
        logits, _ = model(batch, full_mask)
        selected = logits.gather(1, target[:, None]).sum()
        gradient = torch.autograd.grad(selected, batch, create_graph=False)[0]
        attribution = (gradient * batch).abs()
        rankings.append(
            attribution.argsort(dim=1, descending=True)[
                :, :max_acquisitions
            ].detach().cpu()
        )
    return torch.cat(rankings, dim=0)


@torch.no_grad()
def build_teacher_cache(
    model: MaskedPredictor,
    x: torch.Tensor,
    rankings: torch.Tensor,
    max_acquisitions: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    n_rows, n_features = x.shape
    embedding_dim = model.classifier.in_features
    n_classes = model.classifier.out_features
    states = torch.empty(
        (n_rows, max_acquisitions, embedding_dim), dtype=torch.float16
    )
    rewards = torch.empty(
        (n_rows, max_acquisitions, n_classes), dtype=torch.float16
    )
    for start in range(0, n_rows, batch_size):
        stop = min(start + batch_size, n_rows)
        batch = x[start:stop].to(device)
        order = rankings[start:stop].to(device)
        mask = torch.zeros((stop - start, n_features), device=device)
        rows = torch.arange(stop - start, device=device)
        for step in range(max_acquisitions):
            logits, embeddings = model(batch, mask)
            states[start:stop, step] = embeddings.cpu().half()
            rewards[start:stop, step] = logits.softmax(-1).cpu().half()
            mask[rows, order[:, step]] = 1.0
        if start % (10 * batch_size) == 0:
            print(f"teacher cache {stop}/{n_rows}", flush=True)
    return states, rewards


def policy_batch(
    states: torch.Tensor,
    rewards: torch.Tensor,
    rankings: torch.Tensor,
    sample_indices: torch.Tensor,
    window_indices: torch.Tensor,
    context: int,
    dummy_action: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    offsets = window_indices[:, None] + torch.arange(context)[None, :]
    batch_states = states[sample_indices[:, None], offsets].to(device).float()
    batch_rewards = rewards[sample_indices[:, None], offsets].to(device).float()
    targets = rankings[sample_indices[:, None], offsets].to(device).long()
    previous = torch.full_like(targets, dummy_action)
    previous[:, 1:] = targets[:, :-1]
    nonzero = window_indices > 0
    if nonzero.any():
        previous[nonzero, 0] = rankings[
            sample_indices[nonzero], window_indices[nonzero] - 1
        ].to(device)
    # Upstream model_gpt.py expects one global window-start index and adds
    # its own local 0..L-1 position embeddings to the interleaved tokens.
    timesteps = window_indices.to(device).long().view(-1, 1, 1)
    acquired = torch.zeros(
        (len(sample_indices), context, dummy_action + 1), dtype=torch.bool
    )
    acquired[:, :, dummy_action] = True
    full_orders = rankings[sample_indices]
    for local_step in range(context):
        counts = offsets[:, local_step]
        ranked_before_target = (
            torch.arange(rankings.shape[1])[None, :] < counts[:, None]
        )
        acquired[:, local_step, :dummy_action].scatter_(
            1, full_orders, ranked_before_target
        )
    return (
        batch_states,
        previous.unsqueeze(-1),
        targets.unsqueeze(-1),
        batch_rewards,
        timesteps,
        acquired.to(device),
    )


def train_policy(
    policy: nn.Module,
    states: torch.Tensor,
    rewards: torch.Tensor,
    rankings: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float]]:
    context = policy.config.block_size
    # Match upstream training: sample every valid length-four trajectory
    # window so that all global start positions used by sliding inference
    # receive training signal.
    windows = args.max_acquisitions - context + 1
    pair_samples = torch.arange(len(states)).repeat_interleave(windows)
    pair_windows = torch.arange(windows).repeat(len(states))
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.policy_learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator().manual_seed(args.seed + 303)
    history = []
    for epoch in range(1, args.policy_epochs + 1):
        policy.train()
        permutation = torch.randperm(len(pair_samples), generator=generator)
        loss_sum = 0.0
        correct = 0
        count = 0
        for start in range(0, len(permutation), args.policy_batch_size):
            ids = permutation[start : start + args.policy_batch_size]
            batch = policy_batch(
                states,
                rewards,
                rankings,
                pair_samples[ids],
                pair_windows[ids],
                context,
                policy.config.vocab_size - 1,
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = policy(
                batch[0],
                batch[1],
                targets=batch[2],
                rtgs=batch[3],
                timesteps=batch[4],
            )
            logits = logits.masked_fill(batch[5], -torch.inf)
            target = batch[2].squeeze(-1)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * target.numel()
            correct += int((logits.argmax(-1) == target).sum())
            count += target.numel()
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "teacher_imitation_accuracy": correct / count,
        }
        history.append(row)
        print({"policy": row}, flush=True)
    return history


def stratified_indices(
    scenarios: np.ndarray, limit: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique = np.unique(scenarios)
    per_group = limit // len(unique)
    selected = []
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
) -> dict[str, float]:
    predicted_actions = action_table[predicted]
    true_actions = action_table[truth]
    overlap = np.asarray(
        [
            len(set(pred.tolist()).intersection(true.tolist())) / len(true)
            for pred, true in zip(predicted_actions, true_actions)
        ]
    )
    entity_scores = raw_features.reshape(-1, 12, 3) @ SCORE_WEIGHTS
    rows = np.arange(len(predicted_actions))[:, None]
    oracle_utility = entity_scores[rows, true_actions].sum(axis=1)
    predicted_utility = entity_scores[rows, predicted_actions].sum(axis=1)
    return {
        "exact_action_accuracy": float(np.mean(predicted == truth)),
        "mean_action_overlap": float(np.mean(overlap)),
        "decision_regret": float(np.mean(oracle_utility - predicted_utility)),
    }


@torch.no_grad()
def evaluate(
    predictor: MaskedPredictor,
    policy: nn.Module,
    normalized_x: torch.Tensor,
    raw_x: np.ndarray,
    truth: np.ndarray,
    scenarios: np.ndarray,
    action_table: np.ndarray,
    feature_costs: np.ndarray,
    max_acquisitions: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, float | int | str]]:
    predictor.eval()
    policy.eval()
    budgets = {b for b in BUDGETS if b <= max_acquisitions}
    predictions = {budget: [] for budget in budgets}
    costs = {budget: [] for budget in budgets}
    n_features = normalized_x.shape[1]
    dummy_action = n_features
    context = policy.config.block_size
    for start in range(0, len(normalized_x), batch_size):
        stop = min(start + batch_size, len(normalized_x))
        x_batch = normalized_x[start:stop].to(device)
        rows = torch.arange(stop - start, device=device)
        mask = torch.zeros_like(x_batch)
        cumulative = np.zeros(stop - start, dtype=np.float64)
        history_states: list[torch.Tensor] = []
        history_rewards: list[torch.Tensor] = []
        history_actions: list[torch.Tensor] = []
        for step in range(max_acquisitions + 1):
            logits, embedding = predictor(x_batch, mask)
            if step in budgets:
                predictions[step].append(logits.argmax(-1).cpu().numpy())
                costs[step].append(cumulative.copy())
            if step == max_acquisitions:
                break
            history_states.append(embedding)
            history_rewards.append(logits.softmax(-1))
            if step == 0:
                history_actions.append(
                    torch.full((len(x_batch),), dummy_action, device=device)
                )
            else:
                history_actions.append(selected)
            left = max(0, len(history_states) - context)
            state_sequence = torch.stack(history_states[left:], dim=1)
            reward_sequence = torch.stack(history_rewards[left:], dim=1)
            action_sequence = torch.stack(history_actions[left:], dim=1).unsqueeze(-1)
            timestep_sequence = torch.full(
                (len(x_batch), 1, 1), left, device=device, dtype=torch.long
            )
            dummy_targets = torch.zeros_like(action_sequence)
            policy_logits = policy(
                state_sequence,
                action_sequence,
                targets=dummy_targets,
                rtgs=reward_sequence,
                timesteps=timestep_sequence,
            )[:, -1, :n_features]
            policy_logits = policy_logits.masked_fill(mask.bool(), -torch.inf)
            selected = policy_logits.argmax(-1)
            mask[rows, selected] = 1.0
            cumulative += feature_costs[selected.cpu().numpy()]

    records = []
    for budget in sorted(budgets):
        predicted = np.concatenate(predictions[budget])
        byte_cost = np.concatenate(costs[budget])
        for scenario_name, scenario_mask in (
            ("overall", np.ones(len(truth), dtype=bool)),
            ("stationary", scenarios == 0),
            ("shift", scenarios == 1),
        ):
            records.append(
                {
                    "scenario": scenario_name,
                    "acquired_features": budget,
                    "mean_bytes": float(np.mean(byte_cost[scenario_mask])),
                    **prediction_metrics(
                        predicted[scenario_mask],
                        truth[scenario_mask],
                        action_table,
                        raw_x[scenario_mask],
                    ),
                }
            )
    return records


def write_history(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.seed not in SEEDS:
        print(f"Warning: seed {args.seed} is outside the paired seed registry.")
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    raw_path = (root / args.raw_data).resolve()
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    set_seed(args.seed)

    upstream = root / "external_baselines" / "xai_rank_aqa"
    sys.path.insert(0, str(upstream / "Tabular_Experiments"))
    from model_gpt import GPT, GPTConfig

    raw = np.load(raw_path)
    train_n = len(raw["X_train"]) if args.train_limit <= 0 else min(
        args.train_limit, len(raw["X_train"])
    )
    val_n = min(args.val_limit, len(raw["X_val"]))
    teacher_n = train_n if args.teacher_limit <= 0 else min(
        args.teacher_limit, train_n
    )
    x_train_raw = torch.from_numpy(raw["X_train"][:train_n].copy()).float()
    y_train = torch.from_numpy(raw["y_train"][:train_n].copy()).long()
    x_val_raw = torch.from_numpy(raw["X_val"][:val_n].copy()).float()
    y_val = torch.from_numpy(raw["y_val"][:val_n].copy()).long()
    mean = x_train_raw.mean(0)
    std = x_train_raw.std(0).clamp_min(1e-5)
    x_train = (x_train_raw - mean) / std
    x_val = (x_val_raw - mean) / std
    n_features = x_train.shape[1]
    n_classes = len(raw["action_table"])
    embedding_dim = 64

    predictor = MaskedPredictor(n_features, n_classes, embedding_dim).to(device)
    started = time.time()
    predictor_history = train_predictor(
        predictor, x_train, y_train, x_val, y_val, args, device
    )
    torch.save(
        {
            "state_dict": predictor.state_dict(),
            "mean": mean,
            "std": std,
        },
        output / "predictor.pt",
    )
    rankings = gradient_input_rankings(
        predictor,
        x_train[:teacher_n],
        y_train[:teacher_n],
        args.max_acquisitions,
        args.batch_size,
        device,
    )
    states, rewards = build_teacher_cache(
        predictor,
        x_train[:teacher_n],
        rankings,
        args.max_acquisitions,
        args.batch_size,
        device,
    )

    config = GPTConfig(
        vocab_size=n_features + 1,
        block_size=4,
        n_layer=2,
        n_head=4,
        n_embd=embedding_dim,
        model_type="reward_conditioned",
        max_timestep=args.max_acquisitions + 1,
        embd_pdrop=0.10,
        resid_pdrop=0.10,
        attn_pdrop=0.10,
    )
    policy = GPT(config, n_class=n_classes).to(device)
    policy_history = train_policy(
        policy, states, rewards, rankings, args, device
    )
    torch.save(policy.state_dict(), output / "policy.pt")
    del states, rewards
    if device.type == "cuda":
        torch.cuda.empty_cache()

    indices = stratified_indices(
        raw["scenario_test"],
        min(args.eval_limit, len(raw["y_test"])),
        args.seed + 202,
    )
    test_raw = raw["X_test"][indices].astype(np.float32)
    normalized_test = (
        torch.from_numpy(test_raw) - mean
    ) / std
    records = evaluate(
        predictor,
        policy,
        normalized_test,
        test_raw,
        raw["y_test"][indices],
        raw["scenario_test"][indices],
        raw["action_table"],
        raw["feature_cost_bytes"],
        args.max_acquisitions,
        args.batch_size,
        device,
    )
    write_history(output / "predictor_history.csv", predictor_history)
    write_history(output / "policy_history.csv", policy_history)
    curve = output / "test_acquisition_curve.csv"
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    disclosure = {
        "status": "common-task XAI-Rank-GxI adaptation; not a native-task reproduction",
        "official_method": "Explainability-driven active feature acquisition (ICML 2025)",
        "official_model_component": "unmodified GPT/GPTConfig imported from upstream model_gpt.py",
        "official_revision": git_revision(upstream),
        "adaptation": (
            "WorldSync masked MLP predictor; true-class gradient-times-input "
            "teacher; official reward-conditioned decision-transformer policy"
        ),
        "explainer": "absolute gradient-times-normalized-input (GxI)",
        "predictor_mask_distribution": (
            "75% uniform feature count in 0..12; 25% fully observed"
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "train_rows": train_n,
        "validation_rows": val_n,
        "teacher_rows": teacher_n,
        "evaluation_rows": len(indices),
        "predictor_epochs_completed": len(predictor_history),
        "policy_epochs_completed": len(policy_history),
        "context_length": config.block_size,
        "policy_training_windows_per_trajectory": (
            args.max_acquisitions - config.block_size + 1
        ),
        "policy_training_mask": (
            "all previously acquired features and the start token are "
            "excluded before next-feature cross-entropy"
        ),
        "transformer_layers": config.n_layer,
        "transformer_heads": config.n_head,
        "embedding_dimension": config.n_embd,
        "decision_utility_score_weights": SCORE_WEIGHTS.tolist(),
        "budgets": [b for b in BUDGETS if b <= args.max_acquisitions],
        "dataset_sha256": sha256(raw_path),
        "elapsed_seconds": time.time() - started,
    }
    # Write metadata last so aggregation never consumes a partial curve.
    (output / "run_config.json").write_text(
        json.dumps(disclosure, indent=2), encoding="utf-8"
    )
    print(json.dumps(disclosure, indent=2), flush=True)
    print(f"Wrote {curve}", flush=True)
    for row in records:
        print(row, flush=True)


if __name__ == "__main__":
    main()

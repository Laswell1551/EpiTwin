"""Small end-to-end SEFA adapter smoke test.

This deliberately uses a tiny model and two epochs. It verifies that the
official SEFA implementation can consume the WorldSync tensors and emit an
acquisition; it is not a baseline result and must never enter a paper table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import TensorDataset


def accuracy(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    return float((probabilities.argmax(dim=-1) == labels).float().mean().item())


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    sefa_root = root / "external_baselines" / "SEFA"
    sys.path.insert(0, str(sefa_root))
    from models.sefa import SEFA

    data_dir = root / "data" / "adapters" / "sefa" / "worldsync_feature_quick"
    info = torch.load(data_dir / "dataset_dict.pt", weights_only=False)
    x_train = torch.load(data_dir / "X_train_cdf.pt", weights_only=False)
    y_train = torch.load(data_dir / "y_train.pt", weights_only=False)
    m_train = torch.load(data_dir / "M_train.pt", weights_only=False)
    x_val = torch.load(data_dir / "X_val_cdf.pt", weights_only=False)
    y_val = torch.load(data_dir / "y_val.pt", weights_only=False)
    m_val = torch.load(data_dir / "M_val.pt", weights_only=False)

    config = {
        **info,
        "latent_dim": 2,
        "num_hidden_predictor": 1,
        "hidden_dim_predictor": 32,
        "num_hidden_encoder": 1,
        "hidden_dim_encoder": 8,
        "num_samples_train": 4,
        "num_samples_predict": 8,
        "num_samples_acquire": 4,
        "beta": 5e-4,
        "epochs": 2,
        "lr": 1e-3,
        "batchsize": 128,
        "patience": 1,
    }
    model = SEFA(config)
    train = TensorDataset(x_train, y_train, m_train)
    val = TensorDataset(x_val, y_val, m_val)
    output = root / "baseline_runs" / "sefa_smoke"
    output.mkdir(parents=True, exist_ok=True)
    model.fit_parameters(train, val, str(output), accuracy)
    model.load_state_dict(torch.load(output / "best_model.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        val_accuracy = accuracy(model.predict(x_val[:128], m_val[:128]), y_val[:128])
        empty_mask = torch.zeros_like(m_val[:8])
        acquired_mask, selected = model.acquire(
            x_val[:8], empty_mask, m_val[:8], return_features=True
        )
    assert torch.all(acquired_mask.sum(dim=-1) == 1)
    print(f"SEFA adapter smoke PASS; full-feature val128 accuracy={val_accuracy:.4f}")
    print(f"First acquired feature ids: {selected.tolist()}")
    print("This is not a paper result.")


if __name__ == "__main__":
    main()

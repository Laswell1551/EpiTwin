"""Build the feature-level telemetry dataset needed by modern AFA baselines.

The output is a controlled synthetic bridge dataset, not a real-network trace.
Trajectories, rather than individual rows, are assigned to train/validation/test
to prevent temporal leakage. Labels are oracle top-m action classes.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pilot_active_sync import Config, env_params, top_set

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "generated"


FEATURE_NAMES = ("queue_pressure", "channel_pressure", "service_risk")
FEATURE_BYTES = np.array([32.0, 64.0, 16.0])


def action_vocabulary(k: int, m: int) -> tuple[list[tuple[int, ...]], dict[tuple[int, ...], int]]:
    actions = list(itertools.combinations(range(k), m))
    return actions, {action: idx for idx, action in enumerate(actions)}


def generate_trajectory(
    cfg: Config,
    scenario: str,
    seed: int,
    horizon: int,
    action_to_id: dict[tuple[int, ...], int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k, d = cfg.entities, 3
    weights = np.asarray(cfg.score_weights)
    heterogeneity = rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
    state = np.maximum(
        rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0
    )
    features = np.empty((horizon, k * d), dtype=np.float32)
    labels = np.empty(horizon, dtype=np.int64)
    margins = np.empty(horizon, dtype=np.float32)

    for t in range(horizon):
        scores = state @ weights
        oracle_action = np.sort(top_set(scores, cfg.selected))
        labels[t] = action_to_id[tuple(int(i) for i in oracle_action)]
        features[t] = state.reshape(-1)
        ordered = np.sort(scores)
        margins[t] = ordered[-cfg.selected] - ordered[-cfg.selected - 1]

        selected_mask = np.zeros(k)
        selected_mask[oracle_action] = 1.0
        a, b, q = env_params(scenario, t, horizon)
        noise = rng.normal(0.0, np.sqrt(q), size=(k, d))
        service = np.column_stack(
            [0.48 * selected_mask, np.zeros(k), 0.22 * selected_mask]
        )
        state = np.maximum(state * a + b + heterogeneity - service + noise, 0.0)
    return features, labels, margins


def build_split(
    cfg: Config,
    split: str,
    trajectories_per_scenario: int,
    horizon: int,
    seed_offset: int,
    action_to_id: dict[tuple[int, ...], int],
) -> dict[str, np.ndarray]:
    xs, ys, margins, scenarios, trajectories, times = [], [], [], [], [], []
    for scenario_id, scenario in enumerate(cfg.scenarios):
        for local_id in range(trajectories_per_scenario):
            seed = seed_offset + 10_000 * scenario_id + local_id
            x, y, margin = generate_trajectory(
                cfg, scenario, seed, horizon, action_to_id
            )
            xs.append(x)
            ys.append(y)
            margins.append(margin)
            scenarios.append(np.full(horizon, scenario_id, dtype=np.int8))
            trajectories.append(np.full(horizon, seed, dtype=np.int32))
            times.append(np.arange(horizon, dtype=np.int32))
    return {
        f"X_{split}": np.concatenate(xs),
        f"y_{split}": np.concatenate(ys),
        f"margin_{split}": np.concatenate(margins),
        f"scenario_{split}": np.concatenate(scenarios),
        f"trajectory_{split}": np.concatenate(trajectories),
        f"time_{split}": np.concatenate(times),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="output directory (default: data/generated)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="exact .npz output path; overrides --out-dir and the default stem",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    if args.quick:
        counts = {"train": 4, "val": 2, "test": 2}
        horizon = 300
        stem = "worldsync_feature_quick"
    else:
        counts = {"train": 60, "val": 10, "test": 20}
        horizon = 600
        stem = "worldsync_feature_v1"

    actions, action_to_id = action_vocabulary(cfg.entities, cfg.selected)
    arrays: dict[str, np.ndarray] = {}
    offsets = {"train": 100_000, "val": 200_000, "test": 300_000}
    for split in ("train", "val", "test"):
        arrays.update(
            build_split(
                cfg,
                split,
                counts[split],
                horizon,
                offsets[split],
                action_to_id,
            )
        )

    feature_groups = np.repeat(np.arange(cfg.entities), len(FEATURE_NAMES))
    feature_types = np.tile(np.arange(len(FEATURE_NAMES)), cfg.entities)
    feature_costs = np.tile(FEATURE_BYTES, cfg.entities)
    arrays.update(
        {
            "action_table": np.asarray(actions, dtype=np.int16),
            "feature_groups": feature_groups.astype(np.int16),
            "feature_types": feature_types.astype(np.int8),
            "feature_cost_bytes": feature_costs.astype(np.float32),
        }
    )

    if args.output is not None:
        output_path = args.output.expanduser()
        if output_path.suffix.lower() != ".npz":
            raise ValueError("--output must end in .npz")
    else:
        output_path = args.out_dir.expanduser() / f"{stem}.npz"
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem
    np.savez_compressed(output_path, **arrays)

    manifest = {
        "artifact": output_path.name,
        "synthetic": True,
        "entities": cfg.entities,
        "features_per_entity": list(FEATURE_NAMES),
        "feature_cost_bytes": FEATURE_BYTES.tolist(),
        "selected_entities": cfg.selected,
        "action_classes": len(actions),
        "scenarios": list(cfg.scenarios),
        "trajectory_horizon": horizon,
        "trajectories_per_scenario": counts,
        "split_rule": "independent trajectory seeds; no row-level mixing",
        "label": "oracle top-m action class",
        "limitations": [
            "controlled linear-Gaussian dynamics",
            "oracle-policy logging distribution",
            "not a real O-RAN trace",
        ],
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {output_path}")
    for split in ("train", "val", "test"):
        print(split, arrays[f"X_{split}"].shape, arrays[f"y_{split}"].shape)
    print(f"Action classes: {len(actions)}")


if __name__ == "__main__":
    main()

"""Freeze robust KPM centers/scales from seed-disjoint development JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect(files: list[Path], metrics: list[str]) -> dict[str, list[float]]:
    values = {metric: [] for metric in metrics}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") != "ric_indication":
                continue
            for measurement in event.get("metric_sums", {}).values():
                for metric in metrics:
                    if metric in measurement:
                        values[metric].append(float(measurement[metric]))
    return values


def frozen_normalization(
    files: list[Path], config: dict[str, Any]
) -> dict[str, Any]:
    metrics = list(config["metrics"])
    values = collect(files, metrics)
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    counts: dict[str, int] = {}
    for metric in metrics:
        array = np.asarray(values[metric], dtype=float)
        if len(array) < 100:
            raise ValueError(
                f"metric {metric} has {len(array)} observations; at least 100 required"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"metric {metric} contains nonfinite values")
        lower, upper = np.quantile(array, [0.25, 0.75])
        robust_scale = float((upper - lower) / 1.349)
        if robust_scale <= 1e-12:
            raise ValueError(f"metric {metric} has degenerate development scale")
        centers[metric] = float(np.median(array))
        scales[metric] = robust_scale
        counts[metric] = int(len(array))
    return {
        "status": "frozen",
        "estimator": "median_and_iqr_over_1.349",
        "center": centers,
        "scale": scales,
        "counts": counts,
        "development_sha256": {
            str(path): digest(path) for path in files
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--development-jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.base_config.read_text(encoding="utf-8"))
    config["normalization"] = frozen_normalization(
        args.development_jsonl, config
    )
    config["audit_jsonl"] = "primary_events.jsonl"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen configuration: {args.output}")


if __name__ == "__main__":
    main()

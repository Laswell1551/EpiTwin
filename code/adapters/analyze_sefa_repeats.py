"""Aggregate completed SEFA WorldSync repeats without inventing missing runs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("baseline_runs/sefa_worldsync"),
    )
    parser.add_argument("--config", choices=("c1", "c9"), default="c1")
    parser.add_argument("--minimum-repeats", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(__file__).resolve().parents[2]
    root = (project / args.root).resolve()
    frames = []
    configs = []
    for curve in sorted(
        root.glob(f"{args.config}_seed*/test_acquisition_curve.csv")
    ):
        match = re.search(r"seed(\d+)", curve.parent.name)
        if not match:
            continue
        seed = int(match.group(1))
        frame = pd.read_csv(curve)
        if "scenario" not in frame:
            frame.insert(0, "scenario", "overall")
        frame.insert(0, "seed", seed)
        frames.append(frame)
        config_path = curve.parent / "run_config.json"
        if config_path.exists():
            configs.append(json.loads(config_path.read_text(encoding="utf-8")))

    if len(frames) < args.minimum_repeats:
        raise RuntimeError(
            f"Found {len(frames)} completed repeats; need "
            f"{args.minimum_repeats} before aggregation."
        )
    combined = pd.concat(frames, ignore_index=True)
    metric_columns = [
        "mean_bytes",
        "exact_action_accuracy",
        "mean_action_overlap",
        "decision_regret",
    ]
    rows = []
    grouped = combined.groupby(["scenario", "acquired_features"], sort=True)
    for (scenario, budget), group in grouped:
        seeds = group["seed"].nunique()
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=float)
            sem = stats.sem(values) if len(values) > 1 else np.nan
            half_width = (
                stats.t.ppf(0.975, len(values) - 1) * sem
                if len(values) > 1
                else np.nan
            )
            rows.append(
                {
                    "scenario": scenario,
                    "acquired_features": budget,
                    "metric": metric,
                    "repeats": seeds,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "ci95_low": float(values.mean() - half_width),
                    "ci95_high": float(values.mean() + half_width),
                }
            )
    summary = pd.DataFrame(rows)
    combined.to_csv(root / f"sefa_{args.config}_repeat_runs.csv", index=False)
    summary.to_csv(root / f"sefa_{args.config}_repeat_summary.csv", index=False)

    overall = summary[
        (summary["scenario"] == "overall")
        & summary["metric"].isin(["decision_regret", "mean_action_overlap"])
    ]
    lines = [
        f"# SEFA WorldSync {args.config.upper()} repeat report",
        "",
        f"Completed training repeats: {combined['seed'].nunique()}.",
        "",
        "This is a common-task adaptation of the official SEFA model, not a "
        "native-paper reproduction. The model architecture, stochastic "
        "encoder, loss, and acquisition rule are official; validation and "
        "Monte Carlo sample counts are resource-adapted and disclosed in each "
        "`run_config.json`.",
        "",
        "## Overall acquisition curve",
        "",
        "| Features | Metric | Mean | 95% CI |",
        "| ---: | --- | ---: | --- |",
    ]
    for row in overall.itertuples(index=False):
        lines.append(
            f"| {row.acquired_features} | {row.metric} | {row.mean:.5f} | "
            f"[{row.ci95_low:.5f}, {row.ci95_high:.5f}] |"
        )
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            "- These repeats quantify SEFA itself; they do not yet compare "
            "SEFA against EpiSync on the same feature-level protocol.",
            "- Hyperparameter selection across candidate configurations is "
            "still pending.",
            "- The 220-class exact-action formulation should be compared with "
            "a structured set-prediction head before the final protocol is "
            "frozen.",
        ]
    )
    report_path = root / f"SEFA_{args.config.upper()}_REPEAT_REPORT.md"
    report_path.write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"Aggregated {combined['seed'].nunique()} repeats; "
        f"wrote {report_path}"
    )


if __name__ == "__main__":
    main()

"""Aggregate complete common feature-level baseline families.

Only complete registered-seed method families are included. Paired differences
use the shared evaluation-subset seeds and are reported without fabricating
missing configurations. Fixed byte-matched endpoints use interpolation only,
never extrapolation.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METHODS = {
    "EpiSync-feature": ("baseline_runs/episync_feature", "seed*"),
    "AACO-kNN-L4": ("baseline_runs/aaco_worldsync", "aaco_seed*"),
    "SEFA-C1": ("baseline_runs/sefa_worldsync", "c1_seed*"),
    "SEFA-C9": ("baseline_runs/sefa_worldsync", "c9_seed*"),
    "XAI-Rank-GxI": ("baseline_runs/xai_rank_worldsync", "gxi_seed*"),
}
METRICS = (
    "mean_bytes",
    "exact_action_accuracy",
    "mean_action_overlap",
    "decision_regret",
)
EXPECTED_WEIGHTS = np.asarray([1.0, 0.75, 1.3])
EXPECTED_BUDGETS = {0, 1, 2, 3, 4, 6, 8, 12}
EXPECTED_SCENARIOS = {"overall", "stationary", "shift"}
EXPECTED_EVALUATION_ROWS = 256
EXPECTED_SEEDS = {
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
}
BYTE_TARGETS = (128.0, 256.0, 320.0)


def write_csv_with_retry(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    fallback = path.with_name(f"{path.stem}.{int(time.time())}{path.suffix}")
    os.replace(temporary, fallback)
    raise PermissionError(f"Could not replace sync-locked {path}; wrote {fallback}")


def write_text_with_retry(text: str, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    fallback = path.with_name(f"{path.stem}.{int(time.time())}{path.suffix}")
    os.replace(temporary, fallback)
    raise PermissionError(f"Could not replace sync-locked {path}; wrote {fallback}")


def load_method(project: Path, method: str, root_name: str, pattern: str) -> pd.DataFrame | None:
    root = project / root_name
    frames: list[pd.DataFrame] = []
    for run_dir in sorted(root.glob(pattern)):
        curve = run_dir / "test_acquisition_curve.csv"
        config = run_dir / "run_config.json"
        if not curve.exists() or not config.exists():
            continue
        # The corrected SEFA evaluator rewrites run_config.json before its
        # acquisition curve. Reject an older curve paired with a newly written
        # config while a checkpoint-only refresh is still running.
        if method.startswith("SEFA") and curve.stat().st_mtime < config.stat().st_mtime:
            continue
        metadata = json.loads(config.read_text(encoding="utf-8"))
        weights = metadata.get("decision_utility_score_weights")
        if weights is None or not np.allclose(weights, EXPECTED_WEIGHTS):
            continue
        match = re.search(r"seed(\d+)", run_dir.name)
        if not match:
            continue
        seed = int(match.group(1))
        if seed not in EXPECTED_SEEDS:
            continue
        if int(metadata.get("seed", -1)) != seed:
            continue
        if int(metadata.get("evaluation_rows", -1)) != EXPECTED_EVALUATION_ROWS:
            continue
        frame = pd.read_csv(curve)
        if len(frame) != 24 or "scenario" not in frame:
            continue
        if set(frame["scenario"]) != EXPECTED_SCENARIOS:
            continue
        if set(frame["acquired_features"].astype(int)) != EXPECTED_BUDGETS:
            continue
        numeric_metrics = frame[list(METRICS)].to_numpy(dtype=float)
        if not np.isfinite(numeric_metrics).all():
            continue
        cells = frame.groupby(["scenario", "acquired_features"]).size()
        if len(cells) != 24 or not (cells == 1).all():
            continue
        frame.insert(0, "seed", seed)
        frame.insert(0, "method", method)
        frames.append(frame)
    if len(frames) != len(EXPECTED_SEEDS):
        return None
    observed = {int(frame["seed"].iloc[0]) for frame in frames}
    if observed != EXPECTED_SEEDS:
        return None
    return pd.concat(frames, ignore_index=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(
        ["method", "scenario", "acquired_features"], sort=True
    ):
        method, scenario, budget = keys
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            sem = stats.sem(values)
            half = stats.t.ppf(0.975, len(values) - 1) * sem
            rows.append(
                {
                    "method": method,
                    "scenario": scenario,
                    "acquired_features": budget,
                    "metric": metric,
                    "repeats": len(values),
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "ci95_low": values.mean() - half,
                    "ci95_high": values.mean() + half,
                }
            )
    return pd.DataFrame(rows)


def paired_regret(runs: pd.DataFrame) -> pd.DataFrame:
    if "EpiSync-feature" not in set(runs["method"]):
        return pd.DataFrame()
    rows = []
    for baseline in sorted(set(runs["method"]) - {"EpiSync-feature"}):
        if baseline not in set(runs["method"]):
            continue
        subset = runs[
            runs["method"].isin(["EpiSync-feature", baseline])
        ][["method", "seed", "scenario", "acquired_features", "decision_regret"]]
        pivot = subset.pivot(
            index=["seed", "scenario", "acquired_features"],
            columns="method",
            values="decision_regret",
        ).dropna()
        pivot["baseline_minus_episync"] = (
            pivot[baseline] - pivot["EpiSync-feature"]
        )
        for (scenario, budget), group in pivot.reset_index().groupby(
            ["scenario", "acquired_features"]
        ):
            delta = group["baseline_minus_episync"].to_numpy()
            sem = stats.sem(delta)
            half = stats.t.ppf(0.975, len(delta) - 1) * sem
            test = stats.ttest_1samp(delta, popmean=0.0)
            rows.append(
                {
                    "baseline": baseline,
                    "scenario": scenario,
                    "acquired_features": budget,
                    "paired_seeds": len(delta),
                    "baseline_minus_episync_mean": delta.mean(),
                    "ci95_low": delta.mean() - half,
                    "ci95_high": delta.mean() + half,
                    "p_two_sided": float(test.pvalue),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["holm_p_within_baseline_scenario"] = np.nan
    for _, indices in result.groupby(["baseline", "scenario"]).groups.items():
        group_indices = list(indices)
        ordered = sorted(
            group_indices,
            key=lambda idx: result.loc[
                idx, "p_two_sided"
            ],
        )
        running_max = 0.0
        total = len(ordered)
        for rank, idx in enumerate(ordered):
            raw_p = float(result.loc[idx, "p_two_sided"])
            adjusted = min(1.0, (total - rank) * raw_p)
            running_max = max(running_max, adjusted)
            result.loc[idx, "holm_p_within_baseline_scenario"] = running_max
    return result


def byte_matched_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, seed, scenario), group in runs.groupby(
        ["method", "seed", "scenario"], sort=True
    ):
        curve = (
            group[["mean_bytes", "decision_regret"]]
            .sort_values("mean_bytes")
            .drop_duplicates("mean_bytes", keep="last")
        )
        x = curve["mean_bytes"].to_numpy(dtype=float)
        y = curve["decision_regret"].to_numpy(dtype=float)
        for target in BYTE_TARGETS:
            if target < x.min() or target > x.max():
                raise RuntimeError(
                    f"byte target {target} requires extrapolation for "
                    f"{method}, seed={seed}, scenario={scenario}: "
                    f"range=[{x.min()}, {x.max()}]"
                )
            rows.append(
                {
                    "method": method,
                    "seed": int(seed),
                    "scenario": scenario,
                    "target_bytes": target,
                    "interpolated_decision_regret": float(
                        np.interp(target, x, y)
                    ),
                }
            )
    return pd.DataFrame(rows)


def paired_byte_regret(byte_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baselines = sorted(
        set(byte_runs["method"]) - {"EpiSync-feature"}
    )
    for baseline in baselines:
        subset = byte_runs[
            byte_runs["method"].isin(["EpiSync-feature", baseline])
        ]
        pivot = subset.pivot(
            index=["seed", "scenario", "target_bytes"],
            columns="method",
            values="interpolated_decision_regret",
        ).dropna()
        pivot["baseline_minus_episync"] = (
            pivot[baseline] - pivot["EpiSync-feature"]
        )
        for (scenario, target), group in pivot.reset_index().groupby(
            ["scenario", "target_bytes"]
        ):
            delta = group["baseline_minus_episync"].to_numpy(dtype=float)
            sem = stats.sem(delta)
            half = stats.t.ppf(0.975, len(delta) - 1) * sem
            test = stats.ttest_1samp(delta, popmean=0.0)
            rows.append(
                {
                    "baseline": baseline,
                    "scenario": scenario,
                    "target_bytes": target,
                    "paired_seeds": len(delta),
                    "baseline_minus_episync_mean": delta.mean(),
                    "ci95_low": delta.mean() - half,
                    "ci95_high": delta.mean() + half,
                    "p_two_sided": float(test.pvalue),
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p_within_baseline_scenario"] = np.nan
    for _, indices in result.groupby(["baseline", "scenario"]).groups.items():
        ordered = sorted(
            list(indices), key=lambda idx: result.loc[idx, "p_two_sided"]
        )
        running_max = 0.0
        total = len(ordered)
        for rank, idx in enumerate(ordered):
            adjusted = min(
                1.0, (total - rank) * float(result.loc[idx, "p_two_sided"])
            )
            running_max = max(running_max, adjusted)
            result.loc[idx, "holm_p_within_baseline_scenario"] = running_max
    return result


def summarize_byte_regret(byte_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, scenario, target), group in byte_runs.groupby(
        ["method", "scenario", "target_bytes"], sort=True
    ):
        values = group["interpolated_decision_regret"].to_numpy(dtype=float)
        sem = stats.sem(values)
        half = stats.t.ppf(0.975, len(values) - 1) * sem
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "target_bytes": target,
                "repeats": len(values),
                "mean_regret": values.mean(),
                "std_regret": values.std(ddof=1),
                "ci95_low": values.mean() - half,
                "ci95_high": values.mean() + half,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    output = project / "baseline_runs" / "common_feature_comparison"
    output.mkdir(parents=True, exist_ok=True)
    completed = []
    for method, (root_name, pattern) in METHODS.items():
        frame = load_method(project, method, root_name, pattern)
        if frame is not None:
            completed.append(frame)
    completed_names = {
        str(frame["method"].iloc[0]) for frame in completed if not frame.empty
    }
    missing_methods = set(METHODS) - completed_names
    if missing_methods:
        raise RuntimeError(
            "Incomplete ten-seed method families: "
            + ", ".join(sorted(missing_methods))
        )
    runs = pd.concat(completed, ignore_index=True)
    summary = summarize(runs)
    paired = paired_regret(runs)
    byte_runs = byte_matched_runs(runs)
    byte_summary = summarize_byte_regret(byte_runs)
    byte_paired = paired_byte_regret(byte_runs)
    write_csv_with_retry(runs, output / "common_feature_runs.csv")
    write_csv_with_retry(summary, output / "common_feature_summary.csv")
    write_csv_with_retry(paired, output / "episync_vs_baselines_paired.csv")
    write_csv_with_retry(byte_runs, output / "byte_matched_runs.csv")
    write_csv_with_retry(byte_summary, output / "byte_matched_summary.csv")
    write_csv_with_retry(
        byte_paired, output / "byte_matched_paired_tests.csv"
    )
    overall_12 = summary[
        (summary["scenario"] == "overall")
        & (summary["acquired_features"] == 12)
    ]
    lines = [
        "# Common feature-level comparison",
        "",
        "All included methods have ten completed seeds and use the same "
        "stratified evaluation-subset seeds, action utility, feature budgets, "
        "scenario labels, and byte costs.",
        "",
        "## Overall results at 12 acquired features",
        "",
        "| Method | Metric | Mean | 95% CI |",
        "| --- | --- | ---: | --- |",
    ]
    for row in overall_12.sort_values(["method", "metric"]).itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.metric} | {row.mean:.5f} | "
            f"[{row.ci95_low:.5f}, {row.ci95_high:.5f}] |"
        )
    paired_12 = paired[
        (paired["scenario"] == "overall")
        & (paired["acquired_features"] == 12)
    ]
    if not paired_12.empty:
        lines.extend(
            [
                "",
                "## Paired regret comparison at 12 acquired features",
                "",
                "| Baseline | Baseline minus EpiSync | 95% CI | Two-sided p | Holm p |",
                "| --- | ---: | --- | ---: | ---: |",
            ]
        )
        for row in paired_12.sort_values("baseline").itertuples(index=False):
            lines.append(
                f"| {row.baseline} | {row.baseline_minus_episync_mean:.5f} | "
                f"[{row.ci95_low:.5f}, {row.ci95_high:.5f}] | "
                f"{row.p_two_sided:.5f} | "
                f"{row.holm_p_within_baseline_scenario:.5f} |"
            )
    byte_primary = byte_paired[
        (byte_paired["scenario"] == "overall")
        & (byte_paired["target_bytes"] == 256.0)
    ]
    byte_primary_summary = byte_summary[
        (byte_summary["scenario"] == "overall")
        & (byte_summary["target_bytes"] == 256.0)
    ]
    lines.extend(
        [
            "",
            "## Byte-matched regret at 256 bytes",
            "",
            "| Method | Mean regret | 95% CI |",
            "| --- | ---: | --- |",
        ]
    )
    for row in byte_primary_summary.sort_values("method").itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.mean_regret:.5f} | "
            f"[{row.ci95_low:.5f}, {row.ci95_high:.5f}] |"
        )
    lines.extend(
        [
            "",
            "### Paired effects",
            "",
            "| Baseline | Baseline minus EpiSync | 95% CI | Two-sided p | Holm p |",
            "| --- | ---: | --- | ---: | ---: |",
        ]
    )
    for row in byte_primary.sort_values("baseline").itertuples(index=False):
        lines.append(
            f"| {row.baseline} | {row.baseline_minus_episync_mean:.5f} | "
            f"[{row.ci95_low:.5f}, {row.ci95_high:.5f}] | "
            f"{row.p_two_sided:.5f} | "
            f"{row.holm_p_within_baseline_scenario:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            "- EpiSync-feature is a static Gaussian common-task adaptation, "
            "not the full action-conditioned closed-loop controller.",
            "- AACO-kNN-L4 uses the public ICML 2024 AACO inference logic "
            "(kNN conditional estimation, nongreedy subset search, then "
            "one-feature ordering) with WorldSync decision regret. It is a "
            "common-task adaptation, not a native-dataset reproduction.",
            "- SEFA uses official C1/C9 architectures and acquisition rule, "
            "with disclosed resource-adapted Monte Carlo counts and validation.",
            "- XAI-Rank-GxI imports the official ICML 2025 decision transformer "
            "and uses a disclosed gradient-times-input teacher; it is a "
            "WorldSync adaptation rather than a native-task reproduction.",
            "- This controlled synthetic feature task is development evidence; "
            "trace-driven and systems evidence remain required.",
        ]
    )
    write_text_with_retry(
        "\n".join(lines) + "\n", output / "COMMON_FEATURE_REPORT.md"
    )
    print(
        "Included complete methods: "
        + ", ".join(sorted(runs["method"].unique())),
        flush=True,
    )
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()

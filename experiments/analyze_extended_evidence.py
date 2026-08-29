"""Paired statistical analysis for the completed extended evidence suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "extended_evidence"


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p_values[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def main() -> None:
    path = RESULTS / "robustness_runs.csv"
    df = pd.read_csv(path)
    expected = {"condition", "scenario", "method", "seed", "decision_regret"}
    if not expected.issubset(df.columns):
        raise RuntimeError(f"{path} missing {expected - set(df.columns)}")

    rows: list[dict[str, float | int | str]] = []
    baselines = ["aif_efe_proxy", "max_uncertainty", "episync_voi"]
    for (condition, scenario), group in df.groupby(["condition", "scenario"]):
        target = group[group.method == "episync"][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "episync_regret"}
        )
        family_start = len(rows)
        for baseline in baselines:
            base = group[group.method == baseline][["seed", "decision_regret"]].rename(
                columns={"decision_regret": "baseline_regret"}
            )
            paired = target.merge(base, on="seed", validate="one_to_one")
            if len(paired) != 20:
                raise RuntimeError(
                    f"{condition}/{scenario}/{baseline}: expected 20 pairs, got {len(paired)}"
                )
            gain = paired.baseline_regret.to_numpy() - paired.episync_regret.to_numpy()
            sem = stats.sem(gain)
            tcrit = stats.t.ppf(0.975, len(gain) - 1)
            ttest = stats.ttest_rel(
                paired.baseline_regret,
                paired.episync_regret,
                alternative="greater",
            )
            rows.append(
                {
                    "condition": condition,
                    "scenario": scenario,
                    "baseline": baseline,
                    "paired_seeds": len(gain),
                    "baseline_regret": paired.baseline_regret.mean(),
                    "episync_regret": paired.episync_regret.mean(),
                    "baseline_minus_episync_mean": gain.mean(),
                    "mean_paired_relative_gain_pct": float(
                        np.mean(100.0 * gain / paired.baseline_regret.to_numpy())
                    ),
                    "ratio_of_means_gain_pct": 100.0
                    * gain.mean()
                    / paired.baseline_regret.mean(),
                    "ci95_low": gain.mean() - tcrit * sem,
                    "ci95_high": gain.mean() + tcrit * sem,
                    "p_episync_lower_one_sided": float(ttest.pvalue),
                }
            )
        family = rows[family_start:]
        adjusted = holm_adjust(
            np.asarray([r["p_episync_lower_one_sided"] for r in family], dtype=float)
        )
        for row, p_adj in zip(family, adjusted):
            row["holm_p_within_condition_scenario"] = p_adj

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "paired_tests.csv", index=False)

    report = [
        "# Extended Evidence Statistical Report",
        "",
        "- Full suite: 20 paired seeds, 1,000 slots, 150 burn-in slots.",
        "- Holm correction is applied across the three baselines within each condition/scenario.",
        "- Positive baseline-minus-EpiSync gain means lower regret for EpiSync.",
        "- `mean_paired_relative_gain_pct` averages the per-seed relative effect; `ratio_of_means_gain_pct` is retained only as a separately named descriptive estimand.",
        "",
        out.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (RESULTS / "STATISTICAL_REPORT.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(f"wrote {len(out)} paired comparisons")


if __name__ == "__main__":
    main()

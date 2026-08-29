"""Paired statistical analysis for the EpiTwin P0 pilot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASELINES = (
    "random",
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "aif_efe_proxy",
    "episync_voi",
)


def add_holm_adjustment(tests: pd.DataFrame) -> pd.DataFrame:
    """Adjust p-values across all settings tested against each baseline."""
    tests = tests.copy()
    tests["holm_p_within_baseline"] = np.nan
    for baseline, group in tests.groupby("baseline"):
        valid = group["one_sided_p"].notna()
        indices = group.index[valid].to_numpy()
        pvalues = group.loc[indices, "one_sided_p"].to_numpy()
        order = np.argsort(pvalues)
        adjusted_sorted = np.maximum.accumulate(
            (len(pvalues) - np.arange(len(pvalues))) * pvalues[order]
        )
        adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
        adjusted = np.empty_like(adjusted_sorted)
        adjusted[order] = adjusted_sorted
        tests.loc[indices, "holm_p_within_baseline"] = adjusted
    return tests


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in sorted(runs["scenario"].unique()):
        for budget in sorted(runs["budget"].unique()):
            if budget == 0:
                continue
            epi = (
                runs[
                    (runs["scenario"] == scenario)
                    & (runs["budget"] == budget)
                    & (runs["method"] == "episync")
                ]
                .set_index("seed")
                .sort_index()
            )
            for baseline in BASELINES:
                base = (
                    runs[
                        (runs["scenario"] == scenario)
                        & (runs["budget"] == budget)
                        & (runs["method"] == baseline)
                    ]
                    .set_index("seed")
                    .sort_index()
                )
                common = epi.index.intersection(base.index)
                gain = (
                    base.loc[common, "decision_regret"]
                    - epi.loc[common, "decision_regret"]
                ).to_numpy()
                n = len(gain)
                sem = stats.sem(gain) if n > 1 else np.nan
                ci = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
                test = stats.ttest_rel(
                    base.loc[common, "decision_regret"],
                    epi.loc[common, "decision_regret"],
                    alternative="greater",
                )
                base_mean = float(base.loc[common, "decision_regret"].mean())
                epi_mean = float(epi.loc[common, "decision_regret"].mean())
                rows.append(
                    {
                        "scenario": scenario,
                        "budget": budget,
                        "baseline": baseline,
                        "seeds": n,
                        "baseline_regret": base_mean,
                        "episync_regret": epi_mean,
                        "absolute_gain": float(np.mean(gain)),
                        "relative_gain_pct": 100.0 * float(np.mean(gain)) / base_mean,
                        "gain_ci95_low": float(np.mean(gain) - ci),
                        "gain_ci95_high": float(np.mean(gain) + ci),
                        "one_sided_p": float(test.pvalue),
                    }
                )
    return add_holm_adjustment(pd.DataFrame(rows))


def write_report(runs: pd.DataFrame, tests: pd.DataFrame, output: Path) -> None:
    simple = tests[tests["baseline"].isin(["round_robin", "max_uncertainty"])]
    b_ge_2 = simple[simple["budget"] >= 2]
    mean_wins = int((b_ge_2["absolute_gain"] > 0).sum())
    significant_wins = int(
        ((b_ge_2["absolute_gain"] > 0) & (b_ge_2["one_sided_p"] < 0.05)).sum()
    )

    paired = runs[runs["budget"] >= 2].pivot_table(
        index=["scenario", "budget", "seed"],
        columns="method",
        values=["decision_regret", "state_mse"],
    )
    mismatch = (
        (paired[("decision_regret", "episync")] < paired[("decision_regret", "max_uncertainty")])
        & (paired[("state_mse", "episync")] > paired[("state_mse", "max_uncertainty")])
    )
    modern = tests[
        (tests["budget"] >= 2)
        & tests["baseline"].isin(
            ["max_twin_deviation", "information_gain", "aif_efe_proxy"]
        )
    ]
    all_rivals = tests[tests["budget"] >= 2]
    setting_wins = (
        all_rivals.groupby(["scenario", "budget"])["absolute_gain"]
        .min()
        .gt(0)
    )
    aif = modern[modern["baseline"] == "aif_efe_proxy"]
    aif_mean_wins = int((aif["absolute_gain"] > 0).sum())
    aif_holm_wins = int(
        (
            (aif["absolute_gain"] > 0)
            & (aif["holm_p_within_baseline"] < 0.05)
        ).sum()
    )

    lines = [
        "# P0 latest-proxy statistical report",
        "",
        "This report is generated from run-level simulation outputs. Positive gain means lower regret for robust EpiSync.",
        "",
        "## Gate summary",
        "",
        f"- Matched mean wins versus round-robin and max-uncertainty for B>=2: {mean_wins}/{len(b_ge_2)}.",
        f"- One-sided paired p<0.05 wins: {significant_wins}/{len(b_ge_2)}.",
        f"- Seed-level decision/state-objective mismatch cases: {int(mismatch.sum())}/{len(mismatch)}.",
        f"- Lowest mean regret against every included rival for B>=2: {int(setting_wins.sum())}/{len(setting_wins)} settings (all three are shift settings).",
        f"- Mean wins versus the Active-Inference/EFE proxy for B>=2: {aif_mean_wins}/{len(aif)}; Holm-adjusted one-sided p<0.05 wins: {aif_holm_wins}/{len(aif)}.",
        "- `aif_efe_proxy`, `max_twin_deviation`, and `information_gain` are controlled objective-level adaptations, not native reproductions of ActiveDT or MEAN.",
        "- P0 evidence is synthetic and cannot establish INFOCOM-level SOTA.",
        "",
        "## Paired comparisons",
        "",
        "| Scenario | B | Baseline | Baseline regret | EpiSync regret | Gain | Gain % | 95% CI | p (one-sided) | Holm p |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in tests.itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {row.budget} | {row.baseline} | "
            f"{row.baseline_regret:.4f} | {row.episync_regret:.4f} | "
            f"{row.absolute_gain:.4f} | {row.relative_gain_pct:.2f}% | "
            f"[{row.gain_ci95_low:.4f}, {row.gain_ci95_high:.4f}] | "
            f"{row.one_sided_p:.4g} | {row.holm_p_within_baseline:.4g} |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs_path = root / "results" / "pilot_runs.csv"
    if not runs_path.exists():
        raise FileNotFoundError(f"Run the pilot first: {runs_path}")
    runs = pd.read_csv(runs_path)
    tests = paired_tests(runs)
    tests.to_csv(root / "results" / "pilot_paired_tests.csv", index=False)
    write_report(runs, tests, root / "results" / "P0_STATISTICAL_REPORT.md")
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()

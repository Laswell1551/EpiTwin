"""Ablate the number of globally exploratory queries reserved by EpiSync."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pilot_active_sync import Config, simulate_run


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exploration_ablation"

POLICIES = {
    "voi-only-0": ("episync", 0),
    "episync-reserve-1": ("episync", 1),
    "episync-reserve-2": ("episync", 2),
    "efe-proxy": ("aif_efe_proxy", 0),
    "max-uncertainty": ("max_uncertainty", 0),
}


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config(
        horizon=1000,
        burn_in=150,
        seeds=20,
        budgets=(3,),
        scenarios=("stationary", "shift"),
    )
    rows = []
    for scenario_idx, scenario in enumerate(cfg.scenarios):
        for seed_idx in range(cfg.seeds):
            seed = 910_000 + 10_000 * scenario_idx + seed_idx
            for label, (method, reserve) in POLICIES.items():
                row = simulate_run(
                    cfg,
                    method,
                    3,
                    scenario,
                    seed,
                    exploration_queries=reserve,
                )
                row["policy"] = label
                rows.append(row)
        print(f"completed scenario={scenario}", flush=True)

    runs = pd.DataFrame(rows)
    if len(runs) != 2 * 20 * len(POLICIES):
        raise RuntimeError(f"unexpected run count {len(runs)}")
    runs.to_csv(OUT / "runs.csv", index=False)

    metrics = [
        "decision_regret",
        "post_shift_regret",
        "state_mse",
        "top_m_overlap",
        "exact_action_agreement",
    ]
    summary_rows = []
    for (scenario, policy), g in runs.groupby(["scenario", "policy"]):
        for metric in metrics:
            values = g[metric].to_numpy(float)
            sem = stats.sem(values)
            tcrit = stats.t.ppf(0.975, len(values) - 1)
            summary_rows.append(
                {
                    "scenario": scenario,
                    "policy": policy,
                    "metric": metric,
                    "mean": values.mean(),
                    "ci95_low": values.mean() - tcrit * sem,
                    "ci95_high": values.mean() + tcrit * sem,
                    "seeds": len(values),
                }
            )
    pd.DataFrame(summary_rows).to_csv(OUT / "summary.csv", index=False)

    comparisons = []
    for scenario, group in runs.groupby("scenario"):
        target = group[group.policy == "episync-reserve-1"][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target"})
        family_start = len(comparisons)
        for baseline in [p for p in POLICIES if p != "episync-reserve-1"]:
            base = group[group.policy == baseline][["seed", "decision_regret"]].rename(
                columns={"decision_regret": "baseline"}
            )
            paired = target.merge(base, on="seed", validate="one_to_one")
            gain = paired.baseline.to_numpy() - paired.target.to_numpy()
            sem = stats.sem(gain)
            tcrit = stats.t.ppf(0.975, len(gain) - 1)
            p = stats.ttest_rel(
                paired.baseline, paired.target, alternative="greater"
            ).pvalue
            comparisons.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "paired_seeds": len(gain),
                    "baseline_minus_reserve1": gain.mean(),
                    "relative_gain_pct": 100 * gain.mean() / paired.baseline.mean(),
                    "ci95_low": gain.mean() - tcrit * sem,
                    "ci95_high": gain.mean() + tcrit * sem,
                    "p_reserve1_lower_one_sided": p,
                }
            )
        family = comparisons[family_start:]
        adjusted = holm(
            np.asarray([row["p_reserve1_lower_one_sided"] for row in family])
        )
        for row, p_adj in zip(family, adjusted):
            row["holm_p_within_scenario"] = p_adj
    paired = pd.DataFrame(comparisons)
    paired.to_csv(OUT / "paired_tests.csv", index=False)

    report = [
        "# Exploration Reservation Ablation",
        "",
        "- Fixed budget: 3 telemetry bundles/slot.",
        "- 20 paired seeds, 1,000 slots, 150 burn-in slots.",
        "- Reserve-0 is pure decision VoI; reserve-1 is the current EpiSync; reserve-2 leaves one query for decision VoI.",
        "",
        "## Summary",
        "",
        pd.DataFrame(summary_rows).query("metric == 'decision_regret'").to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Paired tests against reserve-1",
        "",
        paired.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {len(runs)} runs to {OUT}", flush=True)


if __name__ == "__main__":
    main()

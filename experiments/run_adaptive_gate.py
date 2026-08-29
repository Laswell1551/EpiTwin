"""Pre-specified adaptive exploration-gate validation.

The gate is not tuned: a queried entity's normalized innovation squared is
compared with a chi-square threshold, with a 1% per-slot family-wise rate
controlled by Bonferroni across the queried entities. A rejection activates
one maximum-uncertainty query in the next slot; otherwise all queries use VoI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pilot_active_sync import Config, simulate_run


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "adaptive_gate"
METHODS = ("episync_voi", "episync", "episync_adaptive", "aif_efe_proxy")
BUDGETS = (2, 3, 4)
SCENARIOS = ("stationary", "shift")
SEEDS = 20


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config(horizon=1800, burn_in=200, seeds=SEEDS, budgets=BUDGETS)
    rows = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            for seed in range(SEEDS):
                actual_seed = 2_100_000 + seed
                for method in METHODS:
                    rows.append(
                        simulate_run(cfg, method, budget, scenario, actual_seed)
                    )
            print(f"completed {scenario} B={budget}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "runs.csv", index=False)

    summary = (
        runs.groupby(["scenario", "budget", "method"])
        .agg(
            mean_regret=("decision_regret", "mean"),
            sem_regret=("decision_regret", "sem"),
            mean_gate_fraction=("adaptive_gate_fraction", "mean"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    tcrit = stats.t.ppf(0.975, SEEDS - 1)
    summary["ci95_low"] = summary.mean_regret - tcrit * summary.sem_regret
    summary["ci95_high"] = summary.mean_regret + tcrit * summary.sem_regret
    summary.to_csv(OUT / "summary.csv", index=False)

    tests = []
    for (scenario, budget), g in runs.groupby(["scenario", "budget"]):
        target = g[g.method == "episync_adaptive"][["seed", "decision_regret"]]
        target = target.rename(columns={"decision_regret": "adaptive"})
        start = len(tests)
        for baseline in ("episync_voi", "episync", "aif_efe_proxy"):
            base = g[g.method == baseline][["seed", "decision_regret"]]
            base = base.rename(columns={"decision_regret": "baseline"})
            paired = target.merge(base, on="seed")
            delta = paired.baseline - paired.adaptive
            sem = stats.sem(delta)
            ci = tcrit * sem
            tests.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "baseline": baseline,
                    "baseline_minus_adaptive": delta.mean(),
                    "ci95_low": delta.mean() - ci,
                    "ci95_high": delta.mean() + ci,
                    "p_adaptive_lower_one_sided": stats.ttest_rel(
                        paired.adaptive, paired.baseline, alternative="less"
                    ).pvalue,
                }
            )
        p = np.array(
            [x["p_adaptive_lower_one_sided"] for x in tests[start:]], dtype=float
        )
        for row, adjusted in zip(tests[start:], holm(p)):
            row["holm_p_within_scenario_budget"] = adjusted
    pd.DataFrame(tests).to_csv(OUT / "paired_tests.csv", index=False)

    manifest = {
        "design_status": "specified after observing the negative real-trace result",
        "validation_order": "controlled stationary/shift first; real trace only afterward",
        "gate": "NIS chi-square, 1% per-slot FWER, Bonferroni over queried entities",
        "methods": list(METHODS),
        "scenarios": list(SCENARIOS),
        "budgets": list(BUDGETS),
        "seeds": SEEDS,
        "horizon": cfg.horizon,
        "burn_in": cfg.burn_in,
        "expected_rows": len(METHODS) * len(SCENARIOS) * len(BUDGETS) * SEEDS,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(runs)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()

"""Full controlled comparison of EpiSync-R against one-step acquisition rules."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import pandas as pd
from scipy import stats

from pilot_active_sync import Config, aggregate, simulate_run


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "multisource_rollout"
METHODS = (
    "random",
    "round_robin",
    "max_uncertainty",
    "aif_efe_proxy",
    "episync_voi",
    "episync",
    "episync_rollout",
)


def run_task(task: tuple[Config, str, int, str, int]) -> dict:
    cfg, method, budget, scenario, seed = task
    return simulate_run(cfg, method, budget, scenario, seed)


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, budget), group in runs[runs.budget > 0].groupby(
        ["scenario", "budget"]
    ):
        target = group[group.method == "episync_rollout"][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target"})
        for baseline in [m for m in METHODS if m != "episync_rollout"]:
            base = group[group.method == baseline][
                ["seed", "decision_regret"]
            ].rename(columns={"decision_regret": "baseline_regret"})
            paired = target.merge(base, on="seed", validate="one_to_one")
            delta = paired.baseline_regret - paired.target
            tcrit = stats.t.ppf(0.975, len(delta) - 1)
            half = tcrit * stats.sem(delta)
            rows.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "baseline": baseline,
                    "paired_seeds": len(delta),
                    "baseline_minus_rollout": delta.mean(),
                    "ci95_low": delta.mean() - half,
                    "ci95_high": delta.mean() + half,
                    "two_sided_p": stats.ttest_rel(
                        paired.baseline_regret, paired.target
                    ).pvalue,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    total = len(cfg.scenarios) * len(cfg.budgets) * cfg.seeds * len(METHODS)
    tasks = []
    for scenario_idx, scenario in enumerate(cfg.scenarios):
        for budget in cfg.budgets:
            for seed_idx in range(cfg.seeds):
                seed = 10_000 * (1 + scenario_idx) + seed_idx
                for method in METHODS:
                    tasks.append((cfg, method, budget, scenario, seed))
    workers = min(8, os.cpu_count() or 1)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for done, row in enumerate(executor.map(run_task, tasks), start=1):
            rows.append(row)
            if done % (cfg.seeds * len(METHODS)) == 0:
                print(f"completed {done}/{total}", flush=True)
    runs = pd.DataFrame(rows)
    summary = aggregate(runs)
    tests = paired_tests(runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    tests.to_csv(OUT / "paired_tests.csv", index=False)
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "controlled multi-source action-conditioned rollout",
                "methods": list(METHODS),
                "config": cfg.__dict__,
                "rollout": {
                    "depth": 1,
                    "terminal_critic": "Gaussian top-m boundary-risk certificate",
                    "observation_integration": "two antithetic score sigma points",
                    "candidate_limit": 4,
                    "discount": 0.95,
                },
                "expected_rows": total,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(runs)} runs to {OUT}", flush=True)


if __name__ == "__main__":
    main()

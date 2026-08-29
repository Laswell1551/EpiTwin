"""Evaluate a decision-flip-probability acquisition baseline.

This is an objective-level, source-blind adaptation of decision-change-triggered
semantic synchronization, not an implementation of SenseCFN. SenseCFN's source
node observes the current local state before deciding whether to transmit; the
central active-acquisition controller evaluated here does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import pilot_active_sync as pilot
import run_ran_trace_replay as ran
import run_trace_packet_emulator as packet


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "decision_flip_baseline"
METHOD = "decision_flip"


def ci95(x: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(x))
    half = float(stats.t.ppf(0.975, len(x) - 1) * stats.sem(x))
    return mean, mean - half, mean + half


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_row(
    setting: str,
    target_name: str,
    target: pd.DataFrame,
    baseline: pd.DataFrame,
    keys: list[str],
    metric: str,
) -> dict[str, float | int | str]:
    paired = target[keys + [metric]].merge(
        baseline[keys + [metric]],
        on=keys,
        suffixes=("_episync", "_flip"),
        validate="one_to_one",
    )
    delta = (
        paired[f"{metric}_flip"].to_numpy(float)
        - paired[f"{metric}_episync"].to_numpy(float)
    )
    mean, low, high = ci95(delta)
    return {
        "setting": setting,
        "target": target_name,
        "metric": metric,
        "paired_seeds": len(delta),
        "flip_minus_target": mean,
        "ci95_low": low,
        "ci95_high": high,
        "p_target_lower_one_sided": float(
            stats.ttest_rel(
                paired[f"{metric}_episync"],
                paired[f"{metric}_flip"],
                alternative="less",
            ).pvalue
        ),
    }


def run_pilot() -> tuple[pd.DataFrame, list[dict]]:
    cfg = pilot.Config()
    rows = []
    for scenario in cfg.scenarios:
        for budget in cfg.budgets:
            for seed_idx in range(cfg.seeds):
                seed = 10_000 * (1 + cfg.scenarios.index(scenario)) + seed_idx
                rows.append(
                    pilot.simulate_run(cfg, METHOD, budget, scenario, seed)
                )
        print(f"decision-flip pilot complete: {scenario}", flush=True)
    flip = pd.DataFrame(rows)
    existing = pd.read_csv(ROOT / "results" / "pilot_runs.csv")
    tests = []
    for target_method in ("episync", "episync_voi"):
        target = existing[existing.method == target_method]
        for scenario in cfg.scenarios:
            for budget in cfg.budgets:
                if budget == 0:
                    continue
                tests.append(
                    paired_row(
                        f"pilot/{scenario}/B={budget}",
                        target_method,
                        target[
                            (target.scenario == scenario)
                            & (target.budget == budget)
                        ],
                        flip[
                            (flip.scenario == scenario)
                            & (flip.budget == budget)
                        ],
                        ["seed"],
                        "decision_regret",
                    )
                )
    return flip, tests


def run_ran() -> tuple[pd.DataFrame, list[dict], dict]:
    panel, active, _, metadata = ran.build_panel()
    rows = []
    for score_name, weights in ran.SCORE_WEIGHTS.items():
        for seed_idx in range(ran.SEEDS):
            seed = (
                1_200_000
                + 10_000 * list(ran.SCORE_WEIGHTS).index(score_name)
                + seed_idx
            )
            row = ran.simulate(
                panel,
                active,
                weights,
                np.asarray(metadata["process_var"]),
                np.asarray(metadata["obs_var"]),
                METHOD,
                seed,
            )
            row["score_definition"] = score_name
            rows.append(row)
        print(f"decision-flip RAN replay complete: {score_name}", flush=True)
    flip = pd.DataFrame(rows)
    existing = pd.read_csv(ROOT / "results" / "ran_trace_replay" / "runs.csv")
    tests = []
    for target_method in ("episync", "voi_only"):
        target = existing[existing.method == target_method]
        for score_name in ran.SCORE_WEIGHTS:
            tests.append(
                paired_row(
                    f"ran/{score_name}",
                    target_method,
                    target[target.score_definition == score_name],
                    flip[flip.score_definition == score_name],
                    ["seed"],
                    "decision_regret",
                )
            )
    return flip, tests, metadata


def run_packet() -> tuple[pd.DataFrame, list[dict], dict]:
    arrivals, service, valid, metadata = packet.build_trace_drivers()
    rows = []
    for scenario_idx, scenario in enumerate(packet.SCENARIOS):
        for seed_idx in range(packet.SEEDS):
            seed = 3_200_000 + 10_000 * scenario_idx + seed_idx
            rows.append(
                packet.simulate(
                    arrivals,
                    service,
                    valid,
                    scenario,
                    METHOD,
                    seed,
                    packet.HORIZON,
                )
            )
        print(f"decision-flip packet emulator complete: {scenario}", flush=True)
    flip = pd.DataFrame(rows)
    existing = pd.read_csv(ROOT / "results" / "trace_packet_emulator" / "runs.csv")
    tests = []
    for target_method in ("episync", "voi_only"):
        target = existing[existing.method == target_method]
        for scenario in packet.SCENARIOS:
            for metric in ("decision_regret", "mean_packet_delay_slots"):
                tests.append(
                    paired_row(
                        f"packet/{scenario}",
                        target_method,
                        target[target.scenario == scenario],
                        flip[flip.scenario == scenario],
                        ["seed"],
                        metric,
                    )
                )
    return flip, tests, metadata


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pilot_runs, pilot_tests = run_pilot()
    ran_runs, ran_tests, ran_metadata = run_ran()
    packet_runs, packet_tests, packet_metadata = run_packet()

    pilot_runs.to_csv(OUT / "pilot_runs.csv", index=False)
    ran_runs.to_csv(OUT / "ran_runs.csv", index=False)
    packet_runs.to_csv(OUT / "packet_runs.csv", index=False)
    tests = pd.DataFrame(pilot_tests + ran_tests + packet_tests)
    tests["family"] = (
        tests["setting"].str.split("/").str[0]
        + "/"
        + tests["target"]
        + "/"
        + tests["metric"]
    )
    tests["holm_p_within_family"] = np.nan
    for _, idx in tests.groupby("family").groups.items():
        tests.loc[idx, "holm_p_within_family"] = holm(
            tests.loc[idx, "p_target_lower_one_sided"].to_numpy(float)
        )
    tests.to_csv(OUT / "paired_tests.csv", index=False)

    manifest = {
        "method": METHOD,
        "interpretation": (
            "source-blind objective-level adaptation of decision-change-triggered "
            "semantic synchronization; not an official SenseCFN reproduction"
        ),
        "score": "posterior probability of crossing the current action boundary",
        "cost_normalization": "all evaluated telemetry bundles have equal cost",
        "pilot_runs": len(pilot_runs),
        "ran_runs": len(ran_runs),
        "packet_runs": len(packet_runs),
        "ran_process_var": ran_metadata["process_var"],
        "packet_trace_metadata": packet_metadata,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    report = [
        "# Decision-Flip Probability Baseline",
        "",
        "This baseline ranks a query by the probability that its Gaussian "
        "posterior-mean update crosses the current action boundary. It omits "
        "the magnitude of the loss beyond that boundary.",
        "",
        "It is an objective-level, source-blind adaptation inspired by "
        "decision-change-triggered semantic synchronization, not an official "
        "SenseCFN reproduction.",
        "",
        "## Paired comparisons",
        "",
        tests.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {len(tests)} paired comparisons to {OUT}", flush=True)


if __name__ == "__main__":
    main()

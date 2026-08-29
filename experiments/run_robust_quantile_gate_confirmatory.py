"""Independent Stage-2 EpiSync-Q campaign from the locked confirmatory protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_robust_quantile_gate_stress as stage1


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "robust_quantile_gate_confirmatory"
SEED_BASE = 22_100_000


def verify_vectorized_recurrences() -> dict[str, Any]:
    checked = 0
    largest_error = 0.0
    for scenario_index, scenario in enumerate(stage1.SCENARIOS):
        thresholds = stage1.max_absolute_thresholds(scenario.threshold_kind)
        for condition_index, condition in enumerate(("null", "shift")):
            seed = 22_000_000 + 100 * scenario_index + 10 * condition_index
            residuals = stage1.generate_residual_batch(
                seed, 3, scenario.generator, condition
            )
            scores = np.max(
                np.abs(residuals[:, stage1.PREFIX :]), axis=2
            )
            batches = {
                "quantile": stage1.batch_quantile_outcomes(scores, thresholds),
                "gaussian": stage1.batch_gaussian_outcomes(residuals),
            }
            for replicate in range(3):
                scalar = stage1.run_gate_pair(residuals[replicate], thresholds)
                for gate, batch in batches.items():
                    alarm, observation, maximum = scalar[gate]
                    batch_observation = int(batch[1][replicate])
                    batch_observation = (
                        batch_observation if batch_observation >= 0 else None
                    )
                    if bool(batch[0][replicate]) != alarm:
                        raise AssertionError("scalar/vector alarm mismatch")
                    if batch_observation != observation:
                        raise AssertionError("scalar/vector observation mismatch")
                    error = abs(float(batch[2][replicate]) - maximum)
                    largest_error = max(largest_error, error)
                    if error > 1e-12:
                        raise AssertionError("scalar/vector e-value mismatch")
                    checked += 1
    return {
        "status": "pass",
        "gate_trajectories_checked": checked,
        "largest_max_log_e_error": largest_error,
    }


def run_campaign() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(stage1.SCENARIOS):
        thresholds = stage1.max_absolute_thresholds(scenario.threshold_kind)
        for condition_index, condition in enumerate(("null", "shift")):
            replicates = (
                stage1.NULL_REPLICATES
                if condition == "null"
                else stage1.SHIFT_REPLICATES
            )
            seed_start = (
                SEED_BASE
                + scenario_index * 100_000
                + condition_index * 20_000
            )
            residuals = stage1.generate_residual_batch(
                seed_start, replicates, scenario.generator, condition
            )
            scores = np.max(
                np.abs(residuals[:, stage1.PREFIX :]), axis=2
            )
            outcomes = {
                "quantile": stage1.batch_quantile_outcomes(scores, thresholds),
                "gaussian": stage1.batch_gaussian_outcomes(residuals),
            }
            for gate, (alarms, observations, maxima) in outcomes.items():
                for replicate in range(replicates):
                    observation = int(observations[replicate])
                    observation = observation if observation >= 0 else None
                    prechange = bool(
                        condition == "shift"
                        and observation is not None
                        and observation <= stage1.CHANGE
                    )
                    postchange = bool(
                        condition == "shift"
                        and observation is not None
                        and observation > stage1.CHANGE
                    )
                    rows.append(
                        {
                            "scenario": scenario.name,
                            "correctly_specified": scenario.correctly_specified,
                            "condition": condition,
                            "gate": gate,
                            "replicate": replicate,
                            "seed": seed_start + replicate,
                            "alarmed": int(bool(alarms[replicate])),
                            "alarm_observation": observation,
                            "prechange_alarm": int(prechange),
                            "postchange_alarm": int(postchange),
                            "postchange_delay": (
                                observation - stage1.CHANGE
                                if postchange
                                else np.nan
                            ),
                            "max_log_e": float(maxima[replicate]),
                        }
                    )
            print(f"completed {scenario.name} {condition}: {replicates} paired runs")
    return pd.DataFrame(rows)


def evaluate(
    summary: pd.DataFrame,
    runs: pd.DataFrame,
    recurrence_qa: dict[str, Any],
) -> dict[str, Any]:
    expected_rows = len(stage1.SCENARIOS) * (
        stage1.NULL_REPLICATES + stage1.SHIFT_REPLICATES
    ) * 2
    integrity = {
        "pass": bool(
            len(runs) == expected_rows
            and not runs.duplicated(
                ["scenario", "condition", "gate", "replicate"]
            ).any()
            and runs.max_log_e.notna().all()
            and recurrence_qa["status"] == "pass"
        ),
        "observed_rows": int(len(runs)),
        "expected_rows": int(expected_rows),
        "recurrence_qa": recurrence_qa,
    }
    robust_null = summary[
        (summary.condition == "null")
        & (summary.gate == "quantile")
        & summary.correctly_specified
    ]
    repair_details: dict[str, Any] = {}
    repair_names = (
        "student_t5",
        "student_t3",
        "centered_lognormal",
        "one_percent_bursts",
    )
    for scenario in repair_names:
        cell = summary[
            (summary.scenario == scenario) & (summary.condition == "null")
        ]
        quantile = float(
            cell[cell.gate == "quantile"].complete_run_alarm_rate.iloc[0]
        )
        gaussian = float(
            cell[cell.gate == "gaussian"].complete_run_alarm_rate.iloc[0]
        )
        reduction = 1.0 - quantile / gaussian if gaussian > 0 else np.nan
        repair_details[scenario] = {
            "quantile_rate": quantile,
            "gaussian_rate": gaussian,
            "relative_reduction": float(reduction),
            "pass": bool(np.isfinite(reduction) and reduction >= 0.80),
        }
    robust_shift = summary[
        (summary.condition == "shift")
        & (summary.gate == "quantile")
        & summary.correctly_specified
    ]
    power = robust_shift[robust_shift.postchange_alarm_rate >= 0.60]
    delay = power[power.median_postchange_delay <= 200]
    misspecified = summary[
        (summary.condition == "null")
        & (summary.gate == "quantile")
        & ~summary.correctly_specified
    ][
        ["scenario", "complete_run_alarm_rate", "alarm_ci95_high"]
    ].to_dict(orient="records")
    decision = {
        "C1_integrity": integrity,
        "C2_robust_null": {
            "pass": bool((robust_null.alarm_ci95_high <= 0.05).all()),
            "passing_cells": int((robust_null.alarm_ci95_high <= 0.05).sum()),
            "required_cells": 8,
        },
        "C3_nongaussian_repair": {
            "pass": all(item["pass"] for item in repair_details.values()),
            "details": repair_details,
        },
        "C4_power": {
            "pass": len(power) >= 6,
            "passing_cells": int(len(power)),
            "required_cells": 6,
        },
        "C5_delay": {
            "pass": len(delay) >= 5,
            "passing_cells": int(len(delay)),
            "required_cells": 5,
        },
        "C6_misspecification_boundary": {
            "pass": len(misspecified) == 2,
            "reported_cells": misspecified,
        },
        "C7_stationary_control_safety": {
            "pass": False,
            "status": "not_evaluated",
        },
        "C8_shifted_control_value": {
            "pass": False,
            "status": "not_evaluated",
        },
    }
    return decision


def write_report(summary: pd.DataFrame, decision: dict[str, Any]) -> None:
    stress_pass = all(
        decision[name]["pass"]
        for name in (
            "C1_integrity",
            "C2_robust_null",
            "C3_nongaussian_repair",
            "C4_power",
            "C5_delay",
            "C6_misspecification_boundary",
        )
    )
    lines = [
        "# EpiSync-Q independent confirmatory report",
        "",
        "Protocol: `research/ROBUST_QUANTILE_GATE_CONFIRMATORY_PREREG.md`",
        "",
        f"Stress-stage decision: **{'PASS' if stress_pass else 'FAIL'}**",
        "",
        "Full promotion additionally requires C7 and C8 controlled-loop gates.",
        "",
        "```json",
        json.dumps(decision, indent=2),
        "```",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recurrence_qa = verify_vectorized_recurrences()
    runs = run_campaign()
    summary = stage1.summarize(runs)
    decision = evaluate(summary, runs, recurrence_qa)
    runs.to_csv(OUT / "runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    write_report(summary, decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

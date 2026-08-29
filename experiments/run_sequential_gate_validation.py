"""Locked final validation of the anytime-valid EpiSync exploration gate."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pilot_active_sync import Config, simulate_run
import run_ran_trace_replay as ran
import run_trace_packet_emulator as packet


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sequential_gate_validation"

CONTROL_METHODS = (
    "episync_voi",
    "episync",
    "episync_egate",
    "aif_efe_proxy",
    "round_robin",
    "episync_oracle_gate",
)
RAN_METHODS = (
    "voi_only",
    "episync",
    "episync_egate",
    "efe_proxy",
    "round_robin",
)
PACKET_METHODS = RAN_METHODS
CONTROL_SEEDS = tuple(range(9_200_000, 9_200_020))
RAN_BASE_SEEDS = {
    "throughput_opportunity": 9_300_000,
    "service_urgency": 9_310_000,
}
PACKET_BASE_SEEDS = {
    "nominal": 9_400_000,
    "load_interference_shift": 9_410_000,
}

_RAN_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
_PACKET_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def controlled_worker(task: tuple[str, int, int, str]) -> dict[str, Any]:
    scenario, budget, seed, method = task
    cfg = Config(
        horizon=1800,
        burn_in=200,
        seeds=len(CONTROL_SEEDS),
        budgets=(2, 3, 4),
    )
    return simulate_run(cfg, method, budget, scenario, seed)


def ran_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _RAN_CACHE
    score_name, seed, method = task
    if _RAN_CACHE is None:
        _RAN_CACHE = ran.build_panel()
    panel, active, _, metadata = _RAN_CACHE
    row = ran.simulate(
        panel,
        active,
        ran.SCORE_WEIGHTS[score_name],
        np.asarray(metadata["process_var"]),
        np.asarray(metadata["obs_var"]),
        method,
        seed,
    )
    row["score_definition"] = score_name
    return row


def packet_worker(task: tuple[str, int, str]) -> dict[str, Any]:
    global _PACKET_CACHE
    scenario, seed, method = task
    if _PACKET_CACHE is None:
        _PACKET_CACHE = packet.build_trace_drivers()
    arrivals, service, valid, _ = _PACKET_CACHE
    return packet.simulate(
        arrivals,
        service,
        valid,
        scenario,
        method,
        seed,
        packet.HORIZON,
    )


def run_parallel(worker: Any, tasks: list[Any], workers: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, row in enumerate(executor.map(worker, tasks, chunksize=1), 1):
            rows.append(row)
            if index % max(1, len(tasks) // 10) == 0:
                print(f"progress {index}/{len(tasks)}", flush=True)
    return rows


def mean_ci(
    values: np.ndarray,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, np.nan, np.nan
    radius = float(
        stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    )
    return mean, mean - radius, mean + radius


def summarize(
    runs: pd.DataFrame,
    group_cols: list[str],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(group_cols + ["method"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        key_values = dict(zip(group_cols + ["method"], keys))
        for metric in metrics:
            mean, low, high = mean_ci(group[metric].to_numpy(float))
            rows.append(
                {
                    **key_values,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": group.seed.nunique(),
                }
            )
    return pd.DataFrame(rows)


def paired_tests(
    runs: pd.DataFrame,
    group_cols: list[str],
    baselines: tuple[str, ...],
    metric: str,
) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        target = group[group.method == "episync_egate"][
            ["seed", metric]
        ].rename(columns={metric: "target"})
        family_start = len(rows)
        for baseline in baselines:
            base = group[group.method == baseline][
                ["seed", metric]
            ].rename(columns={metric: "baseline"})
            paired = target.merge(base, on="seed", validate="one_to_one")
            effect = paired.baseline.to_numpy() - paired.target.to_numpy()
            mean, low, high = mean_ci(effect)
            rows.append(
                {
                    **dict(zip(group_cols, keys)),
                    "metric": metric,
                    "baseline": baseline,
                    "paired_seeds": len(effect),
                    "baseline_minus_egate": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_two_sided": float(
                        stats.ttest_rel(paired.baseline, paired.target).pvalue
                    ),
                    "p_egate_lower_one_sided": float(
                        stats.ttest_rel(
                            paired.target,
                            paired.baseline,
                            alternative="less",
                        ).pvalue
                    ),
                }
            )
        family = rows[family_start:]
        adjusted = holm(
            np.asarray(
                [row["p_egate_lower_one_sided"] for row in family],
                dtype=float,
            )
        )
        for row, value in zip(family, adjusted):
            row["holm_p_within_condition"] = float(value)
    return pd.DataFrame(rows)


def controlled_gate_diagnostics(runs: pd.DataFrame) -> pd.DataFrame:
    gate = runs[runs.method == "episync_egate"].copy()
    rows = []
    for (scenario, budget), group in gate.groupby(["scenario", "budget"]):
        alarmed = group.e_gate_alarm_slot >= 0
        valid_delay = group.loc[
            group.e_gate_detection_delay >= 0, "e_gate_detection_delay"
        ]
        rows.append(
            {
                "scenario": scenario,
                "budget": budget,
                "runs": len(group),
                "alarm_rate": float(alarmed.mean()),
                "false_alarm_rate": float(group.e_gate_false_alarm.mean()),
                "median_alarm_slot": float(
                    group.loc[alarmed, "e_gate_alarm_slot"].median()
                )
                if alarmed.any()
                else np.nan,
                "median_detection_delay": float(valid_delay.median())
                if len(valid_delay)
                else np.nan,
                "mean_gate_fraction": float(group.adaptive_gate_fraction.mean()),
                "mean_null_scale_upper": float(
                    group.e_gate_null_scale_upper.mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    control_summary: pd.DataFrame,
    control_tests: pd.DataFrame,
    diagnostics: pd.DataFrame,
    ran_summary: pd.DataFrame,
    ran_tests: pd.DataFrame,
    packet_summary: pd.DataFrame,
    packet_tests: pd.DataFrame,
) -> None:
    control_shift = control_tests[
        (control_tests.scenario == "shift")
        & (control_tests.metric == "decision_regret")
    ]
    real = ran_tests[ran_tests.metric == "decision_regret"]
    queue = packet_tests[packet_tests.metric == "decision_regret"]
    lines = [
        "# Sequential e-gate final validation",
        "",
        "Date: 2026-07-19",
        "",
        "All rows use seed-disjoint final ranges locked in "
        "`research/SEQUENTIAL_GATE_PLAN.md`. Positive paired effects favor "
        "EpiSync-E. No threshold was changed after these seeds were opened.",
        "",
        "## Controlled detector diagnostics",
        "",
        diagnostics.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Controlled decision-regret effects",
        "",
        control_shift.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Real RAN replay effects",
        "",
        real.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Packet-queue decision-regret effects",
        "",
        queue.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Full summaries",
        "",
        "### Controlled",
        "",
        control_summary.to_markdown(index=False, floatfmt=".6f"),
        "",
        "### RAN replay",
        "",
        ran_summary.to_markdown(index=False, floatfmt=".6f"),
        "",
        "### Packet queues",
        "",
        packet_summary.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(1, os.cpu_count() or 1))
    print(f"workers={workers}", flush=True)

    control_tasks = [
        (scenario, budget, seed, method)
        for scenario in ("stationary", "shift")
        for budget in (2, 3, 4)
        for seed in CONTROL_SEEDS
        for method in CONTROL_METHODS
    ]
    print(f"controlled tasks={len(control_tasks)}", flush=True)
    control_runs = pd.DataFrame(
        run_parallel(controlled_worker, control_tasks, workers)
    )
    control_runs.to_csv(OUT / "controlled_runs.csv", index=False)
    control_summary = summarize(
        control_runs,
        ["scenario", "budget"],
        (
            "decision_regret",
            "post_shift_regret",
            "exact_action_agreement",
            "state_mse",
        ),
    )
    control_summary.to_csv(OUT / "controlled_summary.csv", index=False)
    control_tests = paired_tests(
        control_runs,
        ["scenario", "budget"],
        (
            "episync_voi",
            "episync",
            "aif_efe_proxy",
            "round_robin",
            "episync_oracle_gate",
        ),
        "decision_regret",
    )
    control_tests.to_csv(OUT / "controlled_paired_tests.csv", index=False)
    diagnostics = controlled_gate_diagnostics(control_runs)
    diagnostics.to_csv(OUT / "controlled_gate_diagnostics.csv", index=False)

    ran_tasks = [
        (score_name, RAN_BASE_SEEDS[score_name] + seed_index, method)
        for score_name in ran.SCORE_WEIGHTS
        for seed_index in range(20)
        for method in RAN_METHODS
    ]
    print(f"RAN tasks={len(ran_tasks)}", flush=True)
    ran_runs = pd.DataFrame(run_parallel(ran_worker, ran_tasks, workers))
    ran_runs.to_csv(OUT / "ran_runs.csv", index=False)
    ran_summary = summarize(
        ran_runs,
        ["score_definition"],
        ("decision_regret", "exact_action_agreement", "score_mse"),
    )
    ran_summary.to_csv(OUT / "ran_summary.csv", index=False)
    ran_tests = paired_tests(
        ran_runs,
        ["score_definition"],
        ("voi_only", "episync", "efe_proxy", "round_robin"),
        "decision_regret",
    )
    ran_tests.to_csv(OUT / "ran_paired_tests.csv", index=False)

    packet_tasks = [
        (scenario, PACKET_BASE_SEEDS[scenario] + seed_index, method)
        for scenario in packet.SCENARIOS
        for seed_index in range(20)
        for method in PACKET_METHODS
    ]
    print(f"packet tasks={len(packet_tasks)}", flush=True)
    packet_runs = pd.DataFrame(
        run_parallel(packet_worker, packet_tasks, workers)
    )
    packet_runs.to_csv(OUT / "packet_runs.csv", index=False)
    packet_summary = summarize(
        packet_runs,
        ["scenario"],
        (
            "decision_regret",
            "mean_packet_delay_slots",
            "p95_packet_delay_slots",
            "goodput_packets_per_slot",
            "drop_rate",
        ),
    )
    packet_summary.to_csv(OUT / "packet_summary.csv", index=False)
    packet_tests = paired_tests(
        packet_runs,
        ["scenario"],
        ("voi_only", "episync", "efe_proxy", "round_robin"),
        "decision_regret",
    )
    packet_tests.to_csv(OUT / "packet_paired_tests.csv", index=False)

    write_report(
        control_summary,
        control_tests,
        diagnostics,
        ran_summary,
        ran_tests,
        packet_summary,
        packet_tests,
    )
    manifest = {
        "locked_plan": "research/SEQUENTIAL_GATE_PLAN.md",
        "controlled_methods": list(CONTROL_METHODS),
        "ran_methods": list(RAN_METHODS),
        "packet_methods": list(PACKET_METHODS),
        "controlled_seeds": [CONTROL_SEEDS[0], CONTROL_SEEDS[-1]],
        "ran_seed_bases": RAN_BASE_SEEDS,
        "packet_seed_bases": PACKET_BASE_SEEDS,
        "workers": workers,
        "expected_rows": {
            "controlled": len(control_tasks),
            "ran": len(ran_tasks),
            "packet": len(packet_tasks),
        },
        "source_hashes": {
            "gate": sha256(ROOT / "experiments" / "sequential_e_gate.py"),
            "controlled": sha256(ROOT / "experiments" / "pilot_active_sync.py"),
            "ran": sha256(ROOT / "experiments" / "run_ran_trace_replay.py"),
            "packet": sha256(
                ROOT / "experiments" / "run_trace_packet_emulator.py"
            ),
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"wrote final outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()


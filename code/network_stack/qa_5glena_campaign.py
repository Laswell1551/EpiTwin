"""Integrity gates for the generated 5G-LENA campaign artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
EXPECTED = {
    "dev": 1,
    "dev_shift": 1,
    "dev_shift_long": 1,
    "pilot": 5,
    "pilot_v2": 5,
    "joint_dev": 3,
    "joint_dev_v1": 3,
    "joint_pilot": 5,
    "final": 20,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=EXPECTED, default="pilot")
    args = parser.parse_args()
    run_dir = PROJECT / "baseline_runs" / "5glena_closed_loop" / args.phase
    summaries = sorted(run_dir.glob("summary_*.csv"))
    if not summaries:
        raise SystemExit("No generated summaries")
    frame = pd.concat([pd.read_csv(path) for path in summaries], ignore_index=True)
    checks: list[tuple[str, bool, str]] = []

    expected_seeds = EXPECTED[args.phase]
    cell_counts = frame.groupby(["method", "workload", "query_budget"]).seed.nunique()
    checks.append(
        (
            "complete_seed_cells",
            bool((cell_counts == expected_seeds).all()),
            f"min={cell_counts.min()}, max={cell_counts.max()}, expected={expected_seeds}",
        )
    )
    checks.append(
        (
            "packet_count_reconciliation",
            bool((frame.packet_count_reconciled == 1).all()),
            f"failures={int((frame.packet_count_reconciled != 1).sum())}",
        )
    )
    checks.append(
        (
            "flow_loss_accounting",
            bool(
                (
                    frame.flow_lost_packets
                    == frame.flow_tx_packets - frame.flow_rx_packets
                ).all()
            ),
            "loss is allowed under radio shift; checked lost = tx - rx",
        )
    )

    paired = frame.groupby(["workload", "query_budget", "seed"])
    generated_span = paired.generated.agg(lambda values: values.max() - values.min())
    scheduled_span = paired.controller_control_tx_packets.agg(
        lambda values: values.max() - values.min()
    )
    checks.append(
        (
            "method_independent_arrivals",
            bool((generated_span == 0).all()),
            f"violating_pairs={int((generated_span != 0).sum())}",
        )
    )
    checks.append(
        (
            "equal_scheduled_control_budget",
            bool((scheduled_span == 0).all()),
            f"violating_pairs={int((scheduled_span != 0).sum())}",
        )
    )

    oracle = frame[frame.method == "oracle"]
    checks.append(
        (
            "oracle_zero_regret",
            bool(np.allclose(oracle.mean_decision_regret, 0.0, atol=1e-12)),
            f"max={oracle.mean_decision_regret.max():.12g}",
        )
    )
    non_oracle = frame[frame.method != "oracle"]
    checks.append(
        (
            "nonnegative_regret",
            bool((non_oracle.mean_decision_regret >= 0).all()),
            f"min={non_oracle.mean_decision_regret.min():.12g}",
        )
    )

    epoch_failures = 0
    for summary_path in summaries:
        row = pd.read_csv(summary_path).iloc[0]
        stem = summary_path.stem.removeprefix("summary_")
        epoch_path = run_dir / f"epochs_{stem}.csv"
        if not epoch_path.exists() or len(pd.read_csv(epoch_path)) != int(row.epochs):
            epoch_failures += 1
    checks.append(
        (
            "epoch_trace_rows",
            epoch_failures == 0,
            f"failures={epoch_failures}",
        )
    )

    passed = all(status for _, status, _ in checks)
    lines = [f"# 5G-LENA {args.phase} integrity QA", ""]
    for name, status, detail in checks:
        lines.append(f"- {'PASS' if status else 'FAIL'} `{name}`: {detail}")
    lines.extend(
        [
            "",
            f"Overall: **{'PASS' if passed else 'FAIL'}**",
            "",
            "These checks establish campaign integrity, not superiority or SOTA.",
        ]
    )
    (run_dir / "QA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

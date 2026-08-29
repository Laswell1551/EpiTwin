"""Create the evidence-bound EpiSync-E main figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "sequential_gate_validation"
FIGURES = ROOT / "manuscript" / "figures"

MAGENTA = "#CC79A7"
BLUE = "#0072B2"
ORANGE = "#E69F00"
BLACK = "#222222"
GRAY = "#8A8F98"
LIGHT = "#E7E9ED"


def method_mean(
    summary: pd.DataFrame,
    filters: dict[str, object],
    method: str,
) -> float:
    selected = summary[(summary.method == method) & (summary.metric == "decision_regret")]
    for key, value in filters.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise RuntimeError(f"expected one mean for {filters}, {method}; got {len(selected)}")
    return float(selected.iloc[0]["mean"])


def relative_effect_rows(
    tests: pd.DataFrame,
    summary: pd.DataFrame,
    conditions: list[tuple[dict[str, object], str]],
    baselines: tuple[str, ...],
    source: str,
) -> pd.DataFrame:
    rows = []
    for filters, label in conditions:
        selected = tests[tests.metric == "decision_regret"]
        for key, value in filters.items():
            selected = selected[selected[key] == value]
        for baseline in baselines:
            row = selected[selected.baseline == baseline].iloc[0]
            baseline_mean = method_mean(summary, filters, baseline)
            scale = 100.0 / baseline_mean
            rows.append(
                {
                    "source": source,
                    "condition": label,
                    "baseline": baseline,
                    "effect_pct": float(row.baseline_minus_egate) * scale,
                    "ci95_low_pct": float(row.ci95_low) * scale,
                    "ci95_high_pct": float(row.ci95_high) * scale,
                    "baseline_mean": baseline_mean,
                }
            )
    return pd.DataFrame(rows)


def forest(
    ax: plt.Axes,
    frame: pd.DataFrame,
    order: list[tuple[str, str]],
    colors: dict[str, str],
    labels: dict[str, str],
    xlim: tuple[float, float],
) -> None:
    y = np.arange(len(order))[::-1]
    for ypos, (condition, baseline) in zip(y, order):
        row = frame[
            (frame.condition == condition) & (frame.baseline == baseline)
        ].iloc[0]
        value = float(row.effect_pct)
        low = float(row.ci95_low_pct)
        high = float(row.ci95_high_pct)
        ax.errorbar(
            value,
            ypos,
            xerr=np.array([[value - low], [high - value]]),
            fmt="o",
            markersize=4.2,
            markerfacecolor=colors[baseline],
            markeredgecolor="white",
            markeredgewidth=0.55,
            ecolor=colors[baseline],
            elinewidth=1.15,
            capsize=2.2,
            zorder=3,
        )
    ax.axvline(0, color=GRAY, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{condition}  ·  {labels[baseline]}" for condition, baseline in order])
    ax.set_xlim(*xlim)
    ax.grid(axis="x", color=LIGHT, lw=0.6, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Baseline − EpiSync-E regret (%)\npositive favors EpiSync-E")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    diagnostics = pd.read_csv(RESULTS / "controlled_gate_diagnostics.csv")
    control_tests = pd.read_csv(RESULTS / "controlled_paired_tests.csv")
    control_summary = pd.read_csv(RESULTS / "controlled_summary.csv")
    ran_tests = pd.read_csv(RESULTS / "ran_paired_tests.csv")
    ran_summary = pd.read_csv(RESULTS / "ran_summary.csv")
    packet_tests = pd.read_csv(RESULTS / "packet_paired_tests.csv")
    packet_summary = pd.read_csv(RESULTS / "packet_summary.csv")

    controlled = relative_effect_rows(
        control_tests,
        control_summary,
        [({"scenario": "shift", "budget": budget}, f"B{budget}") for budget in (2, 3, 4)],
        ("episync_voi", "episync"),
        "controlled_paired_tests.csv",
    )
    ran_effect = relative_effect_rows(
        ran_tests,
        ran_summary,
        [
            ({"score_definition": "throughput_opportunity"}, "RAN throughput"),
            ({"score_definition": "service_urgency"}, "RAN urgency"),
        ],
        ("voi_only", "round_robin"),
        "ran_paired_tests.csv",
    )
    packet_effect = relative_effect_rows(
        packet_tests,
        packet_summary,
        [
            ({"scenario": "nominal"}, "Queue nominal"),
            ({"scenario": "load_interference_shift"}, "Queue shift"),
        ],
        ("voi_only", "round_robin"),
        "packet_paired_tests.csv",
    )
    source = pd.concat([controlled, ran_effect, packet_effect], ignore_index=True)
    source.to_csv(FIGURES / "fig_sequential_gate_source.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.7,
        }
    )
    fig = plt.figure(figsize=(7.15, 2.65), constrained_layout=False)
    grid = fig.add_gridspec(1, 3, width_ratios=[0.82, 1.18, 1.42], wspace=0.52)

    ax_a = fig.add_subplot(grid[0, 0])
    budgets = np.array([2, 3, 4])
    stationary = diagnostics[diagnostics.scenario == "stationary"].sort_values("budget")
    shifted = diagnostics[diagnostics.scenario == "shift"].sort_values("budget")
    width = 0.34
    ax_a.bar(
        budgets - width / 2,
        stationary.alarm_rate,
        width,
        facecolor="white",
        edgecolor=BLUE,
        linewidth=1.0,
        hatch="///",
        label="stationary",
    )
    ax_a.bar(
        budgets + width / 2,
        shifted.alarm_rate,
        width,
        color=MAGENTA,
        edgecolor=MAGENTA,
        label="shift",
    )
    for x, rate, delay in zip(
        budgets + width / 2,
        shifted.alarm_rate,
        shifted.median_detection_delay,
    ):
        ax_a.text(
            x,
            rate + 0.035,
            f"{int(delay)} slots",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=BLACK,
        )
    for x in budgets - width / 2:
        ax_a.text(
            x,
            0.025,
            "0/20",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=BLUE,
            rotation=90,
        )
    ax_a.set_ylim(0, 1.12)
    ax_a.set_xticks(budgets)
    ax_a.set_xlabel("Telemetry budget")
    ax_a.set_ylabel("Alarm rate")
    ax_a.grid(axis="y", color=LIGHT, lw=0.6)
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.2)
    ax_a.set_title(
        "(a) Calibrated detector\nseparates controlled shift",
        loc="left",
        fontweight="bold",
        fontsize=7.7,
    )

    ax_b = fig.add_subplot(grid[0, 1])
    order_b = [
        ("B2", "episync_voi"),
        ("B2", "episync"),
        ("B3", "episync_voi"),
        ("B3", "episync"),
        ("B4", "episync_voi"),
        ("B4", "episync"),
    ]
    forest(
        ax_b,
        controlled,
        order_b,
        {"episync_voi": BLUE, "episync": ORANGE},
        {"episync_voi": "VoI", "episync": "fixed"},
        (-6.0, 7.2),
    )
    ax_b.set_title(
        "(b) Detection delay\ntrades power for safety",
        loc="left",
        fontweight="bold",
        fontsize=7.7,
    )

    ax_c = fig.add_subplot(grid[0, 2])
    transfer = pd.concat([ran_effect, packet_effect], ignore_index=True)
    order_c = [
        ("RAN throughput", "voi_only"),
        ("RAN throughput", "round_robin"),
        ("RAN urgency", "voi_only"),
        ("RAN urgency", "round_robin"),
        ("Queue nominal", "voi_only"),
        ("Queue nominal", "round_robin"),
        ("Queue shift", "voi_only"),
        ("Queue shift", "round_robin"),
    ]
    forest(
        ax_c,
        transfer,
        order_c,
        {"voi_only": BLUE, "round_robin": BLACK},
        {"voi_only": "pure VoI", "round_robin": "RR"},
        (-62.0, 43.0),
    )
    ax_c.set_title(
        "(c) Mismatch is not\nalways actionable",
        loc="left",
        fontweight="bold",
        fontsize=7.7,
    )

    fig.subplots_adjust(left=0.065, right=0.995, top=0.89, bottom=0.235)
    for suffix in ("pdf", "svg", "png"):
        kwargs = {"dpi": 240} if suffix == "png" else {}
        fig.savefig(
            FIGURES / f"fig_sequential_gate.{suffix}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)
    print(f"wrote figure and source data to {FIGURES}")


if __name__ == "__main__":
    main()

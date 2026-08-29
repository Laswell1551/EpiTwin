"""Publication figure for the CalEpi-R calibration and blind-test audit."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "calibrated_critic"
FIGURES = ROOT / "manuscript" / "figures"
VISUAL = ROOT / "visual-composer"

CAL_COLOR = "#009E73"
EPI_COLOR = "#D55E00"
SHIFT_COLOR = "#0072B2"
NEUTRAL = "#666666"
LIGHT = "#D9D9D9"
DARK = "#222222"


def paired_effects(
    runs: pd.DataFrame, baseline: str, target: str = "calepi_ucb"
) -> pd.DataFrame:
    rows = []
    for scenario, frame in runs.groupby("scenario"):
        a = frame[frame.method == baseline][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "baseline"})
        b = frame[frame.method == target][
            ["seed", "decision_regret"]
        ].rename(columns={"decision_regret": "target"})
        paired = a.merge(b, on="seed", validate="one_to_one")
        delta = paired.baseline - paired.target
        half = stats.t.ppf(0.975, len(delta) - 1) * stats.sem(delta)
        rows.append(
            {
                "scenario": scenario,
                "baseline": baseline,
                "effect": float(delta.mean()),
                "low": float(delta.mean() - half),
                "high": float(delta.mean() + half),
                "n": len(delta),
            }
        )
    return pd.DataFrame(rows)


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.075,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
    )


def main() -> None:
    configure()
    FIGURES.mkdir(parents=True, exist_ok=True)
    validation = pd.read_csv(RESULTS / "critic_validation.csv")
    development = pd.read_csv(RESULTS / "development_runs.csv")
    final = pd.read_csv(RESULTS / "final_runs.csv")
    final_tests = pd.read_csv(RESULTS / "final_paired_tests.csv")

    expected = {
        "stationary": (72_000, 72_019, 20),
        "shift": (75_000, 75_019, 20),
    }
    for scenario, (low, high, count) in expected.items():
        seeds = final[final.scenario == scenario].seed.unique()
        assert len(seeds) == count and seeds.min() == low and seeds.max() == high

    fig = plt.figure(figsize=(7.05, 5.15), constrained_layout=True)
    grid = fig.add_gridspec(
        2, 2, height_ratios=[0.82, 1.18], width_ratios=[0.92, 1.48]
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[:, 1])
    ax_c = fig.add_subplot(grid[1, 0])

    # (a) Calibration gate.
    order = ["ridge", "hist_gbr"]
    shown = validation.set_index("model").loc[order]
    x = np.arange(len(order))
    bars = ax_a.bar(
        x,
        shown.simultaneous_coverage,
        width=0.58,
        color=[CAL_COLOR, "#56B4E9"],
        edgecolor=DARK,
        linewidth=0.55,
    )
    ax_a.axhline(
        0.90, color=DARK, linestyle=(0, (3, 2)), linewidth=1.0, zorder=0
    )
    ax_a.set_ylim(0.82, 0.955)
    ax_a.set_xticks(x, ["Ridge", "HistGBR"])
    ax_a.set_ylabel("Simultaneous coverage")
    ax_a.set_title("Calibration holds, but intervals remain wide", loc="left")
    ax_a.grid(axis="y", color=LIGHT, linewidth=0.6, alpha=0.8)
    for bar, (_, row) in zip(bars, shown.iterrows()):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{bar.get_height():.1%}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            0.833,
            f"mean radius\n{row.mean_radius:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="white",
            fontweight="bold",
        )
    ax_a.text(
        1.02,
        0.90,
        "90% nominal",
        transform=ax_a.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.8,
        color=DARK,
    )
    panel_label(ax_a, "(a)")

    # (b) Blind-test forest plot.
    labels = {
        "episync": "EpiSync",
        "episync_rollout": "EpiSync-R",
        "max_uncertainty": "Max uncertainty",
        "aif_efe_proxy": "EFE proxy",
    }
    baselines = ["episync", "episync_rollout", "max_uncertainty", "aif_efe_proxy"]
    rows = []
    for scenario in ("stationary", "shift"):
        part = final_tests[
            (final_tests.scenario == scenario)
            & (final_tests.baseline.isin(baselines))
        ].copy()
        for baseline in baselines:
            row = part[part.baseline == baseline].iloc[0]
            rows.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "effect": row.baseline_minus_target,
                    "low": row.ci95_low,
                    "high": row.ci95_high,
                }
            )
    forest = pd.DataFrame(rows)
    y_positions = np.array([7.2, 6.2, 5.2, 4.2, 2.7, 1.7, 0.7, -0.3])
    colors = [NEUTRAL] * 4 + [SHIFT_COLOR] * 4
    markers = ["o", "D", "s", "^"] * 2
    ax_b.axvspan(-0.004, 0.004, color="#F2F2F2", zorder=0)
    ax_b.axvline(0.0, color=DARK, linewidth=0.9, zorder=1)
    for y, (_, row), color, marker in zip(
        y_positions, forest.iterrows(), colors, markers
    ):
        ax_b.errorbar(
            row.effect,
            y,
            xerr=[[row.effect - row.low], [row.high - row.effect]],
            fmt=marker,
            color=color,
            markerfacecolor="white" if marker == "D" else color,
            markeredgewidth=1.0,
            markersize=5.0,
            capsize=2.2,
            linewidth=1.25,
            zorder=3,
        )
        ax_b.text(
            0.046,
            y,
            f"{row.effect:+.3f}",
            ha="right",
            va="center",
            fontsize=7.0,
            color=color,
        )
    ax_b.set_yticks(
        y_positions,
        [labels[row.baseline] for _, row in forest.iterrows()],
    )
    ax_b.set_xlim(-0.031, 0.048)
    ax_b.set_ylim(-0.9, 7.8)
    ax_b.set_xlabel("Baseline − CalEpi-UCB regret  (positive favors CalEpi)")
    ax_b.set_title("Blind test rejects a gain over EpiSync", loc="left")
    ax_b.grid(axis="x", color=LIGHT, linewidth=0.6, alpha=0.8)
    ax_b.text(
        -0.030,
        7.58,
        "Stationary · 20 unseen seeds",
        color=NEUTRAL,
        fontsize=7.3,
        fontweight="bold",
    )
    ax_b.text(
        -0.030,
        3.08,
        "Controlled shift · 20 unseen seeds",
        color=SHIFT_COLOR,
        fontsize=7.3,
        fontweight="bold",
    )
    panel_label(ax_b, "(b)")

    # (c) Locked development direction versus blind test.
    dev = paired_effects(development, "episync")
    test = paired_effects(final, "episync")
    stages = [("Development", dev, "o"), ("Blind test", test, "D")]
    scenario_y = {"stationary": 1.0, "shift": 0.0}
    offsets = {"Development": 0.13, "Blind test": -0.13}
    for stage, frame, marker in stages:
        for _, row in frame.iterrows():
            y = scenario_y[row.scenario] + offsets[stage]
            color = EPI_COLOR if stage == "Development" else CAL_COLOR
            ax_c.errorbar(
                row.effect,
                y,
                xerr=[[row.effect - row.low], [row.high - row.effect]],
                fmt=marker,
                color=color,
                markerfacecolor="white" if stage == "Blind test" else color,
                markersize=4.8,
                capsize=2,
                linewidth=1.15,
                label=stage if row.scenario == "stationary" else None,
            )
    ax_c.axvline(0, color=DARK, linewidth=0.85)
    ax_c.set_yticks([1, 0], ["Stationary", "Shift"])
    ax_c.set_xlim(-0.023, 0.028)
    ax_c.set_ylim(-0.55, 1.55)
    ax_c.set_xlabel("EpiSync − CalEpi-UCB regret")
    ax_c.set_title("Development direction does not replicate", loc="left")
    ax_c.grid(axis="x", color=LIGHT, linewidth=0.6, alpha=0.8)
    ax_c.legend(loc="lower right", frameon=False, handletextpad=0.4)
    panel_label(ax_c, "(c)")

    fig.text(
        0.01,
        -0.012,
        "Bars: held-out candidate-set coverage. Points: paired seed effects with 95% t intervals. "
        "All blind-test seeds were opened after the configuration lock.",
        fontsize=6.8,
        color=NEUTRAL,
    )

    stem = FIGURES / "fig_calibrated_critic"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(fig)

    trace = pd.DataFrame(
        [
            {
                "panel": "a",
                "source": str(RESULTS / "critic_validation.csv"),
                "rows": len(validation),
                "claim": "held-out simultaneous coverage and radius",
            },
            {
                "panel": "b",
                "source": str(RESULTS / "final_paired_tests.csv"),
                "rows": len(final_tests),
                "claim": "blind paired effects against locked CalEpi-UCB",
            },
            {
                "panel": "c-development",
                "source": str(RESULTS / "development_runs.csv"),
                "rows": len(development),
                "claim": "locked development effect versus EpiSync",
            },
            {
                "panel": "c-test",
                "source": str(RESULTS / "final_runs.csv"),
                "rows": len(final),
                "claim": "untouched final effect versus EpiSync",
            },
        ]
    )
    trace.to_csv(
        VISUAL / "calibrated-critic-source-data.csv", index=False
    )
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

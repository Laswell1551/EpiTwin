"""Build the TNSM multi-slice SLA/resource-waste atlas and dense table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "tnsm_slice_service_ols"
DEFAULT_OUT = ROOT / "figures" / "tnsm_extension"
SCENARIO = "joint_load_radio_shift"
SLICES = ("embb", "urllc", "mmtc", "voip")
SLICE_TITLE = {
    "embb": "eMBB",
    "urllc": "uRLLC",
    "mmtc": "mMTC",
    "voip": "VoIP-like",
}
ORDER = (
    "full_state_oracle",
    "pclansa_full",
    "reactive_kpi_full",
    "prorl_mpc",
    "ols_exp3",
    "max_uncertainty",
    "round_robin",
    "episync_egate",
    "pclansa_budgeted",
    "voi_only",
    "static_peak",
    "equal_quota",
)
LABEL = {
    "full_state_oracle": "Full-state oracle",
    "pclansa_full": "PCLANSA-full",
    "prorl_mpc": "PRORL-style MPC",
    "ols_exp3": "OLS/EXP3 adapter",
    "max_uncertainty": "Max uncertainty",
    "round_robin": "RR / AoI",
    "episync_egate": "EpiSync-E",
    "pclansa_budgeted": "PCLANSA-budget",
    "reactive_kpi_full": "Reactive KPI-full",
    "static_peak": "Static peak",
    "equal_quota": "Equal quota",
    "voi_only": "Pure VoI",
}
COLOR = {
    "full_state_oracle": "#222222",
    "pclansa_full": "#2A9D8F",
    "reactive_kpi_full": "#8E949C",
    "prorl_mpc": "#B98221",
    "ols_exp3": "#B98221",
    "max_uncertainty": "#7899B0",
    "round_robin": "#4B5058",
    "episync_egate": "#C05A8A",
    "pclansa_budgeted": "#2A9D8F",
    "voi_only": "#1F77B4",
    "static_peak": "#777C83",
    "equal_quota": "#ADB1B6",
}
BUDGETED = {
    "pclansa_budgeted",
    "prorl_mpc",
    "ols_exp3",
    "max_uncertainty",
    "round_robin",
    "episync_egate",
    "voi_only",
}
FIXED_LEVEL = set(ORDER) - BUDGETED
GROUP_SPLITS = (2.5, 4.5, 9.5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_letter(ax: plt.Axes, letter: str) -> None:
    """Place a single panel identifier without repeating row/column titles."""
    ax.text(
        -0.015,
        1.025,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        weight="bold",
        clip_on=False,
    )


def metric_frame(
    summary: pd.DataFrame,
    metric: str,
    budget: int,
) -> pd.DataFrame:
    return summary[
        (summary.scenario == SCENARIO)
        & (summary.budget == budget)
        & (summary.metric == metric)
    ].set_index("method")


def metric_column_scale(
    summary: pd.DataFrame,
    metric_prefix: str,
) -> tuple[float, float, np.ndarray]:
    """Return a shared, unclipped percent scale for a metric column."""
    metrics = {f"{metric_prefix}_{slice_name}" for slice_name in SLICES}
    sub = summary[
        (summary.scenario == SCENARIO)
        & summary.metric.isin(metrics)
        & summary.method.isin(ORDER)
    ]
    assert not sub.empty
    high = 100.0 * float(sub.ci95_high.max())
    low = 100.0 * float(sub.ci95_low.min())
    step = 5.0 if high <= 35.0 else 10.0
    upper = step * np.ceil(high / step)
    if upper - high < 0.15 * step:
        upper += step
    left_pad = max(0.35, 0.015 * upper)
    lower = min(low - 0.05, -left_pad)
    ticks = np.arange(0.0, upper + 0.5 * step, step)
    return float(lower), float(upper), ticks


def interval_point(
    ax: plt.Axes,
    row: pd.Series,
    ypos: float,
    method: str,
    *,
    filled: bool,
    marker: str = "o",
) -> None:
    mean = 100.0 * float(row["mean"])
    low = 100.0 * float(row.ci95_low)
    high = 100.0 * float(row.ci95_high)
    color = COLOR[method]
    ax.errorbar(
        mean,
        ypos,
        xerr=[[mean - low], [high - mean]],
        fmt=marker,
        markersize=4.1 if marker == "o" else 3.8,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markeredgewidth=0.9,
        color=color,
        ecolor=color,
        capsize=1.7,
        capthick=0.75,
        elinewidth=0.8,
        linewidth=0.8,
        zorder=3,
    )


def dot_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    metric: str,
    show_y: bool,
) -> None:
    b1 = metric_frame(summary, metric, 1)
    b2 = metric_frame(summary, metric, 2)
    y = np.arange(len(ORDER))
    for yi, method in zip(y, ORDER):
        if method in BUDGETED:
            y1, y2 = yi - 0.09, yi + 0.09
            mean1 = 100.0 * float(b1.loc[method, "mean"])
            mean2 = 100.0 * float(b2.loc[method, "mean"])
            ax.plot(
                [mean1, mean2],
                [y1, y2],
                color=COLOR[method],
                linewidth=0.65,
                alpha=0.42,
                solid_capstyle="round",
                zorder=1,
            )
            interval_point(ax, b1.loc[method], y1, method, filled=False)
            interval_point(ax, b2.loc[method], y2, method, filled=True)
        else:
            np.testing.assert_allclose(
                b1.loc[method, ["mean", "ci95_low", "ci95_high"]].to_numpy(float),
                b2.loc[method, ["mean", "ci95_low", "ci95_high"]].to_numpy(float),
                rtol=0.0,
                atol=1e-12,
            )
            interval_point(
                ax,
                b2.loc[method],
                yi,
                method,
                filled=True,
                marker="D",
            )
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in ORDER])
    ax.tick_params(axis="y", labelleft=show_y, length=0, pad=3.0)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", color="#E1E3E6", linewidth=0.48)
    ax.axvline(0, color="#A3A8AE", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color("#7D8288")
    ax.spines["bottom"].set_color("#7D8288")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)


def write_table(summary: pd.DataFrame, out: Path) -> None:
    sub = summary[
        (summary.scenario == SCENARIO)
        & (summary.budget == 2)
    ].pivot(index="method", columns="metric", values="mean")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Trace-driven multi-slice service assurance under the joint load/radio shift at telemetry budget 2. Values are means over 20 paired seeds. Full-KPM methods use four reports/slot; static controls use zero. PCLANSA, PRORL, and OLS/EXP3 are objective-level common-task adapters, not native reproductions.}",
        r"\label{tab:tnsm-slice-service}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Method & Reports/slot $\downarrow$ & Regret $\downarrow$ & SLA viol. (\%) $\downarrow$ & Waste (\%) $\downarrow$ & Drop (\%) $\downarrow$ & Alloc. units $\downarrow$ & Actions/slot $\downarrow$ \\",
        r"\midrule",
    ]
    for method in ORDER:
        row = sub.loc[method]
        lines.append(
            f"{LABEL[method]} & {row.telemetry_reports_per_slot:.1f} & "
            f"{row.decision_regret:.2f} & {100*row.sla_violation:.2f} & "
            f"{100*row.resource_waste:.2f} & {100*row.drop_fraction:.2f} & "
            f"{row.mean_allocated_units:.1f} & {row.scaling_actions_per_slot:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out / "table_tnsm_slice_service.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "source_data" / "slice_service"
    source.mkdir(parents=True, exist_ok=True)
    summary_path = args.results / "summary.csv"
    tests_path = args.results / "paired_tests.csv"
    runs_path = args.results / "runs.csv"
    pareto_path = args.results / "pareto.csv"
    summary = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    pareto = pd.read_csv(pareto_path)
    assert len(runs) == 960
    assert runs.groupby(["scenario", "budget", "method"]).seed.nunique().eq(20).all()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.7,
            "xtick.major.size": 2.8,
            "xtick.major.width": 0.7,
            "ytick.major.size": 0.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        4, 2, figsize=(7.16, 7.20),
        sharex="col", sharey=True,
    )
    fig.subplots_adjust(
        left=0.160,
        right=0.985,
        bottom=0.055,
        top=0.895,
        wspace=0.145,
        hspace=0.255,
    )
    sla_low, sla_high, sla_ticks = metric_column_scale(summary, "sla_violation")
    waste_low, waste_high, waste_ticks = metric_column_scale(
        summary, "resource_waste"
    )
    letters = "abcdefgh"
    for row, slice_name in enumerate(SLICES):
        dot_panel(axes[row, 0], summary, f"sla_violation_{slice_name}", show_y=True)
        panel_letter(axes[row, 0], letters[2 * row])
        dot_panel(axes[row, 1], summary, f"resource_waste_{slice_name}", show_y=False)
        panel_letter(axes[row, 1], letters[2 * row + 1])
        for ax in axes[row, :]:
            for split in GROUP_SPLITS:
                ax.axhline(split, color="#C7CBD0", linewidth=0.68, zorder=0)
            ax.tick_params(axis="x", labelbottom=(row == len(SLICES) - 1))

    # A single logical method order is shared by all panels.  Set the direction
    # once because repeatedly inverting shared axes would toggle the order.
    axes[0, 0].set_ylim(len(ORDER) - 0.5, -0.5)
    for row in range(len(SLICES)):
        axes[row, 0].set_xlim(sla_low, sla_high)
        axes[row, 0].set_xticks(sla_ticks)
        axes[row, 1].set_xlim(waste_low, waste_high)
        axes[row, 1].set_xticks(waste_ticks)

    for col, title in enumerate(
        ("SLA violation fraction ↓", "Wasted capacity ↓")
    ):
        box = axes[0, col].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            0.925,
            title,
            ha="center",
            va="center",
            fontsize=8.6,
            weight="semibold",
        )
    for row, slice_name in enumerate(SLICES):
        box = axes[row, 0].get_position()
        fig.text(
            0.014,
            0.5 * (box.y0 + box.y1),
            SLICE_TITLE[slice_name],
            ha="center",
            va="center",
            rotation=90,
            fontsize=7.5,
            weight="semibold",
        )

    handles = [
        mpl.lines.Line2D(
            [], [], color="#4B5058", marker="o", markerfacecolor="white",
            markeredgewidth=0.9, markersize=4.2, linestyle="none", label="Budget 1"
        ),
        mpl.lines.Line2D(
            [], [], color="#4B5058", marker="o", markerfacecolor="#4B5058",
            markeredgewidth=0.9, markersize=4.2, linestyle="none", label="Budget 2"
        ),
        mpl.lines.Line2D(
            [], [], color="#777C83", marker="D", markerfacecolor="#777C83",
            markeredgewidth=0.9, markersize=3.8, linestyle="none", label="Fixed level"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.994),
        ncol=3,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.15,
    )

    stem = args.out / "fig_tnsm_slice_service_atlas"
    pdf_path = stem.with_suffix(".pdf")
    svg_path = stem.with_suffix(".svg")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)

    slice_metrics = summary[
        (summary.scenario == SCENARIO)
        & summary.metric.str.match(
            r"^(sla_violation|resource_waste)_(embb|urllc|mmtc|voip)$"
        )
    ]
    source_paths = {
        "slice_metric_summary.csv": source / "slice_metric_summary.csv",
        "paired_tests.csv": source / "paired_tests.csv",
        "pareto.csv": source / "pareto.csv",
        "shift_seed_runs.csv": source / "shift_seed_runs.csv",
    }
    slice_metrics.to_csv(source_paths["slice_metric_summary.csv"], index=False)
    tests.to_csv(source_paths["paired_tests.csv"], index=False)
    pareto.to_csv(source_paths["pareto.csv"], index=False)
    runs[runs.scenario == SCENARIO].to_csv(
        source_paths["shift_seed_runs.csv"], index=False
    )
    write_table(summary, args.out)
    table_path = args.out / "table_tnsm_slice_service.tex"
    manifest = {
        "figure": stem.name,
        "layout": "4x2; rows=slices, columns=metrics",
        "figure_size_inches": [7.16, 7.20],
        "png_dpi": 600,
        "minimum_font_pt": 6.8,
        "run_rows": len(runs),
        "paired_seeds_per_cell": 20,
        "panels": [
            f"{slice_name}:{metric}"
            for slice_name in SLICES
            for metric in ("sla_violation", "resource_waste")
        ],
        "method_order": list(ORDER),
        "method_groups": {
            "oracle_and_full_information": list(ORDER[:3]),
            "predictive_and_online_control": list(ORDER[3:5]),
            "budgeted_telemetry": list(ORDER[5:10]),
            "static_controls": list(ORDER[10:]),
        },
        "budget_encoding": {
            "budget_1": "open circle",
            "budget_2": "filled circle",
            "fixed_reporting_level": "filled diamond",
            "paired_budget_points": "connected by a thin line",
        },
        "x_limits_percent": {
            "sla_violation": [sla_low, sla_high],
            "resource_waste": [waste_low, waste_high],
        },
        "inputs_sha256": {
            path.name: sha256(path)
            for path in (summary_path, tests_path, runs_path, pareto_path)
        },
        "source_data_sha256": {
            name: sha256(path) for name, path in source_paths.items()
        },
        "outputs_sha256": {
            path.name: sha256(path)
            for path in (pdf_path, svg_path, png_path, table_path)
        },
        "script_sha256": sha256(Path(__file__)),
        "evidence_boundary": "trace-driven counterfactual emulator; not native O-RAN",
        "adapter_boundary": "PCLANSA/PRORL/OLS-EXP3 objective-level adapters; not native reproductions",
    }
    (args.out / "fig_tnsm_slice_service_atlas_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

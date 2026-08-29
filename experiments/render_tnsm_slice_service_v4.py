"""Render the compact Fig. 5 service-assurance atlas for EpiTwin/TNSM.

The script is intentionally self-contained and read-only with respect to the
project root.  It consumes the four frozen CSV files under
``results/tnsm_slice_service_ols`` and writes all figures, deterministic
derived source data, and a provenance manifest under ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


SCENARIO = "joint_load_radio_shift"
FIGURE_STEM = "fig_tnsm_slice_service_atlas"
CANVAS_IN = (7.16, 5.20)
EXPECTED_SEEDS = 20

SLICES = ("embb", "urllc", "mmtc", "voip")
SLICE_LABEL = {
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
    "reactive_kpi_full": "Reactive KPI-full",
    "prorl_mpc": "PRORL-style MPC",
    "ols_exp3": "OLS/EXP3 adapter",
    "max_uncertainty": "Max uncertainty",
    "round_robin": "RR / AoI",
    "episync_egate": "EpiSync-E",
    "pclansa_budgeted": "PCLANSA-budget",
    "voi_only": "Pure VoI",
    "static_peak": "Static peak",
    "equal_quota": "Equal quota",
}

SHORT_LABEL = {
    "prorl_mpc": "PRORL",
    "ols_exp3": "OLS/EXP3",
    "max_uncertainty": "Max unc.",
    "round_robin": "RR/AoI",
    "episync_egate": "EpiSync-E",
    "pclansa_budgeted": "PCLANSA-B",
    "voi_only": "Pure VoI",
}

COLOR = {
    "full_state_oracle": "#222222",
    "pclansa_full": "#2A9D8F",
    "reactive_kpi_full": "#8E949C",
    "prorl_mpc": "#D4A72C",
    "ols_exp3": "#D55E00",
    "max_uncertainty": "#56B4E9",
    "round_robin": "#30343B",
    "episync_egate": "#C05A8A",
    "pclansa_budgeted": "#2A9D8F",
    "voi_only": "#1F77B4",
    "static_peak": "#777C83",
    "equal_quota": "#ADB1B6",
}

BUDGETED = (
    "prorl_mpc",
    "ols_exp3",
    "max_uncertainty",
    "round_robin",
    "episync_egate",
    "pclansa_budgeted",
    "voi_only",
)
FIXED_LEVEL = tuple(method for method in ORDER if method not in BUDGETED)
GROUP_SPLITS = (2.5, 4.5, 9.5)

SLA_COLUMNS = tuple(f"sla_violation_{slice_name}" for slice_name in SLICES)
WASTE_COLUMNS = tuple(f"resource_waste_{slice_name}" for slice_name in SLICES)

# Point offsets are deterministic and tuned only to keep frozen endpoint labels
# legible.  They never alter a plotted data coordinate.
ARROW_LABEL_CONFIG = {
    "prorl_mpc": (6, 3, "left"),
    "ols_exp3": (5, -10, "left"),
    "max_uncertainty": (7, 18, "left"),
    "round_robin": (7, -15, "left"),
    "episync_egate": (-7, 2, "right"),
    "pclansa_budgeted": (7, 11, "left"),
    "voi_only": (5, 7, "left"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="EpiTwin project root containing results/tnsm_slice_service_ols.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for the figure and derived source data.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def t_summary(values: pd.Series | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) != EXPECTED_SEEDS:
        raise ValueError(
            f"Expected {EXPECTED_SEEDS} observations, received shape {array.shape}."
        )
    if not np.isfinite(array).all():
        raise ValueError("Non-finite value encountered in a plotted estimand.")
    n = int(len(array))
    mean = float(np.mean(array))
    if np.all(array == array[0]):
        low = high = mean
    else:
        sem = float(np.std(array, ddof=1) / np.sqrt(n))
        half = float(student_t.ppf(0.975, n - 1) * sem)
        low, high = mean - half, mean + half
    return {"seeds": n, "mean": mean, "ci95_low": low, "ci95_high": high}


def require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def load_inputs(root: Path) -> tuple[dict[str, Path], dict[str, pd.DataFrame]]:
    data_dir = root / "results" / "reference" / "tnsm_slice_service_ols"
    paths = {
        "summary": data_dir / "summary.csv",
        "runs": data_dir / "runs.csv",
        "paired_tests": data_dir / "paired_tests.csv",
        "pareto": data_dir / "pareto.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    return paths, frames


def validate_inputs(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = frames["summary"]
    runs = frames["runs"]
    paired_tests = frames["paired_tests"]
    pareto = frames["pareto"]

    require_columns(
        runs,
        {
            "scenario",
            "budget",
            "method",
            "seed",
            "sla_violation",
            "resource_waste",
            *SLA_COLUMNS,
            *WASTE_COLUMNS,
        },
        "runs.csv",
    )
    require_columns(
        summary,
        {
            "scenario",
            "budget",
            "method",
            "metric",
            "mean",
            "ci95_low",
            "ci95_high",
            "seeds",
        },
        "summary.csv",
    )
    require_columns(
        paired_tests,
        {"scenario", "budget", "baseline", "target", "metric", "paired_seeds"},
        "paired_tests.csv",
    )
    require_columns(
        pareto,
        {
            "scenario",
            "budget",
            "method",
            "decision_regret",
            "resource_waste",
            "pareto_efficient",
        },
        "pareto.csv",
    )

    selected = runs[
        (runs["scenario"] == SCENARIO)
        & runs["method"].isin(ORDER)
        & runs["budget"].isin((1, 2))
    ].copy()
    expected_cells = {(method, budget) for method in ORDER for budget in (1, 2)}
    actual_cells = set(
        selected[["method", "budget"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    if actual_cells != expected_cells:
        raise ValueError(
            f"Unexpected method/budget cells. Missing={expected_cells - actual_cells}; "
            f"extra={actual_cells - expected_cells}"
        )
    seed_counts = selected.groupby(["method", "budget"])["seed"].nunique()
    if not (seed_counts == EXPECTED_SEEDS).all():
        raise ValueError(f"Every cell must have 20 unique seeds:\n{seed_counts}")
    row_counts = selected.groupby(["method", "budget"]).size()
    if not (row_counts == EXPECTED_SEEDS).all():
        raise ValueError(f"Every cell must have exactly 20 rows:\n{row_counts}")

    if paired_tests[paired_tests["scenario"] == SCENARIO].empty:
        raise ValueError("paired_tests.csv contains no joint-load/radio-shift rows.")
    if pareto[pareto["scenario"] == SCENARIO].empty:
        raise ValueError("pareto.csv contains no joint-load/radio-shift rows.")
    return selected


def validate_summary(
    selected: pd.DataFrame,
    summary: pd.DataFrame,
    metrics: tuple[str, ...],
) -> float:
    """Recompute stored summaries and return the largest absolute discrepancy."""
    max_error = 0.0
    summary_index = summary[
        (summary["scenario"] == SCENARIO)
        & summary["method"].isin(ORDER)
        & summary["budget"].isin((1, 2))
        & summary["metric"].isin(metrics)
    ].set_index(["method", "budget", "metric"])
    for (method, budget), cell in selected.groupby(["method", "budget"], sort=False):
        for metric in metrics:
            computed = t_summary(cell[metric])
            key = (method, budget, metric)
            if key not in summary_index.index:
                raise ValueError(f"summary.csv is missing {key}.")
            stored = summary_index.loc[key]
            if isinstance(stored, pd.DataFrame):
                raise ValueError(f"summary.csv contains duplicate rows for {key}.")
            for field in ("mean", "ci95_low", "ci95_high"):
                error = abs(float(stored[field]) - float(computed[field]))
                max_error = max(max_error, error)
            if int(stored["seeds"]) != EXPECTED_SEEDS:
                raise ValueError(f"summary.csv seed count is not 20 for {key}.")
    if max_error > 1e-12:
        raise ValueError(f"Recomputed summary differs from frozen summary by {max_error}.")
    return max_error


def validate_fixed_level_identity(selected: pd.DataFrame) -> None:
    metrics = ("sla_violation", "resource_waste", *SLA_COLUMNS, *WASTE_COLUMNS)
    for method in FIXED_LEVEL:
        b1 = (
            selected[
                (selected["method"] == method) & (selected["budget"] == 1)
            ]
            .sort_values("seed")
            .reset_index(drop=True)
        )
        b2 = (
            selected[
                (selected["method"] == method) & (selected["budget"] == 2)
            ]
            .sort_values("seed")
            .reset_index(drop=True)
        )
        np.testing.assert_array_equal(b1["seed"].to_numpy(), b2["seed"].to_numpy())
        np.testing.assert_allclose(
            b1[list(metrics)].to_numpy(float),
            b2[list(metrics)].to_numpy(float),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"Fixed-level method {method} differs across budget labels.",
        )


def build_heatmap_source(selected: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    b2 = selected[selected["budget"] == 2]
    for method in ORDER:
        cell = b2[b2["method"] == method].sort_values("seed")
        for slice_name, sla_col, waste_col in zip(
            SLICES, SLA_COLUMNS, WASTE_COLUMNS
        ):
            sla = t_summary(cell[sla_col])
            waste = t_summary(cell[waste_col])
            records.append(
                {
                    "scenario": SCENARIO,
                    "budget": 2,
                    "method": method,
                    "method_label": LABEL[method],
                    "slice": slice_name,
                    "slice_label": SLICE_LABEL[slice_name],
                    "seeds": EXPECTED_SEEDS,
                    "sla_mean": sla["mean"],
                    "sla_ci95_low": sla["ci95_low"],
                    "sla_ci95_high": sla["ci95_high"],
                    "waste_mean": waste["mean"],
                    "waste_ci95_low": waste["ci95_low"],
                    "waste_ci95_high": waste["ci95_high"],
                }
            )
    frame = pd.DataFrame.from_records(records)
    if len(frame) != len(ORDER) * len(SLICES):
        raise AssertionError("Heatmap source must contain 48 rows.")
    return frame


def build_budget_arrow_source(selected: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for method in BUDGETED:
        for budget in (1, 2):
            cell = (
                selected[
                    (selected["method"] == method) & (selected["budget"] == budget)
                ]
                .sort_values("seed")
                .reset_index(drop=True)
            )
            worst_slice = cell[list(SLA_COLUMNS)].max(axis=1)
            worst = t_summary(worst_slice)
            waste = t_summary(cell["resource_waste"])
            records.append(
                {
                    "scenario": SCENARIO,
                    "method": method,
                    "method_label": LABEL[method],
                    "budget": budget,
                    "seeds": EXPECTED_SEEDS,
                    "worst_slice_sla_mean": worst["mean"],
                    "worst_slice_sla_ci95_low": worst["ci95_low"],
                    "worst_slice_sla_ci95_high": worst["ci95_high"],
                    "aggregate_waste_mean": waste["mean"],
                    "aggregate_waste_ci95_low": waste["ci95_low"],
                    "aggregate_waste_ci95_high": waste["ci95_high"],
                }
            )
    frame = pd.DataFrame.from_records(records)
    if len(frame) != len(BUDGETED) * 2:
        raise AssertionError("Budget-arrow source must contain 14 rows.")
    return frame


def build_dumbbell_source(selected: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    b2 = selected[selected["budget"] == 2]
    for method in ORDER:
        cell = b2[b2["method"] == method].sort_values("seed")
        aggregate = cell["sla_violation"].reset_index(drop=True)
        worst_slice = cell[list(SLA_COLUMNS)].max(axis=1).reset_index(drop=True)
        gap = worst_slice - aggregate
        agg_stats = t_summary(aggregate)
        worst_stats = t_summary(worst_slice)
        gap_stats = t_summary(gap)
        records.append(
            {
                "scenario": SCENARIO,
                "budget": 2,
                "method": method,
                "method_label": LABEL[method],
                "seeds": EXPECTED_SEEDS,
                "aggregate_sla_mean": agg_stats["mean"],
                "aggregate_sla_ci95_low": agg_stats["ci95_low"],
                "aggregate_sla_ci95_high": agg_stats["ci95_high"],
                "worst_slice_sla_mean": worst_stats["mean"],
                "worst_slice_sla_ci95_low": worst_stats["ci95_low"],
                "worst_slice_sla_ci95_high": worst_stats["ci95_high"],
                "paired_gap_mean": gap_stats["mean"],
                "paired_gap_ci95_low": gap_stats["ci95_low"],
                "paired_gap_ci95_high": gap_stats["ci95_high"],
            }
        )
    frame = pd.DataFrame.from_records(records)
    if len(frame) != len(ORDER):
        raise AssertionError("Dumbbell source must contain 12 rows.")
    return frame


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.8,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#6E7379",
            "axes.linewidth": 0.7,
            "xtick.major.size": 2.3,
            "ytick.major.size": 0.0,
            "xtick.major.width": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.0,
        }
    )


def panel_title(ax: plt.Axes, letter: str, title: str, y: float = 1.05) -> None:
    ax.text(
        -0.015,
        y,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        weight="bold",
        clip_on=False,
    )
    ax.text(
        0.075,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        weight="semibold",
        clip_on=False,
    )


def text_color(facecolor: tuple[float, float, float, float]) -> str:
    r, g, b = facecolor[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if luminance < 0.48 else "#222222"


def heatmap_panel(
    ax: plt.Axes,
    cax: plt.Axes,
    source: pd.DataFrame,
    field: str,
    letter: str,
    title: str,
    *,
    show_y: bool,
) -> None:
    matrix = np.empty((len(ORDER), len(SLICES)), dtype=float)
    indexed = source.set_index(["method", "slice"])
    for row, method in enumerate(ORDER):
        for col, slice_name in enumerate(SLICES):
            matrix[row, col] = 100.0 * float(indexed.loc[(method, slice_name), field])

    upper = float(5.0 * np.ceil(matrix.max() / 5.0))
    norm = Normalize(vmin=0.0, vmax=max(upper, 5.0))
    cmap = mpl.colormaps["cividis"]
    for row, method in enumerate(ORDER):
        for col, _slice_name in enumerate(SLICES):
            value = float(matrix[row, col])
            face = cmap(norm(value))
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1.0,
                    1.0,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=0.62,
                    zorder=1,
                )
            )
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color=text_color(face),
                zorder=3,
            )

    epi_row = ORDER.index("episync_egate")
    ax.add_patch(
        Rectangle(
            (-0.5, epi_row - 0.5),
            len(SLICES),
            1.0,
            facecolor="none",
            edgecolor=COLOR["episync_egate"],
            linewidth=1.25,
            zorder=5,
            clip_on=False,
        )
    )
    for split in GROUP_SPLITS:
        ax.axhline(split, color="#B9BEC4", linewidth=0.65, zorder=4)

    ax.set_xlim(-0.5, len(SLICES) - 0.5)
    ax.set_ylim(len(ORDER) - 0.5, -0.5)
    ax.set_xticks(range(len(SLICES)), [SLICE_LABEL[s] for s in SLICES])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, pad=2.2, length=0)
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER])
    ax.tick_params(axis="y", labelleft=show_y, pad=3.0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_y:
        for tick, method in zip(ax.get_yticklabels(), ORDER):
            if method == "episync_egate":
                tick.set_color(COLOR[method])
                tick.set_weight("semibold")
    panel_title(ax, letter, title, y=1.18)

    # Draw a discretized scientific colour key from vector rectangles.  A
    # conventional Matplotlib continuous colorbar embeds a tiny raster image
    # in PDF/SVG, which violates the all-vector manuscript contract.
    steps = 32
    span = float(norm.vmax - norm.vmin)
    for index in range(steps):
        low = float(norm.vmin + span * index / steps)
        high = float(norm.vmin + span * (index + 1) / steps)
        midpoint = 0.5 * (low + high)
        cax.add_patch(
            Rectangle(
                (low, 0.0),
                high - low,
                1.0,
                facecolor=cmap(norm(midpoint)),
                edgecolor="none",
                linewidth=0.0,
            )
        )
    cax.set_xlim(float(norm.vmin), float(norm.vmax))
    cax.set_ylim(0.0, 1.0)
    cax.set_yticks([])
    cax.set_xticks([0.0, norm.vmax / 2.0, norm.vmax])
    cax.tick_params(axis="x", length=1.7, width=0.55, pad=1.3, labelsize=6.8)
    cax.set_xlabel("Mean across 20 paired seeds (%)", fontsize=6.8, labelpad=1.5)
    for spine in cax.spines.values():
        spine.set_color("#6E7379")
        spine.set_linewidth(0.55)


def percent_error(row: pd.Series, prefix: str) -> tuple[float, np.ndarray]:
    mean = 100.0 * float(row[f"{prefix}_mean"])
    low = 100.0 * float(row[f"{prefix}_ci95_low"])
    high = 100.0 * float(row[f"{prefix}_ci95_high"])
    return mean, np.asarray([[mean - low], [high - mean]], dtype=float)


def budget_arrow_panel(ax: plt.Axes, source: pd.DataFrame) -> None:
    indexed = source.set_index(["method", "budget"])
    all_x_low: list[float] = []
    all_x_high: list[float] = []
    all_y_low: list[float] = []
    all_y_high: list[float] = []

    for method in BUDGETED:
        b1 = indexed.loc[(method, 1)]
        b2 = indexed.loc[(method, 2)]
        x1, xerr1 = percent_error(b1, "aggregate_waste")
        x2, xerr2 = percent_error(b2, "aggregate_waste")
        y1, yerr1 = percent_error(b1, "worst_slice_sla")
        y2, yerr2 = percent_error(b2, "worst_slice_sla")
        color = COLOR[method]
        prominent = method == "episync_egate"

        for x, y, xerr, yerr in (
            (x1, y1, xerr1, yerr1),
            (x2, y2, xerr2, yerr2),
        ):
            ax.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor=color,
                elinewidth=0.62,
                capsize=1.35,
                capthick=0.58,
                alpha=0.35,
                zorder=1,
            )

        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=7.5,
            linewidth=1.55 if prominent else 0.95,
            color=color,
            alpha=0.95 if prominent else 0.78,
            shrinkA=3.5,
            shrinkB=3.5,
            zorder=2,
        )
        ax.add_patch(arrow)
        ax.scatter(
            x1,
            y1,
            s=24 if prominent else 19,
            marker="o",
            facecolor="white",
            edgecolor=color,
            linewidth=1.05,
            zorder=4,
        )
        ax.scatter(
            x2,
            y2,
            s=28 if prominent else 22,
            marker="o",
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
        dx, dy, horizontal_alignment = ARROW_LABEL_CONFIG[method]
        ax.annotate(
            SHORT_LABEL[method],
            xy=(x2, y2),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=horizontal_alignment,
            va="center",
            fontsize=6.8,
            color=color,
            weight="semibold" if prominent else "normal",
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.45,
                "alpha": 0.55,
                "shrinkA": 1.5,
                "shrinkB": 2.0,
            },
            zorder=6,
        )
        all_x_low.extend(
            [
                x1 - float(xerr1[0, 0]),
                x2 - float(xerr2[0, 0]),
            ]
        )
        all_x_high.extend(
            [
                x1 + float(xerr1[1, 0]),
                x2 + float(xerr2[1, 0]),
            ]
        )
        all_y_low.extend(
            [
                y1 - float(yerr1[0, 0]),
                y2 - float(yerr2[0, 0]),
            ]
        )
        all_y_high.extend(
            [
                y1 + float(yerr1[1, 0]),
                y2 + float(yerr2[1, 0]),
            ]
        )

    xmin, xmax = min(all_x_low), max(all_x_high)
    ymin, ymax = min(all_y_low), max(all_y_high)
    xpad = max(2.0, 0.16 * (xmax - xmin))
    ypad = max(2.0, 0.14 * (ymax - ymin))
    ax.set_xlim(max(0.0, xmin - 0.85 * xpad), xmax + xpad)
    ax.set_ylim(max(0.0, ymin - 0.45 * ypad), ymax + ypad)
    ax.set_xlabel("Aggregate wasted capacity (%)  $\\downarrow$")
    ax.set_ylabel("Worst-slice SLA violation (%)  $\\downarrow$")
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(color="#E0E2E5", linewidth=0.48)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#4B5058",
            markersize=4.3,
            label="Budget 1",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="#4B5058",
            markeredgecolor="white",
            markersize=4.6,
            label="Budget 2",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0.15,
    )
    panel_title(
        ax,
        "c",
        "Budget 1→2 service tradeoff",
        y=1.045,
    )


def dumbbell_panel(ax: plt.Axes, source: pd.DataFrame) -> None:
    indexed = source.set_index("method")
    y = np.arange(len(ORDER), dtype=float)
    x_low: list[float] = []
    x_high: list[float] = []

    for yi, method in zip(y, ORDER):
        row = indexed.loc[method]
        aggregate, agg_err = percent_error(row, "aggregate_sla")
        worst, worst_err = percent_error(row, "worst_slice_sla")
        color = COLOR[method]
        prominent = method == "episync_egate"
        ax.plot(
            [aggregate, worst],
            [yi, yi],
            color=color if prominent else "#9A9FA5",
            linewidth=1.35 if prominent else 0.75,
            alpha=0.9 if prominent else 0.72,
            zorder=1,
        )
        ax.errorbar(
            aggregate,
            yi,
            xerr=agg_err,
            fmt="o",
            markersize=4.4 if prominent else 3.7,
            markerfacecolor="white",
            markeredgecolor=color if prominent else "#4B5058",
            markeredgewidth=0.9,
            ecolor=color if prominent else "#858A90",
            elinewidth=0.72,
            capsize=1.35,
            capthick=0.62,
            zorder=3,
        )
        ax.errorbar(
            worst,
            yi,
            xerr=worst_err,
            fmt="D",
            markersize=4.5 if prominent else 3.7,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
            ecolor=color,
            elinewidth=0.72,
            capsize=1.35,
            capthick=0.62,
            zorder=4,
        )
        x_low.extend(
            [
                aggregate - float(agg_err[0, 0]),
                worst - float(worst_err[0, 0]),
            ]
        )
        x_high.extend(
            [
                aggregate + float(agg_err[1, 0]),
                worst + float(worst_err[1, 0]),
            ]
        )

    xmin = min(0.0, min(x_low))
    xmax = max(x_high)
    pad = max(2.5, 0.08 * (xmax - xmin))
    ax.set_xlim(xmin - 0.2, xmax + pad)
    ax.set_ylim(len(ORDER) - 0.5, -0.5)
    epi_y = ORDER.index("episync_egate")
    ax.add_patch(
        Rectangle(
            (ax.get_xlim()[0], epi_y - 0.47),
            ax.get_xlim()[1] - ax.get_xlim()[0],
            0.94,
            facecolor="none",
            edgecolor=COLOR["episync_egate"],
            linewidth=1.0,
            zorder=5,
            clip_on=False,
        )
    )
    for split in GROUP_SPLITS:
        ax.axhline(split, color="#D0D3D6", linewidth=0.60, zorder=0)
    ax.set_yticks(y, [LABEL[m] for m in ORDER])
    ax.tick_params(axis="y", pad=2.5)
    for tick, method in zip(ax.get_yticklabels(), ORDER):
        if method == "episync_egate":
            tick.set_color(COLOR[method])
            tick.set_weight("semibold")
    ax.set_xlabel("SLA violation (%)  $\\downarrow$")
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", color="#E0E2E5", linewidth=0.48)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#4B5058",
            markersize=4.2,
            label="Aggregate SLA",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            markerfacecolor="#4B5058",
            markeredgecolor="white",
            markersize=4.2,
            label="Worst slice",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        ncol=1,
        frameon=False,
        handletextpad=0.35,
        borderaxespad=0.15,
    )
    panel_title(ax, "d", "Aggregate versus worst-slice SLA", y=1.045)


def render_figure(
    heatmap: pd.DataFrame,
    arrows: pd.DataFrame,
    dumbbell: pd.DataFrame,
    out: Path,
) -> list[Path]:
    configure_style()
    fig = plt.figure(figsize=CANVAS_IN)
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.06, 0.94),
        height_ratios=(1.08, 0.92),
        left=0.174,
        right=0.988,
        bottom=0.095,
        top=0.895,
        wspace=0.315,
        hspace=0.43,
    )
    top_left = outer[0, 0].subgridspec(
        2, 1, height_ratios=(0.90, 0.10), hspace=0.26
    )
    top_right = outer[0, 1].subgridspec(
        2, 1, height_ratios=(0.90, 0.10), hspace=0.26
    )
    ax_a = fig.add_subplot(top_left[0])
    cax_a = fig.add_subplot(top_left[1])
    ax_b = fig.add_subplot(top_right[0], sharey=ax_a)
    cax_b = fig.add_subplot(top_right[1])
    # Keep the rightmost colour-key tick label inside the fixed 7.16-inch canvas.
    # This changes only the colour-key geometry; limits, ticks, and data are unchanged.
    cbar_pos = cax_b.get_position()
    cax_b.set_position(
        [cbar_pos.x0, cbar_pos.y0, cbar_pos.width - 0.008, cbar_pos.height]
    )
    ax_c = fig.add_subplot(outer[1, 0])
    ax_d = fig.add_subplot(outer[1, 1])

    heatmap_panel(
        ax_a,
        cax_a,
        heatmap,
        "sla_mean",
        "a",
        "Budget 2 per-slice SLA violation",
        show_y=True,
    )
    heatmap_panel(
        ax_b,
        cax_b,
        heatmap,
        "waste_mean",
        "b",
        "Budget 2 per-slice resource waste",
        show_y=False,
    )
    budget_arrow_panel(ax_c, arrows)
    dumbbell_panel(ax_d, dumbbell)


    paths = [
        out / f"{FIGURE_STEM}.pdf",
        out / f"{FIGURE_STEM}.svg",
        out / f"{FIGURE_STEM}.png",
    ]
    fig.savefig(paths[0])
    fig.savefig(paths[1])
    fig.savefig(paths[2], dpi=600)
    plt.close(fig)
    return paths


def write_sources(
    source_dir: Path,
    heatmap: pd.DataFrame,
    arrows: pd.DataFrame,
    dumbbell: pd.DataFrame,
) -> dict[str, Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "budget2_slice_heatmap": source_dir / "fig5_v4_budget2_slice_heatmap.csv",
        "budget_arrows": source_dir / "fig5_v4_budget_arrows.csv",
        "aggregate_worst": source_dir / "fig5_v4_aggregate_worst_sla.csv",
    }
    heatmap.to_csv(paths["budget2_slice_heatmap"], index=False, float_format="%.17g")
    arrows.to_csv(paths["budget_arrows"], index=False, float_format="%.17g")
    dumbbell.to_csv(paths["aggregate_worst"], index=False, float_format="%.17g")
    return paths


def write_manifest(
    root: Path,
    out: Path,
    input_paths: dict[str, Path],
    frames: dict[str, pd.DataFrame],
    source_paths: dict[str, Path],
    figure_paths: list[Path],
    summary_max_error: float,
) -> Path:
    generator = Path(__file__).resolve()
    manifest = {
        "schema_version": "1.0",
        "artifact": FIGURE_STEM,
        "generator": {
            "name": generator.name,
            "sha256": sha256(generator),
        },
        "canvas_inches": {"width": CANVAS_IN[0], "height": CANVAS_IN[1]},
        "scenario": SCENARIO,
        "input_files": [
            {
                "path": input_paths[name].relative_to(root).as_posix(),
                "sha256": sha256(input_paths[name]),
                "rows": int(len(frames[name])),
            }
            for name in ("summary", "runs", "paired_tests", "pareto")
        ],
        "derived_source_files": [
            {
                "path": path.relative_to(out).as_posix(),
                "sha256": sha256(path),
                "rows": int(len(pd.read_csv(path))),
            }
            for path in source_paths.values()
        ],
        "output_files": [
            {
                "path": path.relative_to(out).as_posix(),
                "sha256": sha256(path),
            }
            for path in figure_paths
        ],
        "estimands": {
            "heatmaps": (
                "For each method, slice, and Budget-2 cell: arithmetic mean of "
                "the stored per-seed slice metric over 20 seeds."
            ),
            "worst_slice_sla": (
                "For each seed: maximum of the four stored slice-level SLA "
                "violation fractions; then mean and Student-t 95% CI over seeds."
            ),
            "aggregate_waste": (
                "Mean and Student-t 95% CI of the stored aggregate "
                "resource_waste field over the same 20 seeds."
            ),
            "aggregate_vs_worst_gap": (
                "Per seed worst_slice_sla minus stored aggregate sla_violation; "
                "then paired mean and Student-t 95% CI over 20 seeds."
            ),
        },
        "visual_contract": {
            "panel_a": "Budget-2 12x4 exact-value per-slice SLA heatmap.",
            "panel_b": "Budget-2 12x4 exact-value per-slice waste heatmap.",
            "panel_c": "Budgeted-method Budget-1 to Budget-2 paired-mean arrows.",
            "panel_d": "Budget-2 aggregate-versus-worst-slice SLA dumbbells.",
            "fixed_level_methods": list(FIXED_LEVEL),
            "proposed_method": "episync_egate",
            "minimum_declared_font_pt": 6.8,
        },
        "validations": {
            "all_method_budget_cells_have_20_unique_seeds": True,
            "fixed_level_methods_bitwise_numeric_identity_across_budgets": True,
            "recomputed_summary_max_absolute_error": summary_max_error,
            "no_values_inferred_from_images": True,
        },
    }
    path = source_paths["budget2_slice_heatmap"].parent / "fig5_v4_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    input_paths, frames = load_inputs(root)
    selected = validate_inputs(frames)
    used_metrics = (
        "sla_violation",
        "resource_waste",
        *SLA_COLUMNS,
        *WASTE_COLUMNS,
    )
    summary_max_error = validate_summary(
        selected,
        frames["summary"],
        used_metrics,
    )
    validate_fixed_level_identity(selected)

    heatmap = build_heatmap_source(selected)
    arrows = build_budget_arrow_source(selected)
    dumbbell = build_dumbbell_source(selected)
    source_paths = write_sources(
        out / "source_data" / "slice_service_v4",
        heatmap,
        arrows,
        dumbbell,
    )
    figure_paths = render_figure(heatmap, arrows, dumbbell, out)
    manifest_path = write_manifest(
        root,
        out,
        input_paths,
        frames,
        source_paths,
        figure_paths,
        summary_max_error,
    )

    payload = {
        "status": "pass",
        "figure_paths": [str(path) for path in figure_paths],
        "source_paths": [str(path) for path in source_paths.values()],
        "manifest_path": str(manifest_path),
        "heatmap_rows": len(heatmap),
        "arrow_rows": len(arrows),
        "dumbbell_rows": len(dumbbell),
        "summary_max_abs_error": summary_max_error,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

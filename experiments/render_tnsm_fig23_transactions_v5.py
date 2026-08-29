#!/usr/bin/env python3
"""Render Transactions-style Fig. 2 and Fig. 3 plus moved diagnostics.

The renderer is deliberately read-only with respect to the frozen experiment
directories.  It reads the existing CSV campaigns, validates their expected
shape, and writes only into the requested preview directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PROPOSED = "#1F4E79"
BASELINE_DARK = "#4F555B"
BASELINE = "#777D83"
BASELINE_LIGHT = "#A9ADB2"
NEGATIVE = "#D55E00"
GRID = "#DDE0E3"
INK = "#25282C"
PALE = "#F4F5F6"
WHITE = "#FFFFFF"

MAIN_SIZE = (7.16, 3.15)
FIG2_SUPP_SIZE = (7.16, 5.45)
FIG3_SUPP_SIZE = (7.16, 5.05)
PNG_DPI = 600
MIN_FONT_PT = 7.2


FIG2_LABEL = {
    "round_robin": "RR / AoI",
    "max_twin_deviation": "Twin deviation",
    "information_gain": "Information gain",
    "max_uncertainty": "Uncertainty",
    "episync_voi": "Pure VoI",
    "go_ra_marginal": "GO-RA",
    "aif_efe_proxy": "EFE proxy",
    "periodic_refresh": "Periodic refresh",
    "episync_adaptive": "One-step trigger",
    "qkl_gate": "QKL gate",
    "decision_flip": "Decision flip",
    "sac_common_task": "SAC adapter",
    "episync_egate": "EpiSync-E",
}

FIG2_FOREST_ORDER = (
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "episync_voi",
    "go_ra_marginal",
    "aif_efe_proxy",
    "periodic_refresh",
    "episync_adaptive",
    "qkl_gate",
    "decision_flip",
    "sac_common_task",
)

FIG2_CURVES = (
    "round_robin",
    "max_uncertainty",
    "episync_voi",
    "go_ra_marginal",
    "episync_egate",
)

FIG2_CURVE_STYLE = {
    "round_robin": (BASELINE_DARK, "-", 1.15),
    "max_uncertainty": (BASELINE, (0, (4, 2)), 1.05),
    "episync_voi": (BASELINE_DARK, (0, (5, 2, 1.2, 2)), 1.15),
    "go_ra_marginal": (BASELINE_LIGHT, (0, (1.2, 1.8)), 1.15),
    "episync_egate": (PROPOSED, "-", 1.85),
}

OBJ_LABEL = {
    "episync_gaussian": "EpiSync",
    "exact_discrete_voi": "Exact VoI",
    "pragmatic_pull_2step": "Pragmatic pull",
    "got_local_proxy": "Local GoT",
    "goe_proxy": "GoE",
    "uoi_proxy": "UoI",
    "aoii": "AoII",
    "aoi": "AoI",
    "random": "Random",
}

OBJ_FOREST_ORDER = (
    "exact_discrete_voi",
    "pragmatic_pull_2step",
    "got_local_proxy",
    "goe_proxy",
    "uoi_proxy",
    "aoii",
    "aoi",
    "random",
)

OBJ_MATRIX_ORDER = (
    "pragmatic_pull_2step",
    "got_local_proxy",
    "goe_proxy",
    "uoi_proxy",
    "aoii",
    "aoi",
    "random",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.8,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.7,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
        }
    )


def panel_title(ax: plt.Axes, letter: str, title: str, x: float = -0.13) -> None:
    ax.text(
        x,
        1.045,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.set_title(title, loc="left", pad=5.0, fontsize=8.7, fontweight="semibold")


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", colors=INK, pad=2.0)


def effect_color(value: float) -> str:
    return PROPOSED if value >= 0 else NEGATIVE


def draw_effect(
    ax: plt.Axes,
    value: float,
    low: float,
    high: float,
    y: float,
    *,
    offset: float = 0.0,
    marker_size: float = 4.8,
) -> None:
    color = effect_color(value)
    crosses = low <= 0 <= high
    ax.errorbar(
        value,
        y + offset,
        xerr=[[value - low], [high - value]],
        fmt="o",
        markersize=marker_size,
        markerfacecolor=WHITE if crosses else color,
        markeredgecolor=color,
        markeredgewidth=0.95,
        ecolor=BASELINE,
        elinewidth=0.85,
        capsize=2.0,
        capthick=0.75,
        zorder=4,
    )


def add_break_marks(left: plt.Axes, right: plt.Axes) -> None:
    left.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", left=False, labelleft=False)
    d = 0.012
    kwargs = dict(color=BASELINE_DARK, clip_on=False, linewidth=0.75)
    left.plot((1 - d, 1 + d), (-d, +d), transform=left.transAxes, **kwargs)
    right.plot((-d, +d), (-d, +d), transform=right.transAxes, **kwargs)


def validate_text_floor(fig: plt.Figure, name: str) -> float:
    fig.canvas.draw()
    sizes = [
        float(text.get_fontsize())
        for text in fig.findobj(match=mpl.text.Text)
        if text.get_visible() and text.get_text().strip()
    ]
    minimum = min(sizes) if sizes else float("inf")
    if minimum + 1e-9 < MIN_FONT_PT:
        raise AssertionError(f"{name}: text floor {minimum:.2f} pt < {MIN_FONT_PT:.2f} pt")
    return minimum


def save_bundle(fig: plt.Figure, stem: Path) -> tuple[dict[str, Path], float]:
    minimum = validate_text_floor(fig, stem.name)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": stem.with_suffix(".pdf"),
        "svg": stem.with_suffix(".svg"),
        "png": stem.with_suffix(".png"),
    }
    fig.savefig(paths["pdf"], bbox_inches=None)
    fig.savefig(paths["svg"], bbox_inches=None)
    fig.savefig(paths["png"], dpi=PNG_DPI, bbox_inches=None)
    plt.close(fig)
    return paths, minimum


def load_data(root: Path) -> dict[str, object]:
    paths = {
        "fig2_summary": root / "results" / "reference" / "recent_main_baselines" / "combined_summary.csv",
        "fig2_tests": root / "results" / "reference" / "recent_main_baselines" / "combined_paired_tests.csv",
        "fig2_runs": root / "results" / "reference" / "recent_main_baselines" / "combined_runs.csv",
        "fig2_base_summary": root / "results" / "reference" / "tnsm_management_baselines" / "summary.csv",
        "fig3_summary": root / "results" / "reference" / "top_venue_objective_benchmark" / "summary.csv",
        "fig3_tests": root / "results" / "reference" / "top_venue_objective_benchmark" / "paired_tests.csv",
        "fig3_runs": root / "results" / "reference" / "top_venue_objective_benchmark" / "runs.csv",
        "recent_tests": root / "results" / "reference" / "recent_sync_baselines" / "paired_tests.csv",
        "recent_runs": root / "results" / "reference" / "recent_sync_baselines" / "runs.csv",
    }
    for path in paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    frames = {name: pd.read_csv(path) for name, path in paths.items()}

    if len(frames["fig2_runs"]) != 1560:
        raise AssertionError("Fig. 2 requires 1,560 frozen runs.")
    if frames["fig2_runs"].seed.nunique() != 20:
        raise AssertionError("Fig. 2 requires 20 paired seeds per cell.")
    if len(frames["fig2_tests"]) != 144:
        raise AssertionError("Fig. 2 requires the 144-test stored family.")
    if len(frames["fig3_runs"]) != 1080:
        raise AssertionError("Fig. 3 requires 1,080 frozen objective runs.")
    seeds = frames["fig3_runs"].groupby(["scenario", "budget", "method"]).seed.nunique()
    if not seeds.eq(20).all():
        raise AssertionError("Fig. 3 objective cells must contain 20 paired seeds.")
    if len(frames["recent_runs"]) != 480:
        raise AssertionError("Recent-sync supplement requires 480 frozen runs.")
    return {"paths": paths, **frames}


def render_fig2(data: dict[str, object], out: Path) -> tuple[dict[str, Path], float, pd.DataFrame, pd.DataFrame]:
    summary = data["fig2_summary"]
    tests = data["fig2_tests"]
    regret = summary[(summary.scenario == "shift") & (summary.metric == "decision_regret")].copy()
    focal = tests[
        (tests.scenario == "shift")
        & (tests.budget == 3)
        & (tests.metric == "decision_regret")
    ].set_index("baseline").loc[list(FIG2_FOREST_ORDER)].reset_index()
    if len(focal) != 12:
        raise AssertionError("Fig. 2(b) must retain all 12 baseline effects.")

    fig = plt.figure(figsize=MAIN_SIZE)
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.02, 1.18),
        left=0.088,
        right=0.988,
        bottom=0.205,
        top=0.790,
        wspace=0.40,
    )
    ax_a = fig.add_subplot(outer[0])
    for method in FIG2_CURVES:
        rows = regret[regret.method.eq(method)].sort_values("budget")
        if len(rows) != 3:
            raise AssertionError(f"Missing shifted curve for {method}.")
        color, linestyle, linewidth = FIG2_CURVE_STYLE[method]
        x = rows.budget.to_numpy(float)
        y = rows["mean"].to_numpy(float)
        low = rows.ci95_low.to_numpy(float)
        high = rows.ci95_high.to_numpy(float)
        proposed = method == "episync_egate"
        ax_a.fill_between(x, low, high, color=color, alpha=0.11 if proposed else 0.045, linewidth=0)
        ax_a.plot(
            x,
            y,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            marker="o",
            markersize=5.0 if proposed else 4.0,
            markerfacecolor=color if proposed else WHITE,
            markeredgecolor=color,
            markeredgewidth=0.85,
            label=FIG2_LABEL[method],
            zorder=5 if proposed else 3,
        )
    ax_a.set_xticks((2, 3, 4))
    ax_a.set_xlabel("Telemetry budget (bundles/slot)")
    ax_a.set_ylabel(r"Decision regret ($\downarrow$)")
    ax_a.set_ylim(0.88, 1.79)
    style_axis(ax_a, "y")
    panel_title(ax_a, "a", "Management after model shift", x=-0.16)
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.15),
        ncol=3,
        frameon=False,
        handlelength=1.55,
        handletextpad=0.35,
        columnspacing=0.75,
        borderaxespad=0,
    )

    broken = outer[1].subgridspec(1, 2, width_ratios=(4.15, 1.0), wspace=0.055)
    ax_b1 = fig.add_subplot(broken[0])
    ax_b2 = fig.add_subplot(broken[1], sharey=ax_b1)
    y = np.arange(len(focal), dtype=float)
    for yi, row in zip(y, focal.itertuples(index=False)):
        for axis in (ax_b1, ax_b2):
            draw_effect(
                axis,
                float(row.baseline_minus_target),
                float(row.ci95_low),
                float(row.ci95_high),
                yi,
            )
    ax_b1.axvline(0, color=PROPOSED, linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
    ax_b1.set_xlim(-0.060, 0.315)
    ax_b2.set_xlim(0.700, 0.890)
    ax_b1.set_xticks((-0.05, 0.00, 0.10, 0.20))
    ax_b2.set_xticks((0.80, 0.90))
    labels = [FIG2_LABEL[m] for m in FIG2_FOREST_ORDER]
    ax_b1.set_yticks(y, labels)
    ax_b1.set_ylim(len(y) - 0.5, -0.5)
    for boundary in (3.5, 6.5):
        ax_b1.axhline(boundary, color=GRID, linewidth=0.7)
        ax_b2.axhline(boundary, color=GRID, linewidth=0.7)
    for axis in (ax_b1, ax_b2):
        style_axis(axis, "x")
        axis.tick_params(axis="y", length=0)
    add_break_marks(ax_b1, ax_b2)
    panel_title(ax_b1, "b", r"Full baseline family at shift, $B=3$", x=-0.38)
    for tick, row in zip(ax_b1.get_yticklabels(), focal.itertuples(index=False)):
        if float(row.p_holm_all) < 0.05:
            tick.set_fontweight("semibold")
    panel_left = ax_b1.get_position().x0
    panel_right = ax_b2.get_position().x1
    panel_center = 0.5 * (panel_left + panel_right)
    fig.text(panel_center, 0.070, r"Baseline $-$ EpiSync-E regret", ha="center", va="center", fontsize=8.0)
    fig.text(
        panel_center,
        0.126,
        r"$\leftarrow$ favours baseline   |   favours EpiSync-E $\rightarrow$",
        ha="center",
        va="center",
        fontsize=7.2,
        color=BASELINE,
    )
    fig.text(
        panel_right,
        0.965,
        "Open = CI crosses 0; bold = Holm p < 0.05",
        ha="right",
        va="top",
        fontsize=7.2,
        color=BASELINE,
    )
    return (*save_bundle(fig, out / "fig_tnsm_management_baselines"), regret, focal)


def render_fig3(data: dict[str, object], out: Path) -> tuple[dict[str, Path], float, pd.DataFrame, pd.DataFrame]:
    summary = data["fig3_summary"]
    paired = data["fig3_tests"]
    focal = paired[(paired.scenario == "shift") & (paired.budget == 3)].set_index("baseline")
    focal = focal.loc[list(OBJ_FOREST_ORDER)].reset_index()
    if len(focal) != 8:
        raise AssertionError("Fig. 3(a) must retain all eight objective baselines.")

    rank_source = summary[(summary.scenario == "shift") & (summary.budget == 3)].copy()
    rank = rank_source.set_index("method")[["belief_brier", "decision_regret"]].copy()
    rank["fidelity_rank"] = rank.belief_brier.rank(method="min")
    rank["management_rank"] = rank.decision_regret.rank(method="min")
    rank = rank.sort_values("fidelity_rank")
    if len(rank) != 9:
        raise AssertionError("Fig. 3(b) must retain all nine objective methods.")

    fig = plt.figure(figsize=MAIN_SIZE)
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.06, 0.94),
        left=0.110,
        right=0.985,
        bottom=0.195,
        top=0.850,
        wspace=0.39,
    )
    ax_a = fig.add_subplot(grid[0])
    y = np.arange(len(focal), dtype=float)
    for yi, row in zip(y, focal.itertuples(index=False)):
        draw_effect(
            ax_a,
            float(row.baseline_minus_episync),
            float(row.ci_low),
            float(row.ci_high),
            yi,
        )
    ax_a.axvline(0, color=PROPOSED, linewidth=0.9, linestyle=(0, (3, 2)))
    ax_a.set_yticks(y, [OBJ_LABEL[m] for m in OBJ_FOREST_ORDER])
    ax_a.set_ylim(len(y) - 0.5, -0.5)
    ax_a.set_xlim(-0.035, 0.555)
    ax_a.set_xlabel(
        "Baseline $-$ EpiSync regret\npositive favours EpiSync",
        linespacing=1.18,
    )
    style_axis(ax_a, "x")
    ax_a.tick_params(axis="y", length=0)
    panel_title(ax_a, "a", r"Objective effects at shift, $B=3$", x=-0.24)
    for tick, row in zip(ax_a.get_yticklabels(), focal.itertuples(index=False)):
        if float(row.holm_p) < 0.05:
            tick.set_fontweight("semibold")

    ax_b = fig.add_subplot(grid[1])
    y = np.arange(len(rank), dtype=float)
    for yi, (method, row) in enumerate(rank.iterrows()):
        proposed = method == "episync_gaussian"
        color = PROPOSED if proposed else (BASELINE_DARK if method in {"exact_discrete_voi", "pragmatic_pull_2step"} else BASELINE_LIGHT)
        ax_b.plot(
            [row.fidelity_rank, row.management_rank],
            [yi, yi],
            color=color,
            linewidth=1.55 if proposed else 0.85,
            zorder=1,
        )
        ax_b.scatter(
            row.fidelity_rank,
            yi,
            marker="o",
            s=25 if proposed else 20,
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )
        ax_b.scatter(
            row.management_rank,
            yi,
            marker="o",
            s=25 if proposed else 20,
            facecolor=color,
            edgecolor=WHITE,
            linewidth=0.45,
            zorder=4,
        )
    ax_b.set_yticks(y, [OBJ_LABEL[m] for m in rank.index])
    ax_b.set_ylim(len(y) - 0.5, -0.5)
    ax_b.set_xlim(0.5, 9.5)
    ax_b.set_xticks((1, 3, 5, 7, 9))
    ax_b.set_xlabel("Rank (1 = best)")
    style_axis(ax_b, "x")
    ax_b.tick_params(axis="y", length=0)
    panel_title(ax_b, "b", "Fidelity and management ranks diverge", x=-0.24)
    ax_b.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=WHITE, markeredgecolor=BASELINE_DARK, label="Fidelity rank"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=BASELINE_DARK, markeredgecolor=WHITE, label="Regret rank"),
        ],
        loc="lower right",
        frameon=False,
        ncol=1,
        handletextpad=0.35,
        borderaxespad=0.15,
    )
    fig.text(
        0.985,
        0.965,
        "Orange = negative mean; open = CI crosses 0.",
        ha="right",
        va="top",
        fontsize=7.2,
        color=BASELINE,
    )
    return (*save_bundle(fig, out / "fig_tnsm_objective_baselines"), focal, rank.reset_index(names="method"))


def effect_matrix(
    ax: plt.Axes,
    frame: pd.DataFrame,
    row_order: Iterable[str],
    row_labels: dict[str, str],
    value_col: str,
    low_col: str,
    high_col: str,
    holm_col: str,
    *,
    scenarios: tuple[str, str],
    budgets: tuple[int, ...],
    target_name: str,
) -> None:
    rows = list(row_order)
    columns = [(scenario, budget) for scenario in scenarios for budget in budgets]
    matrix = np.zeros((len(rows), len(columns)))
    crosses = np.zeros_like(matrix, dtype=bool)
    holm = np.zeros_like(matrix, dtype=bool)
    for i, method in enumerate(rows):
        for j, (scenario, budget) in enumerate(columns):
            selected = frame[
                frame.baseline.eq(method)
                & frame.scenario.eq(scenario)
                & frame.budget.eq(budget)
            ]
            if len(selected) != 1:
                raise AssertionError(f"Missing matrix cell: {method}, {scenario}, {budget}")
            row = selected.iloc[0]
            matrix[i, j] = float(row[value_col])
            crosses[i, j] = float(row[low_col]) <= 0 <= float(row[high_col])
            holm[i, j] = float(row[holm_col]) < 0.05
    limit = float(np.max(np.abs(matrix)))
    norm = SymLogNorm(linthresh=0.035, linscale=0.8, vmin=-limit, vmax=limit, base=10)
    cmap = LinearSegmentedColormap.from_list("transactions_effect", [NEGATIVE, "#F8F8F8", PROPOSED])
    mesh = ax.pcolormesh(
        np.arange(matrix.shape[1] + 1),
        np.arange(matrix.shape[0] + 1),
        matrix,
        cmap=cmap,
        norm=norm,
        edgecolors=WHITE,
        linewidth=0.75,
        shading="flat",
        rasterized=False,
    )
    ax.set_xlim(0, matrix.shape[1])
    ax.set_ylim(matrix.shape[0], 0)
    ax.set_xticks(
        np.arange(len(columns)) + 0.5,
        [f"{'S' if scenario.startswith('station') else 'D'}{budget}" for scenario, budget in columns],
    )
    ax.set_yticks(np.arange(len(rows)) + 0.5, [row_labels[m] for m in rows])
    ax.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rgba = cmap(norm(matrix[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            color = WHITE if luminance < 0.46 else INK
            value = matrix[i, j]
            label = f"{value:+.1f}" if abs(value) >= 1 else f"{value:+.2f}"
            ax.text(
                j + 0.5,
                i + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                color=color,
                fontweight="semibold" if holm[i, j] else "normal",
            )
            if crosses[i, j]:
                ax.plot(j + 0.85, i + 0.18, marker="o", markersize=2.8, markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.65)


def render_fig2_supp(data: dict[str, object], out: Path) -> tuple[dict[str, Path], float]:
    tests = data["fig2_tests"]
    summary = data["fig2_summary"]
    base_summary = data["fig2_base_summary"]
    fig = plt.figure(figsize=FIG2_SUPP_SIZE)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.15, 0.85),
        width_ratios=(0.88, 1.12),
        left=0.115,
        right=0.985,
        bottom=0.095,
        top=0.940,
        hspace=0.48,
        wspace=0.42,
    )
    ax_a = fig.add_subplot(grid[0, :])
    effects = tests[tests.metric.eq("decision_regret")].copy()
    effect_matrix(
        ax_a,
        effects,
        FIG2_FOREST_ORDER,
        FIG2_LABEL,
        "baseline_minus_target",
        "ci95_low",
        "ci95_high",
        "p_holm_all",
        scenarios=("stationary", "shift"),
        budgets=(2, 3, 4),
        target_name="EpiSync-E",
    )
    panel_title(ax_a, "a", "Full six-cell baseline-effect matrix", x=-0.10)
    ax_a.text(1.0, 1.055, "orange<0 | blue>0 | ring=CI0 | bold=Holm", transform=ax_a.transAxes, fontsize=7.2, color=BASELINE, ha="right", va="bottom")

    ax_b = fig.add_subplot(grid[1, 0])
    response = base_summary[
        base_summary.metric.eq("adaptive_gate_fraction")
        & base_summary.scenario.eq("shift")
        & base_summary.method.isin(("periodic_refresh", "episync_adaptive", "episync_egate"))
    ].copy()
    response_style = {
        "periodic_refresh": (BASELINE_DARK, (0, (4, 2))),
        "episync_adaptive": (BASELINE_LIGHT, (0, (1.2, 1.8))),
        "episync_egate": (PROPOSED, "-"),
    }
    for method in ("periodic_refresh", "episync_adaptive", "episync_egate"):
        rows = response[response.method.eq(method)].sort_values("budget")
        color, linestyle = response_style[method]
        ax_b.plot(
            rows.budget,
            100 * rows["mean"],
            color=color,
            linestyle=linestyle,
            marker="o",
            markerfacecolor=color if method == "episync_egate" else WHITE,
            markeredgecolor=color,
            linewidth=1.6 if method == "episync_egate" else 1.0,
            markersize=4.3,
            label=FIG2_LABEL[method],
        )
    ax_b.set_xticks((2, 3, 4))
    ax_b.set_xlabel("Telemetry budget")
    ax_b.set_ylabel("Slots using response (%)")
    style_axis(ax_b, "y")
    panel_title(ax_b, "b", "Observed response activity", x=-0.22)
    ax_b.legend(frameon=False, loc="upper right", handlelength=1.5, handletextpad=0.3)

    ax_c = fig.add_subplot(grid[1, 1])
    focal = summary[(summary.scenario == "shift") & (summary.budget == 3)]
    mse = focal[focal.metric.eq("state_mse")].set_index("method")["mean"]
    loss = focal[focal.metric.eq("decision_regret")].set_index("method")["mean"]
    rank = pd.DataFrame({"state_mse": mse, "decision_regret": loss})
    rank["fidelity_rank"] = rank.state_mse.rank(method="min")
    rank["management_rank"] = rank.decision_regret.rank(method="min")
    rank = rank.sort_values("fidelity_rank")
    y = np.arange(len(rank))
    for yi, (method, row) in enumerate(rank.iterrows()):
        color = PROPOSED if method == "episync_egate" else BASELINE_LIGHT
        ax_c.plot([row.fidelity_rank, row.management_rank], [yi, yi], color=color, linewidth=1.5 if method == "episync_egate" else 0.75)
        ax_c.scatter(row.fidelity_rank, yi, s=18, facecolor=WHITE, edgecolor=color, linewidth=0.85, zorder=3)
        ax_c.scatter(row.management_rank, yi, s=18, facecolor=color, edgecolor=WHITE, linewidth=0.4, zorder=4)
    ax_c.set_yticks(y, [FIG2_LABEL[m] for m in rank.index])
    ax_c.set_ylim(len(rank) - 0.5, -0.5)
    ax_c.set_xlim(0.5, 13.5)
    ax_c.set_xticks((1, 4, 7, 10, 13))
    ax_c.set_xlabel("Rank (1 = best)")
    style_axis(ax_c, "x")
    ax_c.tick_params(axis="y", length=0, labelsize=7.2)
    panel_title(ax_c, "c", "Continuous-task fidelity to loss ranks", x=-0.28)
    return save_bundle(fig, out / "fig_tnsm_management_diagnostics_supp")


def render_fig3_supp(data: dict[str, object], out: Path) -> tuple[dict[str, Path], float]:
    paired = data["fig3_tests"]
    recent = data["recent_tests"]
    fig = plt.figure(figsize=FIG3_SUPP_SIZE)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.05, 0.95),
        width_ratios=(1.08, 0.92),
        left=0.110,
        right=0.985,
        bottom=0.105,
        top=0.935,
        hspace=0.50,
        wspace=0.43,
    )
    ax_a = fig.add_subplot(grid[0, :])
    effect_matrix(
        ax_a,
        paired,
        OBJ_MATRIX_ORDER,
        OBJ_LABEL,
        "baseline_minus_episync",
        "ci_low",
        "ci_high",
        "holm_p",
        scenarios=("stationary", "shift"),
        budgets=(1, 2, 3),
        target_name="EpiSync",
    )
    panel_title(ax_a, "a", "Full objective-family effect matrix", x=-0.10)
    ax_a.text(1.0, 1.055, "orange<0 | blue>0 | ring=CI0 | bold=Holm", transform=ax_a.transAxes, fontsize=7.2, color=BASELINE, ha="right", va="bottom")

    recent_spec = grid[1, 0].subgridspec(1, 2, width_ratios=(2.8, 1.0), wspace=0.06)
    ax_b1 = fig.add_subplot(recent_spec[0])
    ax_b2 = fig.add_subplot(recent_spec[1], sharey=ax_b1)
    cells = [(s, b) for s in ("stationary", "shift") for b in (1, 2, 3, 4)]
    labels = [f"S{b}" for b in (1, 2, 3, 4)] + [f"D{b}" for b in (1, 2, 3, 4)]
    y = np.arange(len(cells), dtype=float)
    recent_styles = {
        "tmc2025_topk": (BASELINE_DARK, -0.14),
        "sac_common_task": (BASELINE_LIGHT, 0.14),
    }
    for method, (color, offset) in recent_styles.items():
        for yi, (scenario, budget) in zip(y, cells):
            row = recent[
                recent.baseline.eq(method)
                & recent.scenario.eq(scenario)
                & recent.budget.eq(budget)
            ].iloc[0]
            for axis in (ax_b1, ax_b2):
                axis.errorbar(
                    float(row.baseline_minus_episync),
                    yi + offset,
                    xerr=[[float(row.baseline_minus_episync - row.ci95_low)], [float(row.ci95_high - row.baseline_minus_episync)]],
                    fmt="o",
                    markersize=4.1,
                    markerfacecolor=WHITE if method == "tmc2025_topk" else color,
                    markeredgecolor=color,
                    markeredgewidth=0.85,
                    ecolor=color,
                    elinewidth=0.75,
                    capsize=1.8,
                )
    ax_b1.axvline(0, color=PROPOSED, linewidth=0.85, linestyle=(0, (3, 2)))
    ax_b1.set_xlim(-0.045, 0.075)
    ax_b2.set_xlim(0.65, 1.45)
    ax_b1.set_yticks(y, labels)
    ax_b1.set_ylim(len(y) - 0.5, -0.5)
    for axis in (ax_b1, ax_b2):
        style_axis(axis, "x")
        axis.tick_params(axis="y", length=0)
    add_break_marks(ax_b1, ax_b2)
    panel_title(ax_b1, "b", "Independent synchronization replication", x=-0.30)
    ax_b1.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=WHITE, markeredgecolor=BASELINE_DARK, label="TMC Top-K / AoI"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=BASELINE_LIGHT, markeredgecolor=BASELINE_LIGHT, label="TVT SAC adapter"),
        ],
        frameon=False,
        loc="lower left",
        fontsize=7.2,
        handletextpad=0.3,
    )

    ax_c = fig.add_subplot(grid[1, 1])
    exact = paired[paired.baseline.eq("exact_discrete_voi")].copy()
    exact = pd.concat(
        [
            exact[exact.scenario.eq("stationary")].sort_values("budget"),
            exact[exact.scenario.eq("shift")].sort_values("budget"),
        ],
        ignore_index=True,
    )
    y = np.arange(len(exact), dtype=float)
    for yi, row in zip(y, exact.itertuples(index=False)):
        draw_effect(ax_c, float(row.baseline_minus_episync), float(row.ci_low), float(row.ci_high), yi)
    ax_c.axvline(0, color=PROPOSED, linewidth=0.85, linestyle=(0, (3, 2)))
    ax_c.set_yticks(y, [f"S{b}" for b in (1, 2, 3)] + [f"D{b}" for b in (1, 2, 3)])
    ax_c.set_ylim(len(y) - 0.5, -0.5)
    ax_c.set_xlabel(r"Exact VoI $-$ Gaussian EpiSync regret")
    style_axis(ax_c, "x")
    ax_c.tick_params(axis="y", length=0)
    panel_title(ax_c, "c", "Exact-versus-Gaussian discrepancy", x=-0.25)
    return save_bundle(fig, out / "fig_tnsm_objective_diagnostics_supp")


def write_sources(
    out: Path,
    fig2_curve: pd.DataFrame,
    fig2_focal: pd.DataFrame,
    fig3_focal: pd.DataFrame,
    fig3_rank: pd.DataFrame,
) -> dict[str, Path]:
    source = out / "source_data"
    source.mkdir(parents=True, exist_ok=True)
    payload = {
        "fig2_shift_curves.csv": fig2_curve,
        "fig2_shift_b3_full_effects.csv": fig2_focal,
        "fig3_shift_b3_objective_effects.csv": fig3_focal,
        "fig3_fidelity_management_ranks.csv": fig3_rank,
    }
    paths = {}
    for name, frame in payload.items():
        path = source / name
        frame.to_csv(path, index=False)
        paths[name] = path
    return paths


def main() -> int:
    args = parse_args()
    configure_style()
    args.out.mkdir(parents=True, exist_ok=True)
    supplement = args.out / "supplement"
    supplement.mkdir(parents=True, exist_ok=True)
    data = load_data(args.root)

    fig2_paths, fig2_min, fig2_curve, fig2_focal = render_fig2(data, args.out)
    fig3_paths, fig3_min, fig3_focal, fig3_rank = render_fig3(data, args.out)
    fig2_supp_paths, fig2_supp_min = render_fig2_supp(data, supplement)
    fig3_supp_paths, fig3_supp_min = render_fig3_supp(data, supplement)
    source_paths = write_sources(args.out, fig2_curve, fig2_focal, fig3_focal, fig3_rank)

    input_paths = data["paths"]
    script_path = Path(__file__).resolve()
    manifest = {
        "renderer": script_path.name,
        "script_sha256": sha256(script_path),
        "no_fabrication": "All plotted values are copied from or deterministically ranked from frozen CSV campaigns; no source CSV is modified.",
        "style_contract": {
            "proposed": PROPOSED,
            "baselines": [BASELINE_DARK, BASELINE, BASELINE_LIGHT],
            "negative_effect": NEGATIVE,
            "minimum_text_pt": MIN_FONT_PT,
            "axis_and_legend_pt": "7.6-8.0",
            "marker_grammar": "circle only; open versus filled carries interval/rank semantics",
        },
        "fig2": {
            "canvas_inches": MAIN_SIZE,
            "panel_map": {
                "a": "shifted management curves with marginal 95% confidence intervals",
                "b": "all 12 D3 baseline-minus-EpiSync-E paired effects with a declared broken axis",
            },
            "minimum_rendered_text_pt": fig2_min,
            "outputs_sha256": {kind: sha256(path) for kind, path in fig2_paths.items()},
        },
        "fig3": {
            "canvas_inches": MAIN_SIZE,
            "panel_map": {
                "a": "all eight finite-state D3 objective baseline effects",
                "b": "all nine finite-state fidelity-to-management rank displacements",
            },
            "minimum_rendered_text_pt": fig3_min,
            "outputs_sha256": {kind: sha256(path) for kind, path in fig3_paths.items()},
        },
        "supplement": {
            "fig2_diagnostics_minimum_text_pt": fig2_supp_min,
            "fig3_diagnostics_minimum_text_pt": fig3_supp_min,
            "outputs_sha256": {
                **{f"fig2_{kind}": sha256(path) for kind, path in fig2_supp_paths.items()},
                **{f"fig3_{kind}": sha256(path) for kind, path in fig3_supp_paths.items()},
            },
        },
        "inputs_sha256": {name: sha256(path) for name, path in input_paths.items()},
        "source_data_sha256": {name: sha256(path) for name, path in source_paths.items()},
    }
    manifest_path = args.out / "fig23_transactions_v5_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

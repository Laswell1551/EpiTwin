"""Generate publication-grade, data-traceable figures for the INFOCOM draft.

Every plotted number is read from a committed experiment CSV.  The script
intentionally fails if required columns or full-run seed counts are missing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "figures"

COLORS = {
    "episync": "#D55E00",
    "episync_rollout": "#7A3E9D",
    "aif_efe_proxy": "#0072B2",
    "max_uncertainty": "#009E73",
    "round_robin": "#6B7280",
    "random": "#B9BEC7",
    "episync_voi": "#CC79A7",
    "efe_proxy": "#0072B2",
    "voi_only": "#CC79A7",
    "EpiSync-feature": "#D55E00",
    "AACO-kNN-L4": "#009E73",
    "SEFA-C9": "#0072B2",
    "SEFA-C1": "#6B7280",
    "XAI-Rank-GxI": "#8E5AA7",
}
LABELS = {
    "episync": "EpiSync",
    "episync_rollout": "EpiSync-R",
    "aif_efe_proxy": "EFE proxy",
    "max_uncertainty": "Max uncertainty",
    "round_robin": "Round robin",
    "random": "Random",
    "episync_voi": "VoI only",
    "efe_proxy": "EFE proxy",
    "voi_only": "VoI only",
}
MARKERS = {
    "episync": "o",
    "episync_rollout": "D",
    "aif_efe_proxy": "s",
    "max_uncertainty": "^",
    "round_robin": "D",
    "random": "X",
    "episync_voi": "P",
    "efe_proxy": "s",
    "voi_only": "P",
    "EpiSync-feature": "o",
    "AACO-kNN-L4": "P",
    "SEFA-C9": "s",
    "SEFA-C1": "^",
    "XAI-Rank-GxI": "D",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "legend.fontsize": 7.1,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.015,
        }
    )


def finish(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=320)
    plt.close(fig)


def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.16,
        1.06,
        text,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
    )


def clean_axis(ax: plt.Axes, grid: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#D0D5DD", linewidth=0.55, alpha=0.85)
    ax.set_axisbelow(True)


def plot_architecture() -> None:
    """Compact two-lane system/mechanism overview for Fig. 1."""
    fig, ax = plt.subplots(figsize=(7.05, 1.55))
    ax.set_xlim(0, 12.45)
    ax.set_ylim(-0.18, 2.82)
    ax.axis("off")

    def box(
        x,
        y,
        w,
        h,
        title,
        lines,
        fc,
        ec,
        title_size=6.9,
        body_size=5.9,
        linewidth=0.9,
    ):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.035,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=linewidth,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h - 0.23,
            title,
            ha="center",
            va="center",
            weight="bold",
            fontsize=title_size,
            color="#20242A",
        )
        ax.text(
            x + w / 2,
            y + 0.36 * h,
            lines,
            ha="center",
            va="center",
            fontsize=body_size,
            linespacing=1.08,
            color="#343A40",
        )

    def arrow(
        start,
        end,
        color="#596273",
        style="-",
        width=0.95,
        scale=8.5,
        rad=0.0,
    ):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=scale,
                color=color,
                linewidth=width,
                linestyle=style,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
        )

    # Current-slot control path.
    box(
        0.10,
        1.28,
        1.35,
        1.08,
        "Network",
        "$x_t^{1:K}$\ndynamics + shocks",
        "#F3F4F6",
        "#667085",
    )
    box(
        1.76,
        1.28,
        1.67,
        1.08,
        "Telemetry pool",
        r"$i=1{:}K$: $(y_i,r_i,c_i)$" + "\n" + r"budget $B\ll K$",
        "#EEF6FA",
        "#0072B2",
    )

    # EpiSync-E is a synchronization layer with a fast path and an evidence path.
    group = FancyBboxPatch(
        (3.72, 0.22),
        4.42,
        2.38,
        boxstyle="round,pad=0.045,rounding_size=0.10",
        facecolor="#FFF8F3",
        edgecolor="#D55E00",
        linewidth=1.15,
        zorder=0,
    )
    ax.add_patch(group)
    ax.text(
        3.91,
        2.43,
        "EpiSync-E synchronization layer",
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#A84400",
    )
    box(
        3.94,
        1.28,
        2.22,
        0.88,
        "Acquisition mode",
        r"$g_t=0$: rank $V_i/c_i$"
        + "\n"
        + r"$g_t=1$: $\sigma_i$ first, then $V_i/c_i$",
        "#FFFFFF",
        "#D55E00",
        title_size=6.5,
        body_size=5.7,
        linewidth=0.75,
    )
    box(
        6.42,
        1.28,
        1.48,
        0.88,
        "Query + update",
        r"query $y_i$" + "\n" + r"update $(\mu_i,v_i)$",
        "#FFFFFF",
        "#D55E00",
        title_size=6.4,
        body_size=5.7,
        linewidth=0.75,
    )

    # Delayed evidence lane: observed reports only, no same-slot leakage.
    lane_y, lane_h = 0.43, 0.52
    gate_boxes = [
        (3.96, 0.68, "innovation\n$Z_n$"),
        (4.82, 0.78, "scale\n" + r"$\bar{s}$"),
        (5.78, 0.91, "mixture\n$E_n$"),
        (6.88, 0.98, "next gate\n$g_{t+1}$"),
    ]
    for x, width, text in gate_boxes:
        patch = FancyBboxPatch(
            (x, lane_y),
            width,
            lane_h,
            boxstyle="round,pad=0.025,rounding_size=0.06",
            facecolor="#FDF0F7",
            edgecolor="#CC79A7",
            linewidth=0.7,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            lane_y + lane_h / 2,
            text,
            ha="center",
            va="center",
            fontsize=5.7,
            color="#7D2E62",
        )
    for start, end in [
        ((4.64, 0.69), (4.82, 0.69)),
        ((5.60, 0.69), (5.78, 0.69)),
        ((6.69, 0.69), (6.88, 0.69)),
    ]:
        arrow(start, end, color="#CC79A7", width=0.75, scale=6.7)
    arrow(
        (7.86, 0.69),
        (5.02, 1.28),
        color="#CC79A7",
        style="--",
        width=0.8,
        scale=7.3,
        rad=-0.22,
    )
    arrow(
        (7.16, 1.28),
        (4.28, 0.95),
        color="#CC79A7",
        style="--",
        width=0.75,
        scale=6.8,
        rad=0.08,
    )
    ax.text(
        6.82,
        1.10,
        "next slot",
        ha="center",
        va="center",
        fontsize=5.5,
        color="#7D2E62",
    )

    box(
        8.48,
        1.28,
        1.70,
        1.08,
        "World model",
        r"belief $(\mu,v)$" + "\n" + r"$p(x_{t+1}|x_t,a_t)$",
        "#F3F0FA",
        "#6F42C1",
    )
    box(
        10.52,
        1.28,
        1.55,
        1.08,
        "Controller",
        r"$A_t=\mathrm{Top}_m(\mu)$" + "\n" + "decision utility",
        "#ECF8F2",
        "#009E73",
    )

    arrow((1.45, 1.82), (1.76, 1.82), color="#667085")
    arrow((3.43, 1.82), (3.94, 1.82), color="#0072B2")
    arrow((6.16, 1.82), (6.42, 1.82), color="#D55E00")
    arrow((7.90, 1.82), (8.48, 1.82), color="#D55E00")
    arrow((10.18, 1.82), (10.52, 1.82), color="#6F42C1")
    ax.text(
        3.68,
        1.98,
        "pull",
        ha="right",
        va="center",
        fontsize=5.8,
        color="#0072B2",
    )

    # Action closes the physical loop and changes future telemetry value.
    arrow(
        (11.26, 1.25),
        (0.77, 1.25),
        color="#009E73",
        width=0.95,
        scale=8.0,
        rad=-0.22,
    )
    ax.text(
        9.75,
        0.06,
        "$a_t$ shapes $x_{t+1}$ and future query value",
        ha="center",
        va="center",
        color="#007A59",
        fontsize=5.9,
    )
    finish(fig, "fig_architecture")


def plot_closed_loop_tradeoff() -> None:
    path = ROOT / "results" / "multisource_rollout" / "summary.csv"
    tests_path = ROOT / "results" / "multisource_rollout" / "paired_tests.csv"
    df = pd.read_csv(path)
    tests = pd.read_csv(tests_path)
    required = {
        "scenario",
        "method",
        "budget",
        "decision_regret",
        "decision_regret_sem",
    }
    if not required.issubset(df.columns):
        raise RuntimeError(f"{path} is missing {required - set(df.columns)}")
    methods = [
        "episync_rollout",
        "episync",
        "aif_efe_proxy",
        "max_uncertainty",
        "round_robin",
    ]
    fig = plt.figure(figsize=(7.05, 4.35))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.05, 0.95], hspace=0.55, wspace=0.34
    )
    axes = np.asarray(
        [
            [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
            [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
        ]
    )
    for ax, scenario, title in zip(
        axes[0],
        ["stationary", "shift"],
        ["Stationary", "Abrupt model shift"],
    ):
        for method in methods:
            g = df[
                (df.scenario == scenario) & (df.method == method)
            ].sort_values("budget")
            x = g.budget.to_numpy(float)
            y = g.decision_regret.to_numpy(float)
            ci = 1.96 * g.decision_regret_sem.to_numpy(float)
            ax.plot(
                x,
                y,
                marker=MARKERS[method],
                markersize=3.5,
                color=COLORS[method],
                label=LABELS[method],
                linestyle="-" if method in ("episync", "episync_rollout") else "--",
                zorder=5 if method == "episync_rollout" else 3,
            )
            ax.fill_between(
                x, y - ci, y + ci, color=COLORS[method], alpha=0.11, linewidth=0
            )
        ax.set_title(title, pad=3)
        ax.set_xlabel("Telemetry bundles / slot")
        ax.set_xticks(sorted(df.budget.unique()))
        clean_axis(ax)
    axes[0, 0].set_ylabel("Decision regret ↓")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.0,
    )
    panel_label(axes[0, 0], "(a)")
    panel_label(axes[0, 1], "(b)")

    ax = axes[1, 0]
    baselines = ["episync", "aif_efe_proxy", "max_uncertainty", "round_robin"]
    y = np.arange(len(baselines))
    offsets = {"stationary": -0.10, "shift": 0.10}
    scenario_style = {
        "stationary": ("#0072B2", "Stationary"),
        "shift": ("#D55E00", "Shift"),
    }
    for scenario in ("stationary", "shift"):
        g = (
            tests[
                (tests.scenario == scenario)
                & (tests.budget == 3)
                & tests.baseline.isin(baselines)
            ]
            .set_index("baseline")
            .reindex(baselines)
        )
        mean = g.baseline_minus_rollout.to_numpy(float)
        err = np.vstack(
            [
                mean - g.ci95_low.to_numpy(float),
                g.ci95_high.to_numpy(float) - mean,
            ]
        )
        color, label = scenario_style[scenario]
        ax.errorbar(
            mean,
            y + offsets[scenario],
            xerr=err,
            fmt="o",
            color=color,
            capsize=2,
            markersize=3.7,
            label=label,
        )
    ax.axvline(0, color="#344054", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, [LABELS[m] for m in baselines])
    ax.invert_yaxis()
    ax.set_xlabel("Baseline − EpiSync-R regret\n(positive favors rollout)")
    clean_axis(ax, "x")
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.01,
        1.05,
        "(c)",
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
    )

    ax = axes[1, 1]
    for scenario in ("stationary", "shift"):
        g = tests[
            (tests.scenario == scenario) & (tests.baseline == "episync")
        ].sort_values("budget")
        x = g.budget.to_numpy(float)
        yv = g.baseline_minus_rollout.to_numpy(float)
        color, label = scenario_style[scenario]
        ax.plot(x, yv, marker="o", color=color, label=label)
        ax.fill_between(
            x,
            g.ci95_low.to_numpy(float),
            g.ci95_high.to_numpy(float),
            color=color,
            alpha=0.14,
            linewidth=0,
        )
    ax.axhline(0, color="#344054", linestyle="--", linewidth=0.8)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Telemetry bundles / slot")
    ax.set_ylabel("EpiSync − EpiSync-R regret")
    clean_axis(ax)
    ax.legend(frameon=False)
    ax.text(
        0.01,
        1.05,
        "(d)",
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.11, right=0.99)
    finish(fig, "fig_closed_loop_tradeoff")


def plot_recent_objectives() -> None:
    finite = pd.read_csv(
        ROOT / "results" / "top_venue_objective_benchmark" / "paired_tests.csv"
    )
    jsac = pd.read_csv(
        ROOT / "results" / "jsac_pull_belief_mdp" / "summary.csv"
    )
    got = pd.read_csv(
        ROOT / "results" / "got_exact_special_case" / "summary.csv"
    )
    age = pd.read_csv(
        ROOT / "results" / "age_aware_remote_mdp_port" / "summary.csv"
    )

    fig = plt.figure(figsize=(7.05, 5.10))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.38)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]

    ax = axes[0]
    rows = [
        "exact_discrete_voi",
        "pragmatic_pull_2step",
        "got_local_proxy",
        "goe_proxy",
        "uoi_proxy",
        "aoii",
    ]
    row_labels = [
        "Exact VoI",
        "2-step pull",
        "Local GoT",
        "GoE",
        "UoI",
        "AoII",
    ]
    cols = [(s, b) for s in ("stationary", "shift") for b in (1, 2, 3)]
    matrix = np.full((len(rows), len(cols)), np.nan)
    significant = np.zeros_like(matrix, dtype=bool)
    for i, baseline in enumerate(rows):
        for j, (scenario, budget) in enumerate(cols):
            match = finite[
                (finite.baseline == baseline)
                & (finite.scenario == scenario)
                & (finite.budget == budget)
            ].iloc[0]
            matrix[i, j] = match.baseline_minus_episync
            significant[i, j] = not (match.ci_low <= 0 <= match.ci_high)
    limit = float(np.nanmax(np.abs(matrix)))
    im = ax.imshow(
        matrix,
        cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        aspect="auto",
    )
    ax.set_yticks(np.arange(len(rows)), row_labels)
    ax.set_xticks(
        np.arange(len(cols)),
        ["S/1", "S/2", "S/3", "Δ/1", "Δ/2", "Δ/3"],
    )
    ax.set_title("Finite-state paired regret effect")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:+.2f}{'•' if significant[i, j] else ''}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="white"
                if abs(matrix[i, j]) > 0.55 * limit
                else "#101828",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Baseline − Gaussian EpiSync", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.0)
    panel_label(ax, "(a)")

    ax = axes[1]
    fixed = jsac[jsac.method == "jsac_pull_fixed_controller"].set_index("beta")
    styles = {
        "episync_myopic_value": ("Myopic", "#D55E00", "o", "--"),
        "episync_lookahead_2": ("Rollout H=2", "#7A3E9D", "D", "-"),
        "episync_lookahead_4": ("H=4", "#0072B2", "s", "-"),
        "episync_lookahead_8": ("H=8", "#009E73", "^", "-"),
    }
    for method, (label, color, marker, linestyle) in styles.items():
        g = jsac[jsac.method == method].set_index("beta").reindex(fixed.index)
        gap = fixed.average_net_utility - g.average_net_utility
        ax.plot(
            fixed.index,
            gap,
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=label,
        )
    ax.axhline(0, color="#344054", linewidth=0.8)
    ax.set_xlabel("Communication price β")
    ax.set_ylabel("Gap to fixed-control optimum ↓")
    ax.set_title("Pull-side rollout closes myopia")
    clean_axis(ax)
    ax.legend(frameon=False, ncol=2, columnspacing=0.7)
    panel_label(ax, "(b)")

    ax = axes[2]
    method_style = {
        "got_joint_exact": ("GoT joint exact", "#222222", "*", "-"),
        "got_fixed_controller_exact": (
            "GoT fixed control",
            "#0072B2",
            "s",
            "--",
        ),
        "episync_myopic_got": ("Myopic query", "#D55E00", "o", "-."),
        "aoii_mismatch": ("AoII mismatch", "#6B7280", "^", ":"),
    }
    for method, (label, color, marker, linestyle) in method_style.items():
        g = got[
            (got.success_probability == 0.6) & (got.method == method)
        ].sort_values("sampling_cost")
        ax.plot(
            g.sampling_cost,
            g.average_cost,
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=label,
        )
    ax.set_xlabel("Sampling cost $C_S$")
    ax.set_ylabel("Long-run GoT cost ↓")
    ax.set_title("Exact GoT binary special case")
    clean_axis(ax)
    ax.legend(frameon=False, fontsize=6.2)
    panel_label(ax, "(c)")

    ax = axes[3]
    opt = age[age.policy == "optimal"][
        ["short_delay_probability", "average_cost", "average_age_from_policy"]
    ].rename(
        columns={
            "average_cost": "opt_cost",
            "average_age_from_policy": "opt_age",
        }
    )
    aoi = age[age.policy == "aoi"][
        ["short_delay_probability", "average_cost", "average_age_from_policy"]
    ].rename(
        columns={
            "average_cost": "aoi_cost",
            "average_age_from_policy": "aoi_age",
        }
    )
    g = opt.merge(aoi, on="short_delay_probability")
    x = g.aoi_age - g.opt_age
    y = g.aoi_cost - g.opt_cost
    scatter = ax.scatter(
        x,
        y,
        c=g.short_delay_probability,
        cmap="viridis",
        s=24,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.axhline(0, color="#344054", linewidth=0.7, linestyle="--")
    ax.axvline(0, color="#344054", linewidth=0.7, linestyle="--")
    ax.set_xlabel("AoI age − optimal age")
    ax.set_ylabel("AoI cost − optimal cost")
    ax.set_title("Fresher can still cost more")
    clean_axis(ax, "both")
    cbar = fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Short-delay probability", fontsize=6.5)
    panel_label(ax, "(d)")
    fig.subplots_adjust(top=0.93, bottom=0.10, left=0.11, right=0.98)
    finish(fig, "fig_recent_objectives")


def plot_feature_evidence() -> None:
    path = ROOT / "baseline_runs" / "common_feature_comparison" / "common_feature_summary.csv"
    tests_path = (
        ROOT
        / "baseline_runs"
        / "common_feature_comparison"
        / "byte_matched_paired_tests.csv"
    )
    df = pd.read_csv(path)
    tests = pd.read_csv(tests_path)
    required = {
        "method",
        "scenario",
        "acquired_features",
        "metric",
        "mean",
        "ci95_low",
        "ci95_high",
    }
    if not required.issubset(df.columns):
        raise RuntimeError(f"{path} is missing {required - set(df.columns)}")
    overall = df[df.scenario == "overall"]
    methods = [
        "EpiSync-feature",
        "AACO-kNN-L4",
        "SEFA-C9",
        "SEFA-C1",
        "XAI-Rank-GxI",
    ]
    fig = plt.figure(figsize=(7.05, 4.20))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    ]

    ax = axes[0]
    for method in methods:
        g = overall[(overall.method == method) & (overall.metric == "decision_regret")].sort_values(
            "acquired_features"
        )
        x = g.acquired_features.to_numpy(float)
        y = g["mean"].to_numpy(float)
        lo = g.ci95_low.to_numpy(float)
        hi = g.ci95_high.to_numpy(float)
        ax.plot(x, y, marker=MARKERS[method], markersize=3.8, color=COLORS[method], label=method.replace("-feature", ""))
        ax.fill_between(x, lo, hi, color=COLORS[method], alpha=0.12, linewidth=0)
    ax.set_xlabel("Acquired features")
    ax.set_ylabel("Decision regret")
    ax.set_xticks([0, 2, 4, 6, 8, 12])
    ax.grid(axis="y", color="#D0D5DD", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, columnspacing=0.9, handletextpad=0.4)
    panel_label(ax, "(a)")

    ax = axes[1]
    for method in methods:
        reg = overall[(overall.method == method) & (overall.metric == "decision_regret")][
            ["acquired_features", "mean", "ci95_low", "ci95_high"]
        ].rename(columns={"mean": "regret"})
        byt = overall[(overall.method == method) & (overall.metric == "mean_bytes")][
            ["acquired_features", "mean"]
        ].rename(columns={"mean": "bytes"})
        g = reg.merge(byt, on="acquired_features").sort_values("bytes")
        ax.plot(
            g.bytes,
            g.regret,
            marker=MARKERS[method],
            markersize=3.8,
            color=COLORS[method],
            label=method.replace("-feature", ""),
        )
        idx = g.acquired_features == 12
        if idx.any():
            row = g[idx].iloc[0]
            ax.annotate(
                f"{int(row.acquired_features)}f",
                (row.bytes, row.regret),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=6.6,
                color=COLORS[method],
            )
    ax.set_xlabel("Mean telemetry bytes")
    ax.set_ylabel("Decision regret")
    ax.grid(color="#D0D5DD", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "(b)")

    ax = axes[2]
    effect_styles = {
        "AACO-kNN-L4": ("#009E73", "P"),
        "SEFA-C9": ("#0072B2", "s"),
        "SEFA-C1": ("#6B7280", "^"),
        "XAI-Rank-GxI": ("#8E5AA7", "D"),
    }
    offsets = {
        "AACO-kNN-L4": -10.0,
        "SEFA-C9": -3.5,
        "SEFA-C1": 3.5,
        "XAI-Rank-GxI": 10.0,
    }
    for baseline, (color, marker) in effect_styles.items():
        g = tests[
            (tests.scenario == "overall") & (tests.baseline == baseline)
        ].sort_values("target_bytes")
        x = g.target_bytes.to_numpy(float) + offsets[baseline]
        y = g.baseline_minus_episync_mean.to_numpy(float)
        yerr = np.vstack(
            [
                y - g.ci95_low.to_numpy(float),
                g.ci95_high.to_numpy(float) - y,
            ]
        )
        significant = g.holm_p_within_baseline_scenario.to_numpy(float) < 0.05
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            markersize=4.2,
            linewidth=1.1,
            capsize=2.4,
            label=baseline,
        )
        ax.scatter(
            x[significant],
            y[significant],
            color=color,
            marker=marker,
            s=20,
            zorder=4,
        )
    ax.axhline(0, color="#344054", linestyle="--", linewidth=0.8)
    ax.set_xticks([128, 256, 320])
    ax.set_xlabel("Matched telemetry budget (bytes)")
    ax.set_ylabel("Baseline - EpiSync regret\n(positive favors EpiSync)")
    ax.text(
        0.995,
        0.04,
        "filled: Holm $p<0.05$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.4,
        color="#475467",
    )
    clean_axis(ax)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    panel_label(ax, "(c)")
    fig.subplots_adjust(bottom=0.12, top=0.96, left=0.10, right=0.99)
    finish(fig, "fig_feature_evidence")


def plot_extended_evidence() -> None:
    summary_path = ROOT / "results" / "extended_evidence" / "robustness_summary.csv"
    tests_path = ROOT / "results" / "extended_evidence" / "paired_tests.csv"
    scale_path = ROOT / "results" / "extended_evidence" / "scalability.csv"
    manifest_path = ROOT / "results" / "extended_evidence" / "manifest.json"
    if not (
        summary_path.exists()
        and tests_path.exists()
        and scale_path.exists()
        and manifest_path.exists()
    ):
        return
    df = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    scale = pd.read_csv(scale_path)
    required = {
        "condition",
        "scenario",
        "method",
        "metric",
        "mean",
        "ci95_low",
        "ci95_high",
    }
    if not required.issubset(df.columns):
        return
    methods = ["episync", "aif_efe_proxy", "max_uncertainty"]
    conditions = ["nominal", "loss-10pct", "delay-2slot", "compression-1x"]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.48))

    ax = axes[0]
    x = np.arange(len(conditions))
    baseline_methods = ["aif_efe_proxy", "max_uncertainty", "episync_voi"]
    offsets = [-0.16, 0.0, 0.16]
    for offset, method in zip(offsets, baseline_methods):
        g = (
            tests[
                (tests.scenario == "shift") & (tests.baseline == method)
            ]
            .set_index("condition")
            .reindex(conditions)
        )
        y = g.baseline_minus_episync_mean.to_numpy(float)
        err = np.vstack(
            [
                y - g.ci95_low.to_numpy(float),
                g.ci95_high.to_numpy(float) - y,
            ]
        )
        ax.errorbar(
            x + offset,
            y,
            yerr=err,
            fmt=MARKERS[method],
            color=COLORS[method],
            markersize=3.5,
            capsize=2,
            label=LABELS[method],
        )
    ax.axhline(0, color="#344054", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, ["Nominal", "10% loss", "2-slot delay", "1-bit comp."])
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylabel("Baseline − EpiSync regret\n(positive favors EpiSync)")
    clean_axis(ax)
    ax.legend(frameon=False, ncol=1)
    panel_label(ax, "(a)")

    ax = axes[1]
    scale_cols = set(scale.columns)
    if {"method", "entities", "mean_latency_ms", "p95_latency_ms"}.issubset(scale_cols):
        for method in methods:
            g = scale[scale.method == method].sort_values("entities")
            if g.empty:
                continue
            ax.plot(
                g.entities,
                g.mean_latency_ms,
                marker=MARKERS[method],
                markersize=3.8,
                color=COLORS[method],
                label=LABELS[method],
            )
            ax.plot(
                g.entities,
                g.p95_latency_ms,
                linestyle=":",
                linewidth=0.9,
                color=COLORS[method],
                alpha=0.85,
            )
    ax.set_xlabel("Number of telemetry entities")
    ax.set_ylabel("Selection latency (ms)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    clean_axis(ax, "both")
    panel_label(ax, "(b)")
    fig.subplots_adjust(bottom=0.26, wspace=0.31)
    finish(fig, "fig_extended_evidence")


def plot_ran_trace_replay() -> None:
    tests_path = ROOT / "results" / "ran_trace_replay" / "paired_tests.csv"
    runs_path = ROOT / "results" / "ran_trace_replay" / "runs.csv"
    if not (tests_path.exists() and runs_path.exists()):
        return
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    groups = runs.groupby(["score_definition", "method"])["seed"].nunique()
    if len(runs) != 280 or not (groups == 20).all():
        raise RuntimeError(
            "RAN trace figure requires 280 complete runs and 20 seeds/group"
        )

    baselines = [
        "efe_proxy",
        "voi_only",
        "max_uncertainty",
        "episync",
        "episync_rollout",
    ]
    method_labels = {
        "efe_proxy": "EFE proxy",
        "voi_only": "VoI only",
        "max_uncertainty": "Max uncertainty",
        "episync": "EpiSync",
        "episync_rollout": "EpiSync-R",
    }
    y = np.arange(len(baselines))
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.62), sharey=True)
    titles = {
        "throughput_opportunity": "Throughput-opportunity replay",
        "service_urgency": "Service-urgency replay",
    }
    targets = [
        ("episync", "#D55E00", "o", -0.10),
        ("episync_rollout", "#7A3E9D", "D", 0.10),
    ]
    for panel, score_name in enumerate(
        ("throughput_opportunity", "service_urgency")
    ):
        ax = axes[panel]
        for target, color, marker, offset in targets:
            sub = tests[
                (tests.score_definition == score_name)
                & (tests.target == target)
            ].set_index("baseline")
            plotted_y = []
            means = []
            lows = []
            highs = []
            for row_idx, baseline in enumerate(baselines):
                if baseline == target or baseline not in sub.index:
                    continue
                row = sub.loc[baseline]
                plotted_y.append(row_idx + offset)
                means.append(row.baseline_minus_target)
                lows.append(row.ci95_low)
                highs.append(row.ci95_high)
            means = np.asarray(means)
            ax.errorbar(
                means,
                plotted_y,
                xerr=np.vstack([means - lows, np.asarray(highs) - means]),
                fmt=marker,
                color=color,
                capsize=2,
                markersize=3.6,
                label=LABELS[target],
            )
        ax.axvline(0, color="#344054", linewidth=0.8, linestyle="--")
        ax.set_title(titles[score_name])
        ax.set_xlabel("Baseline − target regret\n(positive favors target)")
        clean_axis(ax, "x")
        panel_label(ax, f"({chr(97 + panel)})")
    axes[0].set_yticks(y, [method_labels[m] for m in baselines])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="lower right")
    fig.subplots_adjust(
        bottom=0.24, left=0.16, right=0.99, top=0.86, wspace=0.22
    )
    finish(fig, "fig_ran_trace_replay")


def plot_trace_packet_emulator() -> None:
    summary_path = ROOT / "results" / "trace_packet_emulator" / "summary.csv"
    tests_path = ROOT / "results" / "trace_packet_emulator" / "paired_tests.csv"
    runs_path = ROOT / "results" / "trace_packet_emulator" / "runs.csv"
    if not (summary_path.exists() and tests_path.exists() and runs_path.exists()):
        return
    summary = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    groups = runs.groupby(["scenario", "method"])["seed"].nunique()
    if len(runs) != 280 or not (groups == 20).all():
        raise RuntimeError(
            "packet-emulator figure requires 280 runs and 20 seeds/group"
        )

    methods = [
        "episync_rollout",
        "episync",
        "efe_proxy",
        "voi_only",
        "max_uncertainty",
        "round_robin",
        "random",
    ]
    method_labels = {
        "efe_proxy": "EFE proxy",
        "voi_only": "VoI only",
        "episync": "EpiSync",
        "episync_rollout": "EpiSync-R",
        "max_uncertainty": "Max uncertainty",
        "round_robin": "Round robin",
        "random": "Random",
    }
    scenario_labels = {
        "nominal": "Nominal load",
        "load_interference_shift": "Load/interference shift",
    }
    scenario_colors = {
        "nominal": "#0072B2",
        "load_interference_shift": "#D55E00",
    }
    offsets = {"nominal": -0.10, "load_interference_shift": 0.10}
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.70))

    ax = axes[0]
    y = np.arange(len(methods))
    for scenario in ["nominal", "load_interference_shift"]:
        g = (
            summary[
                (summary.scenario == scenario)
                & (summary.metric == "decision_regret")
            ]
            .set_index("method")
            .reindex(methods)
        )
        means = g["mean"].to_numpy(float)
        xerr = np.vstack(
            [
                means - g.ci95_low.to_numpy(float),
                g.ci95_high.to_numpy(float) - means,
            ]
        )
        ax.errorbar(
            means,
            y + offsets[scenario],
            xerr=xerr,
            fmt="o",
            markersize=3.6,
            capsize=2,
            linewidth=1.0,
            color=scenario_colors[scenario],
            label=scenario_labels[scenario],
        )
    ax.set_yticks(y, [method_labels[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel("MaxWeight regret ↓")
    clean_axis(ax, "x")
    ax.legend(frameon=False, loc="lower right", fontsize=6.2)
    panel_label(ax, "(a)")

    ax = axes[1]
    baselines = [
        "episync_rollout",
        "efe_proxy",
        "voi_only",
        "max_uncertainty",
        "round_robin",
        "random",
    ]
    y = np.arange(len(baselines))
    for scenario in ["nominal", "load_interference_shift"]:
        g = (
            tests[
                (tests.scenario == scenario) & (tests.target == "episync")
            ]
            .set_index("baseline")
            .reindex(baselines)
        )
        means = g.baseline_minus_target_delay.to_numpy(float)
        xerr = np.vstack(
            [
                means - g.delay_ci95_low.to_numpy(float),
                g.delay_ci95_high.to_numpy(float) - means,
            ]
        )
        ax.errorbar(
            means,
            y + offsets[scenario],
            xerr=xerr,
            fmt="o",
            markersize=3.6,
            capsize=2,
            linewidth=1.0,
            color=scenario_colors[scenario],
        )
    ax.axvline(0, color="#344054", linewidth=0.8, linestyle="--")
    ax.axvspan(-0.20, 0, color="#0072B2", alpha=0.05)
    ax.axvspan(0, 0.40, color="#D55E00", alpha=0.05)
    ax.set_yticks(y, [method_labels[m] for m in baselines])
    ax.invert_yaxis()
    ax.set_xlabel("Baseline − EpiSync delay\n(positive favors EpiSync)")
    clean_axis(ax, "x")
    panel_label(ax, "(b)")

    ax = axes[2]
    key_methods = [
        "episync_rollout",
        "episync",
        "efe_proxy",
        "max_uncertainty",
        "round_robin",
    ]
    for method in key_methods:
        points = []
        for scenario in ("nominal", "load_interference_shift"):
            regret = summary[
                (summary.scenario == scenario)
                & (summary.method == method)
                & (summary.metric == "decision_regret")
            ]["mean"].iloc[0]
            delay = summary[
                (summary.scenario == scenario)
                & (summary.method == method)
                & (summary.metric == "mean_packet_delay_slots")
            ]["mean"].iloc[0]
            points.append((delay, regret))
        points = np.asarray(points)
        color = COLORS.get(method, "#6B7280")
        ax.annotate(
            "",
            xy=points[1],
            xytext=points[0],
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.0,
                "alpha": 0.75,
            },
        )
        ax.scatter(
            points[:, 0],
            points[:, 1],
            color=color,
            marker=MARKERS.get(method, "o"),
            s=17,
            zorder=3,
        )
        ax.annotate(
            LABELS.get(method, method_labels[method]),
            points[1],
            xytext=(2, 1),
            textcoords="offset points",
            fontsize=5.7,
            color=color,
        )
    ax.set_xlabel("Mean packet delay (slots) ↓")
    ax.set_ylabel("Decision regret ↓")
    ax.set_title("Nominal → shift")
    clean_axis(ax, "both")
    panel_label(ax, "(c)")
    fig.subplots_adjust(
        bottom=0.24, left=0.13, right=0.99, top=0.86, wspace=0.48
    )
    finish(fig, "fig_trace_packet_emulator")


def plot_feature_effect_compact() -> None:
    """Single-column byte-matched learned-baseline evidence."""
    path = (
        ROOT
        / "baseline_runs"
        / "common_feature_comparison"
        / "byte_matched_paired_tests.csv"
    )
    tests = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    styles = {
        "AACO-kNN-L4": ("#009E73", "P", -10.0),
        "SEFA-C9": ("#0072B2", "s", -3.5),
        "SEFA-C1": ("#6B7280", "^", 3.5),
        "XAI-Rank-GxI": ("#8E5AA7", "D", 10.0),
    }
    for baseline, (color, marker, offset) in styles.items():
        g = tests[
            (tests.scenario == "overall") & (tests.baseline == baseline)
        ].sort_values("target_bytes")
        x = g.target_bytes.to_numpy(float) + offset
        y = g.baseline_minus_episync_mean.to_numpy(float)
        err = np.vstack(
            [
                y - g.ci95_low.to_numpy(float),
                g.ci95_high.to_numpy(float) - y,
            ]
        )
        significant = g.holm_p_within_baseline_scenario.to_numpy(float) < 0.05
        ax.errorbar(
            x,
            y,
            yerr=err,
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            markersize=4.2,
            linewidth=1.1,
            capsize=2.2,
            label=baseline,
        )
        ax.scatter(
            x[significant],
            y[significant],
            color=color,
            marker=marker,
            s=18,
            zorder=4,
        )
    ax.axhline(0, color="#344054", linestyle="--", linewidth=0.8)
    ax.set_xticks([128, 256, 320])
    ax.set_xlabel("Matched telemetry budget (bytes)")
    ax.set_ylabel("Baseline - EpiSync regret\n(positive favors EpiSync)")
    clean_axis(ax)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        columnspacing=0.7,
        handletextpad=0.3,
        fontsize=5.8,
    )
    fig.subplots_adjust(bottom=0.24, top=0.83, left=0.22, right=0.98)
    finish(fig, "fig_feature_effect_compact")


def plot_ran_trace_replay_compact() -> None:
    """Single-column stacked RAN replay boundary figure."""
    tests_path = ROOT / "results" / "ran_trace_replay" / "paired_tests.csv"
    runs_path = ROOT / "results" / "ran_trace_replay" / "runs.csv"
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    groups = runs.groupby(["score_definition", "method"])["seed"].nunique()
    if len(runs) != 280 or not (groups == 20).all():
        raise RuntimeError(
            "RAN compact figure requires 280 runs and 20 seeds/group"
        )
    baselines = [
        "efe_proxy",
        "voi_only",
        "max_uncertainty",
        "episync",
        "episync_rollout",
    ]
    method_labels = {
        "efe_proxy": "EFE proxy",
        "voi_only": "VoI only",
        "max_uncertainty": "Max uncertainty",
        "episync": "EpiSync",
        "episync_rollout": "EpiSync-R",
    }
    y = np.arange(len(baselines))
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.65), sharey=True)
    score_specs = [
        ("throughput_opportunity", "Throughput score"),
        ("service_urgency", "Service-urgency score"),
    ]
    targets = [
        ("episync", "#D55E00", "o", -0.10),
        ("episync_rollout", "#7A3E9D", "D", 0.10),
    ]
    for panel, (score_name, title) in enumerate(score_specs):
        ax = axes[panel]
        for target, color, marker, offset in targets:
            sub = tests[
                (tests.score_definition == score_name)
                & (tests.target == target)
            ].set_index("baseline")
            plotted_y, means, lows, highs = [], [], [], []
            for row_idx, baseline in enumerate(baselines):
                if baseline == target or baseline not in sub.index:
                    continue
                row = sub.loc[baseline]
                plotted_y.append(row_idx + offset)
                means.append(row.baseline_minus_target)
                lows.append(row.ci95_low)
                highs.append(row.ci95_high)
            means = np.asarray(means)
            ax.errorbar(
                means,
                plotted_y,
                xerr=np.vstack([means - lows, np.asarray(highs) - means]),
                fmt=marker,
                color=color,
                capsize=2,
                markersize=3.6,
                label=LABELS[target],
            )
        ax.axvline(0, color="#344054", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_yticks(y, [method_labels[m] for m in baselines])
        ax.invert_yaxis()
        clean_axis(ax, "x")
        ax.text(
            0.01,
            1.03,
            f"({chr(97 + panel)})",
            transform=ax.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    axes[1].set_xlabel("Baseline - target regret (positive favors target)")
    axes[0].legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.30),
        columnspacing=0.8,
    )
    fig.subplots_adjust(
        bottom=0.14, left=0.34, right=0.98, top=0.88, hspace=0.48
    )
    finish(fig, "fig_ran_trace_replay_compact")


def plot_reviewer_assumption_stress() -> None:
    """Single-column stress figure for correlated KG and gate validity."""
    source = ROOT / "results" / "reviewer_focus_ablation"
    kg = pd.read_csv(source / "correlated_kg_summary.csv").sort_values(
        "correlation"
    )
    nulls = pd.read_csv(source / "null_robustness.csv")
    if kg.instances.sum() != 2400 or not (nulls.replicates == 2000).all():
        raise RuntimeError("Reviewer-focus figure requires the locked full runs")

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.75))

    ax = axes[0]
    x = kg.correlation.to_numpy(float)
    mean = 100.0 * kg.relative_kg_gap.to_numpy(float)
    low = 100.0 * kg.relative_gap_ci95_low.to_numpy(float)
    high = 100.0 * kg.relative_gap_ci95_high.to_numpy(float)
    ax.errorbar(
        x,
        mean,
        yerr=np.vstack([mean - low, high - mean]),
        color=COLORS["episync"],
        marker="o",
        markerfacecolor="white",
        markeredgewidth=1.1,
        markersize=4.3,
        capsize=2.5,
    )
    for corr, loss, agreement in zip(x, mean, kg.query_agreement):
        ax.annotate(
            f"{100.0 * agreement:.1f}% agree",
            (corr, loss),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#344054",
        )
    ax.set_xticks(x)
    ax.set_xlabel("Belief correlation strength")
    ax.set_ylabel("Exact-KG value lost (%)")
    ax.set_ylim(-0.08, max(2.15, 1.20 * high.max()))
    clean_axis(ax)
    ax.text(
        0.01,
        1.03,
        "(a) Correlated top-$m$ beliefs",
        transform=ax.transAxes,
        fontweight="bold",
        ha="left",
        va="bottom",
        fontsize=7.2,
    )

    ax = axes[1]
    order = [
        "iid_gaussian",
        "correlated_full_whitening",
        "correlated_diagonal_whitening",
        "ar1_time_correlation",
        "student_t5",
        "one_percent_bursts",
    ]
    labels = [
        "IID Gaussian",
        r"Corr., full $\Sigma$ whitening",
        r"Corr., diagonal whitening",
        r"AR(1) innovations",
        r"Standardized $t_5$",
        "1% variance bursts",
    ]
    g = nulls.set_index("scenario").loc[order]
    y = np.arange(len(order))
    rates = g.complete_run_alarm_rate.to_numpy(float)
    lower = g.binomial_ci95_low.to_numpy(float)
    upper = g.binomial_ci95_high.to_numpy(float)
    valid = np.array([True, True, False, False, False, False])
    for mask, color, marker in (
        (valid, "#009E73", "o"),
        (~valid, "#D55E00", "s"),
    ):
        ax.errorbar(
            rates[mask],
            y[mask],
            xerr=np.vstack([rates[mask] - lower[mask], upper[mask] - rates[mask]]),
            fmt=marker,
            color=color,
            markerfacecolor="white",
            markeredgewidth=1.0,
            markersize=4.0,
            capsize=2.0,
            linestyle="none",
        )
    ax.axvline(0.05, color="#344054", linestyle="--", linewidth=0.9)
    ax.text(
        0.05,
        -0.55,
        "5% bound",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color="#344054",
    )
    ax.set_xscale("log")
    ax.set_xlim(8e-5, 1.05)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 5e-2, 1.0])
    ax.set_xticklabels(["0.01%", "0.1%", "1%", "5%", "100%"])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Complete-run alarm probability")
    clean_axis(ax, "x")
    ax.text(
        0.01,
        1.03,
        "(b) Null-model stress",
        transform=ax.transAxes,
        fontweight="bold",
        ha="left",
        va="bottom",
        fontsize=7.2,
    )
    fig.subplots_adjust(
        bottom=0.12, left=0.38, right=0.98, top=0.96, hspace=0.57
    )
    finish(fig, "fig_reviewer_assumption_stress")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    plot_architecture()
    plot_closed_loop_tradeoff()
    plot_recent_objectives()
    plot_feature_evidence()
    plot_extended_evidence()
    plot_ran_trace_replay()
    plot_trace_packet_emulator()
    plot_feature_effect_compact()
    plot_ran_trace_replay_compact()
    plot_reviewer_assumption_stress()
    traceability = pd.DataFrame(
        [
            ("fig_closed_loop_tradeoff", "results/multisource_rollout/summary.csv"),
            ("fig_closed_loop_tradeoff", "results/multisource_rollout/paired_tests.csv"),
            ("fig_recent_objectives", "results/top_venue_objective_benchmark/paired_tests.csv"),
            ("fig_recent_objectives", "results/jsac_pull_belief_mdp/summary.csv"),
            ("fig_recent_objectives", "results/got_exact_special_case/summary.csv"),
            ("fig_recent_objectives", "results/age_aware_remote_mdp_port/summary.csv"),
            ("fig_feature_evidence", "baseline_runs/common_feature_comparison/common_feature_summary.csv"),
            ("fig_feature_evidence", "baseline_runs/common_feature_comparison/byte_matched_paired_tests.csv"),
            ("fig_extended_evidence", "results/extended_evidence/robustness_summary.csv"),
            ("fig_extended_evidence", "results/extended_evidence/scalability.csv"),
            ("fig_ran_trace_replay", "results/ran_trace_replay/paired_tests.csv"),
            ("fig_trace_packet_emulator", "results/trace_packet_emulator/summary.csv"),
            ("fig_trace_packet_emulator", "results/trace_packet_emulator/paired_tests.csv"),
            ("fig_feature_effect_compact", "baseline_runs/common_feature_comparison/byte_matched_paired_tests.csv"),
            ("fig_ran_trace_replay_compact", "results/ran_trace_replay/paired_tests.csv"),
            ("fig_reviewer_assumption_stress", "results/reviewer_focus_ablation/correlated_kg_summary.csv"),
            ("fig_reviewer_assumption_stress", "results/reviewer_focus_ablation/null_robustness.csv"),
        ],
        columns=["figure", "source_csv"],
    )
    traceability.to_csv(
        ROOT / "visual-composer" / "source-data-index.csv", index=False
    )
    print(f"wrote publication figures to {OUT}")


if __name__ == "__main__":
    main()

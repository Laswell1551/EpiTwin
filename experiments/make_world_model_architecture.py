"""Render Fig. 1: EpiTwin closed-loop architecture and evidence timing."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "figures"

NAVY = "#1F4E79"
BLUE = "#0072B2"
PALE_BLUE = "#EDF5FA"
ORANGE = "#E69F00"
PALE_ORANGE = "#FFF5E5"
GREEN = "#009E73"
PALE_GREEN = "#EAF7F2"
CHARCOAL = "#30343B"
MID = "#AEB5BC"
LIGHT = "#F4F5F6"
WHITE = "#FFFFFF"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output directory (default: repository figures directory)",
    )
    return parser.parse_args()


def rounded_box(
    ax,
    xy,
    width,
    height,
    title,
    body="",
    *,
    edge=CHARCOAL,
    face=WHITE,
    linewidth=0.9,
    title_color=None,
    title_size=7.7,
    body_size=7.2,
    title_offset=0.022,
    body_offset=0.076,
    zorder=3,
):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.012,
        y + height - title_offset,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=title_size,
        weight="semibold",
        color=title_color or edge,
        zorder=zorder + 1,
    )
    if body:
        ax.text(
            x + 0.012,
            y + height - body_offset,
            body,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=body_size,
            linespacing=1.16,
            color=CHARCOAL,
            zorder=zorder + 1,
        )
    return patch


def arrow(
    ax,
    start,
    end,
    *,
    color=CHARCOAL,
    dashed=False,
    linewidth=1.0,
    label=None,
    label_xy=None,
    label_color=None,
    mutation_scale=8,
    arrowstyle="-|>",
    connectionstyle="arc3,rad=0",
    zorder=2,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=(0, (3, 2)) if dashed else "solid",
        color=color,
        transform=ax.transAxes,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if label:
        x, y = label_xy or (
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2,
        )
        ax.text(
            x,
            y,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.2,
            weight="semibold",
            color=label_color or color,
            bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.7),
            zorder=zorder + 3,
        )
    return patch


def path_node(ax, center, label, *, width=0.052, edge=GREEN):
    x, y = center
    rounded_box(
        ax,
        (x - width / 2, y - 0.032),
        width,
        0.064,
        "",
        edge=edge,
        face=WHITE,
        linewidth=0.95,
        zorder=7,
    )
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.2,
        weight="semibold",
        color=CHARCOAL,
        zorder=9,
    )


def branch_pill(ax, xy, width, text, *, edge, face, text_color=CHARCOAL):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        0.050,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.85,
        transform=ax.transAxes,
        zorder=7,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + 0.025,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.2,
        weight="semibold",
        color=text_color,
        zorder=8,
    )


def draw_network(ax):
    nodes = (
        (0.030, 0.625),
        (0.060, 0.690),
        (0.105, 0.625),
        (0.045, 0.595),
        (0.102, 0.695),
    )
    edges = ((0, 1), (1, 4), (0, 3), (3, 2), (2, 4), (1, 2))
    for first, second in edges:
        a, b = nodes[first], nodes[second]
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=MID,
            linewidth=0.75,
            transform=ax.transAxes,
            zorder=5,
        )
    for x, y in nodes:
        ax.scatter(
            x,
            y,
            s=15,
            facecolor=WHITE,
            edgecolor=NAVY,
            linewidth=0.75,
            transform=ax.transAxes,
            zorder=6,
        )
    ax.text(
        0.068,
        0.545,
        r"state $x[t]$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.2,
        color=CHARCOAL,
        zorder=6,
    )


def architecture(out: Path):
    fig = plt.figure(figsize=(7.16, 3.35))
    ax = fig.add_axes([0.01, 0.270, 0.98, 0.715])
    ax.set_axis_off()

    # Closed-loop return is drawn first so it frames, rather than crosses, the modules.
    ax.plot(
        [0.895, 0.895, 0.068],
        [0.805, 0.925, 0.925],
        color=CHARCOAL,
        linewidth=1.15,
        transform=ax.transAxes,
        zorder=1,
    )
    arrow(
        ax,
        (0.068, 0.925),
        (0.068, 0.790),
        color=CHARCOAL,
        linewidth=1.15,
        mutation_scale=9,
        zorder=1,
    )
    ax.text(
        0.525,
        0.952,
        "future consequence shapes the next state and query value",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.4,
        weight="semibold",
        color=CHARCOAL,
        bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.8),
        zorder=4,
    )

    # Physical system and budgeted observation.
    rounded_box(
        ax,
        (0.006, 0.505),
        0.138,
        0.285,
        "Physical network",
        edge=NAVY,
        face=LIGHT,
        linewidth=0.95,
        title_color=NAVY,
        title_size=7.5,
    )
    draw_network(ax)
    rounded_box(
        ax,
        (0.006, 0.195),
        0.138,
        0.175,
        "Telemetry budget",
        r"$\sum c(q) \leq C[t]$",
        edge=BLUE,
        face=PALE_BLUE,
        linewidth=0.95,
        title_color=BLUE,
        body_offset=0.082,
    )
    arrow(
        ax,
        (0.068, 0.505),
        (0.068, 0.370),
        color=BLUE,
        linewidth=1.05,
        label="Observe",
        label_xy=(0.096, 0.438),
        label_color=BLUE,
        arrowstyle="->",
    )

    # EpiTwin contribution cascade: base -> trigger -> authorization.
    outer = FancyBboxPatch(
        (0.158, 0.075),
        0.420,
        0.805,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        facecolor=WHITE,
        edgecolor=NAVY,
        linewidth=1.10,
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(outer)
    ax.text(
        0.174,
        0.868,
        "EpiTwin: value → detect → authorize",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        weight="semibold",
        color=NAVY,
        zorder=6,
    )

    rounded_box(
        ax,
        (0.181, 0.655),
        0.374,
        0.145,
        "EpiSync — telemetry valuation",
        "Preventable decision-loss value",
        edge=BLUE,
        face=PALE_BLUE,
        linewidth=1.00,
        title_color=BLUE,
    )
    rounded_box(
        ax,
        (0.181, 0.455),
        0.374,
        0.140,
        "EpiSync-E — mismatch trigger",
        "Anytime-valid mismatch evidence",
        edge=ORANGE,
        face=PALE_ORANGE,
        linewidth=1.00,
        title_color="#A66700",
    )
    rounded_box(
        ax,
        (0.181, 0.115),
        0.374,
        0.285,
        "EpiTwin-SR — response authorization",
        edge=GREEN,
        face=PALE_GREEN,
        linewidth=1.40,
        title_color="#007A5A",
        title_size=7.9,
    )
    arrow(
        ax,
        (0.368, 0.655),
        (0.368, 0.595),
        color=ORANGE,
        dashed=True,
        linewidth=1.05,
        mutation_scale=8,
        zorder=5,
    )
    arrow(
        ax,
        (0.368, 0.455),
        (0.368, 0.400),
        color=GREEN,
        linewidth=1.15,
        mutation_scale=8,
        zorder=5,
    )

    ax.text(
        0.368,
        0.300,
        "Declared path?",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.2,
        weight="semibold",
        color="#007A5A",
        zorder=8,
    )
    centers = [0.218, 0.293, 0.368, 0.443, 0.518]
    labels = [r"$T[t]$", r"$B[t]$", r"$A[t]$", r"$S[t+1]$", r"$L[t+1:]$"]
    widths = [0.050, 0.050, 0.050, 0.062, 0.064]
    for index, (center, label, width) in enumerate(zip(centers, labels, widths)):
        path_node(ax, (center, 0.240), label, width=width)
        if index < len(centers) - 1:
            arrow(
                ax,
                (center + width / 2 + 0.003, 0.240),
                (centers[index + 1] - widths[index + 1] / 2 - 0.003, 0.240),
                color=GREEN,
                linewidth=0.95,
                mutation_scale=6,
                zorder=6,
            )
    branch_pill(
        ax,
        (0.202, 0.135),
        0.190,
        "YES → authorize response",
        edge=GREEN,
        face=WHITE,
        text_color="#007A5A",
    )
    branch_pill(
        ax,
        (0.400, 0.135),
        0.148,
        "NO → retain pure VoI",
        edge=MID,
        face=WHITE,
    )
    # Candidate reports enter the valuation layer without crossing other arrows.
    ax.plot(
        [0.144, 0.149, 0.149],
        [0.282, 0.282, 0.728],
        color=BLUE,
        linewidth=1.05,
        transform=ax.transAxes,
        zorder=2,
    )
    arrow(
        ax,
        (0.149, 0.728),
        (0.181, 0.728),
        color=BLUE,
        linewidth=1.05,
        mutation_scale=8,
        arrowstyle="->",
        zorder=2,
    )
    # Compact digital-twin control loop.
    rounded_box(
        ax,
        (0.620, 0.640),
        0.160,
        0.160,
        "Digital twin",
        "belief + rollout model",
        edge=NAVY,
        face=PALE_BLUE,
        linewidth=0.95,
        title_color=NAVY,
    )
    rounded_box(
        ax,
        (0.620, 0.345),
        0.160,
        0.135,
        "Controller",
        "future-loss decision",
        edge=CHARCOAL,
        face=LIGHT,
        linewidth=0.90,
    )
    rounded_box(
        ax,
        (0.825, 0.345),
        0.158,
        0.135,
        "Network action",
        r"actuation $a[t]$",
        edge=CHARCOAL,
        face=LIGHT,
        linewidth=0.90,
        body_offset=0.080,
    )
    rounded_box(
        ax,
        (0.825, 0.640),
        0.158,
        0.160,
        "Future consequence",
        "future state + loss",
        edge=CHARCOAL,
        face=LIGHT,
        linewidth=0.90,
        title_size=7.5,
    )

    arrow(
        ax,
        (0.555, 0.727),
        (0.620, 0.727),
        color=BLUE,
        linewidth=1.15,
        label=None,
        label_xy=(0.588, 0.758),
        label_color=BLUE,
        arrowstyle="->",
    )
    arrow(
        ax,
        (0.620, 0.670),
        (0.555, 0.525),
        color=ORANGE,
        dashed=True,
        linewidth=1.05,
        label=None,
        label_xy=(0.587, 0.586),
        label_color="#A66700",
        connectionstyle="arc3,rad=0.12",
    )
    arrow(
        ax,
        (0.700, 0.640),
        (0.700, 0.480),
        color=CHARCOAL,
        linewidth=1.15,
        label="Decide",
        label_xy=(0.735, 0.560),
    )
    arrow(
        ax,
        (0.780, 0.412),
        (0.825, 0.412),
        color=CHARCOAL,
        linewidth=1.15,
        label="Act",
        label_xy=(0.803, 0.447),
    )
    arrow(
        ax,
        (0.897, 0.480),
        (0.897, 0.640),
        color=CHARCOAL,
        linewidth=1.15,
        label="Consequence",
        label_xy=(0.932, 0.560),
    )

    # Timing semantics: evidence from slot t can only change slot t+1 acquisition.
    timing = fig.add_axes([0.02, 0.025, 0.96, 0.235])
    timing.set_xlim(0, 1)
    timing.set_ylim(0, 1)
    timing.axis("off")
    timing.add_patch(
        FancyBboxPatch(
            (0, 0.02),
            1,
            0.94,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor="#FAFAFA",
            edgecolor=MID,
            linewidth=0.75,
        )
    )
    timing.text(
        0.038,
        0.830,
        r"slot $t$",
        ha="left",
        va="center",
        fontsize=7.6,
        weight="semibold",
        color=NAVY,
    )
    timing.axvline(0.785, ymin=0.17, ymax=0.87, color=MID, linewidth=0.75, linestyle=(0, (2, 2)))
    timing.text(
        0.812,
        0.830,
        r"slot $t+1$",
        ha="left",
        va="center",
        fontsize=7.6,
        weight="semibold",
        color="#007A5A",
    )

    stage_x = [0.085, 0.285, 0.490, 0.685, 0.885]
    stage_text = [
        "Select query",
        "Store residual\n(pre-update)",
        "Update belief",
        "Update evidence\n(end of slot)",
        "Gate changes\nacquisition",
    ]
    stage_color = [BLUE, BLUE, BLUE, ORANGE, GREEN]
    for index, (x, text, color) in enumerate(zip(stage_x, stage_text, stage_color)):
        timing.scatter(
            [x],
            [0.580],
            s=24,
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.1,
            zorder=4,
        )
        timing.text(
            x,
            0.355,
            text,
            ha="center",
            va="center",
            fontsize=7.3,
            linespacing=1.28,
            weight="semibold" if index in (0, 4) else "normal",
            color=CHARCOAL,
        )
        if index < len(stage_x) - 1:
            next_color = ORANGE if index == 2 else GREEN if index == 3 else BLUE
            timing.annotate(
                "",
                xy=(stage_x[index + 1] - 0.026, 0.580),
                xytext=(x + 0.026, 0.580),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=next_color,
                    linewidth=0.95,
                    linestyle="--" if index >= 2 else "solid",
                    mutation_scale=8,
                ),
            )
    timing.text(
        0.500,
        0.110,
        "next-slot gate only",
        ha="center",
        va="center",
        fontsize=7.2,
        style="italic",
        color="#555B61",
    )

    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg"):
        fig.savefig(out / f"fig_architecture.{suffix}")
    fig.savefig(out / "fig_architecture.png", dpi=600)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    architecture(args.out.resolve())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the evidence-dense Fig. 4 variable-overhead mosaic.

The renderer reuses the validated data preparation and plotting primitives from
``experiments/make_tnsm_variable_overhead_figure.py``.  It changes only the
panel hierarchy: two wide frontier anchors above a compact operational-cost
block, paired-effect forest, and raw-seed distribution.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WIDTH_IN = 7.16
HEIGHT_IN = 4.55


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base(root: Path):
    experiments = root / "experiments"
    sys.path.insert(0, str(experiments))
    return importlib.import_module("make_tnsm_variable_overhead_figure")


def paired_effect_panel(ax: plt.Axes, tests: pd.DataFrame, base) -> None:
    full_tests = tests[
        (tests.scenario == "load_interference_shift")
        & (tests.metric == "decision_regret")
    ].set_index("baseline")
    methods = ("round_robin", "max_uncertainty", "efe_proxy", "voi_only")
    y = np.arange(len(methods))
    for yi, method in zip(y, methods):
        row = full_tests.loc[method]
        ax.errorbar(
            row.baseline_minus_target,
            yi,
            xerr=[
                [row.baseline_minus_target - row.ci95_low],
                [row.ci95_high - row.baseline_minus_target],
            ],
            color=base.COLOR[method],
            ecolor=base.COLOR[method],
            marker=base.MARKER[method],
            markerfacecolor=base.COLOR[method],
            markeredgecolor="white",
            markeredgewidth=0.45,
            capsize=2.0,
            capthick=0.72,
            elinewidth=0.9,
            markersize=4.8,
            zorder=4,
        )
    ax.axvline(
        0,
        color="#666666",
        linewidth=0.8,
        linestyle=(0, (3, 2)),
        zorder=1,
    )
    ax.set_yticks(y, [base.SHORT[method] for method in methods])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Baseline $-$ EpiSync-E regret\n"
        "(positive favours EpiSync-E)"
    )
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
    ax.tick_params(axis="both", length=2.2, width=0.65, pad=1.6)
    ax.margins(x=0.12, y=0.24)
    base.panel_letter(ax, "d", "Equal-overhead paired effects")


def seed_distribution_panel(ax: plt.Axes, runs: pd.DataFrame, base) -> None:
    shift = runs[runs.scenario == "load_interference_shift"]
    methods = (
        "round_robin",
        "max_uncertainty",
        "episync_egate",
        "voi_only",
        "efe_proxy",
    )
    arrays = [
        shift[shift.method == method].decision_regret.to_numpy(float)
        for method in methods
    ]
    if not all(len(values) == 20 for values in arrays):
        raise ValueError("Fig. 4(e) requires all 20 seeds for five methods.")
    positions = np.arange(len(methods))
    boxes = ax.boxplot(
        arrays,
        vert=False,
        positions=positions,
        showfliers=False,
        patch_artist=True,
        widths=0.42,
        manage_ticks=False,
        medianprops={"color": "#30343B", "linewidth": 1.0},
        whiskerprops={"color": "#7A7A7A", "linewidth": 0.75},
        capprops={"color": "#7A7A7A", "linewidth": 0.75},
    )
    rng = np.random.default_rng(20260730)
    for pos, values, patch, method in zip(
        positions, arrays, boxes["boxes"], methods
    ):
        patch.set_facecolor(base.COLOR[method])
        patch.set_alpha(0.13 if method != "episync_egate" else 0.20)
        patch.set_edgecolor(base.COLOR[method])
        patch.set_linewidth(1.1 if method == "episync_egate" else 0.8)
        jitter = rng.uniform(-0.10, 0.10, len(values))
        ax.scatter(
            values,
            pos + jitter,
            s=7.5,
            color=base.COLOR[method],
            edgecolor="white",
            linewidth=0.25,
            alpha=0.48,
            zorder=3,
        )
    ax.set_yticks(positions, [base.SHORT[method] for method in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Per-seed decision regret ($\\downarrow$)")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
    ax.tick_params(axis="both", length=2.2, width=0.65, pad=1.6)
    ax.margins(x=0.08, y=0.20)
    base.panel_letter(ax, "e", "Full-report seed variability")


def render(root: Path, out: Path) -> tuple[Path, dict]:
    base = load_base(root)
    results = root / "results" / "reference" / "tnsm_variable_overhead"
    out.mkdir(parents=True, exist_ok=True)
    source = out / "source_data" / "variable_overhead"

    summary_path = results / "summary.csv"
    tests_path = results / "paired_tests.csv"
    runs_path = results / "runs.csv"
    pareto_path = results / "pareto.csv"
    input_paths = (summary_path, tests_path, runs_path, pareto_path)
    summary = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    pareto = pd.read_csv(pareto_path)
    frontier = base.build_frontier_source(runs)
    base.validate_frontier_source(frontier, summary)

    if len(runs) != 560:
        raise ValueError("The frozen variable-overhead campaign must have 560 runs.")
    if not runs.groupby(["scenario", "method"]).seed.nunique().eq(20).all():
        raise ValueError("Every scenario/method cell must contain 20 paired seeds.")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": 7.2,
            "axes.labelsize": 7.3,
            "axes.titlesize": 8.35,
            "axes.linewidth": 0.72,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    grid = fig.add_gridspec(
        2,
        6,
        height_ratios=(1.10, 0.90),
        left=0.078,
        right=0.988,
        bottom=0.105,
        top=0.805,
        wspace=0.95,
        hspace=0.72,
    )
    ax_a = fig.add_subplot(grid[0, 0:3])
    ax_b = fig.add_subplot(grid[0, 3:6])
    cost_grid = grid[1, 0:2].subgridspec(2, 1, hspace=0.13)
    ax_c_delay = fig.add_subplot(cost_grid[0])
    ax_c_sla = fig.add_subplot(cost_grid[1], sharex=ax_c_delay)
    ax_d = fig.add_subplot(grid[1, 2:4])
    ax_e = fig.add_subplot(grid[1, 4:6])

    base.frontier_panel(
        ax_a,
        frontier,
        "a",
        "Decision regret ($\\downarrow$)",
        anchor=True,
        log_y=True,
    )
    base.panel_letter(ax_a, "a", "Nominal management frontier")
    base.add_pareto_rings(
        ax_a, frontier, pareto, "a", "nominal", anchor=True
    )

    base.frontier_panel(
        ax_b,
        frontier,
        "b",
        "Decision regret ($\\downarrow$)",
        anchor=True,
        log_y=True,
    )
    base.panel_letter(ax_b, "b", "Shifted management frontier")
    base.add_pareto_rings(
        ax_b,
        frontier,
        pareto,
        "b",
        "load_interference_shift",
        anchor=True,
    )

    base.frontier_panel(
        ax_c_delay,
        frontier,
        "c",
        "Mean delay\n(slots)",
        anchor=False,
    )
    ax_c_delay.set_xlabel("")
    ax_c_delay.tick_params(axis="x", labelbottom=False)
    ax_c_delay.margins(y=0.22)
    base.panel_letter(ax_c_delay, "c", "Operational cost")

    base.frontier_panel(
        ax_c_sla,
        frontier,
        "d",
        "Head-delay\nSLA viol.",
        anchor=False,
    )
    ax_c_sla.yaxis.set_major_formatter(
        mpl.ticker.PercentFormatter(xmax=1.0, decimals=0)
    )
    ax_c_sla.margins(y=0.22)

    paired_effect_panel(ax_d, tests, base)
    seed_distribution_panel(ax_e, runs, base)

    family_handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=base.COLOR["tt"],
            marker="D",
            markerfacecolor="white",
            linewidth=1.5,
            label="TT-INT threshold",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color=base.COLOR["periodic"],
            marker="o",
            linestyle=(0, (4, 2)),
            linewidth=1.5,
            label="AIDITA periodic",
        ),
    ]
    method_handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=base.COLOR[method],
            marker=base.MARKER[method],
            linestyle="none",
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=6.1 if method == "episync_egate" else 4.7,
            label=base.SHORT[method],
        )
        for method in base.FULL
    ]
    pareto_handle = mpl.lines.Line2D(
        [],
        [],
        color="#30343B",
        marker="o",
        markerfacecolor="none",
        linestyle="none",
        markersize=5.1,
        label="Pareto point",
    )
    fig.legend(
        handles=[
            family_handles[0],
            method_handles[2],
            family_handles[1],
            method_handles[3],
            method_handles[0],
            method_handles[4],
            method_handles[1],
            pareto_handle,
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        handletextpad=0.40,
        columnspacing=0.85,
        borderaxespad=0.0,
    )
    fig.text(
        0.5,
        0.865,
        "Whiskers are marginal 95% Student-t CIs over the same 20 paired seeds; "
        "all operating points and negative comparisons are retained.",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#555555",
    )

    stem = out / "fig_tnsm_variable_overhead"
    pdf_path = stem.with_suffix(".pdf")
    svg_path = stem.with_suffix(".svg")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)

    base.write_table(summary, pareto, out)
    source_hashes = base.save_source_data(
        source,
        summary,
        tests,
        pareto,
        runs,
        frontier,
        input_paths,
    )
    manifest = {
        "figure": stem.name,
        "paper_figure_number": "Fig. 4",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "renderer": "experiments/render_fig4_v4.py",
        "canvas_inches": [WIDTH_IN, HEIGHT_IN],
        "layout": (
            "two wide frontier anchors above an operational-cost strip, "
            "paired-effect forest, and raw-seed distribution"
        ),
        "panels": {
            "a": "nominal decision-regret/report frontier",
            "b": "shifted decision-regret/report frontier",
            "c": "aligned packet-delay and SLA strips",
            "d": "equal-overhead paired effects",
            "e": "all 20 full-report seed outcomes",
        },
        "run_rows": int(len(runs)),
        "paired_seeds_per_cell": 20,
        "inputs_sha256": {
            str(path.relative_to(root)).replace("\\", "/"): sha256(path)
            for path in input_paths
        },
        "source_data_sha256": source_hashes,
        "outputs_sha256": {
            path.name: sha256(path)
            for path in (pdf_path, svg_path, png_path)
        },
        "no_fabrication": (
            "All coordinates, intervals, Pareto flags, and seed points are "
            "copied from or deterministically recomputed from frozen inputs."
        ),
    }
    manifest_path = out / "fig_tnsm_variable_overhead_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return stem, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stem, manifest = render(args.root.resolve(), args.out.resolve())
    print(stem.with_suffix(".pdf"))
    print(json.dumps({"canvas_inches": manifest["canvas_inches"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

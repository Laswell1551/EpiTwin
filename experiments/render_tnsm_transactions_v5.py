"""Render the Transactions-v5 main/supplement figures for EpiTwin.

This wrapper changes evidence hierarchy, geometry, typography, and colour
semantics only.  Every plotted value is loaded from the frozen project results
and validated by the existing v4 derivation functions.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BLUE = "#1F4E79"
BLUE_PALE = "#E7EFF6"
CHARCOAL = "#30343B"
GREY_1 = "#555C64"
GREY_2 = "#7B838C"
GREY_3 = "#A0A7AF"
LIGHT_GREY = "#E2E5E8"
PALE_GREY = "#F4F5F6"
ORANGE = "#D97706"
ORANGE_PALE = "#FBEBDD"
TEAL = "#2A7F73"
WHITE = "#FFFFFF"
MIN_FONT_PT = 7.2
PNG_DPI = 600


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def manifest_key(path: Path) -> str:
    """Return a stable repository-relative key without leaking host paths."""

    resolved = path.resolve()
    repository = Path(__file__).resolve().parents[1]
    try:
        return resolved.relative_to(repository).as_posix()
    except ValueError:
        return f"external/{resolved.name}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure_transactions_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans"],
            "font.size": 7.6,
            "axes.labelsize": 7.8,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.4,
            "figure.titlesize": 9.0,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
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


def enforce_minimum_text(fig: plt.Figure, minimum: float = MIN_FONT_PT) -> None:
    # Matplotlib creates some tick labels lazily; instantiate them before the
    # final-size typography audit and then raise every quantitative axis.
    fig.canvas.draw()
    for axis in fig.axes:
        axis.tick_params(axis="both", which="both", labelsize=minimum)
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() and text.get_fontsize() < minimum:
            text.set_fontsize(minimum)


def relabel_panel(fig: plt.Figure, old: str, new: str) -> None:
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() == old:
            text.set_text(new)


def save_bundle(fig: plt.Figure, out: Path, stem: str) -> dict[str, Path]:
    enforce_minimum_text(fig)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": out / f"{stem}.pdf",
        "svg": out / f"{stem}.svg",
        "png": out / f"{stem}.png",
    }
    fig.savefig(paths["pdf"])
    fig.savefig(paths["svg"])
    fig.savefig(paths["png"], dpi=600)
    plt.close(fig)
    return paths


def write_manifest(
    out: Path,
    stem: str,
    size: tuple[float, float],
    panels: dict[str, str],
    inputs: Iterable[Path],
    outputs: dict[str, Path],
    layout: str,
) -> None:
    existing_inputs = [Path(path) for path in inputs if Path(path).is_file()]
    payload = {
        "figure": stem,
        "renderer": Path(__file__).name,
        "visual_revision": "transactions-v5",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure_size_inches": list(size),
        "minimum_font_pt": MIN_FONT_PT,
        "png_dpi": PNG_DPI,
        "layout": layout,
        "panels": panels,
        "input_sha256": {manifest_key(path): sha256(path) for path in existing_inputs},
        "outputs_sha256": {kind: sha256(path) for kind, path in outputs.items()},
        "data_integrity": (
            "Layout, label hierarchy, and displayed audit checks are revised. "
            "Values, intervals, and check counts are loaded from frozen inputs "
            "and deterministic derivations; no values are inferred, "
            "interpolated, or altered."
        ),
    }
    (out / f"{stem}_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def render_fig4(root: Path, out: Path, supplement: Path) -> None:
    exp = root / "experiments"
    v4 = load_module(exp / "render_tnsm_variable_overhead_v4.py", "var_v4")
    base = v4.load_base(root)
    base.COLOR.update(
        {
            "round_robin": CHARCOAL,
            "max_uncertainty": GREY_2,
            "efe_proxy": GREY_1,
            "voi_only": GREY_3,
            "episync_egate": BLUE,
            "tt": GREY_1,
            "periodic": GREY_3,
        }
    )
    base.MARKER.update(
        {
            "round_robin": "s",
            "max_uncertainty": "^",
            "efe_proxy": "P",
            "voi_only": "o",
            "episync_egate": "D",
        }
    )
    configure_transactions_style()
    results = root / "results" / "reference" / "tnsm_variable_overhead"
    summary_path = results / "summary.csv"
    tests_path = results / "paired_tests.csv"
    runs_path = results / "runs.csv"
    pareto_path = results / "pareto.csv"
    summary = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    pareto = pd.read_csv(pareto_path)
    frontier = base.build_frontier_source(runs)
    base.validate_frontier_source(frontier, summary)

    size = (7.16, 4.05)
    fig = plt.figure(figsize=size)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.0, 0.78),
        left=0.082,
        right=0.99,
        bottom=0.105,
        top=0.855,
        wspace=0.28,
        hspace=0.63,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    cost_grid = grid[1, :].subgridspec(1, 2, wspace=0.25)
    ax_c1 = fig.add_subplot(cost_grid[0, 0])
    ax_c2 = fig.add_subplot(cost_grid[0, 1], sharex=ax_c1)

    base.frontier_panel(ax_a, frontier, "a", "Decision regret (↓)", anchor=True, log_y=True)
    base.panel_letter(ax_a, "a", "Nominal management frontier")
    base.add_pareto_rings(ax_a, frontier, pareto, "a", "nominal", anchor=True)
    base.frontier_panel(ax_b, frontier, "b", "Decision regret (↓)", anchor=True, log_y=True)
    base.panel_letter(ax_b, "b", "Shifted management frontier")
    base.add_pareto_rings(
        ax_b, frontier, pareto, "b", "load_interference_shift", anchor=True
    )
    base.frontier_panel(ax_c1, frontier, "c", "Mean packet delay (slots)", anchor=False)
    base.frontier_panel(
        ax_c2, frontier, "d", "Head-delay SLA violation", anchor=False
    )
    ax_c2.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    ax_c1.set_title("Packet delay", loc="left", fontsize=8.5, fontweight="semibold", pad=5)
    ax_c2.set_title("SLA violation", loc="left", fontsize=8.5, fontweight="semibold", pad=5)
    fig.text(
        0.082,
        0.405,
        "(c)",
        fontsize=9.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        0.115,
        0.405,
        "Operational cost at the same report rates",
        fontsize=8.8,
        fontweight="semibold",
        ha="left",
        va="bottom",
    )

    handles = [
        Line2D([], [], color=GREY_1, marker="D", markerfacecolor="white", label="TT-INT threshold"),
        Line2D([], [], color=GREY_3, marker="o", linestyle=(0, (4, 2)), label="AIDITA periodic"),
        Line2D([], [], color=CHARCOAL, marker="s", linestyle="none", label="RR/AoI"),
        Line2D([], [], color=GREY_2, marker="^", linestyle="none", label="Uncertainty"),
        Line2D([], [], color=GREY_1, marker="P", linestyle="none", label="EFE"),
        Line2D([], [], color=GREY_3, marker="o", linestyle="none", label="Pure VoI"),
        Line2D([], [], color=BLUE, marker="D", linestyle="none", label="EpiSync-E"),
        Line2D([], [], color=CHARCOAL, marker="o", markerfacecolor="none", linestyle="none", label="Pareto point"),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=0.9,
        handletextpad=0.4,
    )
    stem = "fig_tnsm_variable_overhead"
    outputs = save_bundle(fig, out, stem)
    write_manifest(
        out,
        stem,
        size,
        {
            "a": "nominal management frontier",
            "b": "shifted management frontier",
            "c": "delay and SLA cost at aligned reporting rates",
        },
        (summary_path, tests_path, runs_path, pareto_path),
        outputs,
        "two management frontiers above one full-width operational-cost panel",
    )

    sup_size = (7.16, 2.75)
    fig = plt.figure(figsize=sup_size)
    grid = fig.add_gridspec(
        1, 2, left=0.10, right=0.985, bottom=0.20, top=0.88, wspace=0.42
    )
    ax_1 = fig.add_subplot(grid[0, 0])
    ax_2 = fig.add_subplot(grid[0, 1])
    v4.paired_effect_panel(ax_1, tests, base)
    v4.seed_distribution_panel(ax_2, runs, base)
    relabel_panel(fig, "(d)", "(a)")
    relabel_panel(fig, "(e)", "(b)")
    save_bundle(fig, supplement, "fig_tnsm_variable_overhead_diagnostics")


def render_fig5(root: Path, out: Path, supplement: Path) -> None:
    module = load_module(
        root / "experiments" / "render_tnsm_slice_service_v4.py", "slice_v4"
    )
    module.COLOR.update({method: GREY_2 for method in module.ORDER})
    module.COLOR.update(
        {
            "full_state_oracle": CHARCOAL,
            "episync_egate": BLUE,
            "voi_only": GREY_3,
            "static_peak": ORANGE,
        }
    )
    input_paths, frames = module.load_inputs(root)
    selected = module.validate_inputs(frames)
    used_metrics = (
        "sla_violation",
        "resource_waste",
        *module.SLA_COLUMNS,
        *module.WASTE_COLUMNS,
    )
    module.validate_summary(selected, frames["summary"], used_metrics)
    module.validate_fixed_level_identity(selected)
    heatmap = module.build_heatmap_source(selected)
    arrows = module.build_budget_arrow_source(selected)
    dumbbell = module.build_dumbbell_source(selected)
    configure_transactions_style()

    size = (7.16, 4.55)
    fig = plt.figure(figsize=size)
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.12, 0.88),
        left=0.175,
        right=0.988,
        bottom=0.10,
        top=0.91,
        wspace=0.24,
        hspace=0.48,
    )
    left = outer[0, 0].subgridspec(2, 1, height_ratios=(0.89, 0.11), hspace=0.20)
    right = outer[0, 1].subgridspec(2, 1, height_ratios=(0.89, 0.11), hspace=0.20)
    ax_a = fig.add_subplot(left[0])
    cax_a = fig.add_subplot(left[1])
    ax_b = fig.add_subplot(right[0], sharey=ax_a)
    cax_b = fig.add_subplot(right[1])
    ax_c = fig.add_subplot(outer[1, :])
    cbar_position = cax_b.get_position()
    cax_b.set_position(
        [cbar_position.x0, cbar_position.y0, cbar_position.width - 0.012, cbar_position.height]
    )
    module.heatmap_panel(
        ax_a, cax_a, heatmap, "sla_mean", "a", "Per-slice SLA violation", show_y=True
    )
    module.heatmap_panel(
        ax_b, cax_b, heatmap, "waste_mean", "b", "Per-slice resource waste", show_y=False
    )
    module.budget_arrow_panel(ax_c, arrows)
    # Keep every frozen trajectory and endpoint, but reserve direct labels for
    # the focal method, strong comparators, and the salient failure case. The
    # two unlabeled methods remain fully visible here and named in panels a--b.
    for annotation in list(ax_c.texts):
        if annotation.get_text() in {"Max unc.", "RR/AoI"}:
            annotation.remove()
    stem = "fig_tnsm_slice_service_atlas"
    outputs = save_bundle(fig, out, stem)
    write_manifest(
        out,
        stem,
        size,
        {
            "a": "budget-two per-slice SLA matrix",
            "b": "budget-two per-slice waste matrix",
            "c": "budget-one to budget-two worst-slice SLA/waste tradeoff",
        },
        input_paths.values(),
        outputs,
        "two aligned matrices above one full-width budget-transition panel",
    )

    sup_size = (7.16, 3.55)
    fig, ax = plt.subplots(figsize=sup_size)
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.16, top=0.88)
    module.dumbbell_panel(ax, dumbbell)
    relabel_panel(fig, "(d)", "(a)")
    save_bundle(fig, supplement, "fig_tnsm_slice_aggregate_diagnostic")


def draw_route_v5(ax: plt.Axes, module: Any) -> None:
    """Draw an explicit and symmetric yes/no structural-routing branch."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.text(0.0, 1.03, "(a)", fontsize=9.0, fontweight="bold", va="bottom")
    ax.text(
        0.045,
        1.03,
        "Structural eligibility precedes response",
        fontsize=8.8,
        fontweight="semibold",
        va="bottom",
    )
    module.add_box(
        ax, (0.02, 0.35), 0.15, 0.36, "Mismatch alarm", PALE_GREY, CHARCOAL, 7.4
    )
    module.add_box(
        ax,
        (0.22, 0.25),
        0.27,
        0.56,
        "Declared path?\nT → B → A → S′ → L",
        BLUE_PALE,
        BLUE,
        7.4,
    )
    module.add_box(
        ax, (0.59, 0.57), 0.18, 0.28, "Reachable\nuse EpiSync-E", BLUE_PALE, BLUE, 7.4
    )
    module.add_box(
        ax,
        (0.59, 0.13),
        0.18,
        0.28,
        "No declared path\nretain Pure VoI",
        ORANGE_PALE,
        ORANGE,
        7.4,
    )
    arrow = dict(arrowstyle="-|>", color=CHARCOAL, linewidth=0.85, mutation_scale=8)
    ax.annotate("", xy=(0.22, 0.53), xytext=(0.17, 0.53), xycoords=ax.transAxes, arrowprops=arrow)
    ax.annotate("", xy=(0.59, 0.70), xytext=(0.49, 0.64), xycoords=ax.transAxes, arrowprops=arrow)
    ax.annotate("", xy=(0.59, 0.27), xytext=(0.49, 0.40), xycoords=ax.transAxes, arrowprops=arrow)
    ax.text(0.54, 0.70, "yes", fontsize=7.2, color=BLUE, ha="center", va="bottom")
    ax.text(0.54, 0.29, "no", fontsize=7.2, color=ORANGE, ha="center", va="top")

    chips = (
        (0.83, 0.70, "Controlled: 2 edges", BLUE, BLUE_PALE),
        (0.83, 0.48, "Packet: 1 edge", BLUE, BLUE_PALE),
        (0.83, 0.26, "RAN replay: 0 edges", GREY_2, PALE_GREY),
    )
    for x, y, label, edge, face in chips:
        ax.text(
            x,
            y,
            label,
            fontsize=7.2,
            color=edge,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.55,
            ),
        )
    ax.text(
        0.02,
        0.015,
        "Declared-path eligibility only; reachability does not certify benefit.",
        fontsize=7.2,
        fontstyle="italic",
        color=GREY_2,
        ha="left",
        va="bottom",
    )


def render_fig6_fig7(root: Path, out: Path, supplement: Path) -> None:
    module = load_module(
        root / "experiments" / "render_tnsm_actionability_structural_v4.py",
        "action_v4",
    )
    configure_transactions_style()
    module.BLUE = BLUE
    module.PALE_BLUE = BLUE_PALE
    module.MAGENTA = BLUE
    module.PALE_MAGENTA = BLUE_PALE
    module.ORANGE = ORANGE
    module.PALE_ORANGE = ORANGE_PALE
    module.ROUTE_SPEC["inflation"]["color"] = ORANGE
    module.ROUTE_SPEC["inflation"]["pale"] = ORANGE_PALE
    for route in ("dual", "shadow"):
        module.ROUTE_SPEC[route]["color"] = GREY_1 if route == "dual" else GREY_2
        module.ROUTE_SPEC[route]["pale"] = PALE_GREY
    module.DOMAIN_STYLE["controlled"].update(color=BLUE, pale=BLUE_PALE)
    module.DOMAIN_STYLE["packet"].update(color=BLUE, pale=BLUE_PALE)
    module.DOMAIN_STYLE["ran"].update(color=GREY_2, pale=PALE_GREY)

    effects6, ledger6, diagnostics6, gates6, inputs6 = module.derive_fig6(root)
    _seed7, summary7, coprimary7, identity7, decision7, inputs7 = module.derive_fig7(root)

    original_save = module.save_exact_bundle

    def normalized_save(fig: plt.Figure, stem: Path) -> None:
        replacements = {
            "Route / clock": "Route",
            "Domain counts": "Exposure / clock",
            "switch / decision": "",
            "max log-e": "log-e",
            "A / R = alarm / response": "A/R: alarms/responses",
            "Pure VoI - route regret (% of Pure VoI; positive favors route)": (
                "Paired regret effect (% of Pure VoI)\npositive favors route"
            ),
            "Locked gates: all three routes fail": (
                "Locked gates: P pass · F fail · — N/A"
            ),
            "P pass | F fail | -- N/A": "",
            (
                "Development evidence only (n=5 per task). Negative and null "
                "results are retained; promotion was not granted."
            ): "",
        }
        for text in fig.findobj(mpl.text.Text):
            if text.get_text() in replacements:
                text.set_text(replacements[text.get_text()])
            x, y = text.get_position()
            if np.isclose(x, 0.91):
                text.set_x(0.855)
            if text.get_text() == "P pass | F fail | -- N/A":
                text.set_text("P = pass · F = fail · — = N/A")
                text.set_y(0.405)
            if "\n" in text.get_text() and all(
                token in text.get_text() for token in ("C ", "R ", "P ")
            ):
                text.set_linespacing(1.12)
        if len(fig.axes) >= 2:
            fig.axes[0].set_position([0.125, 0.145, 0.43, 0.77])
            fig.axes[1].set_position([0.585, 0.145, 0.40, 0.77])
        enforce_minimum_text(fig)
        original_save(fig, stem)

    module.save_exact_bundle = normalized_save
    module.FIG6_SIZE = (7.16, 3.70)
    module.render_fig6(effects6, ledger6, diagnostics6, gates6, out)
    fig6_outputs = {
        ext: out / f"{module.FIG6_STEM}.{ext}" for ext in ("pdf", "svg", "png")
    }
    write_manifest(
        out,
        module.FIG6_STEM,
        module.FIG6_SIZE,
        {
            "a": "all 18 retained development-task effects",
            "b": "route activity, evidence ceiling, and promotion-gate ledger",
        },
        inputs6,
        fig6_outputs,
        "one forest plot and one compact route audit",
    )

    size = (7.16, 4.05)
    fig = plt.figure(figsize=size)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=(0.23, 0.77),
        left=0.13,
        right=0.988,
        bottom=0.115,
        top=0.95,
        hspace=0.28,
    )
    route_ax = fig.add_subplot(outer[0])
    lower = outer[1].subgridspec(1, 2, width_ratios=(0.68, 0.32), wspace=0.23)
    forest_ax = fig.add_subplot(lower[0])
    identity_ax = fig.add_subplot(lower[1])
    draw_route_v5(route_ax, module)
    module.draw_fig7_forest(forest_ax, summary7)
    module.draw_fig7_identity(identity_ax, identity7)
    relabel_panel(fig, "(d)", "(c)")
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() == (
            "Pure VoI - EpiTwin-SR (% of Pure VoI; positive favors EpiTwin-SR)"
        ):
            text.set_text(
                "Paired regret reduction (% of Pure VoI; ↑ favors EpiTwin-SR)"
            )
    stem = module.FIG7_STEM
    outputs = save_bundle(fig, out, stem)
    write_manifest(
        out,
        stem,
        size,
        {
            "a": "declared structural routing rule",
            "b": "paired relative effect across ten task cells",
            "c": "identity and structural-witness checks",
        },
        inputs7,
        outputs,
        "routing band above confirmatory forest and identity ledger",
    )

    sup_size = (7.16, 2.70)
    fig, ax = plt.subplots(figsize=sup_size)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.20, top=0.84)
    module.draw_fig7_seed_strip(ax, coprimary7, decision7)
    relabel_panel(fig, "(c)", "(a)")
    save_bundle(fig, supplement, "fig_tnsm_causal_seed_effects")


def render_fig8_fig9(root: Path, out: Path, supplement: Path) -> None:
    module = load_module(
        root / "experiments" / "render_tnsm_robustness_5glena_v4.py",
        "robust_v4",
    )
    configure_transactions_style()
    module.BLUE = BLUE
    module.MAGENTA = BLUE
    module.SKY = GREY_3
    module.BROWN = GREY_2
    module.ORANGE = ORANGE
    module.CHARCOAL = CHARCOAL
    module.GREY = GREY_2
    module.MID_GREY = GREY_3
    module.LIGHT_GREY = LIGHT_GREY
    module.PALE_GREY = PALE_GREY
    module.TEAL = TEAL
    module.FIG8_BASELINE_STYLE = {
        "aif_efe_proxy": (GREY_1, "P", "EFE proxy", -0.20),
        "max_uncertainty": (GREY_2, "^", "Max uncertainty", 0.0),
        "episync_voi": (GREY_3, "o", "Pure VoI", 0.20),
    }
    module.FIG8_NULL_COLOR = {
        "iid_gaussian": BLUE,
        "correlated_full_whitening": BLUE,
        "correlated_diagonal_whitening": ORANGE,
        "ar1_time_correlation": ORANGE,
        "student_t5": ORANGE,
        "one_percent_bursts": ORANGE,
    }
    module.FIG8_GATE_STYLE = {
        2: (GREY_2, "o", -0.18),
        3: (BLUE, "s", 0.0),
        4: (GREY_1, "^", 0.18),
    }
    module.FIG8_STANDARD_METHOD = {
        "max_uncertainty": (GREY_2, "^", "Max uncertainty"),
        "aif_efe_proxy": (GREY_1, "P", "EFE proxy"),
        "episync": (BLUE, "o", "EpiSync"),
    }
    module.FIG8_CORRELATED_METHOD = {
        "closed_form_diagonal": (BLUE, "o", "Diagonal closed form"),
        "quadrature_correlated_kg": (ORANGE, "s", "Correlated quadrature"),
    }
    data8 = module.load_fig8_data(root)

    size8 = (7.16, 4.05)
    fig = plt.figure(figsize=size8)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.0, 0.82),
        left=0.13,
        right=0.985,
        bottom=0.10,
        top=0.94,
        wspace=0.45,
        hspace=0.58,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    module.plot_fig8_impairment(ax_a, data8.impairment)
    module.plot_fig8_null(ax_b, data8.null_stress)
    module.plot_fig8_gate(ax_c, data8.gate_sensitivity)
    ax_c.set_xlabel("Candidate - locked regret (positive = worse)")
    for text in ax_c.texts:
        if text.get_text() == "(c)":
            text.set_x(-0.12)
    ax_c.legend(
        loc="upper right",
        ncol=3,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.7,
        borderaxespad=0.25,
    )
    for text in ax_b.texts:
        if text.get_text() == r"$\alpha=2.5\%$":
            text.set_text(r"e-process $\alpha=2.5\%$")
            text.set_transform(ax_b.get_xaxis_transform())
            text.set_position((2.65, 0.97))
            text.set_ha("left")
            text.set_va("top")
    alpha_values = data8.null_stress["nominal_alpha"].drop_duplicates().to_numpy(float)
    if len(alpha_values) != 1 or not np.isclose(alpha_values[0], 0.025):
        raise ValueError("Fig. 8 requires the locked alpha=delta=0.025 configuration.")
    complete_run_bound_pct = 200.0 * float(alpha_values[0])
    ax_b.axvline(
        complete_run_bound_pct,
        color=CHARCOAL,
        linewidth=0.9,
        linestyle=(0, (1.2, 1.8)),
        zorder=1,
    )
    ax_b.text(
        complete_run_bound_pct * 1.07,
        0.80,
        r"run bound $\alpha+\delta=5\%$",
        transform=ax_b.get_xaxis_transform(),
        fontsize=7.2,
        color=CHARCOAL,
        ha="left",
        va="top",
    )
    stem8 = "fig_tnsm_robustness_scaling"
    outputs8 = save_bundle(fig, out, stem8)
    write_manifest(
        out,
        stem8,
        size8,
        {
            "a": "paired impairment effects",
            "b": "complete-run null stress with alpha and alpha-plus-delta references",
            "c": "locked-gate sensitivity",
        },
        data8.input_paths,
        outputs8,
        "two boundary panels above one full-width gate-sensitivity panel",
    )

    sup_size = (7.16, 3.25)
    fig = plt.figure(figsize=sup_size)
    grid = fig.add_gridspec(
        1, 2, left=0.10, right=0.985, bottom=0.17, top=0.89, wspace=0.38
    )
    ax_d = fig.add_subplot(grid[0, 0])
    latency = grid[0, 1].subgridspec(1, 2, width_ratios=(1.28, 0.92), wspace=0.24)
    ax_e1 = fig.add_subplot(latency[0, 0])
    ax_e2 = fig.add_subplot(latency[0, 1], sharey=ax_e1)
    module.plot_fig8_correlation_matrix(ax_d, data8.correlation)
    module.plot_fig8_latency(
        ax_e1, ax_e2, data8.standard_latency, data8.correlated_latency
    )
    relabel_panel(fig, "(d)", "(a)")
    relabel_panel(fig, "(e)", "(b)")
    save_bundle(fig, supplement, "fig_tnsm_approximation_runtime_diagnostics")

    data9 = module.load_fig9_data(root)

    def load_oran_integrity() -> tuple[pd.DataFrame, list[Path]]:
        summary_path = (
            root
            / "results"
            / "reference"
            / "oran_phase0_integrity"
            / "summary.json"
        )
        record = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            record.get("schema_version") != 1
            or record.get("status") != "paper_evidence_eligible_protocol_only"
            or not record.get("paper_evidence_eligible", False)
            or record.get("normalization_status") != "frozen"
        ):
            raise ValueError("Native O-RAN summary is not paper-evidence eligible.")

        topology = record["topology"]
        if (
            int(topology["ues_attached"]) != 1
            or "single S-NSSAI" not in str(record["scope"])
        ):
            raise ValueError("Native O-RAN scope is not the locked single-UE setup.")

        xapp = record["xapp_active_counts"]
        packet_capture = record["pcap_active_counts"]
        xapp_counts = (
            int(xapp["kpm_indications"]),
            int(xapp["control_requests"]),
            int(xapp["control_acknowledgements"]),
        )
        packet_capture_counts = (
            int(packet_capture["kpm_indications"]),
            int(packet_capture["control_requests"]),
            int(packet_capture["control_acknowledgements"]),
        )
        if xapp_counts != (104, 104, 104) or packet_capture_counts != xapp_counts:
            raise ValueError("Native O-RAN active-window counts do not reconcile.")

        failures = int(record["control_failures"])
        termination = record["termination_window"]
        termination_count = int(termination["indication_count"])
        termination_frame = int(termination["indication_frame"])
        if (
            failures != 0
            or termination_count != 1
            or int(termination["delete_request_frame"]) != 317
            or termination_frame != 318
            or int(termination["delete_response_frame"]) != 319
        ):
            raise ValueError("Native O-RAN failure or termination-window audit failed.")

        rows = pd.DataFrame(
            [
                {
                    "group": "O-RAN",
                    "check": "KPM / control / acknowledgement",
                    "observed": "/".join(map(str, xapp_counts)),
                },
                {
                    "group": "O-RAN",
                    "check": "Active packet-capture match",
                    "observed": "/".join(map(str, packet_capture_counts)),
                },
                {
                    "group": "O-RAN",
                    "check": "Failures / termination-window",
                    "observed": (
                        f"{failures} / {termination_count} (f{termination_frame})"
                    ),
                },
            ]
        )
        return rows, [summary_path]

    oran_audit, oran_input_paths = load_oran_integrity()
    module.FIG9_GROUPS = (
        ("oracle", ("oracle",), "Full-state oracle", CHARCOAL, "D"),
        ("rr", ("rr",), "Round robin", GREY_1, "s"),
        ("efe", ("efe",), "EFE proxy", GREY_2, "P"),
        ("fixed", ("fixed",), "Fixed reserve-one", GREY_3, "^"),
        ("episync_voi", ("episync", "voi"), "EpiSync-E = VoI", BLUE, "o"),
        ("aoi_uncertainty", ("aoi", "uncertainty"), "AoI = uncertainty", GREY_3, "v"),
    )
    module.FIG9_GROUP_BY_KEY = {item[0]: item for item in module.FIG9_GROUPS}
    module.FIG9_REPRESENTATIVE = {
        group: methods[0]
        for group, methods, _label, _color, _marker in module.FIG9_GROUPS
    }

    def draw_fig9_ledger(
        ax: plt.Axes, audit: pd.DataFrame, oran: pd.DataFrame
    ) -> None:
        label_map = {
            "EpiSync-E = Pure VoI trace identity": "EpiSync-E = Pure VoI",
            "Packet-count reconciliation": "Packet reconciliation",
            "Oracle zero decision regret": "Oracle zero regret",
        }
        ax.set_axis_off()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.text(-0.10, 1.03, "(c)", fontsize=9.0, fontweight="bold", va="bottom")
        ax.text(
            0.0,
            1.03,
            "Deployment-integrity ledger",
            fontsize=8.8,
            fontweight="semibold",
            va="bottom",
        )
        five_g_checks = [
            "EpiSync-E = Pure VoI trace identity",
            "Packet-count reconciliation",
            "Oracle zero decision regret",
        ]
        five_g = audit.set_index("check").loc[five_g_checks].reset_index()
        five_g.insert(0, "group", "5G-LENA")
        rows = pd.concat(
            [five_g[["group", "check", "observed"]], oran], ignore_index=True
        )
        y_positions = np.linspace(0.84, 0.09, len(rows))
        for index, (y, row) in enumerate(zip(y_positions, rows.itertuples(index=False))):
            if index % 2 == 0:
                ax.axhspan(y - 0.06, y + 0.06, color=PALE_GREY, zorder=0)
            if index == len(five_g):
                ax.axhline(y + 0.075, color=LIGHT_GREY, linewidth=0.8, zorder=1)
            group_color = BLUE if str(row.group) == "5G-LENA" else ORANGE
            ax.text(
                0.012,
                y,
                str(row.group),
                fontsize=7.2,
                fontweight="semibold",
                color=group_color,
                ha="left",
                va="center",
            )
            ax.text(
                0.205,
                y,
                label_map.get(str(row.check), str(row.check)),
                fontsize=7.2,
                ha="left",
                va="center",
            )
            observed = str(row.observed)
            observed = observed.replace(" ", "")
            ax.text(
                0.975,
                y,
                observed,
                fontsize=7.2,
                fontweight="semibold",
                ha="right",
                va="center",
            )

    size9 = (7.16, 4.15)
    fig = plt.figure(figsize=size9)
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(0.94, 1.34),
        height_ratios=(0.62, 0.38),
        left=0.125,
        right=0.985,
        bottom=0.10,
        top=0.86,
        wspace=0.38,
        hspace=0.40,
    )
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])
    module.plot_fig9_hero(ax_a, data9.hero_pairs)
    module.plot_fig9_matrix(ax_b, data9.evidence_matrix)
    draw_fig9_ledger(ax_c, data9.audit, oran_audit)
    for text in fig.findobj(mpl.text.Text):
        if text.get_text().startswith("Small endpoints:"):
            text.set_text("")
        if text.get_text().startswith("Cell = nominal"):
            text.set_text("")
    stem9 = "fig_tnsm_5glena_system_atlas"
    outputs9 = save_bundle(fig, out, stem9)
    write_manifest(
        out,
        stem9,
        size9,
        {
            "a": "five paired nominal-to-mixed decision-regret trajectories",
            "b": "five-metric cross-layer evidence matrix",
            "c": "5G-LENA and native O-RAN deployment-integrity audit",
        },
        [*data9.input_paths, *oran_input_paths],
        outputs9,
        "decision-regret hero beside a cross-layer matrix and deployment audit",
    )


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if not (root / "results" / "reference").is_dir():
        raise FileNotFoundError(f"Invalid project root: {root}")
    if root == out:
        raise ValueError("--out must differ from --root")
    supplement = out / "supplement"
    out.mkdir(parents=True, exist_ok=True)
    supplement.mkdir(parents=True, exist_ok=True)

    render_fig4(root, out, supplement)
    render_fig5(root, out, supplement)
    render_fig6_fig7(root, out, supplement)
    render_fig8_fig9(root, out, supplement)
    print(json.dumps({"status": "pass", "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

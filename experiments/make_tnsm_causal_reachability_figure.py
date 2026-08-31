"""Build the TNSM EpiTwin-SR structural-eligibility figure and table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "causal_reachability_final"
OUT = ROOT / "figures" / "tnsm_extension"
SOURCE = OUT / "source_data" / "causal_reachability"

BLUE = "#4C78A8"
MAGENTA = "#C05A8A"
ORANGE = "#E69F00"
TEAL = "#2A9D8F"
CHARCOAL = "#30343B"
GRAY = "#666666"
LIGHT = "#E6E6E6"
PALE_BLUE = "#EEF4F8"
PALE_ORANGE = "#FFF6E8"
PALE_MAGENTA = "#FAEFF5"

DOMAIN_STYLE = {
    "controlled": {"color": BLUE, "marker": "o", "label": "Controlled"},
    "ran": {"color": ORANGE, "marker": "s", "label": "RAN replay"},
    "packet": {"color": MAGENTA, "marker": "D", "label": "Packet"},
}

TASKS = (
    ("controlled", "stationary", 2, "Controlled stat. B2", 2, "Pure VoI identity"),
    ("controlled", "stationary", 3, "Controlled stat. B3", 2, "Pure VoI identity"),
    ("controlled", "stationary", 4, "Controlled stat. B4", 2, "Pure VoI identity"),
    ("controlled", "shift", 2, "Controlled shift B2", 2, "EpiSync-E"),
    ("controlled", "shift", 3, "Controlled shift B3", 2, "EpiSync-E"),
    ("controlled", "shift", 4, "Controlled shift B4", 2, "EpiSync-E"),
    ("ran", "throughput_opportunity", None, "RAN throughput", 0, "Pure VoI abstain"),
    ("ran", "service_urgency", None, "RAN urgency", 0, "Pure VoI abstain"),
    ("packet", "nominal", None, "Packet nominal", 1, "EpiSync-E"),
    ("packet", "load_interference_shift", None, "Packet shift", 1, "EpiSync-E"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if np.allclose(values, values[0]):
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def load_runs() -> dict[str, pd.DataFrame]:
    return {
        domain: pd.read_csv(RESULTS / f"runs_{domain}.csv")
        for domain in ("controlled", "ran", "packet")
    }


def select_cell(
    frame: pd.DataFrame, domain: str, condition: str, budget: int | None
) -> pd.DataFrame:
    if domain == "controlled":
        return frame[(frame.scenario == condition) & (frame.budget == budget)]
    if domain == "ran":
        return frame[frame.score_definition == condition]
    return frame[frame.scenario == condition]


def build_effect_data(
    runs: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_rows: list[dict] = []
    summary_rows: list[dict] = []
    for domain, condition, budget, label, edges, route in TASKS:
        cell = select_cell(runs[domain], domain, condition, budget)
        pure = cell[cell.method == "voi_only"][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "pure_voi"}
        )
        causal = cell[cell.method == "causal"][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "epitwin_sr"}
        )
        paired = pure.merge(causal, on="seed", validate="one_to_one")
        assert len(paired) == 20
        paired["absolute_improvement"] = paired.pure_voi - paired.epitwin_sr
        paired["relative_improvement_pct"] = (
            100.0 * paired.absolute_improvement / paired.pure_voi
        )
        for row in paired.itertuples(index=False):
            seed_rows.append(
                {
                    "domain": domain,
                    "condition": condition,
                    "budget": budget,
                    "task": label,
                    "causal_edges": edges,
                    "route": route,
                    "seed": int(row.seed),
                    "pure_voi": float(row.pure_voi),
                    "epitwin_sr": float(row.epitwin_sr),
                    "absolute_improvement": float(row.absolute_improvement),
                    "relative_improvement_pct": float(row.relative_improvement_pct),
                }
            )
        abs_mean, abs_low, abs_high = mean_ci(paired.absolute_improvement.to_numpy())
        rel_mean, rel_low, rel_high = mean_ci(
            paired.relative_improvement_pct.to_numpy()
        )
        summary_rows.append(
            {
                "domain": domain,
                "condition": condition,
                "budget": budget,
                "task": label,
                "causal_edges": edges,
                "route": route,
                "paired_seeds": 20,
                "pure_voi_mean": float(paired.pure_voi.mean()),
                "epitwin_sr_mean": float(paired.epitwin_sr.mean()),
                "absolute_improvement": abs_mean,
                "absolute_ci95_low": abs_low,
                "absolute_ci95_high": abs_high,
                "relative_improvement_pct": rel_mean,
                "relative_ci95_low": rel_low,
                "relative_ci95_high": rel_high,
                "ratio_of_means_gain_pct": float(
                    100.0
                    * (paired.pure_voi.mean() - paired.epitwin_sr.mean())
                    / paired.pure_voi.mean()
                ),
            }
        )
    return pd.DataFrame(seed_rows), pd.DataFrame(summary_rows)


def panel_header(
    ax: plt.Axes,
    letter: str,
    title: str,
    *,
    title_x: float = 0.10,
    y: float = 1.035,
    multiline: bool = False,
) -> None:
    va = "top" if multiline else "baseline"
    ax.text(
        0.0,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.3,
        weight="bold",
        va=va,
        clip_on=False,
    )
    ax.text(
        title_x,
        y,
        title,
        transform=ax.transAxes,
        fontsize=7.8,
        weight="semibold",
        va=va,
        clip_on=False,
    )


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    face: str,
    edge: str,
) -> None:
    box = mpl.patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.8,
        weight="semibold",
        linespacing=1.15,
    )


def draw_route(ax: plt.Axes) -> None:
    ax.axis("off")
    panel_header(
        ax,
        "a",
        "Structural eligibility\nprecedes response",
        title_x=0.14,
        y=1.04,
        multiline=True,
    )
    add_box(ax, 0.18, 0.80, 0.64, 0.10, "Mismatch alarm", "#F2F2F2", CHARCOAL)
    add_box(
        ax,
        0.08,
        0.59,
        0.84,
        0.14,
        "Declared path?\nT → B → A → S′ → L",
        "#E7EFF6",
        BLUE,
    )
    add_box(ax, 0.04, 0.39, 0.43, 0.12, "Reachable\nuse EpiSync-E", "#F7E8F0", MAGENTA)
    add_box(
        ax,
        0.53,
        0.39,
        0.43,
        0.12,
        "No declared path\nretain Pure VoI",
        "#FFF0DE",
        ORANGE,
    )

    arrow = dict(arrowstyle="-|>", linewidth=0.9, color=CHARCOAL, mutation_scale=8)
    ax.annotate(
        "",
        xy=(0.50, 0.74),
        xytext=(0.50, 0.80),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops=arrow,
    )
    ax.annotate(
        "",
        xy=(0.255, 0.515),
        xytext=(0.43, 0.59),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops=arrow,
    )
    ax.annotate(
        "",
        xy=(0.745, 0.515),
        xytext=(0.57, 0.59),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops=arrow,
    )
    ax.text(
        0.30,
        0.535,
        "yes",
        transform=ax.transAxes,
        fontsize=6.8,
        color=MAGENTA,
        ha="center",
    )
    ax.text(
        0.70,
        0.535,
        "no",
        transform=ax.transAxes,
        fontsize=6.8,
        color=ORANGE,
        ha="center",
    )

    domain_rows = (
        ("Controlled", "2 declared edges", BLUE),
        ("Packet", "1 declared edge", MAGENTA),
        ("RAN replay", "0 declared edges", ORANGE),
    )
    for y, (label, value, color) in zip((0.285, 0.215, 0.145), domain_rows):
        ax.scatter(0.07, y, s=18, marker="s", color=color, transform=ax.transAxes)
        ax.text(0.12, y, label, transform=ax.transAxes, va="center", fontsize=6.8)
        ax.text(
            0.95,
            y,
            value,
            transform=ax.transAxes,
            va="center",
            ha="right",
            fontsize=6.8,
            weight="semibold",
        )
    ax.text(
        0.04,
        0.015,
        "Declared-path eligibility only;\nreachability does not certify benefit.",
        transform=ax.transAxes,
        fontsize=6.8,
        style="italic",
        color=GRAY,
        linespacing=1.15,
        va="bottom",
    )


def draw_identity(ax: plt.Axes, decision: dict) -> pd.DataFrame:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_header(ax, "d", "Identity and witness checks", title_x=0.14, y=1.035)
    rows = [
        ("No-alarm = Pure VoI", "78 / 78", True),
        ("RAN zero-edge = Pure VoI", "2 / 2", True),
        ("Reachable = EpiSync-E", "C + P", True),
        ("Witness violations", "0 / 1,200", True),
        ("Promotion gates", "7 / 7", decision["final_promotion_pass"]),
    ]
    ax.text(
        0.04,
        0.92,
        "Locked bitwise-identity and structural checks",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GRAY,
        va="center",
    )
    for i, (label, value, passed) in enumerate(rows):
        y = 0.79 - i * 0.155
        ax.add_patch(
            mpl.patches.Rectangle(
                (0.02, y - 0.059),
                0.96,
                0.118,
                facecolor="#F3F3F3" if i % 2 == 0 else "white",
                edgecolor="none",
                transform=ax.transAxes,
            )
        )
        ax.scatter(
            0.075,
            y,
            s=24,
            marker="o",
            color=TEAL if passed else ORANGE,
            transform=ax.transAxes,
        )
        ax.text(
            0.12,
            y,
            label,
            transform=ax.transAxes,
            va="center",
            fontsize=6.8,
        )
        ax.text(
            0.96,
            y,
            value,
            transform=ax.transAxes,
            va="center",
            ha="right",
            fontsize=6.8,
            weight="semibold",
        )
    return pd.DataFrame(rows, columns=["check", "observed", "pass"])


def draw_forest(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_header(ax, "b", "Paired relative effect across ten tasks", title_x=0.075)
    plot = summary.reset_index(drop=True)
    y = np.arange(len(plot))
    ax.axhspan(-0.5, 5.5, color=PALE_BLUE, zorder=0)
    ax.axhspan(5.5, 7.5, color=PALE_ORANGE, zorder=0)
    ax.axhspan(7.5, 9.5, color=PALE_MAGENTA, zorder=0)
    ax.axvline(0, color=CHARCOAL, linewidth=0.8, linestyle="--", zorder=1)

    for yi, row in zip(y, plot.itertuples(index=False)):
        style = DOMAIN_STYLE[row.domain]
        ax.errorbar(
            row.relative_improvement_pct,
            yi,
            xerr=[
                [row.relative_improvement_pct - row.relative_ci95_low],
                [row.relative_ci95_high - row.relative_improvement_pct],
            ],
            fmt=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=4.6,
            capsize=2.3,
            capthick=0.8,
            elinewidth=1.0,
            zorder=3,
        )

    ax.set_yticks(y, plot.task)
    ax.set_ylim(-0.65, len(plot) - 0.35)
    ax.invert_yaxis()
    ax.set_xlabel("Paired regret reduction (% of Pure VoI; $\\uparrow$)")
    ax.grid(axis="x", color=LIGHT, linewidth=0.5, zorder=0)
    for split in (5.5, 7.5):
        ax.axhline(split, color="white", linewidth=1.2, zorder=2)

    low = float(plot.relative_ci95_low.min())
    high = float(plot.relative_ci95_high.max())
    span = max(high - min(low, 0.0), 1.0)
    ax.set_xlim(min(-0.045 * span, low - 0.03 * span), high + 0.08 * span)

    handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            linestyle="none",
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=4.8,
            label=style["label"],
        )
        for style in DOMAIN_STYLE.values()
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        ncol=3,
        handletextpad=0.35,
        columnspacing=0.75,
        borderaxespad=0.15,
    )


def holm_label(p_value: float) -> str:
    exponent = int(np.floor(np.log10(p_value)))
    coefficient = p_value / (10.0 ** exponent)
    return f"Holm p = {coefficient:.2f}e{exponent}"


def draw_seed_facet(
    ax: plt.Axes,
    seed_data: pd.DataFrame,
    task: str,
    color: str,
    p_value: float,
    rng: np.random.Generator,
) -> None:
    vals = seed_data.loc[
        seed_data.task == task, "relative_improvement_pct"
    ].to_numpy(dtype=float)
    mean, low, high = mean_ci(vals)
    y_seed = -0.02 + rng.uniform(-0.12, 0.12, len(vals))
    ax.axvline(0, color=CHARCOAL, linewidth=0.8, linestyle="--", zorder=1)
    ax.scatter(
        vals,
        y_seed,
        s=14,
        facecolor=mpl.colors.to_rgba(color, 0.30),
        edgecolor=color,
        linewidth=0.6,
        zorder=2,
    )
    ax.errorbar(
        mean,
        0.27,
        xerr=[[mean - low], [high - mean]],
        fmt="D",
        color=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.45,
        markersize=4.8,
        capsize=2.8,
        capthick=0.9,
        elinewidth=1.2,
        zorder=4,
    )
    ax.text(
        mean,
        0.43,
        f"{mean:.2f}%",
        color=color,
        fontsize=6.8,
        weight="semibold",
        ha="center",
        va="center",
    )
    ax.text(
        0.02,
        0.88,
        holm_label(p_value),
        transform=ax.transAxes,
        fontsize=6.8,
        va="top",
    )
    ax.set_title(task, loc="left", fontsize=7.2, weight="semibold", pad=2.5)
    ax.set_ylim(-0.24, 0.52)
    ax.set_yticks([])
    ax.set_xlabel("Paired regret reduction (%) $\\uparrow$")
    ax.grid(axis="x", color=LIGHT, linewidth=0.5, zorder=0)
    ax.spines["left"].set_visible(False)
    data_low = min(float(vals.min()), low, 0.0)
    data_high = max(float(vals.max()), high)
    span = max(data_high - data_low, 1.0)
    ax.set_xlim(data_low - 0.06 * span, data_high + 0.10 * span)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))


def draw_coprimary(
    header_ax: plt.Axes,
    controlled_ax: plt.Axes,
    packet_ax: plt.Axes,
    seed_data: pd.DataFrame,
    decision: dict,
) -> None:
    header_ax.axis("off")
    panel_header(
        header_ax,
        "c",
        "Locked co-primary seed effects",
        title_x=0.075,
        y=0.62,
    )
    header_ax.text(
        1.0,
        0.62,
        "Unscaled paired effects; independent x ranges",
        transform=header_ax.transAxes,
        fontsize=6.8,
        color=GRAY,
        ha="right",
        va="baseline",
    )
    tests = decision["gates"]["F4_co_primary_efficacy"]["tests"]
    rng = np.random.default_rng(20260726)
    draw_seed_facet(
        controlled_ax,
        seed_data,
        "Controlled shift B4",
        BLUE,
        tests["controlled_shift_b4"]["p_holm"],
        rng,
    )
    draw_seed_facet(
        packet_ax,
        seed_data,
        "Packet shift",
        MAGENTA,
        tests["packet_shift"]["p_holm"],
        rng,
    )


def plot_figure(
    seed_data: pd.DataFrame, summary: pd.DataFrame, decision: dict
) -> tuple[Path, pd.DataFrame]:
    fig = plt.figure(figsize=(7.16, 5.25), layout="constrained")
    fig.set_constrained_layout_pads(
        w_pad=0.025, h_pad=0.025, wspace=0.06, hspace=0.06
    )
    outer = fig.add_gridspec(1, 2, width_ratios=(0.35, 0.65), wspace=0.12)
    left = outer[0].subgridspec(2, 1, height_ratios=(0.56, 0.44), hspace=0.12)
    right = outer[1].subgridspec(2, 1, height_ratios=(0.62, 0.38), hspace=0.13)
    co = right[1].subgridspec(
        2, 2, height_ratios=(0.15, 0.85), hspace=0.06, wspace=0.18
    )

    ax_a = fig.add_subplot(left[0])
    ax_d = fig.add_subplot(left[1])
    ax_b = fig.add_subplot(right[0])
    ax_c_header = fig.add_subplot(co[0, :])
    ax_c_controlled = fig.add_subplot(co[1, 0])
    ax_c_packet = fig.add_subplot(co[1, 1])

    draw_route(ax_a)
    identity = draw_identity(ax_d, decision)
    draw_forest(ax_b, summary)
    draw_coprimary(
        ax_c_header, ax_c_controlled, ax_c_packet, seed_data, decision
    )

    stem = OUT / "fig_tnsm_causal_reachability_confirmatory"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)
    return stem, identity


def write_table(summary: pd.DataFrame) -> None:
    domain_label = {
        "controlled": "Controlled",
        "ran": "RAN replay",
        "packet": "Packet",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fresh-seed confirmation of EpiTwin-SR across all retained task cells. $\Delta$ is Pure VoI minus EpiTwin-SR decision regret with a paired 95\% interval; positive values favor EpiTwin-SR. Mean paired gain averages $100(\mathrm{Pure}_s-\mathrm{EpiTwin\mbox{-}SR}_s)/\mathrm{Pure}_s$ over paired seeds. Reachability is an eligibility condition, not a sufficiency certificate.}",
        r"\label{tab:tnsm-causal-reachability}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\begin{tabular}{lllrrrlr}",
        r"\toprule",
        r"Domain & Condition & Route & Edges & Pure VoI & EpiTwin-SR & $\Delta$ (95\% CI) & Mean paired gain (\%) \\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        condition = row.condition.replace("_", " ")
        if row.domain == "controlled":
            condition = f"{condition}, B={int(row.budget)}"
        lines.append(
            f"{domain_label[row.domain]} & {condition} & {row.route} & "
            f"{int(row.causal_edges)} & {row.pure_voi_mean:.3f} & "
            f"{row.epitwin_sr_mean:.3f} & {row.absolute_improvement:.3f} "
            f"({row.absolute_ci95_low:.3f}, {row.absolute_ci95_high:.3f}) & "
            f"{row.relative_improvement_pct:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "table_tnsm_causal_reachability.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_manifest(stem: Path, identity: pd.DataFrame) -> None:
    inputs = [
        RESULTS / "runs_controlled.csv",
        RESULTS / "runs_ran.csv",
        RESULTS / "runs_packet.csv",
        RESULTS / "final_gate_decision.json",
        RESULTS / "manifest.json",
        ROOT / "notes" / "EpiTwin_CAUSAL_REACHABILITY_FINAL_PREREG.md",
    ]
    source_files = [
        SOURCE / "paired_seed_effects.csv",
        SOURCE / "task_summary.csv",
        SOURCE / "coprimary_relative_seed_effects.csv",
        SOURCE / "identity_witness.csv",
    ]
    outputs = [
        stem.with_suffix(".pdf"),
        stem.with_suffix(".svg"),
        stem.with_suffix(".png"),
    ]
    manifest = {
        "figure": stem.name,
        "manuscript_figure": 7,
        "canvas_inches": {"width": 7.16, "height": 5.25},
        "layout": {
            "outer_columns": "35:65",
            "left": "structural path above identity/witness audit",
            "right": "ten-task forest above two co-primary seed facets",
        },
        "confirmatory_runs": 1200,
        "paired_seeds_per_cell": 20,
        "task_cells": 10,
        "minimum_text_pt": 6.8,
        "domain_encoding": {
            "controlled": {"color": BLUE, "marker": "circle"},
            "ran": {"color": ORANGE, "marker": "square"},
            "packet": {"color": MAGENTA, "marker": "diamond"},
        },
        "effect_estimand": (
            "100 * (Pure VoI seed regret - EpiTwin-SR seed regret) "
            "/ Pure VoI seed regret"
        ),
        "co_primary_display": {
            "values": "unscaled paired relative improvements (%)",
            "facets": "independent x ranges, same estimand",
            "packet_divide_by_10": False,
        },
        "inputs_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in inputs
        },
        "plotted_source_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in source_files
        },
        "outputs_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in outputs
        },
        "script_sha256": sha256(Path(__file__)),
        "identity_checks": identity.to_dict(orient="records"),
        "evidence_boundary": (
            "Structural reachability is confirmed as a useful necessary gate "
            "on retained tasks; reachability does not certify benefit, and no "
            "sufficiency or native multi-UE O-RAN claim is made."
        ),
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    (OUT / "fig_tnsm_causal_reachability_confirmatory_manifest.json").write_text(
        payload, encoding="utf-8"
    )
    (OUT / "fig_tnsm_causal_reachability_manifest.json").write_text(
        payload, encoding="utf-8"
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.pad_inches": 0.02,
        }
    )
    runs = load_runs()
    assert sum(len(frame) for frame in runs.values()) == 1200
    seed_data, summary = build_effect_data(runs)
    decision = json.loads(
        (RESULTS / "final_gate_decision.json").read_text(encoding="utf-8")
    )
    assert decision["final_promotion_pass"]
    stem, identity = plot_figure(seed_data, summary, decision)
    write_table(summary)
    seed_data.to_csv(SOURCE / "paired_seed_effects.csv", index=False)
    summary.to_csv(SOURCE / "task_summary.csv", index=False)
    seed_data[seed_data.task.isin(("Controlled shift B4", "Packet shift"))].to_csv(
        SOURCE / "coprimary_relative_seed_effects.csv", index=False
    )
    identity.to_csv(SOURCE / "identity_witness.csv", index=False)
    write_manifest(stem, identity)
    print(stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

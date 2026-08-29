"""Redraw objective-aligned and recent synchronization baselines for TNSM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from matplotlib.patches import Rectangle
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OBJECTIVE = ROOT / "results" / "top_venue_objective_benchmark"
RECENT = ROOT / "results" / "recent_sync_baselines"
OUT = ROOT / "figures" / "tnsm_extension"
SOURCE = OUT / "source_data"

MAGENTA = "#C05A8A"
BLUE = "#1F77B4"
SKY = "#56B4E9"
GREEN = "#009E73"
AMBER = "#E69F00"
ORANGE = "#D55E00"
CHARCOAL = "#30343B"
GREY = "#7A7F87"
LIGHT = "#E2E4E7"
PURPLE = "#7A5195"

OBJECTIVE_ROWS = (
    "pragmatic_pull_2step",
    "got_local_proxy",
    "goe_proxy",
    "uoi_proxy",
    "aoii",
    "aoi",
    "random",
)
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
OBJ_COLOR = {
    "episync_gaussian": MAGENTA,
    "exact_discrete_voi": BLUE,
    "pragmatic_pull_2step": AMBER,
    "got_local_proxy": GREEN,
    "goe_proxy": SKY,
    "uoi_proxy": GREY,
    "aoii": CHARCOAL,
    "aoi": "#5B5F66",
    "random": "#B2B5B9",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.11, 1.055, label, transform=ax.transAxes, fontsize=8.8,
            weight="bold", ha="left", va="bottom", color=CHARCOAL,
            clip_on=False)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    obj_summary_path = OBJECTIVE / "summary.csv"
    obj_paired_path = OBJECTIVE / "paired_tests.csv"
    obj_runs_path = OBJECTIVE / "runs.csv"
    recent_summary_path = RECENT / "summary.csv"
    recent_paired_path = RECENT / "paired_tests.csv"
    recent_runs_path = RECENT / "runs.csv"

    summary = pd.read_csv(obj_summary_path)
    paired = pd.read_csv(obj_paired_path)
    runs = pd.read_csv(obj_runs_path)
    recent_summary = pd.read_csv(recent_summary_path)
    recent_paired = pd.read_csv(recent_paired_path)
    recent_runs = pd.read_csv(recent_runs_path)

    expected_obj = set(OBJ_LABEL)
    if set(summary.method) != expected_obj or len(runs) != 1080:
        raise ValueError("objective suite completeness failure")
    seeds_per_cell = runs.groupby(["scenario", "budget", "method"]).seed.nunique()
    if len(paired) != 48 or sorted(seeds_per_cell.unique().tolist()) != [20]:
        raise ValueError("objective paired-family failure")
    if set(recent_runs.method) != {"episync", "tmc2025_topk", "sac_common_task"}:
        raise ValueError("recent synchronization method-set failure")
    if len(recent_runs) != 480 or recent_runs.seed.nunique() != 40:
        # Separate stationary/shift seed families produce 40 unique seed IDs.
        raise ValueError("recent synchronization completeness failure")

    style()
    fig = plt.figure(figsize=(7.16, 5.02))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.09, 0.91], height_ratios=[1.05, 0.95],
        left=0.110, right=0.965, bottom=0.105, top=0.900,
        wspace=0.34, hspace=0.46,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) Objective-family paired effects, without duplicating exact VoI.
    cols = [(s, b) for s in ("stationary", "shift") for b in (1, 2, 3)]
    matrix = np.zeros((len(OBJECTIVE_ROWS), len(cols)))
    ci_crosses = np.zeros_like(matrix, dtype=bool)
    holm = np.zeros_like(matrix, dtype=bool)
    matrix_records = []
    for i, method in enumerate(OBJECTIVE_ROWS):
        for j, (scenario, budget) in enumerate(cols):
            row = paired[
                (paired.baseline == method) & (paired.scenario == scenario)
                & (paired.budget == budget)
            ].iloc[0]
            matrix[i, j] = row.baseline_minus_episync
            ci_crosses[i, j] = bool(row.ci_low <= 0 <= row.ci_high)
            holm[i, j] = bool(row.holm_p < 0.05)
            matrix_records.append(
                {
                    "method": method, "scenario": scenario, "budget": int(budget),
                    "baseline_minus_episync": row.baseline_minus_episync,
                    "ci95_low": row.ci_low, "ci95_high": row.ci_high,
                    "p_holm": row.holm_p,
                }
            )
    lim = float(np.max(np.abs(matrix)))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = mpl.colormaps["PuOr_r"]
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax_a.add_patch(Rectangle(
                (j, i), 1.0, 1.0,
                facecolor=cmap(norm(matrix[i, j])),
                edgecolor="white", linewidth=0.85,
            ))
    ax_a.set_xlim(0, 6)
    ax_a.set_ylim(7, 0)
    ax_a.set_xticks(np.arange(6) + 0.5, ["S1", "S2", "S3", "D1", "D2", "D3"])
    ax_a.set_yticks(np.arange(7) + 0.5, [OBJ_LABEL[m] for m in OBJECTIVE_ROWS])
    ax_a.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rgba = cmap(norm(matrix[i, j]))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            color = "white" if lum < 0.48 else CHARCOAL
            ax_a.text(j + 0.5, i + 0.5, f"{matrix[i, j]:+.2f}",
                      ha="center", va="center", fontsize=6.8, color=color,
                      weight="bold" if holm[i, j] else "normal")
            if ci_crosses[i, j]:
                ax_a.plot(j + 0.86, i + 0.18, "o", ms=2.7, mfc="none",
                          mec=color, mew=0.65)
    # Build the effect scale from explicit Rectangle artists. A conventional
    # continuous colorbar is encoded as a raster image by Matplotlib's PDF/SVG
    # backends; the stepped scale below preserves the mapping as pure vectors.
    panel_box = ax_a.get_position()
    bar_width = panel_box.width * 0.035
    bar_pad = panel_box.width * 0.025
    ax_a.set_position([
        panel_box.x0, panel_box.y0,
        panel_box.width - bar_width - bar_pad, panel_box.height,
    ])
    cax = fig.add_axes([
        panel_box.x1 - bar_width, panel_box.y0,
        bar_width, panel_box.height,
    ])
    edges = np.linspace(-lim, lim, 25)
    for lower, upper in zip(edges[:-1], edges[1:]):
        cax.add_patch(Rectangle(
            (0.0, lower), 1.0, upper - lower,
            facecolor=cmap(norm(0.5 * (lower + upper))),
            edgecolor="none", linewidth=0,
        ))
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(-lim, lim)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks([-lim, 0.0, lim], [f"−{lim:.2f}", "0", f"{lim:.2f}"])
    cax.tick_params(axis="y", labelsize=6.8, length=2.0, width=0.6, pad=1.2)
    for spine in cax.spines.values():
        spine.set_linewidth(0.6)
    ax_a.set_title("Objective effects: baseline − EpiSync", loc="left", weight="semibold")
    ax_a.text(0, -0.15,
              "ring: 95% CI crosses zero; bold: Holm p < 0.05",
              transform=ax_a.transAxes, fontsize=6.8, color=GREY)
    panel_label(ax_a, "(a)")

    # (b) Independent-seed replication with 2025 synchronization baselines.
    cells = [(s, b) for s in ("stationary", "shift") for b in (1, 2, 3, 4)]
    cell_labels = [f"S{b}" for b in (1, 2, 3, 4)] + [f"D{b}" for b in (1, 2, 3, 4)]
    recent_styles = {
        "tmc2025_topk": ("TMC Top-K/AoI", CHARCOAL, "s", -0.13),
        "sac_common_task": ("TVT SAC adapter", PURPLE, "D", 0.13),
    }
    recent_records = []
    for method, (label, color, marker, offset) in recent_styles.items():
        xs, lows, highs = [], [], []
        for scenario, budget in cells:
            row = recent_paired[
                (recent_paired.baseline == method)
                & (recent_paired.scenario == scenario)
                & (recent_paired.budget == budget)
            ].iloc[0]
            xs.append(float(row.baseline_minus_episync))
            lows.append(float(row.ci95_low))
            highs.append(float(row.ci95_high))
            recent_records.append(row.to_dict())
        xs = np.asarray(xs)
        lows = np.asarray(lows)
        highs = np.asarray(highs)
        y = np.arange(8) + offset
        ax_b.errorbar(
            xs, y, xerr=[xs - lows, highs - xs], fmt=marker,
            color=color, mfc="white" if method == "tmc2025_topk" else color,
            ms=4.4, capsize=2.1, elinewidth=0.8, label=label,
        )
    ax_b.axvline(0, color="#62666C", lw=0.8, ls=(0, (3, 2)))
    ax_b.axhline(3.5, color="#BFC2C6", lw=0.7)
    ax_b.set_xscale("symlog", linthresh=0.04, linscale=0.9)
    ax_b.set_xticks(
        [-0.05, 0.0, 0.05, 0.5, 1.0],
        ["−0.05", "0", "0.05", "0.5", "1"],
    )
    ax_b.set_yticks(np.arange(8), cell_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(
        "Baseline − robust EpiSync regret (symlog)", labelpad=2.2
    )
    ax_b.grid(axis="x", color=LIGHT, lw=0.45)
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncol=2, loc="upper right",
        bbox_to_anchor=(0.975, 0.995), handlelength=1.4,
        handletextpad=0.35, columnspacing=0.9,
    )
    ax_b.set_title("Independent-seed replication", loc="left", weight="semibold")
    panel_label(ax_b, "(b)")

    # (c) Exact discrete versus Gaussian closed form, stated as discrepancy.
    exact = paired[paired.baseline == "exact_discrete_voi"].copy()
    exact["cell"] = exact.scenario.str[0].str.upper() + exact.budget.astype(str)
    exact = exact.sort_values(["scenario", "budget"], ascending=[False, True])
    # Force S1..S3,D1..D3 reading order.
    exact = pd.concat([
        exact[exact.scenario == "stationary"].sort_values("budget"),
        exact[exact.scenario == "shift"].sort_values("budget"),
    ], ignore_index=True)
    y = np.arange(len(exact))
    x = exact.baseline_minus_episync.to_numpy(float)
    low = exact.ci_low.to_numpy(float)
    high = exact.ci_high.to_numpy(float)
    colors = [BLUE] * 3 + [MAGENTA] * 3
    markers = ["o"] * 3 + ["s"] * 3
    for yi, value, lo, hi, color, marker in zip(y, x, low, high, colors, markers):
        ax_c.errorbar(value, yi, xerr=[[value - lo], [hi - value]], fmt=marker,
                      color=color, mfc="white" if marker == "o" else color,
                      ms=4.5, capsize=2.3, elinewidth=0.85)
    ax_c.axvline(0, color=CHARCOAL, lw=0.8, ls=(0, (3, 2)))
    ax_c.set_yticks(y, [f"S{b}" for b in (1, 2, 3)] + [f"D{b}" for b in (1, 2, 3)])
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Exact VoI − Gaussian EpiSync regret", labelpad=2.2)
    ax_c.grid(axis="x", color=LIGHT, lw=0.5)
    ax_c.set_title("Exact versus Gaussian VoI", loc="left", weight="semibold")
    panel_label(ax_c, "(c)")

    # (d) Bump chart: rank displacement is more honest than magnifying Brier range.
    focal = summary[(summary.scenario == "shift") & (summary.budget == 3)].copy()
    rank = focal.set_index("method")[["belief_brier", "decision_regret"]].copy()
    rank["fidelity_rank"] = rank.belief_brier.rank(method="min")
    rank["management_rank"] = rank.decision_regret.rank(method="min")
    emphasize = {"episync_gaussian", "exact_discrete_voi", "pragmatic_pull_2step", "got_local_proxy"}
    for method, row in rank.iterrows():
        active = method in emphasize
        color = OBJ_COLOR[method] if active else "#B8BBC0"
        ax_d.plot([0, 1], [row.fidelity_rank, row.management_rank],
                  color=color, lw=1.35 if active else 0.65,
                  alpha=1.0 if active else 0.72, marker="o", ms=3.2)
        ax_d.text(-0.04, row.fidelity_rank, OBJ_LABEL[method], ha="right", va="center",
                  fontsize=6.8, color=CHARCOAL if active else "#73777D")
        ax_d.text(1.04, row.management_rank, OBJ_LABEL[method], ha="left", va="center",
                  fontsize=6.8, color=CHARCOAL if active else "#73777D")
    ax_d.set_xlim(-0.42, 1.42)
    ax_d.set_ylim(9.55, 0.45)
    ax_d.set_xticks([0, 1], ["Fidelity rank", "Management rank"])
    ax_d.set_yticks([])
    ax_d.spines["left"].set_visible(False)
    ax_d.tick_params(axis="x", length=0)
    ax_d.set_title("Fidelity–management rank displacement", loc="left", weight="semibold")
    panel_label(ax_d, "(d)")

    stem = OUT / "fig_tnsm_objective_baselines"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)

    pd.DataFrame(matrix_records).to_csv(SOURCE / "fig3_objective_effect_matrix.csv", index=False)
    pd.DataFrame(recent_records).to_csv(SOURCE / "fig3_recent_replication.csv", index=False)
    exact.to_csv(SOURCE / "fig3_exact_voi_discrepancy.csv", index=False)
    rank.reset_index(names="method").to_csv(SOURCE / "fig3_fidelity_rank.csv", index=False)
    manifest = {
        "figure": stem.name,
        "objective_run_rows": int(len(runs)),
        "recent_replication_run_rows": int(len(recent_runs)),
        "paired_seeds_per_cell": 20,
        "width_inches": 7.16,
        "height_inches": 5.02,
        "minimum_text_points": 6.8,
        "formats": ["pdf", "svg", "png"],
        "panel_map": {
            "a": "objective-aligned paired-effect matrix",
            "b": "independent-seed recent synchronization replication",
            "c": "exact-discrete minus Gaussian VoI paired discrepancy",
            "d": "fidelity versus management rank displacement",
        },
        "inputs_sha256": {
            "objective_summary.csv": sha256(obj_summary_path),
            "objective_paired_tests.csv": sha256(obj_paired_path),
            "objective_runs.csv": sha256(obj_runs_path),
            "recent_summary.csv": sha256(recent_summary_path),
            "recent_paired_tests.csv": sha256(recent_paired_path),
            "recent_runs.csv": sha256(recent_runs_path),
        },
        "source_data_sha256": {
            "fig3_objective_effect_matrix.csv": sha256(SOURCE / "fig3_objective_effect_matrix.csv"),
            "fig3_recent_replication.csv": sha256(SOURCE / "fig3_recent_replication.csv"),
            "fig3_exact_voi_discrepancy.csv": sha256(SOURCE / "fig3_exact_voi_discrepancy.csv"),
            "fig3_fidelity_rank.csv": sha256(SOURCE / "fig3_fidelity_rank.csv"),
        },
        "outputs_sha256": {
            suffix.lstrip("."): sha256(stem.with_suffix(suffix))
            for suffix in (".pdf", ".svg", ".png")
        },
        "script_sha256": sha256(Path(__file__)),
        "interpretation_boundary": (
            "Panel c reports paired discrepancy and does not claim formal equivalence; "
            "TMC/SAC labels are exact special case/common-task adapter respectively"
        ),
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (SOURCE / "fig3_manifest.json").write_text(manifest_text, encoding="utf-8")
    (OUT / "fig_tnsm_objective_baselines_manifest.json").write_text(
        manifest_text, encoding="utf-8"
    )
    print(stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
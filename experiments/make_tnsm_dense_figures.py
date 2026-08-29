"""Build the evidence-led equal-budget TNSM figure from verified paired runs."""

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
DEFAULT_BASE = ROOT / "results" / "tnsm_management_baselines"
DEFAULT_RECENT = ROOT / "results" / "recent_main_baselines"
DEFAULT_OUT = ROOT / "figures" / "tnsm_extension"

LABEL = {
    "round_robin": "RR / AoI",
    "max_twin_deviation": "Twin deviation",
    "information_gain": "Information gain",
    "max_uncertainty": "Uncertainty",
    "episync_voi": "Pure VoI",
    "periodic_refresh": "Periodic refresh",
    "episync_adaptive": "One-step trigger",
    "qkl_gate": "QKL gate",
    "aif_efe_proxy": "EFE proxy",
    "decision_flip": "Decision flip",
    "go_ra_marginal": "GO-RA marginal",
    "sac_common_task": "SAC adapter",
    "episync_egate": "EpiSync-E",
}
SHORT = {
    "round_robin": "RR/AoI",
    "max_twin_deviation": "Twin dev.",
    "information_gain": "Info. gain",
    "max_uncertainty": "Uncertainty",
    "episync_voi": "Pure VoI",
    "go_ra_marginal": "GO-RA",
    "aif_efe_proxy": "EFE proxy",
    "decision_flip": "Decision flip",
    "sac_common_task": "SAC adapter",
    "periodic_refresh": "Periodic",
    "episync_adaptive": "1-step",
    "qkl_gate": "QKL",
    "episync_egate": "EpiSync-E",
}
COLOR = {
    "round_robin": "#30343B",
    "max_twin_deviation": "#9A9A9A",
    "information_gain": "#7E8BA6",
    "max_uncertainty": "#56B4E9",
    "episync_voi": "#1F77B4",
    "periodic_refresh": "#009E73",
    "episync_adaptive": "#E69F00",
    "qkl_gate": "#7E6148",
    "aif_efe_proxy": "#D4A72C",
    "decision_flip": "#D55E00",
    "go_ra_marginal": "#2A788E",
    "sac_common_task": "#7A5195",
    "episync_egate": "#C05A8A",
}
MARKER = {
    "round_robin": "s",
    "max_twin_deviation": "v",
    "information_gain": "P",
    "max_uncertainty": "^",
    "episync_voi": "o",
    "periodic_refresh": "D",
    "episync_adaptive": "X",
    "qkl_gate": ">",
    "aif_efe_proxy": "p",
    "decision_flip": "h",
    "go_ra_marginal": "d",
    "sac_common_task": "<",
    "episync_egate": "*",
}
MATRIX_ORDER = (
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "episync_voi",
    "go_ra_marginal",
    "aif_efe_proxy",
    "decision_flip",
    "sac_common_task",
    "periodic_refresh",
    "episync_adaptive",
    "qkl_gate",
)
MAIN_LINES = (
    "round_robin",
    "max_uncertainty",
    "episync_voi",
    "go_ra_marginal",
    "episync_egate",
)
RECENT = (
    "go_ra_marginal",
    "sac_common_task",
    "decision_flip",
    "aif_efe_proxy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--recent", type=Path, default=DEFAULT_RECENT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.145, 1.055, label, transform=ax.transAxes,
        fontsize=8.8, weight="bold", ha="left", va="bottom",
        color="#25282D", clip_on=False,
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "source_data"
    source.mkdir(parents=True, exist_ok=True)

    base_summary_path = args.base / "summary.csv"
    base_runs_path = args.base / "runs.csv"
    combined_summary_path = args.recent / "combined_summary.csv"
    combined_tests_path = args.recent / "combined_paired_tests.csv"
    combined_runs_path = args.recent / "combined_runs.csv"
    summary = pd.read_csv(combined_summary_path)
    tests = pd.read_csv(combined_tests_path)
    runs = pd.read_csv(combined_runs_path)
    base_summary = pd.read_csv(base_summary_path)

    expected_methods = set(LABEL)
    if set(runs.method) != expected_methods:
        raise ValueError(f"unexpected method set: {sorted(set(runs.method))}")
    if len(runs) != 1560 or runs.seed.nunique() != 20:
        raise ValueError("expected 1,560 rows and 20 paired seeds")
    if runs.duplicated(["scenario", "budget", "seed", "method"]).any():
        raise ValueError("duplicate paired-run key")
    if len(tests) != 144:
        raise ValueError("expected 144 full-family paired tests")

    configure_style()
    fig = plt.figure(figsize=(7.16, 5.45))
    outer = fig.add_gridspec(
        2, 3,
        width_ratios=[1.16, 1.16, 0.92],
        height_ratios=[0.92, 1.18],
        left=0.095, right=0.972, bottom=0.085, top=0.935,
        wspace=0.44, hspace=0.42,
    )
    ax_a = fig.add_subplot(outer[0, :2])
    ax_b = fig.add_subplot(outer[0, 2])
    ax_c = fig.add_subplot(outer[1, :2])
    right = outer[1, 2].subgridspec(2, 1, hspace=0.64)
    ax_d = fig.add_subplot(right[0, 0])
    ax_e = fig.add_subplot(right[1, 0])

    regret = summary[summary.metric == "decision_regret"].copy()

    # (a) Main shifted operating curve. Use bands to keep the anchor readable.
    for method in MAIN_LINES:
        g = regret[(regret.scenario == "shift") & (regret.method == method)].sort_values("budget")
        x = g.budget.to_numpy(float)
        y = g["mean"].to_numpy(float)
        low = g.ci95_low.to_numpy(float)
        high = g.ci95_high.to_numpy(float)
        prominent = method == "episync_egate"
        ax_a.fill_between(x, low, high, color=COLOR[method], alpha=0.10 if prominent else 0.055, linewidth=0)
        ax_a.plot(
            x, y, color=COLOR[method], marker=MARKER[method],
            ms=5.8 if prominent else 4.2,
            lw=1.65 if prominent else 1.05,
            markerfacecolor=COLOR[method] if method != "episync_voi" else "white",
            markeredgewidth=0.8, label=SHORT[method],
            zorder=5 if prominent else 3,
        )
    ax_a.set_xticks([2, 3, 4])
    ax_a.set_xlabel("Telemetry budget (bundles/slot)")
    ax_a.set_ylabel("Decision regret ↓")
    ax_a.grid(axis="y", color="#E1E3E6", lw=0.5)
    ax_a.set_title("Management after model shift", loc="left", weight="semibold")
    target_effect = tests[
        (tests.scenario == "shift") & (tests.budget == 3)
        & (tests.metric == "decision_regret") & (tests.baseline == "episync_voi")
    ].iloc[0]
    ax_a.annotate(
        f"Pure VoI − EpiSync-E = {target_effect.baseline_minus_target:+.3f}",
        xy=(3, regret[(regret.scenario == "shift") & (regret.budget == 3) & (regret.method == "episync_egate")]["mean"].iloc[0]),
        xytext=(2.30, ax_a.get_ylim()[0] + 0.08 * np.diff(ax_a.get_ylim())[0]),
        fontsize=6.8, color="#5B5F66",
        arrowprops=dict(arrowstyle="-", color="#8B8F95", lw=0.65),
    )
    ax_a.legend(
        loc="upper right", ncol=3, frameon=False,
        columnspacing=0.9, handletextpad=0.35, borderaxespad=0.2,
    )
    panel_label(ax_a, "(a)")

    # (b) Recent common-task adapters at the focal cell.
    focal = tests[
        (tests.scenario == "shift") & (tests.budget == 3)
        & (tests.metric == "decision_regret")
    ].set_index("baseline")
    y = np.arange(len(RECENT))
    for yi, method in zip(y, RECENT):
        row = focal.loc[method]
        ax_b.errorbar(
            row.baseline_minus_target, yi,
            xerr=[[row.baseline_minus_target - row.ci95_low], [row.ci95_high - row.baseline_minus_target]],
            fmt=MARKER[method], color=COLOR[method], mfc=COLOR[method],
            ms=4.8, capsize=2.2, elinewidth=0.85, zorder=3,
        )
    ax_b.axvline(0, color="#5B5F66", lw=0.8, ls=(0, (3, 2)))
    ax_b.set_yticks(y, [SHORT[m] for m in RECENT])
    ax_b.invert_yaxis()
    ax_b.set_xlabel(
        "Baseline − EpiSync-E regret\npositive favors EpiSync-E",
        labelpad=3.0, linespacing=1.30,
    )
    ax_b.grid(axis="x", color="#E1E3E6", lw=0.5)
    ax_b.set_title("Recent adapters (D3)", loc="left", weight="semibold")
    panel_label(ax_b, "(b)")

    # (c) Full paired-effect matrix; values retain magnitude and uncertainty.
    columns = [(s, b) for s in ("stationary", "shift") for b in (2, 3, 4)]
    matrix = np.zeros((len(MATRIX_ORDER), len(columns)))
    ci_excludes = np.zeros_like(matrix, dtype=bool)
    holm = np.zeros_like(matrix, dtype=bool)
    matrix_rows = []
    for i, method in enumerate(MATRIX_ORDER):
        for j, (scenario, budget) in enumerate(columns):
            row = tests[
                (tests.baseline == method) & (tests.scenario == scenario)
                & (tests.budget == budget) & (tests.metric == "decision_regret")
            ].iloc[0]
            value = float(row.baseline_minus_target)
            matrix[i, j] = value
            ci_excludes[i, j] = bool(row.ci95_low > 0 or row.ci95_high < 0)
            holm[i, j] = bool(row.p_holm_all < 0.05)
            matrix_rows.append(
                {
                    "method": method, "scenario": scenario, "budget": budget,
                    "baseline_minus_target": value,
                    "ci95_low": row.ci95_low, "ci95_high": row.ci95_high,
                    "p_holm_all": row.p_holm_all,
                }
            )
    limit = float(np.max(np.abs(matrix)))
    norm = mpl.colors.SymLogNorm(
        linthresh=0.035, linscale=0.8, vmin=-limit, vmax=limit, base=10
    )
    mesh = ax_c.pcolormesh(
        np.arange(matrix.shape[1] + 1), np.arange(matrix.shape[0] + 1), matrix,
        cmap="PuOr_r", norm=norm, edgecolors="white", linewidth=0.75, shading="flat",
        rasterized=False,
    )
    ax_c.set_xlim(0, matrix.shape[1])
    ax_c.set_ylim(matrix.shape[0], 0)
    ax_c.set_xticks(np.arange(6) + 0.5, ["S2", "S3", "S4", "D2", "D3", "D4"])
    ax_c.set_yticks(np.arange(len(MATRIX_ORDER)) + 0.5, [SHORT[m] for m in MATRIX_ORDER])
    ax_c.tick_params(length=0)
    for boundary in (4, 9):
        ax_c.axhline(boundary, color="#4C4F54", lw=0.75)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rgba = mesh.cmap(mesh.norm(matrix[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            text_color = "white" if luminance < 0.49 else "#202328"
            value = matrix[i, j]
            fmt = f"{value:+.1f}" if abs(value) >= 1 else f"{value:+.2f}"
            ax_c.text(
                j + 0.5, i + 0.5, fmt,
                ha="center", va="center", fontsize=6.8, color=text_color,
                weight="bold" if holm[i, j] else "normal",
            )
            if not ci_excludes[i, j]:
                ax_c.plot(j + 0.86, i + 0.18, marker="o", ms=2.7,
                          mfc="none", mec=text_color, mew=0.65)
    cbar = fig.colorbar(mesh, ax=ax_c, fraction=0.022, pad=0.018)
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
    cbar_ticks = [
        tick for tick in (-1.0, -0.1, 0.0, 0.1, 1.0)
        if -limit <= tick <= limit
    ]
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels(
        [f"−{abs(tick):g}" if tick < 0 else f"{tick:g}" for tick in cbar_ticks]
    )
    cbar.ax.tick_params(labelsize=6.8)
    ax_c.set_title("All 13 methods: baseline − EpiSync-E regret", loc="left", weight="semibold")
    ax_c.text(
        0.0, -0.12,
        "S/D: stationary/shift; ring: CI crosses zero; bold: Holm p < 0.05",
        transform=ax_c.transAxes, fontsize=6.8, color="#666A70", va="top",
    )
    panel_label(ax_c, "(c)")

    # (d) Only policies with a meaningful refresh response are shown.
    response = base_summary[
        (base_summary.metric == "adaptive_gate_fraction")
        & (base_summary.scenario == "shift")
        & (base_summary.method.isin(["periodic_refresh", "episync_adaptive", "episync_egate"]))
    ].copy()
    for method in ("periodic_refresh", "episync_adaptive", "episync_egate"):
        g = response[response.method == method].sort_values("budget")
        ax_d.plot(
            g.budget, 100 * g["mean"], color=COLOR[method], marker=MARKER[method],
            lw=1.3 if method == "episync_egate" else 0.95, ms=4.2,
            label=SHORT[method],
        )
    ax_d.set_xticks([2, 3, 4])
    ax_d.set_ylabel("Slots (%)", labelpad=1.5)
    ax_d.grid(axis="y", color="#E1E3E6", lw=0.45)
    ax_d.set_title("Refresh activity", loc="left", weight="semibold")
    ax_d.legend(
        frameon=False, ncol=1, loc="center right", bbox_to_anchor=(0.98, 0.48),
        handletextpad=0.30, handlelength=1.0, labelspacing=0.20,
        markerscale=0.85, borderaxespad=0.0,
    )
    panel_label(ax_d, "(d)")

    # (e) Rank mismatch avoids over-reading a narrow-range fidelity scatter.
    focal_summary = summary[(summary.scenario == "shift") & (summary.budget == 3)]
    mse = focal_summary[focal_summary.metric == "state_mse"].set_index("method")["mean"]
    loss = focal_summary[focal_summary.metric == "decision_regret"].set_index("method")["mean"]
    rank_data = pd.DataFrame({"state_mse": mse, "decision_regret": loss})
    rank_data["mse_rank"] = rank_data.state_mse.rank(method="min")
    rank_data["regret_rank"] = rank_data.decision_regret.rank(method="min")
    highlight = {"episync_egate", "round_robin", "go_ra_marginal", "sac_common_task"}
    ax_e.plot([1, len(rank_data)], [1, len(rank_data)], color="#C7C9CD", lw=0.7, ls=(0, (2, 2)))
    for method, row in rank_data.iterrows():
        active = method in highlight
        ax_e.scatter(
            row.mse_rank, row.regret_rank,
            s=26 if active else 11, color=COLOR[method] if active else "#B8BBC0",
            marker=MARKER[method] if active else "o", zorder=3 if active else 1,
            edgecolor="white", linewidth=0.35,
        )
        if active:
            label_right = row.mse_rank > 10
            ax_e.annotate(
                SHORT[method], (row.mse_rank, row.regret_rank),
                xytext=(-3, 2) if label_right else (3, 2),
                textcoords="offset points", fontsize=6.8,
                ha="right" if label_right else "left",
                va="bottom",
                clip_on=True,
            )
    ax_e.set_xlim(0.5, len(rank_data) + 2.2)
    ax_e.set_ylim(0.5, len(rank_data) + 2.0)
    ax_e.set_xticks([1, 7, 13])
    ax_e.set_yticks([1, 7, 13])
    ax_e.set_xlabel("State-MSE rank ↓")
    ax_e.set_ylabel("Regret rank ↓", labelpad=1.5)
    ax_e.set_title("Fidelity–loss rank gap", loc="left", weight="semibold")
    panel_label(ax_e, "(e)")

    stem = args.out / "fig_tnsm_management_baselines"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)

    regret.to_csv(source / "fig2_decision_regret_summary.csv", index=False)
    tests[tests.metric == "decision_regret"].to_csv(source / "fig2_paired_effects.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(source / "fig2_effect_matrix.csv", index=False)
    response.to_csv(source / "fig2_response_activity.csv", index=False)
    rank_data.reset_index(names="method").to_csv(source / "fig2_fidelity_rank.csv", index=False)
    manifest = {
        "figure": stem.name,
        "question": "Do recent common-task baselines change the equal-budget conclusion?",
        "run_rows": int(len(runs)),
        "methods": len(expected_methods),
        "paired_seeds": int(runs.seed.nunique()),
        "width_inches": 7.16,
        "height_inches": 5.45,
        "minimum_text_points": 6.8,
        "formats": ["pdf", "svg", "png"],
        "panel_map": {
            "a": "shifted operating curves with marginal 95% confidence intervals",
            "b": "recent common-task adapter forest at shift budget 3",
            "c": "13-method paired-effect matrix over six scenario-budget cells",
            "d": "observed refresh-response activity",
            "e": "state-fidelity versus management-regret rank displacement",
        },
        "statistics": "paired Student-t 95% CI; Holm correction over 144 stored tests",
        "inputs_sha256": {
            "base_summary.csv": sha256(base_summary_path),
            "base_runs.csv": sha256(base_runs_path),
            "combined_summary.csv": sha256(combined_summary_path),
            "combined_paired_tests.csv": sha256(combined_tests_path),
            "combined_runs.csv": sha256(combined_runs_path),
        },
        "source_data_sha256": {
            "fig2_decision_regret_summary.csv": sha256(source / "fig2_decision_regret_summary.csv"),
            "fig2_paired_effects.csv": sha256(source / "fig2_paired_effects.csv"),
            "fig2_effect_matrix.csv": sha256(source / "fig2_effect_matrix.csv"),
            "fig2_response_activity.csv": sha256(source / "fig2_response_activity.csv"),
            "fig2_fidelity_rank.csv": sha256(source / "fig2_fidelity_rank.csv"),
        },
        "outputs_sha256": {
            suffix.lstrip("."): sha256(stem.with_suffix(suffix))
            for suffix in (".pdf", ".svg", ".png")
        },
        "script_sha256": sha256(Path(__file__)),
        "adapter_boundary": (
            "GO-RA, EFE, decision-flip, and SAC are disclosed common-task adapters; "
            "TMC 2025 Top-K is the equal-bundle RR/AoI identity and is not duplicated"
        ),
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (source / "fig2_manifest.json").write_text(manifest_text, encoding="utf-8")
    (args.out / "fig_tnsm_management_baselines_manifest.json").write_text(
        manifest_text, encoding="utf-8"
    )
    print(stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

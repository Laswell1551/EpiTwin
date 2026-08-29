# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) paired-effect forest | BarComparison/plot_comparison_Trajectory.py | param inherit
# (b) runtime scaling | LineTrend/plot_sweep.py | param inherit
# (c) gate-sensitivity forest | BarComparison/plot_comparison_Trajectory.py | param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.

# Academic Figure Skill Typography Baseline — copy verbatim at the top.
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Monochrome print palette. Shape, fill, and line style remain the primary
# encodings; luminance is secondary so every distinction survives B/W print.
CATEGORICAL = ["#111111", "#4A4A4A", "#777777", "#A0A0A0", "#303030", "#666666"]
CATEGORICAL_EXTENDED = [
    "#111111", "#4A4A4A", "#777777", "#A0A0A0", "#303030", "#666666",
    "#202020", "#585858", "#858585", "#B0B0B0", "#3C3C3C", "#999999",
]
DIVERGING   = ["#1A1A1A", "#F7F7F7", "#707070"]
SEQUENTIAL  = ["#F7F7F7", "#A0A0A0", "#202020"]
ACCENT_RED  = "#303030"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — copy verbatim.
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

from pathlib import Path
import json
import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("EPISYNC_FIGURE_OUT", ROOT / "manuscript" / "figures"))
REPORT = Path(os.environ.get(
    "EPISYNC_FIGURE_REPORT",
    ROOT / "visual-composer" / "impairment_runtime_statistics.md",
))
SOURCE = OUT / "source_data"

BLUE, RED, GREEN = CATEGORICAL[:3]


def panel_label(ax, label):
    ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom", color=BLACK)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    tests_path = ROOT / "results" / "extended_evidence" / "paired_tests.csv"
    scale_path = ROOT / "results" / "extended_evidence" / "scalability.csv"
    sensitivity_path = ROOT / "results" / "reviewer_focus_ablation" / "gate_sensitivity_paired.csv"
    tests = pd.read_csv(tests_path)
    scale = pd.read_csv(scale_path)
    sensitivity_all = pd.read_csv(sensitivity_path)

    conditions = ["nominal", "loss-10pct", "delay-2slot", "compression-1x"]
    baselines = ["aif_efe_proxy", "max_uncertainty", "episync_voi"]
    methods = ["episync", "aif_efe_proxy", "max_uncertainty"]
    paired = tests[(tests.scenario == "shift") & tests.baseline.isin(baselines)].copy()
    sensitivity = sensitivity_all[sensitivity_all.scenario == "shift"].copy()

    assert len(paired) == 12
    assert set(paired.condition) == set(conditions)
    assert set(paired.baseline) == set(baselines)
    assert (paired.paired_seeds == 20).all()
    assert len(scale) == 15
    assert set(scale.entities) == {12, 24, 48, 96, 192}
    assert set(scale.method) == set(methods)
    assert (scale.repeats == 60).all()
    assert len(sensitivity) == 18
    assert set(sensitivity.budget) == {2, 3, 4}
    assert sensitivity.variant.nunique() == 6
    assert np.isfinite(paired[["baseline_minus_episync_mean", "ci95_low", "ci95_high"]]).all().all()
    assert np.isfinite(scale[["mean_latency_ms", "p95_latency_ms"]]).all().all()
    assert (scale[["mean_latency_ms", "p95_latency_ms"]] > 0).all().all()

    paired.to_csv(SOURCE / "fig6a_impairment_effects.csv", index=False)
    scale.to_csv(SOURCE / "fig6b_runtime_scaling.csv", index=False)
    sensitivity.to_csv(SOURCE / "fig6c_gate_sensitivity.csv", index=False)

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(3.504, 3.85),
                                        gridspec_kw={"height_ratios": [1.00, 0.84, 1.05]})

    x = np.arange(len(conditions), dtype=float)
    style = {
        "aif_efe_proxy": (BLUE, "s", "EFE proxy", -0.16),
        "max_uncertainty": (GREEN, "D", "Max uncertainty", 0.0),
        "episync_voi": (RED, "^", "Pure VoI", 0.16),
    }
    for baseline in baselines:
        color, marker, label, offset = style[baseline]
        g = paired[paired.baseline == baseline].set_index("condition").loc[conditions]
        y = g.baseline_minus_episync_mean.to_numpy(float)
        lo = g.ci95_low.to_numpy(float)
        hi = g.ci95_high.to_numpy(float)
        ax0.errorbar(x + offset, y, yerr=[y - lo, hi - y], fmt=marker,
                     ms=3.8, color=color, mfc=color, mec="white", mew=0.4,
                     ecolor=color, elinewidth=0.9, capsize=2.0, label=label)
    ax0.axhline(0, color=BLACK, ls=(0, (3, 2)), lw=0.7)
    ax0.set_xticks(x, ["Nominal", "10% loss", "2-slot delay", "1-bit comp."])
    ax0.tick_params(axis="x", rotation=14, labelsize=6.3)
    ax0.set_ylabel("Baseline $-$ EpiSync regret")
    ax0.set_ylim(-0.058, 0.166)
    ax0.legend(loc="upper left", ncol=3, fontsize=5.8, handletextpad=0.25,
               columnspacing=0.65, borderaxespad=0.2)
    ax0.text(0.99, 0.04, "positive favors EpiSync", transform=ax0.transAxes,
             ha="right", va="bottom", fontsize=5.7, color="#555555")
    panel_label(ax0, "a")

    runtime_style = {
        "episync": (RED, "o", "EpiSync"),
        "aif_efe_proxy": (BLUE, "s", "EFE proxy"),
        "max_uncertainty": (GREEN, "^", "Max uncertainty"),
    }
    for method in methods:
        color, marker, label = runtime_style[method]
        g = scale[scale.method == method].sort_values("entities")
        ax1.plot(g.entities, g.mean_latency_ms, color=color, marker=marker,
                 ms=3.5, lw=1.0, label=label)
        ax1.plot(g.entities, g.p95_latency_ms, color=color, marker=marker,
                 mfc="white", mec=color, mew=0.7, ms=3.2, lw=0.75,
                 ls=(0, (2, 1.5)), alpha=0.9)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([12, 24, 48, 96, 192], ["12", "24", "48", "96", "192"])
    ax1.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlabel("Telemetry entities, $K$")
    ax1.set_ylabel("Selection latency (ms, log)")
    ax1.legend(loc="upper left", ncol=3, fontsize=5.8, handletextpad=0.25,
               columnspacing=0.65, borderaxespad=0.2)
    panel_label(ax1, "b")

    variant_order = [
        "grid_sparse", "grid_dense", "horizon_2x", "horizon_4x",
        "response_information_gain", "response_inflated_boundary",
    ]
    variant_labels = [
        "Sparse grid", "Dense grid", "Horizon $2N$", "Horizon $4N$",
        "Information gain", "Inflated boundary",
    ]
    budget_style = {
        2: (BLUE, "o", -0.18),
        3: (CATEGORICAL[3], "s", 0.0),
        4: (CATEGORICAL[4], "^", 0.18),
    }
    ybase = np.arange(len(variant_order))[::-1].astype(float)
    ax2.axhspan(-0.45, 0.45, color="#E2E2E2", alpha=0.5, zorder=0)
    for budget in [2, 3, 4]:
        color, marker, offset = budget_style[budget]
        g = sensitivity[sensitivity.budget == budget].set_index("variant").loc[variant_order]
        effect = g.candidate_minus_locked.to_numpy(float)
        lo = g.ci95_low.to_numpy(float)
        hi = g.ci95_high.to_numpy(float)
        ax2.errorbar(effect, ybase + offset, xerr=[effect - lo, hi - effect],
                     fmt=marker, ms=3.4, color=color, mfc=color, mec="white",
                     mew=0.35, capsize=1.7, elinewidth=0.75, label=f"$B={budget}$")
    ax2.axvline(0, color=BLACK, lw=0.7)
    ax2.set_yticks(ybase, variant_labels)
    ax2.tick_params(axis="y", labelsize=5.8)
    ax2.set_xlim(-0.021, 0.057)
    ax2.set_xlabel("Candidate $-$ locked regret")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.54, 1.18), ncol=3,
               fontsize=5.8, handletextpad=0.25, columnspacing=0.7, borderaxespad=0.0)
    panel_label(ax2, "c")

    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.105, top=0.98, hspace=0.76)
    target = OUT / "fig_impairment_runtime_academic"
    save_cns_figure(fig, target)
    fig.savefig(f"{target}.svg", bbox_inches="tight")
    plt.close(fig)

    report = f"""# Figure 6 statistics and reproducibility

- Panel a uses every shifted row from `{tests_path.relative_to(ROOT)}` for three baselines across four pre-registered impairment conditions (12 effects; 20 paired seeds per effect).
- Centers are paired mean baseline-minus-EpiSync decision-regret differences; intervals are the stored paired 95% confidence intervals.
- Panel b uses every row from `{scale_path.relative_to(ROOT)}` (3 methods x 5 entity counts; 60 timed repeats per point). Solid markers show means; dotted hollow markers show empirical 95th percentiles.
- Panel c uses all 18 shifted rows from `{sensitivity_path.relative_to(ROOT)}` (6 candidate variants x 3 budgets). Centers are paired candidate-minus-locked regret differences; bars are paired 95% confidence intervals.
- No rows were removed or downsampled. The log latency axis is valid because all measurements are strictly positive.
- Asset mode: parameter inheritance. The available production scripts use incompatible grouped-bar and generic sweep data structures, so only their panel hierarchy, spacing, marker, and line conventions are inherited.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    manifest = {
        "figure": "fig_impairment_runtime_academic",
        "formats": ["pdf", "png", "svg"],
        "paired_rows": len(paired),
        "runtime_rows": len(scale),
        "sensitivity_rows": len(sensitivity),
        "paired_seeds": 20,
        "runtime_repeats": 60,
    }
    (SOURCE / "fig6_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()




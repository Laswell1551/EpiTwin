# Asset confirmation table (academic-figure-skill production-assets preflight)
# Figure/panel | Candidate asset | Mode | Decision
# Fig. 1 mechanism | no production schematic asset | cross-type inherit | custom vector schematic; reuse typography/palette/export contract
# Fig. 2a detector probabilities | GroupedBarChart/plot_GroupedBarChartv2.py | param inherit | grouped semantic separation only; binomial point-ranges are data-appropriate
# Fig. 2b regret-budget trends | LineTrend/plot_sweep.py | param inherit | ordered-budget line, marker, and confidence-band grammar; project data structure is multi-method paired-seed summary
# Fig. 3 AFA effects | BarComparison/plot_comparison_Trajectory.py | param inherit | compact point-ranges replace interpolation-implying lines
# Fig. 4a-b transfer effects | BarComparison/plot_comparison_Trajectory.py | param inherit | paired-effect forest is the truthful data contract
# Fig. 4c actionability plane | MarginalDensity/plot_VariableCorrelation.py | param inherit | 2-D semantics retained without space-heavy marginals
# Fig. 5a correlated KG | LineTrend/plot_sweep.py | param inherit | point-ranges replace trend interpolation
# Fig. 5b null stress | BarComparison/plot_comparison_Trajectory.py | param inherit | paired gate comparison with log probability axis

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
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Circle

warnings.filterwarnings("ignore", message="Glyph .* missing from current font")

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("EPISYNC_FIGURE_OUT", ROOT / "manuscript" / "figures"))
SOURCE = OUT / "source_data"
REPORT = Path(os.environ.get("EPISYNC_FIGURE_REPORT", ROOT / "visual-composer" / "academic_figure_statistics.md"))

BLUE, RED, GREEN, ORANGE, PURPLE, GREY_D = CATEGORICAL
LIGHT_BLUE = "#E4E4E4"
LIGHT_RED = "#D8D8D8"
LIGHT_GREEN = "#EEEEEE"
LIGHT_GREY = "#F3F3F3"


def export(fig, stem):
    target = OUT / stem
    save_cns_figure(fig, target)
    fig.savefig(f"{target}.svg", bbox_inches="tight")
    plt.close(fig)


def panel_label(ax, label, x=-0.12, y=1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=BLACK)


def wilson_interval(successes, n, z=1.959963984540054):
    p = successes / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, ctr - half), min(1.0, ctr + half)


def rounded_box(ax, xy, w, h, title, body, face, edge, title_color=BLACK):
    x, y = xy
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.012,rounding_size=0.018",
                         linewidth=0.9, edgecolor=edge, facecolor=face)
    ax.add_patch(box)
    ax.text(x + 0.025 * w, y + 0.76 * h, title, fontsize=6.5,
            fontweight="bold", color=title_color, ha="left", va="center")
    ax.text(x + 0.025 * w, y + 0.25 * h, body, fontsize=5.3,
            color=BLACK, ha="left", va="center", linespacing=1.25)
    return box


def arrow(ax, start, end, color=BLACK, style="-", lw=0.9, rad=0.0):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=8,
                                linewidth=lw, color=color, linestyle=style,
                                connectionstyle=f"arc3,rad={rad}"))


def make_architecture():
    fig, ax = plt.subplots(figsize=(7.205, 1.88))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.012, 0.925, "CURRENT SLOT  t", fontsize=7.4, fontweight="bold", color=BLUE)
    ax.text(0.012, 0.525, "EVIDENCE ACROSS SLOTS", fontsize=7.4, fontweight="bold", color=RED)
    ax.text(0.012, 0.165, "PHYSICAL CLOSED LOOP", fontsize=7.4, fontweight="bold", color=GREEN)
    ax.plot([0.01, 0.99], [0.58, 0.58], color="#D8D8D8", lw=0.6)
    ax.plot([0.01, 0.99], [0.20, 0.20], color="#D8D8D8", lw=0.6)

    rounded_box(ax, (0.03, 0.66), 0.19, 0.19, "Belief + boundary",
                "$\\mu_t,\\sigma_t$; current top-$m$ set\nand closest challenger", LIGHT_BLUE, BLUE)
    rounded_box(ax, (0.27, 0.66), 0.17, 0.19, "Freeze evidence gate",
                "$g_t=\\mathbb{1}\\{E_{t-1}\\geq1/\\alpha\\}$\nfixed throughout slot $t$", LIGHT_RED, RED)
    rounded_box(ax, (0.49, 0.66), 0.19, 0.19, "First-query response",
                "$g_t=0$: boundary VoI / byte\n$g_t=1$: one uncertainty probe", "#EFEFEF", ORANGE)
    rounded_box(ax, (0.73, 0.66), 0.24, 0.19, "Sequential boundary VoI",
                "observe $\\rightarrow$ update belief\nrecompute boundary until budget ends", LIGHT_GREEN, GREEN)

    arrow(ax, (0.22, 0.755), (0.27, 0.755), BLUE)
    arrow(ax, (0.44, 0.755), (0.49, 0.755), BLACK)
    arrow(ax, (0.68, 0.755), (0.73, 0.755), GREEN)

    rounded_box(ax, (0.27, 0.30), 0.17, 0.15, "Gate at $t+1$",
                "alarm persists; used next slot", "#FAFAFA", RED)
    rounded_box(ax, (0.49, 0.30), 0.19, 0.15, "Mixture e-process",
                "update $E_t$; false alarm $\\leq\\alpha$", LIGHT_RED, RED)
    rounded_box(ax, (0.73, 0.30), 0.24, 0.15, "Predictable residual",
                "selected $j$ is predictable; compute\n$z_{t,j}$ before belief update", "#FAFAFA", GREY)
    arrow(ax, (0.85, 0.66), (0.85, 0.45), RED, style="--")
    arrow(ax, (0.73, 0.375), (0.68, 0.375), RED, style="--")
    arrow(ax, (0.49, 0.375), (0.44, 0.375), RED, style="--")
    arrow(ax, (0.355, 0.45), (0.355, 0.66), RED, style="--")

    rounded_box(ax, (0.12, 0.025), 0.20, 0.095, "Schedule top-$m$",
                "controller action", LIGHT_GREEN, GREEN)
    rounded_box(ax, (0.42, 0.025), 0.20, 0.095, "Evolve network",
                "action-conditioned dynamics", LIGHT_GREEN, GREEN)
    rounded_box(ax, (0.72, 0.025), 0.20, 0.095, "New telemetry",
                "state, delay, and utility", LIGHT_GREEN, GREEN)
    arrow(ax, (0.32, 0.073), (0.42, 0.073), GREEN)
    arrow(ax, (0.62, 0.073), (0.72, 0.073), GREEN)
    export(fig, "fig_architecture_academic")


def make_gate_control():
    diag = pd.read_csv(ROOT / "results" / "sequential_gate_validation" / "controlled_gate_diagnostics.csv")
    summary = pd.read_csv(ROOT / "results" / "sequential_gate_validation" / "controlled_summary.csv")
    closest = pd.read_csv(ROOT / "results" / "closest_baselines" / "summary.csv")
    qkl_diag = pd.read_csv(ROOT / "results" / "closest_baselines" / "qkl_diagnostics.csv")
    assert set(diag["budget"]) == {2, 3, 4}
    assert (diag["runs"] == 20).all()
    closest_regret = closest[(closest.scenario == "shift") &
                             (closest.metric == "decision_regret")]
    closest_pivot = closest_regret.pivot(index="budget", columns="method", values="mean")
    assert np.max(np.abs(closest_pivot["topm_kg"] - closest_pivot["episync_voi"])) < 1e-12
    assert np.max(np.abs(closest_pivot["qkl_gate"] - closest_pivot["episync_voi"])) < 1e-12
    qkl_diag.to_csv(SOURCE / "fig2_qkl_diagnostics.csv", index=False)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.205, 2.30),
                                   gridspec_kw={"width_ratios": [0.88, 1.42]})
    budgets = np.array([2, 3, 4])
    rows = []
    for scenario, color, marker, label in [
        ("stationary", BLUE, "o", "Stationary alarm"),
        ("shift", RED, "s", "Shift detection"),
    ]:
        sub = diag[diag.scenario == scenario].set_index("budget").loc[budgets]
        vals = sub["alarm_rate"].to_numpy(float)
        lo, hi = [], []
        for p, n in zip(vals, sub["runs"].to_numpy(int)):
            l, h = wilson_interval(int(round(p * n)), int(n))
            lo.append(l); hi.append(h)
        ax0.errorbar(budgets, vals, yerr=[vals - np.array(lo), np.array(hi) - vals],
                     fmt=marker, ls="-", lw=1.0, ms=4.5,
                     mfc=("white" if scenario == "stationary" else color),
                     mec=color, mew=0.9, ecolor=color, elinewidth=0.9, capsize=2.3,
                     label=label, zorder=3)
        for b, p, l, h in zip(budgets, vals, lo, hi):
            rows.append({"scenario": scenario, "budget": b, "rate": p,
                         "wilson_low": l, "wilson_high": h})
        if scenario == "shift":
            for b, p, delay in zip(budgets, vals, sub["median_detection_delay"]):
                ax0.annotate(f"{int(delay)} slots", (b, p), xytext=(0, 7),
                             textcoords="offset points", ha="center", va="bottom",
                             fontsize=6.1, color=RED)
    pd.DataFrame(rows).to_csv(SOURCE / "fig2a_detector_rates.csv", index=False)
    ax0.axhline(0.05, color=GREY, ls=(0, (3, 2)), lw=0.8)
    ax0.text(2.02, 0.072, "$\\alpha=0.05$", fontsize=6.3, color="#666666")
    ax0.set(xlim=(1.75, 4.25), ylim=(-0.03, 1.12), xticks=budgets,
            xlabel="Telemetry budget, $B$", ylabel="Complete-run probability")
    ax0.legend(loc="upper left", fontsize=6.7, handletextpad=0.4)
    ax0.set_title("Calibrated detection", loc="left", pad=6, fontweight="bold")
    panel_label(ax0, "a")

    methods = ["episync_egate", "episync_voi", "episync", "aif_efe_proxy"]
    trend = summary[(summary.scenario == "shift") &
                    (summary.metric == "decision_regret") &
                    summary.method.isin(methods)].copy()
    assert len(trend) == 12 and set(trend.budget) == {2, 3, 4}
    assert (trend.seeds == 20).all()
    trend.to_csv(SOURCE / "fig2b_regret_budget.csv", index=False)
    styles = {
        "episync_egate": (RED, "o", "-", "EpiSync-E", 1.55),
        "episync_voi": (BLUE, "s", (0, (4, 2)), "VoI = top-$m$ KG = Q+KL", 1.15),
        "episync": (ORANGE, "D", (0, (3, 1, 1, 1)), "Fixed exploration", 1.15),
        "aif_efe_proxy": (GREEN, "^", (0, (1, 1.5)), "EFE proxy", 1.15),
    }
    for method in methods:
        color, marker, linestyle, label, linewidth = styles[method]
        g = trend[trend.method == method].sort_values("budget")
        x = g.budget.to_numpy(float)
        mean = g["mean"].to_numpy(float)
        low = g.ci95_low.to_numpy(float)
        high = g.ci95_high.to_numpy(float)
        assert (mean.max() - mean.min()) / mean.mean() > 0.1
        ax1.fill_between(x, low, high, color=color, alpha=0.10, linewidth=0, zorder=1)
        ax1.plot(x, mean, color=color, marker=marker, linestyle=linestyle,
                 lw=linewidth, ms=4.2, mfc=color, mec="white", mew=0.45,
                 label=label, zorder=(5 if method == "episync_egate" else 3))
    ax1.set(xlim=(1.80, 4.20), ylim=(0.84, 1.76), xticks=budgets,
            xlabel="Telemetry budget, $B$", ylabel="Mean decision regret")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.25,
               columnspacing=0.9, handlelength=2.1, handletextpad=0.35,
               borderaxespad=0.2)
    ax1.text(0.02, 0.04, "lower is better", transform=ax1.transAxes,
             ha="left", va="bottom", fontsize=6.1, color="#555555")
    ax1.set_title("Shifted control trade-off", loc="left", pad=6, fontweight="bold")
    panel_label(ax1, "b", x=-0.17)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.20, top=0.85, wspace=0.40)
    export(fig, "fig_gate_control_academic")

def make_afa():
    data = pd.read_csv(ROOT / "baseline_runs" / "common_feature_comparison" / "byte_matched_paired_tests.csv")
    data = data[data.scenario == "overall"].copy()
    expected = {"AACO-kNN-L4", "SEFA-C1", "SEFA-C9", "XAI-Rank-GxI"}
    assert set(data.baseline) == expected and len(data) == 12
    data.to_csv(SOURCE / "fig3_afa_effects.csv", index=False)
    styles = {
        "AACO-kNN-L4": (BLUE, "o", "AACO-kNN-L4"),
        "SEFA-C1": (GREEN, "s", "SEFA-C1"),
        "SEFA-C9": (PURPLE, "D", "SEFA-C9"),
        "XAI-Rank-GxI": (RED, "^", "XAI-Rank-GxI"),
    }
    offsets = {"AACO-kNN-L4": -5.4, "SEFA-C1": -1.8, "SEFA-C9": 1.8, "XAI-Rank-GxI": 5.4}
    fig, ax = plt.subplots(figsize=(3.504, 1.88))
    for name, (color, marker, label) in styles.items():
        sub = data[data.baseline == name].sort_values("target_bytes")
        x = sub.target_bytes.to_numpy(float) + offsets[name]
        y = sub.baseline_minus_episync_mean.to_numpy(float)
        lo = sub.ci95_low.to_numpy(float)
        hi = sub.ci95_high.to_numpy(float)
        sig = sub.holm_p_within_baseline_scenario.to_numpy(float) < 0.05
        ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="none", ecolor=color,
                    elinewidth=0.9, capsize=2.0, zorder=2)
        for xx, yy, ss in zip(x, y, sig):
            ax.plot(xx, yy, marker=marker, ms=4.2, mec=color, mew=0.9,
                    mfc=(color if ss else "white"), linestyle="none", zorder=3)
    ax.axhline(0, color=BLACK, lw=0.7)
    ax.set_xticks([128, 256, 320])
    ax.set_xlim(105, 347)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Telemetry budget (bytes)")
    ax.set_ylabel("Baseline $-$ EpiSync regret")
    handles = [Line2D([0], [0], marker=v[1], color="none", markerfacecolor=v[0],
                      markeredgecolor=v[0], markersize=4.2, label=v[2]) for v in styles.values()]
    ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=6.0,
              columnspacing=0.8, handletextpad=0.25, borderaxespad=0.2)
    ax.text(0.98, 0.04, "positive favors EpiSync", transform=ax.transAxes,
            fontsize=6.0, color="#555555", ha="right", va="bottom")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.23, top=0.96)
    export(fig, "fig_afa_academic")


def paired_xy(df, scenario, target="episync_egate", baseline="voi_only"):
    sub = df[(df.scenario == scenario) & (df.method.isin([target, baseline]))]
    piv = sub.pivot(index="seed", columns="method", values=["decision_regret", "mean_packet_delay_slots"])
    assert len(piv) == 20 and not piv.isna().any().any()
    return pd.DataFrame({
        "seed": piv.index,
        "regret_gain": piv[("decision_regret", baseline)] - piv[("decision_regret", target)],
        "delay_gain": piv[("mean_packet_delay_slots", baseline)] - piv[("mean_packet_delay_slots", target)],
    }).reset_index(drop=True)


def make_actionability():
    ran_tests = pd.read_csv(ROOT / "results" / "sequential_gate_validation" / "ran_paired_tests.csv")
    packet_tests = pd.read_csv(ROOT / "results" / "sequential_gate_validation" / "packet_paired_tests.csv")
    packet_runs = pd.read_csv(ROOT / "results" / "sequential_gate_validation" / "packet_runs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.205, 2.42),
                             gridspec_kw={"width_ratios": [1.05, 1.0, 1.15]})
    ax0, ax1, ax2 = axes

    r = ran_tests[(ran_tests.metric == "decision_regret") & (ran_tests.baseline.isin(["voi_only", "efe_proxy"]))].copy()
    r["score"] = r.score_definition.map({"throughput_opportunity": "Throughput", "service_urgency": "Urgency"})
    r["baseline_label"] = r.baseline.map({"voi_only": "pure VoI", "efe_proxy": "EFE proxy"})
    r.to_csv(SOURCE / "fig4a_ran_effects.csv", index=False)
    ypos, ylabels = [], []
    pos = 3
    for score in ["Throughput", "Urgency"]:
        for baseline, color, marker in [("voi_only", BLUE, "o"), ("efe_proxy", PURPLE, "D")]:
            row = r[(r.score == score) & (r.baseline == baseline)].iloc[0]
            ax0.errorbar(row.baseline_minus_egate, pos,
                         xerr=[[row.baseline_minus_egate-row.ci95_low], [row.ci95_high-row.baseline_minus_egate]],
                         fmt=marker, ms=4.2, color=color, mfc=color, mec="white", mew=0.4,
                         elinewidth=0.9, capsize=2.0)
            ypos.append(pos); ylabels.append(f"{score}: {row.baseline_label}")
            pos -= 1
    ax0.axvline(0, color=BLACK, lw=0.7)
    ax0.set_yticks(ypos, ylabels)
    ax0.tick_params(axis="y", labelsize=5.9)
    ax0.set_xlabel("Baseline $-$ EpiSync-E regret")
    ax0.set_title("Exogenous RAN replay", loc="left", pad=6, fontweight="bold")
    ax0.text(0.02, 0.04, "negative: gate hurts", transform=ax0.transAxes,
             fontsize=5.9, color=RED, ha="left")
    panel_label(ax0, "a", x=-0.19)

    p = packet_tests[(packet_tests.scenario == "load_interference_shift") &
                     (packet_tests.metric == "decision_regret") &
                     (packet_tests.baseline.isin(["voi_only", "episync", "efe_proxy", "round_robin"]))].copy()
    order = ["voi_only", "efe_proxy", "episync", "round_robin"]
    labels = {"voi_only": "pure VoI", "efe_proxy": "EFE proxy", "episync": "fixed exploration", "round_robin": "round robin"}
    colors = {"voi_only": BLUE, "efe_proxy": PURPLE, "episync": ORANGE, "round_robin": GREY_D}
    markers = {"voi_only": "o", "efe_proxy": "D", "episync": "s", "round_robin": "^"}
    p.to_csv(SOURCE / "fig4b_queue_effects.csv", index=False)
    for yi, baseline in enumerate(order[::-1]):
        row = p[p.baseline == baseline].iloc[0]
        ax1.errorbar(row.baseline_minus_egate, yi,
                     xerr=[[row.baseline_minus_egate-row.ci95_low], [row.ci95_high-row.baseline_minus_egate]],
                     fmt=markers[baseline], ms=4.2, color=colors[baseline], mfc=colors[baseline],
                     mec="white", mew=0.4, elinewidth=0.9, capsize=2.0)
    ax1.axvline(0, color=BLACK, lw=0.7)
    ax1.set_yticks(range(4), [labels[b] for b in order[::-1]])
    ax1.tick_params(axis="y", labelsize=6.1)
    ax1.set_xlabel("Baseline $-$ EpiSync-E regret")
    ax1.set_title("Endogenous queues under shift", loc="left", pad=6, fontweight="bold")
    ax1.text(0.98, 0.04, "positive: gate helps", transform=ax1.transAxes,
             fontsize=5.9, color=BLUE, ha="right")
    panel_label(ax1, "b", x=-0.20)

    xy = paired_xy(packet_runs, "load_interference_shift")
    xy.to_csv(SOURCE / "fig4c_queue_seed_actionability.csv", index=False)
    ax2.scatter(xy.regret_gain, xy.delay_gain, s=13, facecolors="white", edgecolors=BLUE,
                linewidths=0.7, alpha=0.9, zorder=2)
    mx, my = xy.regret_gain.mean(), xy.delay_gain.mean()
    ci_x = 1.96 * xy.regret_gain.std(ddof=1) / math.sqrt(len(xy))
    ci_y = 1.96 * xy.delay_gain.std(ddof=1) / math.sqrt(len(xy))
    ax2.errorbar(mx, my, xerr=ci_x, yerr=ci_y, fmt="o", ms=5.0, color=RED,
                 mfc=RED, mec="white", mew=0.5, capsize=2.2, elinewidth=1.0, zorder=4)
    ax2.axvline(0, color=GREY, lw=0.65)
    ax2.axhline(0, color=GREY, lw=0.65)
    ax2.set_xlabel("Per-seed regret gain vs pure VoI")
    ax2.set_ylabel("Per-seed delay gain (slots)")
    ax2.set_title("Actionability across paired seeds", loc="left", pad=6, fontweight="bold")
    ax2.text(0.98, 0.96, "$n=20$; filled = mean $\\pm$ 95% CI", transform=ax2.transAxes,
             ha="right", va="top", fontsize=5.8, color="#555555")
    panel_label(ax2, "c", x=-0.19)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.22, top=0.84, wspace=0.57)
    export(fig, "fig_actionability_academic")


def make_robustness():
    kg = pd.read_csv(ROOT / "results" / "reviewer_focus_ablation" / "correlated_kg_summary.csv")
    # Preserve the literal scenario condition "null"; pandas otherwise parses it as NaN.
    robust = pd.read_csv(ROOT / "results" / "robust_quantile_gate_confirmatory" / "summary.csv",
                         keep_default_na=False)
    null = robust[robust.condition == "null"].copy()
    assert len(kg) == 3 and len(null) == 20
    assert (null.replicates == 2000).all()
    kg.to_csv(SOURCE / "fig5a_correlated_kg.csv", index=False)
    null.to_csv(SOURCE / "fig5b_gate_nulls.csv", index=False)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.205, 2.75),
                                   gridspec_kw={"width_ratios": [0.72, 1.65]})
    x = kg.correlation.to_numpy(float)
    y = 100 * kg.relative_kg_gap.to_numpy(float)
    lo = 100 * kg.relative_gap_ci95_low.to_numpy(float)
    hi = 100 * kg.relative_gap_ci95_high.to_numpy(float)
    ax0.errorbar(x, y, yerr=[y-lo, hi-y], fmt="o", ms=4.8, color=BLUE,
                 mfc=BLUE, mec="white", mew=0.5, capsize=2.3, elinewidth=1.0)
    for xx, yy, agree in zip(x, y, 100 * kg.query_agreement):
        ax0.annotate(f"{agree:.1f}% agree", (xx, yy), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=5.9, color="#555555")
    ax0.set_xticks(x)
    ax0.set_xlim(-0.08, 0.68)
    ax0.set_ylim(-0.12, 2.12)
    ax0.set_xlabel("Belief correlation, $\\rho$")
    ax0.set_ylabel("Exact KG value lost (%)")
    ax0.set_title("Diagonal VoI vs correlated KG", loc="left", pad=6, fontweight="bold")
    panel_label(ax0, "a", x=-0.22)

    scenario_order = [
        "iid_gaussian", "correlated_full_whitening", "student_t5", "student_t3",
        "centered_lognormal", "one_percent_bursts", "ar1_conditioned",
        "garch_conditioned", "ar1_unmodeled", "student_t5_gaussian_threshold",
    ]
    scenario_labels = {
        "iid_gaussian": "Gaussian, iid",
        "correlated_full_whitening": "Correlated, full whitening",
        "student_t5": "$t_5$",
        "student_t3": "$t_3$",
        "centered_lognormal": "Centered log-normal",
        "one_percent_bursts": "1% bursts",
        "ar1_conditioned": "AR(1), conditioned",
        "garch_conditioned": "GARCH, conditioned",
        "ar1_unmodeled": "AR(1), unmodeled",
        "student_t5_gaussian_threshold": "$t_5$, Gaussian threshold",
    }
    ybase = np.arange(len(scenario_order))[::-1]
    for gate, color, marker, offset, label in [
        ("gaussian", BLUE, "o", 0.14, "EpiSync-E"),
        ("quantile", RED, "s", -0.14, "EpiSync-Q"),
    ]:
        sub = null[null.gate == gate].set_index("scenario").loc[scenario_order]
        vals = sub.complete_run_alarm_rate.to_numpy(float)
        lo = sub.alarm_ci95_low.to_numpy(float)
        hi = sub.alarm_ci95_high.to_numpy(float)
        ax1.errorbar(vals, ybase + offset, xerr=[vals-lo, hi-vals], fmt=marker,
                     ms=3.8, color=color, mfc=color, mec="white", mew=0.4,
                     capsize=1.7, elinewidth=0.8, label=label, zorder=3)
    ax1.axvline(0.05, color=GREY_D, ls=(0, (3, 2)), lw=0.8)
    ax1.set_xscale("log")
    ax1.set_xlim(5e-4, 1.15)
    ax1.set_yticks(ybase, [scenario_labels[s] for s in scenario_order])
    ax1.tick_params(axis="y", labelsize=6.1)
    ax1.set_xlabel("Complete-run false-alarm probability (log scale)")
    ax1.set_title("Conditional coverage is the validity boundary", loc="left", pad=6, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.4, ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax1.axhspan(-0.48, 1.48, color=LIGHT_RED, alpha=0.25, zorder=0)
    panel_label(ax1, "b", x=-0.19)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.18, top=0.87, wspace=0.55)
    export(fig, "fig_robustness_academic")


def write_statistics_report():
    packet = pd.read_csv(SOURCE / "fig4c_queue_seed_actionability.csv")
    null = pd.read_csv(SOURCE / "fig5b_gate_nulls.csv")
    report = f"""# Academic figure statistics and traceability\n\nGenerated by `experiments/make_academic_figure_suite.py`. No values were invented or downsampled.\n\n## Figure contracts\n\n- **Figure 1:** causal mechanism and timing semantics; diagrammatic, no quantitative claim.\n- **Figure 2:** detector calibration and shifted regret--budget trends; Wilson intervals for 20-run binomial rates and seed-based 95% confidence intervals for four pre-specified control policies (20 paired seeds per point).\n- **Figure 3:** byte-matched AFA paired effects; all 12 locked overall rows, 10 paired seeds each; marker fill encodes Holm-adjusted significance.\n- **Figure 4:** exogenous-versus-endogenous actionability; all selected pre-registered baselines and all 20 queue seed pairs.\n- **Figure 5:** correlation cost and gate validity boundary; all three KG correlations and all 20 confirmatory null rows (10 scenarios x 2 gates), 2,000 repetitions per row.\n\n## Direct recomputation checks\n\n- Queue mean regret gain vs pure VoI: **{packet.regret_gain.mean():.6f}** (normal 95% CI half-width {1.96*packet.regret_gain.std(ddof=1)/math.sqrt(len(packet)):.6f}).\n- Queue mean delay gain vs pure VoI: **{packet.delay_gain.mean():.6f} slots** (normal 95% CI half-width {1.96*packet.delay_gain.std(ddof=1)/math.sqrt(len(packet)):.6f}).\n- Confirmatory null rows: **{len(null)}**, each with **{int(null.replicates.min())}** runs; plotted without filtering or downsampling.\n\n## Source tables\n\nEvery quantitative panel has a machine-readable CSV in `manuscript/figures/source_data/`. The script asserts expected row counts, seeds, budgets, and scenario coverage before export.\n"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    make_architecture()
    make_gate_control()
    make_afa()
    make_actionability()
    make_robustness()
    write_statistics_report()
    manifest = {
        "figures": [
            "fig_architecture_academic", "fig_gate_control_academic", "fig_afa_academic",
            "fig_actionability_academic", "fig_robustness_academic"
        ],
        "formats": ["pdf", "png", "svg"],
        "source_data_dir": str(SOURCE),
        "statistics_report": str(REPORT),
    }
    (SOURCE / "academic_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()




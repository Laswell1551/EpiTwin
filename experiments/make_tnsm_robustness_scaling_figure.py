"""Render the five-panel TNSM robustness and operational-boundary figure.

All plotted quantities are derived from frozen experiment CSVs. In particular,
panel (a) uses the manuscript's per-seed relative-effect estimand and panel (b)
exposes all six retained complete-run null-stress conditions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "tnsm_extension"
SOURCE = OUT / "source_data"
EXTENDED = ROOT / "results" / "extended_evidence"
REVIEWER = ROOT / "results" / "reviewer_focus_ablation"

MAGENTA = "#C05A8A"
BLUE = "#1F77B4"
SKY = "#56B4E9"
GREEN = "#009E73"
AMBER = "#E69F00"
ORANGE = "#D55E00"
CHARCOAL = "#30343B"
GREY = "#7A7F87"
LIGHT = "#E6E8EB"

IMPAIRMENT_ORDER = ("nominal", "loss-10pct", "delay-2slot", "compression-1x")
IMPAIRMENT_LABEL = {
    "nominal": "Nominal",
    "loss-10pct": "10% report loss",
    "delay-2slot": "Two-slot delay",
    "compression-1x": "1-bit compression",
}
BASELINE_ORDER = ("aif_efe_proxy", "max_uncertainty", "episync_voi")
BASELINE_STYLE = {
    "aif_efe_proxy": (AMBER, "P", "EFE proxy", -0.20),
    "max_uncertainty": (SKY, "^", "Max uncertainty", 0.0),
    "episync_voi": (BLUE, "o", "Pure VoI", 0.20),
}

NULL_ORDER = (
    "iid_gaussian",
    "correlated_full_whitening",
    "correlated_diagonal_whitening",
    "ar1_time_correlation",
    "student_t5",
    "one_percent_bursts",
)
NULL_LABEL = {
    "iid_gaussian": "IID Gaussian",
    "correlated_full_whitening": "Full-cov. whitening",
    "correlated_diagonal_whitening": "Diagonal whitening",
    "ar1_time_correlation": "AR(1) dependence",
    "student_t5": "Student-t (df=5)",
    "one_percent_bursts": "1% bursts",
}
NOMINAL_ALPHA = 0.025

GATE_VARIANTS = (
    "grid_sparse",
    "grid_dense",
    "horizon_2x",
    "horizon_4x",
    "response_information_gain",
    "response_inflated_boundary",
)
GATE_LABEL = {
    "grid_sparse": "Sparse mixture grid",
    "grid_dense": "Dense mixture grid",
    "horizon_2x": "Evidence horizon 2N",
    "horizon_4x": "Evidence horizon 4N",
    "response_information_gain": "Info-gain response",
    "response_inflated_boundary": "Inflated boundary",
}
GATE_BUDGET_STYLE = {
    2: (CHARCOAL, "o", -0.18),
    3: (MAGENTA, "s", 0.0),
    4: (BLUE, "^", 0.18),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def mean_t_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2 or np.allclose(values, values[0]):
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def exact_binomial_ci(successes: int, trials: int) -> tuple[float, float]:
    """Two-sided 95% Clopper-Pearson interval."""
    lower = 0.0 if successes == 0 else float(
        stats.beta.ppf(0.025, successes, trials - successes + 1)
    )
    upper = 1.0 if successes == trials else float(
        stats.beta.ppf(0.975, successes + 1, trials - successes)
    )
    return lower, upper


def build_impairment_relative_effects(
    runs: pd.DataFrame, paired_summary: pd.DataFrame
) -> pd.DataFrame:
    shifted = runs[runs.scenario == "shift"].copy()
    target = shifted[shifted.method == "episync"][
        ["condition", "budget", "seed", "decision_regret"]
    ].rename(columns={"decision_regret": "episync_regret"})
    rows: list[dict] = []
    for baseline in BASELINE_ORDER:
        base = shifted[shifted.method == baseline][
            ["condition", "budget", "seed", "decision_regret"]
        ].rename(columns={"decision_regret": "baseline_regret"})
        paired = base.merge(
            target, on=["condition", "budget", "seed"], validate="one_to_one"
        )
        paired["relative_effect_pct"] = 100.0 * (
            paired.baseline_regret - paired.episync_regret
        ) / paired.baseline_regret
        for condition in IMPAIRMENT_ORDER:
            values = paired.loc[
                paired.condition == condition, "relative_effect_pct"
            ].to_numpy(float)
            assert len(values) == 20
            mean, low, high = mean_t_ci(values)
            stored = paired_summary[
                (paired_summary.scenario == "shift")
                & (paired_summary.condition == condition)
                & (paired_summary.baseline == baseline)
            ]
            assert len(stored) == 1
            assert np.isclose(
                mean,
                float(stored.iloc[0].mean_paired_relative_gain_pct),
                rtol=0,
                atol=1e-11,
            )
            rows.append(
                {
                    "condition": condition,
                    "baseline": baseline,
                    "paired_seeds": len(values),
                    "mean_relative_effect_pct": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "estimand": (
                        "mean_s 100*(regret_baseline_s-regret_episync_s)"
                        "/regret_baseline_s"
                    ),
                }
            )
    result = pd.DataFrame(rows)
    assert len(result) == 12
    return result


def prepare_null_stress(null_stress: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for scenario in NULL_ORDER:
        selected = null_stress[null_stress.scenario == scenario]
        assert len(selected) == 1
        row = selected.iloc[0]
        trials = int(row.replicates)
        alarms = int(row.alarms)
        low, high = exact_binomial_ci(alarms, trials)
        assert np.isclose(low, float(row.binomial_ci95_low), atol=1e-13)
        assert np.isclose(high, float(row.binomial_ci95_high), atol=1e-13)
        rows.append(
            {
                **row.to_dict(),
                "exact_ci95_low": low,
                "exact_ci95_high": high,
                "nominal_alpha": NOMINAL_ALPHA,
                "interval": "Clopper-Pearson exact 95% CI",
            }
        )
    result = pd.DataFrame(rows)
    assert len(result) == 6
    return result


def prepare_correlation(summary: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for row in summary.sort_values("correlation").itertuples(index=False):
        trials = runs[runs.correlation == row.correlation]
        assert len(trials) == int(row.instances) == 800
        successes = int(trials.query_agreement.sum())
        low, high = exact_binomial_ci(successes, len(trials))
        rows.append(
            {
                **row._asdict(),
                "agreement_ci95_low": low,
                "agreement_ci95_high": high,
                "agreement_interval": "Clopper-Pearson exact 95% CI",
            }
        )
    result = pd.DataFrame(rows)
    assert len(result) == 3
    return result


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.15, 1.06, f"({letter})", transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", ha="left", va="bottom",
        color=CHARCOAL, clip_on=False,
    )
    ax.set_title(title, loc="left", fontweight="semibold", pad=5)


def plot_impairment(ax: plt.Axes, effects: pd.DataFrame) -> None:
    y = np.arange(len(IMPAIRMENT_ORDER), dtype=float)
    indexed = effects.set_index(["condition", "baseline"])
    for baseline in BASELINE_ORDER:
        color, marker, label, offset = BASELINE_STYLE[baseline]
        means = np.array([
            indexed.loc[(condition, baseline), "mean_relative_effect_pct"]
            for condition in IMPAIRMENT_ORDER
        ])
        lows = np.array([
            indexed.loc[(condition, baseline), "ci95_low"]
            for condition in IMPAIRMENT_ORDER
        ])
        highs = np.array([
            indexed.loc[(condition, baseline), "ci95_high"]
            for condition in IMPAIRMENT_ORDER
        ])
        ax.errorbar(
            means, y + offset, xerr=[means - lows, highs - means],
            fmt=marker, color=color,
            markerfacecolor=color if baseline != "max_uncertainty" else "white",
            markeredgecolor=color, markeredgewidth=0.9, markersize=4.5,
            capsize=2.1, elinewidth=0.9, label=label, zorder=3,
        )
    ax.axvline(0, color=CHARCOAL, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_yticks(y, [IMPAIRMENT_LABEL[c] for c in IMPAIRMENT_ORDER])
    ax.invert_yaxis()
    ax.set_ylim(3.5, -1.0)
    ax.set_xlabel("Paired regret reduction (%)\npositive favours EpiSync")
    ax.grid(axis="x", color=LIGHT, linewidth=0.5)
    ax.legend(
        ncol=3, loc="upper left", columnspacing=0.65,
        handletextpad=0.3, borderaxespad=0.15,
    )
    panel_title(ax, "a", "Robustness to telemetry impairments")


def plot_null_stress(ax: plt.Axes, null_data: pd.DataFrame) -> None:
    ordered = null_data.set_index("scenario").loc[list(NULL_ORDER)]
    y = np.arange(len(NULL_ORDER), dtype=float)
    rates = ordered.complete_run_alarm_rate.to_numpy(float)
    lows = ordered.exact_ci95_low.to_numpy(float)
    highs = ordered.exact_ci95_high.to_numpy(float)
    colors = [BLUE, GREEN, ORANGE, ORANGE, MAGENTA, MAGENTA]
    markers = ["o", "s", "^", "D", "P", "X"]
    for yi, rate, low, high, color, marker in zip(
        y, rates, lows, highs, colors, markers
    ):
        ax.errorbar(
            rate, yi, xerr=[[rate - low], [high - rate]], fmt=marker,
            color=color, markerfacecolor="white" if yi < 2 else color,
            markeredgewidth=0.9, markersize=4.5, capsize=2.0,
            elinewidth=0.9, zorder=3,
        )
        text_offset = (-5, 0) if rate >= 0.30 else (5, 0)
        text_align = "right" if rate >= 0.30 else "left"
        ax.annotate(
            f"{100 * rate:.2f}%", (rate, yi), xytext=text_offset,
            textcoords="offset points", va="center", ha=text_align, fontsize=6.8,
            color=CHARCOAL,
        )
    ax.axvline(NOMINAL_ALPHA, color=AMBER, linewidth=1.0, linestyle=(0, (4, 2)))
    ax.text(
        NOMINAL_ALPHA, -0.55, r"nominal $\alpha=2.5\%$",
        ha="center", va="bottom", fontsize=6.8, color=ORANGE,
    )
    ax.set_xscale("log")
    ax.set_xlim(8e-5, 1.60)
    ax.set_xticks(
        [0.001, 0.01, 0.025, 0.1, 1.0],
        ["0.1%", "1%", "2.5%", "10%", "100%"],
    )
    ax.set_yticks(y, [NULL_LABEL[c] for c in NULL_ORDER])
    ax.invert_yaxis()
    ax.set_ylim(5.5, -1.0)
    ax.set_xlabel("Complete-run alarm rate (log scale)")
    ax.grid(axis="x", color=LIGHT, linewidth=0.5, which="major")
    panel_title(ax, "b", "Anytime-validity stress boundary")


def plot_gate_sensitivity(ax: plt.Axes, sensitivity: pd.DataFrame) -> None:
    y = np.arange(len(GATE_VARIANTS), dtype=float)
    indexed = sensitivity.set_index(["variant", "budget"])
    for budget in (2, 3, 4):
        color, marker, offset = GATE_BUDGET_STYLE[budget]
        means = np.array([
            indexed.loc[(variant, budget), "candidate_minus_locked"]
            for variant in GATE_VARIANTS
        ])
        lows = np.array([
            indexed.loc[(variant, budget), "ci95_low"]
            for variant in GATE_VARIANTS
        ])
        highs = np.array([
            indexed.loc[(variant, budget), "ci95_high"]
            for variant in GATE_VARIANTS
        ])
        ax.errorbar(
            means, y + offset, xerr=[means - lows, highs - means],
            fmt=marker, color=color,
            markerfacecolor=color if budget != 2 else "white",
            markeredgewidth=0.9, markersize=4.2, capsize=2.0,
            elinewidth=0.85, label=f"B={budget}", zorder=3,
        )
    ax.axvline(0, color=CHARCOAL, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_yticks(y, [GATE_LABEL[v] for v in GATE_VARIANTS])
    ax.invert_yaxis()
    ax.set_ylim(6.35, -0.5)
    for split in (1.5, 3.5):
        ax.axhline(split, color=LIGHT, linewidth=0.7, zorder=0)
    ax.set_xlabel("Candidate − locked-gate regret\npositive means candidate is worse")
    ax.grid(axis="x", color=LIGHT, linewidth=0.5)
    ax.legend(
        ncol=3, loc="lower right", columnspacing=0.65,
        handletextpad=0.3, borderaxespad=0.15,
    )
    panel_title(ax, "c", "Sensitivity relative to the locked gate")


def plot_correlation(
    ax_top: plt.Axes, ax_bottom: plt.Axes, correlation: pd.DataFrame
) -> None:
    ordered = correlation.sort_values("correlation")
    x = ordered.correlation.to_numpy(float)
    agreement = 100.0 * ordered.query_agreement.to_numpy(float)
    agreement_low = 100.0 * ordered.agreement_ci95_low.to_numpy(float)
    agreement_high = 100.0 * ordered.agreement_ci95_high.to_numpy(float)
    ax_top.errorbar(
        x, agreement, yerr=[agreement - agreement_low, agreement_high - agreement],
        fmt="o-", color=BLUE, markerfacecolor=BLUE, markersize=4.3,
        linewidth=1.2, capsize=2.0, elinewidth=0.85,
    )
    ax_top.set_ylabel("Agreement (%)")
    ax_top.set_ylim(80, 101.5)
    ax_top.grid(axis="y", color=LIGHT, linewidth=0.5)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.text(
        0.02, 0.10, "Selected-query agreement", transform=ax_top.transAxes,
        color=BLUE, fontsize=6.8, va="bottom",
    )
    panel_title(ax_top, "d", "Correlation audit of diagonal valuation")

    gap = 100.0 * ordered.relative_kg_gap.to_numpy(float)
    gap_low = 100.0 * ordered.relative_gap_ci95_low.to_numpy(float)
    gap_high = 100.0 * ordered.relative_gap_ci95_high.to_numpy(float)
    ax_bottom.errorbar(
        x, gap, yerr=[gap - gap_low, gap_high - gap], fmt="s--",
        color=MAGENTA, markerfacecolor="white", markeredgewidth=0.9,
        markersize=4.2, linewidth=1.15, capsize=2.0, elinewidth=0.85,
    )
    ax_bottom.set_xlabel(r"State correlation $\rho$")
    ax_bottom.set_ylabel("KG gap (%)")
    ax_bottom.set_xticks(x)
    ax_bottom.set_ylim(-0.08, max(2.15, 1.15 * gap_high.max()))
    ax_bottom.grid(axis="y", color=LIGHT, linewidth=0.5)
    ax_bottom.text(
        0.02, 0.88, "Relative value loss", transform=ax_bottom.transAxes,
        color=MAGENTA, fontsize=6.8, va="top",
    )


def plot_latency(
    ax: plt.Axes, scaling: pd.DataFrame, correlated_runtime: pd.DataFrame
) -> None:
    styles = {
        "episync": (MAGENTA, "*", "EpiSync"),
        "aif_efe_proxy": (AMBER, "P", "EFE proxy"),
        "max_uncertainty": (SKY, "^", "Max uncertainty"),
    }
    for method, (color, marker, label) in styles.items():
        group = scaling[scaling.method == method].sort_values("entities")
        ax.plot(
            group.entities, group.mean_latency_ms, color=color, marker=marker,
            markerfacecolor=color, markersize=4.5 if method != "episync" else 5.7,
            linewidth=1.35, label=label,
        )
        ax.plot(
            group.entities, group.p95_latency_ms, color=color, marker=marker,
            markerfacecolor="white", markeredgewidth=0.9, markersize=4.0,
            linewidth=0.95, linestyle=(0, (2, 1.5)),
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([12, 24, 48, 96, 192], ["12", "24", "48", "96", "192"])
    ax.set_yticks([0.1, 1.0, 10.0], ["0.1", "1", "10"])
    ax.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax.get_yaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("Telemetry entities, K")
    ax.set_ylabel("Selection latency (ms, log scale)")
    ax.grid(color=LIGHT, linewidth=0.5, which="major")
    ax.legend(
        ncol=3, loc="upper left", columnspacing=0.8,
        handletextpad=0.35, borderaxespad=0.2,
    )
    ax.text(
        0.99, 0.96, "solid/filled: mean   dashed/open: p95",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=GREY,
    )
    at_192 = correlated_runtime[correlated_runtime.entities == 192].set_index("method")
    closed = float(at_192.loc["closed_form_diagonal", "mean_ms"])
    quadrature = float(at_192.loc["quadrature_correlated_kg", "mean_ms"])
    ax.text(
        0.99, 0.07,
        "Separate correlated-KG audit at K=192: "
        f"closed form {closed:.2f} ms; quadrature {quadrature:.2f} ms "
        f"({quadrature / closed:.1f}×)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
        color=CHARCOAL,
        bbox=dict(
            boxstyle="square,pad=0.22", facecolor="white",
            edgecolor="#BFC3C8", linewidth=0.55,
        ),
    )
    panel_title(ax, "e", "Online selection latency")


def write_source_and_manifest(
    target: Path,
    effects: pd.DataFrame,
    null_data: pd.DataFrame,
    sensitivity: pd.DataFrame,
    correlation: pd.DataFrame,
    scaling: pd.DataFrame,
    correlated_runtime: pd.DataFrame,
    input_paths: list[Path],
) -> None:
    exports = {
        "fig8_impairment_relative_effects.csv": effects,
        "fig8_null_stress.csv": null_data,
        "fig8_gate_sensitivity.csv": sensitivity,
        "fig8_correlated_kg.csv": correlation,
        "fig8_scalability.csv": scaling,
        "fig8_correlated_kg_runtime.csv": correlated_runtime,
    }
    exported_paths: list[Path] = []
    for name, frame in exports.items():
        path = SOURCE / name
        frame.to_csv(path, index=False)
        exported_paths.append(path)

    manifest = {
        "figure": target.name,
        "figure_number": 8,
        "layout": "five-panel asymmetric 3x2 mosaic; panel e spans both columns",
        "formats": ["pdf", "svg", "png"],
        "width_inches": 7.16,
        "height_inches": 6.10,
        "minimum_text_points": 6.8,
        "input_sha256": {relpath(path): sha256(path) for path in input_paths},
        "plotted_source_csv_sha256": {
            relpath(path): sha256(path) for path in exported_paths
        },
        "source_rows": {
            "impairment_relative_effects": int(len(effects)),
            "null_stress_conditions": int(len(null_data)),
            "gate_sensitivity_cells": int(len(sensitivity)),
            "correlation_levels": int(len(correlation)),
            "scaling_cells": int(len(scaling)),
            "correlated_runtime_cells": int(len(correlated_runtime)),
        },
        "statistics": {
            "impairment": (
                "mean over paired seeds of 100*(baseline-EpiSync)/baseline; "
                "Student-t 95% CI, n=20"
            ),
            "null_stress": (
                "complete-run alarm fraction with exact two-sided 95% "
                "Clopper-Pearson interval, n=2000 per condition; "
                "reference alpha=0.025"
            ),
            "gate_sensitivity": (
                "stored candidate-minus-locked paired mean and Student-t 95% CI, n=20"
            ),
            "correlation": (
                "query agreement with exact binomial 95% CI and relative KG gap "
                "with stored 95% CI, n=800 per correlation"
            ),
            "latency": "stored mean and p95 over 60 repeats per standard cell",
        },
        "script_sha256": sha256(Path(__file__)),
        "no_fabrication": (
            "Every plotted value is copied from or deterministically derived "
            "from the hashed frozen input CSVs."
        ),
    }
    manifest_path = OUT / f"{target.name}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    input_paths = [
        EXTENDED / "robustness_runs.csv",
        EXTENDED / "paired_tests.csv",
        EXTENDED / "scalability.csv",
        REVIEWER / "gate_sensitivity_paired.csv",
        REVIEWER / "correlated_kg_summary.csv",
        REVIEWER / "correlated_kg_runs.csv",
        REVIEWER / "correlated_kg_runtime.csv",
        REVIEWER / "null_robustness.csv",
    ]
    (
        robustness_runs,
        paired_summary,
        scaling,
        sensitivity_all,
        correlation_summary,
        correlation_runs,
        correlated_runtime,
        null_stress,
    ) = [pd.read_csv(path) for path in input_paths]

    assert len(robustness_runs) == 640
    assert set(robustness_runs.condition) == set(IMPAIRMENT_ORDER)
    assert set(robustness_runs.method) == {
        "aif_efe_proxy", "max_uncertainty", "episync_voi", "episync"
    }
    assert robustness_runs.groupby(
        ["condition", "scenario", "method"]
    ).seed.nunique().eq(20).all()

    effects = build_impairment_relative_effects(robustness_runs, paired_summary)
    sensitivity = sensitivity_all[sensitivity_all.scenario == "shift"].copy()
    sensitivity["budget"] = sensitivity.budget.astype(int)
    assert len(sensitivity) == 18
    assert set(sensitivity.variant) == set(GATE_VARIANTS)
    assert set(sensitivity.budget) == {2, 3, 4}

    null_data = prepare_null_stress(null_stress)
    correlation = prepare_correlation(correlation_summary, correlation_runs)
    assert len(scaling) == 15
    assert (scaling.repeats == 60).all()
    assert set(scaling.entities.astype(int)) == {12, 24, 48, 96, 192}
    assert set(correlated_runtime.method) == {
        "closed_form_diagonal", "quadrature_correlated_kg"
    }

    numeric_checks = [
        (effects, ["mean_relative_effect_pct", "ci95_low", "ci95_high"]),
        (null_data, ["complete_run_alarm_rate", "exact_ci95_low", "exact_ci95_high"]),
        (sensitivity, ["candidate_minus_locked", "ci95_low", "ci95_high"]),
        (correlation, [
            "query_agreement", "agreement_ci95_low", "agreement_ci95_high",
            "relative_kg_gap", "relative_gap_ci95_low", "relative_gap_ci95_high",
        ]),
        (scaling, ["mean_latency_ms", "p95_latency_ms"]),
        (correlated_runtime, ["mean_ms", "p95_ms"]),
    ]
    for frame, columns in numeric_checks:
        assert np.isfinite(frame[columns].to_numpy(float)).all()

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig = plt.figure(figsize=(7.16, 6.10))
    grid = fig.add_gridspec(
        3, 2, width_ratios=(1.06, 0.94), height_ratios=(1.00, 1.16, 0.94),
        left=0.160, right=0.985, bottom=0.085, top=0.950,
        wspace=0.55, hspace=0.62,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    corr_grid = grid[1, 1].subgridspec(2, 1, hspace=0.12)
    ax_d_top = fig.add_subplot(corr_grid[0, 0])
    ax_d_bottom = fig.add_subplot(corr_grid[1, 0], sharex=ax_d_top)
    ax_e = fig.add_subplot(grid[2, :])

    plot_impairment(ax_a, effects)
    plot_null_stress(ax_b, null_data)
    plot_gate_sensitivity(ax_c, sensitivity)
    plot_correlation(ax_d_top, ax_d_bottom, correlation)
    plot_latency(ax_e, scaling, correlated_runtime)

    target = OUT / "fig_tnsm_robustness_scaling"
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".svg"))
    fig.savefig(target.with_suffix(".png"), dpi=600)
    plt.close(fig)

    write_source_and_manifest(
        target, effects, null_data, sensitivity, correlation,
        scaling, correlated_runtime, input_paths,
    )
    print(target.with_suffix(".pdf"))
    print(target.with_suffix(".svg"))
    print(target.with_suffix(".png"))
    print(OUT / f"{target.name}_manifest.json")


if __name__ == "__main__":
    main()
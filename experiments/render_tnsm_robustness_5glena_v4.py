"""Render evidence-dense v4 versions of EpiTwin TNSM Figs. 8 and 9.

The script is intentionally read-only with respect to ``--root``.  It reads
only frozen CSV/JSON artifacts, derives plotted statistics deterministically,
and writes figures, plotted source data, and provenance manifests below
``--out``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats


MAGENTA = "#C05A8A"
BLUE = "#1F77B4"
SKY = "#56B4E9"
GREEN = "#009E73"
AMBER = "#E69F00"
ORANGE = "#D55E00"
BROWN = "#7E6148"
CHARCOAL = "#30343B"
GREY = "#747A82"
MID_GREY = "#A8ADB3"
LIGHT_GREY = "#E3E6E9"
PALE_GREY = "#F4F5F6"
WHITE = "#FFFFFF"
TEAL = "#2A9D8F"

FIG8_SIZE = (7.16, 5.25)
FIG9_SIZE = (7.16, 4.55)
PNG_DPI = 600
MIN_FONT_PT = 6.8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_key(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return f"local:{path.name}"


def mean_t_ci(values: Iterable[float]) -> tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Student-t interval requires finite, nonempty values.")
    mean = float(array.mean())
    if array.size < 2 or np.allclose(array, array[0], rtol=0.0, atol=0.0):
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, array.size - 1) * stats.sem(array))
    return mean, mean - radius, mean + radius


def exact_binomial_ci(successes: int, trials: int) -> tuple[float, float]:
    if not 0 <= successes <= trials or trials <= 0:
        raise ValueError("Invalid binomial count.")
    low = (
        0.0
        if successes == 0
        else float(stats.beta.ppf(0.025, successes, trials - successes + 1))
    )
    high = (
        1.0
        if successes == trials
        else float(stats.beta.ppf(0.975, successes + 1, trials - successes))
    )
    return low, high


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.35,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    *,
    label_x: float = -0.12,
    title_pad: float = 4.5,
) -> None:
    ax.text(
        label_x,
        1.035,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.7,
        fontweight="bold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.set_title(
        title,
        loc="left",
        pad=title_pad,
        fontsize=8.35,
        fontweight="semibold",
        color=CHARCOAL,
    )


def style_quant_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.grid(axis=grid_axis, color=LIGHT_GREY, linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(axis="both", colors=CHARCOAL, pad=1.8)


def save_vector_and_preview(
    fig: plt.Figure,
    out: Path,
    stem: str,
) -> dict[str, Path]:
    paths = {
        "pdf": out / f"{stem}.pdf",
        "svg": out / f"{stem}.svg",
        "png": out / f"{stem}.png",
    }
    fig.savefig(paths["pdf"])
    fig.savefig(paths["svg"])
    fig.savefig(paths["png"], dpi=PNG_DPI)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Figure 8
# ---------------------------------------------------------------------------


FIG8_IMPAIRMENT_ORDER = (
    "nominal",
    "loss-10pct",
    "delay-2slot",
    "compression-1x",
)
FIG8_IMPAIRMENT_LABEL = {
    "nominal": "Nominal",
    "loss-10pct": "10% report loss",
    "delay-2slot": "Two-slot delay",
    "compression-1x": "1-bit compression",
}
FIG8_BASELINE_ORDER = ("aif_efe_proxy", "max_uncertainty", "episync_voi")
FIG8_BASELINE_STYLE = {
    "aif_efe_proxy": (AMBER, "P", "EFE proxy", -0.20),
    "max_uncertainty": (SKY, "^", "Max uncertainty", 0.0),
    "episync_voi": (BLUE, "o", "Pure VoI", 0.20),
}
FIG8_NULL_ORDER = (
    "iid_gaussian",
    "correlated_full_whitening",
    "correlated_diagonal_whitening",
    "ar1_time_correlation",
    "student_t5",
    "one_percent_bursts",
)
FIG8_NULL_LABEL = {
    "iid_gaussian": "IID Gaussian",
    "correlated_full_whitening": "Full-cov. whitening",
    "correlated_diagonal_whitening": "Diagonal whitening",
    "ar1_time_correlation": "AR(1) dependence",
    "student_t5": "Student-t (df=5)",
    "one_percent_bursts": "1% bursts",
}
FIG8_NULL_COLOR = {
    "iid_gaussian": BLUE,
    "correlated_full_whitening": GREEN,
    "correlated_diagonal_whitening": SKY,
    "ar1_time_correlation": AMBER,
    "student_t5": ORANGE,
    "one_percent_bursts": MAGENTA,
}
FIG8_GATE_ORDER = (
    "grid_sparse",
    "grid_dense",
    "horizon_2x",
    "horizon_4x",
    "response_information_gain",
    "response_inflated_boundary",
)
FIG8_GATE_LABEL = {
    "grid_sparse": "Sparse grid",
    "grid_dense": "Dense grid",
    "horizon_2x": "Horizon 2N",
    "horizon_4x": "Horizon 4N",
    "response_information_gain": "Info-gain response",
    "response_inflated_boundary": "Inflated boundary",
}
FIG8_GATE_STYLE = {
    2: (CHARCOAL, "o", -0.18),
    3: (MAGENTA, "s", 0.0),
    4: (BLUE, "^", 0.18),
}
FIG8_STANDARD_METHOD = {
    "max_uncertainty": (SKY, "^", "Max uncertainty"),
    "aif_efe_proxy": (AMBER, "P", "EFE proxy"),
    "episync": (MAGENTA, "o", "EpiSync"),
}
FIG8_CORRELATED_METHOD = {
    "closed_form_diagonal": (BLUE, "o", "Diagonal closed form"),
    "quadrature_correlated_kg": (ORANGE, "s", "Correlated quadrature"),
}


@dataclass
class Fig8Data:
    impairment: pd.DataFrame
    null_stress: pd.DataFrame
    gate_sensitivity: pd.DataFrame
    correlation: pd.DataFrame
    standard_latency: pd.DataFrame
    correlated_latency: pd.DataFrame
    input_paths: list[Path]


def load_fig8_data(root: Path) -> Fig8Data:
    extended = root / "results" / "reference" / "extended_evidence"
    reviewer = root / "results" / "reference" / "reviewer_focus_ablation"
    paths = [
        extended / "robustness_runs.csv",
        extended / "paired_tests.csv",
        extended / "scalability.csv",
        reviewer / "gate_sensitivity_paired.csv",
        reviewer / "correlated_kg_summary.csv",
        reviewer / "correlated_kg_runs.csv",
        reviewer / "correlated_kg_runtime.csv",
        reviewer / "null_robustness.csv",
    ]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    (
        runs,
        paired_summary,
        standard_latency,
        gate_all,
        correlation_summary,
        correlation_runs,
        correlated_latency,
        null_raw,
    ) = [pd.read_csv(path) for path in paths]

    if len(runs) != 640:
        raise ValueError(f"Fig. 8 impairment suite must have 640 rows, found {len(runs)}.")
    shifted = runs[runs.scenario == "shift"].copy()
    target = shifted[shifted.method == "episync"][
        ["condition", "budget", "seed", "decision_regret"]
    ].rename(columns={"decision_regret": "episync_regret"})
    impairment_rows: list[dict] = []
    for baseline in FIG8_BASELINE_ORDER:
        base = shifted[shifted.method == baseline][
            ["condition", "budget", "seed", "decision_regret"]
        ].rename(columns={"decision_regret": "baseline_regret"})
        paired = base.merge(
            target,
            on=["condition", "budget", "seed"],
            how="inner",
            validate="one_to_one",
        )
        paired["relative_effect_pct"] = (
            100.0
            * (paired.baseline_regret - paired.episync_regret)
            / paired.baseline_regret
        )
        for condition in FIG8_IMPAIRMENT_ORDER:
            values = paired.loc[
                paired.condition == condition, "relative_effect_pct"
            ].to_numpy(float)
            if len(values) != 20:
                raise ValueError(
                    f"Expected 20 paired seeds for {baseline}/{condition}, found {len(values)}."
                )
            mean, low, high = mean_t_ci(values)
            stored = paired_summary[
                (paired_summary.scenario == "shift")
                & (paired_summary.condition == condition)
                & (paired_summary.baseline == baseline)
            ]
            if len(stored) != 1:
                raise ValueError("Missing locked paired summary row.")
            stored_row = stored.iloc[0]
            if "mean_paired_relative_gain_pct" in stored.columns:
                if not np.isclose(
                    mean,
                    float(stored_row.mean_paired_relative_gain_pct),
                    atol=1e-11,
                    rtol=0.0,
                ):
                    raise ValueError(
                        "Recomputed relative impairment estimand disagrees with locked summary."
                    )
            elif "baseline_minus_episync_mean" in stored.columns:
                absolute_effect = float(
                    (
                        paired.loc[paired.condition == condition, "baseline_regret"]
                        - paired.loc[paired.condition == condition, "episync_regret"]
                    ).mean()
                )
                if not np.isclose(
                    absolute_effect,
                    float(stored_row.baseline_minus_episync_mean),
                    atol=1e-11,
                    rtol=0.0,
                ):
                    raise ValueError(
                        "Recomputed absolute paired effect disagrees with locked summary."
                    )
            else:
                raise ValueError("Locked paired summary has no recognised effect field.")
            impairment_rows.append(
                {
                    "condition": condition,
                    "baseline": baseline,
                    "paired_seeds": 20,
                    "mean_relative_effect_pct": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "estimand": (
                        "mean_s 100*(regret_baseline_s-regret_episync_s)"
                        "/regret_baseline_s"
                    ),
                }
            )
    impairment = pd.DataFrame(impairment_rows)
    if len(impairment) != 12:
        raise ValueError("Fig. 8 impairment table must contain 12 cells.")

    null_rows: list[dict] = []
    for scenario in FIG8_NULL_ORDER:
        selected = null_raw[null_raw.scenario == scenario]
        if len(selected) != 1:
            raise ValueError(f"Missing null-stress condition {scenario}.")
        row = selected.iloc[0]
        trials = int(row.replicates)
        alarms = int(row.alarms)
        low, high = exact_binomial_ci(alarms, trials)
        if not np.isclose(low, float(row.binomial_ci95_low), atol=1e-13):
            raise ValueError("Null-stress lower CI mismatch.")
        if not np.isclose(high, float(row.binomial_ci95_high), atol=1e-13):
            raise ValueError("Null-stress upper CI mismatch.")
        null_rows.append(
            {
                **row.to_dict(),
                "exact_ci95_low": low,
                "exact_ci95_high": high,
                "nominal_alpha": 0.025,
                "interval": "Clopper-Pearson exact 95% CI",
            }
        )
    null_stress = pd.DataFrame(null_rows)

    gate = gate_all[gate_all.scenario == "shift"].copy()
    gate["budget"] = gate.budget.astype(int)
    if len(gate) != 18:
        raise ValueError(f"Expected 18 shifted gate cells, found {len(gate)}.")
    if set(gate.variant) != set(FIG8_GATE_ORDER) or set(gate.budget) != {2, 3, 4}:
        raise ValueError("Unexpected Fig. 8 gate-sensitivity design.")

    correlation_rows: list[dict] = []
    for row in correlation_summary.sort_values("correlation").itertuples(index=False):
        trial = correlation_runs[
            np.isclose(correlation_runs.correlation, float(row.correlation))
        ]
        if len(trial) != int(row.instances) or len(trial) != 800:
            raise ValueError("Each correlation level must contain 800 raw trials.")
        agreement_successes = int(trial.query_agreement.sum())
        agree_low, agree_high = exact_binomial_ci(agreement_successes, len(trial))
        if not np.isclose(
            float(trial.relative_kg_gap.mean()),
            float(row.relative_kg_gap),
            atol=1e-14,
            rtol=0.0,
        ):
            raise ValueError("Raw relative KG-gap trials disagree with summary.")
        correlation_rows.append(
            {
                **row._asdict(),
                "agreement_ci95_low": agree_low,
                "agreement_ci95_high": agree_high,
                "agreement_interval": "Clopper-Pearson exact 95% CI",
            }
        )
    correlation = pd.DataFrame(correlation_rows)

    if len(standard_latency) != 15 or set(standard_latency.method) != set(
        FIG8_STANDARD_METHOD
    ):
        raise ValueError("Unexpected standard latency table.")
    if set(standard_latency.repeats.astype(int)) != {60}:
        raise ValueError("Standard latency cells must use 60 repeats.")
    if len(correlated_latency) != 8 or set(correlated_latency.method) != set(
        FIG8_CORRELATED_METHOD
    ):
        raise ValueError("Unexpected correlated-KG latency table.")
    repeats_192 = set(
        correlated_latency.loc[
            correlated_latency.entities == 192, "repeats"
        ].astype(int)
    )
    repeats_other = set(
        correlated_latency.loc[
            correlated_latency.entities != 192, "repeats"
        ].astype(int)
    )
    if repeats_192 != {12} or repeats_other != {30}:
        raise ValueError("Correlated-KG repeat counts do not match the locked harness.")

    return Fig8Data(
        impairment=impairment,
        null_stress=null_stress,
        gate_sensitivity=gate,
        correlation=correlation,
        standard_latency=standard_latency,
        correlated_latency=correlated_latency,
        input_paths=paths,
    )


def plot_fig8_impairment(ax: plt.Axes, data: pd.DataFrame) -> None:
    y = np.arange(len(FIG8_IMPAIRMENT_ORDER), dtype=float)
    indexed = data.set_index(["condition", "baseline"])
    for baseline in FIG8_BASELINE_ORDER:
        color, marker, label, offset = FIG8_BASELINE_STYLE[baseline]
        for yi, condition in enumerate(FIG8_IMPAIRMENT_ORDER):
            row = indexed.loc[(condition, baseline)]
            mean = float(row.mean_relative_effect_pct)
            ax.errorbar(
                mean,
                yi + offset,
                xerr=[
                    [mean - float(row.ci95_low)],
                    [float(row.ci95_high) - mean],
                ],
                fmt=marker,
                markersize=4.5,
                color=color,
                ecolor=color,
                markerfacecolor=color,
                markeredgecolor=WHITE,
                markeredgewidth=0.45,
                elinewidth=0.85,
                capsize=1.8,
                capthick=0.75,
                zorder=3,
                label=label if yi == 0 else None,
            )
    ax.axvline(0, color=GREY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.set_yticks(y, [FIG8_IMPAIRMENT_LABEL[key] for key in FIG8_IMPAIRMENT_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Paired regret reduction (%)\npositive favours EpiSync")
    ax.margins(x=0.08, y=0.18)
    style_quant_axis(ax)
    ax.legend(
        loc="lower right",
        frameon=False,
        handlelength=1.4,
        handletextpad=0.35,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    panel_title(ax, "a", "Robustness to telemetry impairments", label_x=-0.16)


def format_median_observation(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def plot_fig8_null(ax: plt.Axes, data: pd.DataFrame) -> None:
    indexed = data.set_index("scenario").loc[list(FIG8_NULL_ORDER)]
    y = np.arange(len(indexed), dtype=float)
    for yi, scenario in enumerate(FIG8_NULL_ORDER):
        row = indexed.loc[scenario]
        rate = 100.0 * float(row.complete_run_alarm_rate)
        low = 100.0 * float(row.exact_ci95_low)
        high = 100.0 * float(row.exact_ci95_high)
        color = FIG8_NULL_COLOR[scenario]
        ax.errorbar(
            rate,
            yi,
            xerr=[[rate - low], [high - rate]],
            fmt="o",
            markersize=4.3,
            color=color,
            ecolor=color,
            markerfacecolor=color,
            markeredgecolor=WHITE,
            markeredgewidth=0.45,
            elinewidth=0.85,
            capsize=1.7,
            capthick=0.72,
            zorder=3,
        )
        median = format_median_observation(float(row.median_alarm_observation))
        label_on_left = rate >= 25.0
        ax.text(
            rate / 1.20 if label_on_left else rate * 1.22,
            yi,
            f"{rate:.2f}%; {median}",
            fontsize=6.8,
            color=CHARCOAL,
            ha="right" if label_on_left else "left",
            va="center",
            clip_on=True,
        )
    ax.axvline(
        2.5,
        color=AMBER,
        linewidth=0.9,
        linestyle=(0, (3, 2)),
        zorder=1,
    )
    ax.text(
        100.0,
        -0.58,
        r"$\alpha=2.5\%$",
        fontsize=6.8,
        color="#A66E00",
        ha="right",
        va="bottom",
        clip_on=False,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.055, 150.0)
    ax.set_xticks([0.1, 1.0, 10.0, 100.0], ["0.1", "1", "10", "100"])
    ax.set_yticks(y, [FIG8_NULL_LABEL[key] for key in FIG8_NULL_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Complete-run alarm rate (%, log)\nlabel: rate; median alarm observation")
    style_quant_axis(ax)
    panel_title(ax, "b", "Anytime-validity stress", label_x=-0.20)


def plot_fig8_gate(ax: plt.Axes, data: pd.DataFrame) -> None:
    indexed = data.set_index(["variant", "budget"])
    y = np.arange(len(FIG8_GATE_ORDER), dtype=float)
    for budget in (2, 3, 4):
        color, marker, offset = FIG8_GATE_STYLE[budget]
        for yi, variant in enumerate(FIG8_GATE_ORDER):
            row = indexed.loc[(variant, budget)]
            mean = float(row.candidate_minus_locked)
            low = float(row.ci95_low)
            high = float(row.ci95_high)
            exact_zero = mean == 0.0 and low == 0.0 and high == 0.0
            ax.errorbar(
                mean,
                yi + offset,
                xerr=[[mean - low], [high - mean]],
                fmt=marker,
                markersize=4.2,
                color=color,
                ecolor=color,
                markerfacecolor=WHITE if exact_zero else color,
                markeredgecolor=color,
                markeredgewidth=0.8,
                elinewidth=0.82,
                capsize=1.7,
                capthick=0.72,
                zorder=3,
                label=f"B={budget}" if yi == 0 else None,
            )
    ax.axvline(0, color=GREY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.set_yticks(y, [FIG8_GATE_LABEL[key] for key in FIG8_GATE_ORDER])
    ax.invert_yaxis()
    for label, variant in zip(ax.get_yticklabels(), FIG8_GATE_ORDER):
        if variant == "response_inflated_boundary":
            label.set_color(ORANGE)
            label.set_fontweight("semibold")
    ax.set_xlabel("Candidate − locked regret\npositive means candidate is worse")
    ax.margins(x=0.10, y=0.13)
    style_quant_axis(ax)
    ax.legend(
        loc="lower right",
        ncol=3,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.7,
        borderaxespad=0.2,
    )
    panel_title(ax, "c", "Sensitivity relative to the locked gate", label_x=-0.16)


def plot_fig8_correlation_matrix(ax: plt.Axes, data: pd.DataFrame) -> None:
    ordered = data.sort_values("correlation").reset_index(drop=True)
    if len(ordered) != 3:
        raise ValueError("Correlation matrix requires exactly three rho levels.")

    agreement = ordered.query_agreement.to_numpy(float) * 100.0
    agreement_low = ordered.agreement_ci95_low.to_numpy(float) * 100.0
    agreement_high = ordered.agreement_ci95_high.to_numpy(float) * 100.0
    rel_gap = ordered.relative_kg_gap.to_numpy(float) * 100.0
    rel_low = ordered.relative_gap_ci95_low.to_numpy(float) * 100.0
    rel_high = ordered.relative_gap_ci95_high.to_numpy(float) * 100.0
    abs_gap = ordered.absolute_kg_gap.to_numpy(float) * 1000.0
    abs_low = ordered.absolute_gap_ci95_low.to_numpy(float) * 1000.0
    abs_high = ordered.absolute_gap_ci95_high.to_numpy(float) * 1000.0

    severity = np.vstack(
        [
            100.0 - agreement,
            rel_gap,
            abs_gap,
        ]
    )
    normalized = np.zeros_like(severity)
    for row in range(severity.shape[0]):
        maximum = float(np.max(severity[row]))
        if maximum > 0:
            normalized[row] = severity[row] / maximum
    cmap = LinearSegmentedColormap.from_list(
        "audit_tint", [WHITE, "#F9E9DC", "#E8A16C"]
    )
    n_rows, n_columns = normalized.shape
    ax.pcolormesh(
        np.arange(n_columns + 1) - 0.5,
        np.arange(n_rows + 1) - 0.5,
        normalized,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="flat",
        edgecolors=WHITE,
        linewidth=0.8,
    )
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)

    rows = [
        (agreement, agreement_low, agreement_high, "{:.2f}", "%"),
        (rel_gap, rel_low, rel_high, "{:.2f}", "%"),
        (abs_gap, abs_low, abs_high, "{:.3f}", ""),
    ]
    for ri, (mean_values, low_values, high_values, formatter, suffix) in enumerate(rows):
        for ci in range(3):
            mean_text = formatter.format(mean_values[ci])
            low_text = formatter.format(low_values[ci])
            high_text = formatter.format(high_values[ci])
            ax.text(
                ci,
                ri,
                f"{mean_text}{suffix}\n[{low_text}, {high_text}]",
                ha="center",
                va="center",
                fontsize=6.8,
                color=CHARCOAL,
                linespacing=1.08,
            )

    ax.set_xticks(
        np.arange(3),
        [rf"$\rho={value:g}$" for value in ordered.correlation.to_numpy(float)],
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_yticks(
        np.arange(3),
        [
            "Query agreement (%) ↑",
            "Relative KG gap (%) ↓",
            "Absolute KG gap (×10^-3) ↓",
        ],
    )
    ax.tick_params(axis="both", length=0, pad=2.2)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color=WHITE, linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.text(
        0.0,
        -0.23,
        "Mean [95% CI]; n=800/ρ; row-normalized tint.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        ha="left",
        va="top",
        clip_on=False,
    )
    panel_title(ax, "d", "Correlation audit of diagonal valuation", label_x=-0.20)


def plot_latency_curve(
    ax: plt.Axes,
    frame: pd.DataFrame,
    styles: dict[str, tuple[str, str, str]],
    *,
    show_ylabel: bool,
) -> None:
    for method, (color, marker, _label) in styles.items():
        group = frame[frame.method == method].sort_values("entities")
        mean_field = (
            "mean_latency_ms" if "mean_latency_ms" in group.columns else "mean_ms"
        )
        p95_field = (
            "p95_latency_ms" if "p95_latency_ms" in group.columns else "p95_ms"
        )
        ax.plot(
            group.entities,
            group[mean_field],
            color=color,
            marker=marker,
            markersize=3.8,
            linewidth=1.25,
            linestyle="-",
            zorder=3,
        )
        ax.plot(
            group.entities,
            group[p95_field],
            color=color,
            marker=marker,
            markerfacecolor=WHITE,
            markeredgecolor=color,
            markersize=3.5,
            linewidth=0.95,
            linestyle=(0, (3, 2)),
            zorder=2,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1.0, 10.0], ["0.1", "1", "10"])
    entities = sorted(frame.entities.astype(int).unique())
    ax.set_xticks(entities, [str(value) for value in entities])
    ax.set_xlabel("Telemetry entities, K")
    if show_ylabel:
        ax.set_ylabel("Selection latency (ms, log)")
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_ylim(0.075, 18.5)
    style_quant_axis(ax, grid_axis="y")


def plot_fig8_latency(
    ax_standard: plt.Axes,
    ax_correlated: plt.Axes,
    standard: pd.DataFrame,
    correlated: pd.DataFrame,
) -> None:
    plot_latency_curve(
        ax_standard, standard, FIG8_STANDARD_METHOD, show_ylabel=True
    )
    plot_latency_curve(
        ax_correlated, correlated, FIG8_CORRELATED_METHOD, show_ylabel=False
    )
    ax_standard.set_title(
        "Standard harness · 60 repeats/cell",
        loc="left",
        fontsize=6.8,
        fontweight="semibold",
        pad=1.5,
        color=CHARCOAL,
    )
    ax_correlated.set_title(
        "Correlated-KG harness · n=30; K=192 n=12",
        loc="left",
        fontsize=6.8,
        fontweight="semibold",
        pad=1.5,
        color=CHARCOAL,
    )
    ax_standard.text(
        -0.075,
        1.18,
        "(e)",
        transform=ax_standard.transAxes,
        fontsize=8.7,
        fontweight="bold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax_standard.text(
        0.0,
        1.18,
        "Online selection latency",
        transform=ax_standard.transAxes,
        fontsize=8.35,
        fontweight="semibold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
        clip_on=False,
    )

    method_handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markersize=3.8,
            linewidth=1.2,
            label=label,
        )
        for color, marker, label in FIG8_STANDARD_METHOD.values()
    ]
    style_handles = [
        Line2D([], [], color=CHARCOAL, linewidth=1.2, label="Mean"),
        Line2D(
            [],
            [],
            color=CHARCOAL,
            linewidth=1.0,
            linestyle=(0, (3, 2)),
            label="p95",
        ),
    ]
    ax_standard.legend(
        handles=method_handles + style_handles,
        loc="upper left",
        ncol=3,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.35,
        columnspacing=0.75,
        borderaxespad=0.25,
    )
    corr_handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markersize=3.8,
            linewidth=1.2,
            label=label,
        )
        for color, marker, label in FIG8_CORRELATED_METHOD.values()
    ]
    ax_correlated.legend(
        handles=corr_handles,
        loc="upper left",
        frameon=False,
        handlelength=1.5,
        handletextpad=0.35,
        borderaxespad=0.25,
    )


def render_fig8(root: Path, out: Path) -> dict:
    data = load_fig8_data(root)
    configure_style()
    fig = plt.figure(figsize=FIG8_SIZE)
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=(1.08, 0.92),
        height_ratios=(1.16, 1.10, 0.86),
        left=0.125,
        right=0.985,
        bottom=0.085,
        top=0.945,
        wspace=0.44,
        hspace=0.62,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    latency_grid = grid[2, :].subgridspec(
        1, 2, width_ratios=(1.32, 0.88), wspace=0.24
    )
    ax_e1 = fig.add_subplot(latency_grid[0, 0])
    ax_e2 = fig.add_subplot(latency_grid[0, 1], sharey=ax_e1)

    plot_fig8_impairment(ax_a, data.impairment)
    plot_fig8_null(ax_b, data.null_stress)
    plot_fig8_gate(ax_c, data.gate_sensitivity)
    plot_fig8_correlation_matrix(ax_d, data.correlation)
    plot_fig8_latency(
        ax_e1,
        ax_e2,
        data.standard_latency,
        data.correlated_latency,
    )

    stem = "fig_tnsm_robustness_scaling"
    outputs = save_vector_and_preview(fig, out, stem)

    source_dir = out / "source_data" / "fig8_v4"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_payload = {
        "impairment_relative_effects.csv": data.impairment,
        "null_stress_with_median.csv": data.null_stress,
        "gate_sensitivity_shift.csv": data.gate_sensitivity,
        "correlation_exact_values.csv": data.correlation,
        "standard_selector_latency.csv": data.standard_latency,
        "correlated_kg_latency.csv": data.correlated_latency,
    }
    source_paths: dict[str, Path] = {}
    for name, frame in source_payload.items():
        path = source_dir / name
        frame.to_csv(path, index=False)
        source_paths[name] = path

    manifest = {
        "figure": stem,
        "renderer": Path(__file__).name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure_size_inches": list(FIG8_SIZE),
        "png_dpi": PNG_DPI,
        "minimum_font_pt": MIN_FONT_PT,
        "layout": "asymmetric 3x2; panel e spans width as two explicitly separate runtime harnesses",
        "panels": {
            "a": "12 paired impairment effects, seed-average relative estimand, n=20",
            "b": "6 complete-run null conditions, exact binomial CI and median alarm observation",
            "c": "18 shifted gate-sensitivity cells, candidate minus locked regret",
            "d": "3x3 exact-value correlation audit matrix, n=800 per rho",
            "e": "standard selector and separate correlated-KG latency harnesses",
        },
        "runtime_harnesses": {
            "standard": "60 repeats per method/entity cell",
            "correlated_kg": "30 repeats per cell except K=192, where n=12",
            "not_pooled": True,
        },
        "input_sha256": {
            relative_key(path, root): sha256(path) for path in data.input_paths
        },
        "source_data_sha256": {
            relative_key(path, out): sha256(path)
            for path in source_paths.values()
        },
        "outputs_sha256": {
            relative_key(path, out): sha256(path) for path in outputs.values()
        },
        "script_sha256": sha256(Path(__file__)),
        "no_fabrication": (
            "Every plotted value is copied from or deterministically derived from "
            "the hashed frozen CSV inputs; no interpolation or synthetic values."
        ),
    }
    manifest_path = out / f"{stem}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "figure": stem,
        "outputs": outputs,
        "source_paths": source_paths,
        "manifest": manifest_path,
    }


# ---------------------------------------------------------------------------
# Figure 9
# ---------------------------------------------------------------------------


FIG9_METHOD_ORDER = (
    "oracle",
    "rr",
    "efe",
    "uncertainty",
    "fixed",
    "episync",
    "voi",
    "aoi",
)
FIG9_EXPECTED_SEEDS = tuple(range(10150000, 10150005))
FIG9_WORKLOADS = ("nominal", "mixed")


@dataclass(frozen=True)
class Fig9Metric:
    field: str
    short_label: str
    scale: float
    unit: str
    direction: str
    decimals: int


FIG9_METRICS = (
    Fig9Metric("deadline_miss_rate", "Deadline miss", 100.0, "%", "lower", 1),
    Fig9Metric("task_goodput_per_s", "Goodput", 1.0, "tasks/s", "higher", 1),
    Fig9Metric("p95_report_rtt_ms", "Report RTT", 1.0, "p95 ms", "lower", 1),
    Fig9Metric("p95_task_delay_ms", "Task delay", 1.0, "p95 ms", "lower", 1),
    Fig9Metric("flow_loss_rate", "Flow loss", 100.0, "%", "lower", 1),
)
FIG9_GROUPS = (
    ("oracle", ("oracle",), "Full-state oracle", CHARCOAL, "D"),
    ("rr", ("rr",), "Round robin", "#4B5058", "s"),
    ("efe", ("efe",), "EFE proxy", GREEN, "P"),
    ("fixed", ("fixed",), "Fixed reserve-one", AMBER, "^"),
    (
        "episync_voi",
        ("episync", "voi"),
        "EpiSync-E = VoI",
        MAGENTA,
        "o",
    ),
    (
        "aoi_uncertainty",
        ("aoi", "uncertainty"),
        "AoI = uncertainty",
        SKY,
        "v",
    ),
)
FIG9_GROUP_BY_KEY = {item[0]: item for item in FIG9_GROUPS}
FIG9_REPRESENTATIVE = {
    group: methods[0] for group, methods, _label, _color, _marker in FIG9_GROUPS
}
FIG9_PAIR_DEFINITION = {
    "episync_voi": ("episync", "voi"),
    "aoi_uncertainty": ("aoi", "uncertainty"),
}


@dataclass
class Fig9Data:
    runs: pd.DataFrame
    hero_pairs: pd.DataFrame
    evidence_matrix: pd.DataFrame
    trace_identity: pd.DataFrame
    audit: pd.DataFrame
    input_paths: list[Path]


def dataframes_exact_equal_excluding_method(
    left: pd.DataFrame,
    right: pd.DataFrame,
    ignored_fields: Iterable[str] = (),
) -> bool:
    if list(left.columns) != list(right.columns):
        return False
    ignored = {"method", *ignored_fields}
    columns = [column for column in left.columns if column not in ignored]
    return left[columns].reset_index(drop=True).equals(
        right[columns].reset_index(drop=True)
    )


def load_fig9_runs(pilot: Path) -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(pilot.glob("summary_*.csv"))
    if len(paths) != 80:
        raise ValueError(f"Expected 80 5G-LENA summary files, found {len(paths)}.")
    frames = [pd.read_csv(path) for path in paths]
    if not all(len(frame) == 1 for frame in frames):
        raise ValueError("Each 5G-LENA summary file must contain one row.")
    runs = pd.concat(frames, ignore_index=True)
    required = {
        "method",
        "workload",
        "seed",
        "ue_count",
        "query_budget",
        "grant_budget",
        "epochs",
        "mean_decision_regret",
        "gate_alarmed",
        "reserve_rate",
        "packet_count_reconciled",
        *(metric.field for metric in FIG9_METRICS),
    }
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"5G-LENA summaries miss fields: {sorted(missing)}")
    if len(runs) != 80 or runs.duplicated(["method", "workload", "seed"]).any():
        raise ValueError("5G-LENA run keys are incomplete or duplicated.")
    if set(runs.method) != set(FIG9_METHOD_ORDER):
        raise ValueError("Unexpected 5G-LENA method set.")
    if set(runs.workload) != set(FIG9_WORKLOADS):
        raise ValueError("Unexpected 5G-LENA workload set.")
    if tuple(sorted(runs.seed.unique())) != FIG9_EXPECTED_SEEDS:
        raise ValueError("Unexpected 5G-LENA seed family.")
    if not runs.groupby(["method", "workload"]).size().eq(5).all():
        raise ValueError("Every method/workload cell must have five seeds.")
    for field, expected in (
        ("ue_count", 12),
        ("query_budget", 3),
        ("grant_budget", 2),
        ("epochs", 86),
    ):
        if not runs[field].eq(expected).all():
            raise ValueError(f"Unexpected fixed configuration in {field}.")
    numeric = ["mean_decision_regret", *(metric.field for metric in FIG9_METRICS)]
    if not np.isfinite(runs[numeric].to_numpy(float)).all():
        raise ValueError("5G-LENA plotted metrics contain non-finite values.")
    return runs, paths


def build_fig9_trace_identity(
    runs: pd.DataFrame,
    pilot: Path,
) -> tuple[pd.DataFrame, list[Path]]:
    rows: list[dict] = []
    epoch_paths: list[Path] = []
    for pair_name, (left_method, right_method) in FIG9_PAIR_DEFINITION.items():
        for workload in FIG9_WORKLOADS:
            for seed in FIG9_EXPECTED_SEEDS:
                left_path = (
                    pilot
                    / f"epochs_{left_method}_{workload}_b3_seed{seed}.csv"
                )
                right_path = (
                    pilot
                    / f"epochs_{right_method}_{workload}_b3_seed{seed}.csv"
                )
                if not left_path.exists() or not right_path.exists():
                    raise FileNotFoundError(f"Missing identity trace for {pair_name}.")
                epoch_paths.extend([left_path, right_path])
                left_epoch = pd.read_csv(left_path)
                right_epoch = pd.read_csv(right_path)
                if len(left_epoch) != 86 or len(right_epoch) != 86:
                    raise ValueError("Every identity trace must contain 86 epochs.")
                trace_equal = dataframes_exact_equal_excluding_method(
                    left_epoch, right_epoch
                )
                if not trace_equal:
                    raise ValueError(
                        f"{left_method}/{right_method} epoch traces differ "
                        f"for {workload}/seed{seed}."
                    )

                summary_pair = runs[
                    (runs.workload == workload)
                    & (runs.seed == seed)
                    & runs.method.isin([left_method, right_method])
                ].sort_values("method")
                left_summary = summary_pair[summary_pair.method == left_method]
                right_summary = summary_pair[summary_pair.method == right_method]
                allowed = (
                    (
                        "gate_online_observations",
                        "gate_scale_upper",
                        "gate_max_log_e",
                    )
                    if pair_name == "episync_voi"
                    else ()
                )
                summary_equal = dataframes_exact_equal_excluding_method(
                    left_summary, right_summary, ignored_fields=allowed
                )
                if not summary_equal:
                    raise ValueError(
                        f"{left_method}/{right_method} summaries differ "
                        f"for {workload}/seed{seed}."
                    )
                epi_alarm = np.nan
                epi_reserve = np.nan
                if pair_name == "episync_voi":
                    epi = left_summary.iloc[0]
                    epi_alarm = int(epi.gate_alarmed)
                    epi_reserve = float(epi.reserve_rate)
                    if epi_alarm != 0 or epi_reserve != 0.0:
                        raise ValueError("EpiSync-E identity requires no alarm and no reserve.")
                rows.append(
                    {
                        "pair": pair_name,
                        "left_method": left_method,
                        "right_method": right_method,
                        "workload": workload,
                        "seed": int(seed),
                        "epochs": 86,
                        "trace_identical_excluding_method": trace_equal,
                        "summary_identical_excluding_method": summary_equal,
                        "allowed_summary_differences": ",".join(allowed),
                        "episync_gate_alarmed": epi_alarm,
                        "episync_reserve_rate": epi_reserve,
                    }
                )
    identity = pd.DataFrame(rows)
    if len(identity) != 20:
        raise ValueError("Expected 20 identity checks across two method pairs.")
    return identity, epoch_paths


def build_fig9_hero_pairs(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for group, _methods, label, _color, _marker in FIG9_GROUPS:
        representative = FIG9_REPRESENTATIVE[group]
        for seed in FIG9_EXPECTED_SEEDS:
            pair = runs[
                (runs.method == representative) & (runs.seed == seed)
            ].set_index("workload")
            if set(pair.index) != set(FIG9_WORKLOADS):
                raise ValueError("Incomplete nominal/mixed seed pair.")
            nominal = float(pair.loc["nominal", "mean_decision_regret"])
            mixed = float(pair.loc["mixed", "mean_decision_regret"])
            rows.append(
                {
                    "group": group,
                    "group_label": label,
                    "representative_method": representative,
                    "seed": int(seed),
                    "metric": "mean_decision_regret",
                    "nominal": nominal,
                    "mixed": mixed,
                    "mixed_minus_nominal": mixed - nominal,
                }
            )
    result = pd.DataFrame(rows)
    if len(result) != 30:
        raise ValueError("Hero panel requires six groups by five paired seeds.")
    return result


def build_fig9_evidence_matrix(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for group, _methods, label, _color, _marker in FIG9_GROUPS:
        representative = FIG9_REPRESENTATIVE[group]
        for metric in FIG9_METRICS:
            paired_degradation: list[float] = []
            nominal_values: list[float] = []
            mixed_values: list[float] = []
            for seed in FIG9_EXPECTED_SEEDS:
                pair = runs[
                    (runs.method == representative) & (runs.seed == seed)
                ].set_index("workload")
                nominal = float(pair.loc["nominal", metric.field]) * metric.scale
                mixed = float(pair.loc["mixed", metric.field]) * metric.scale
                nominal_values.append(nominal)
                mixed_values.append(mixed)
                degradation = (
                    mixed - nominal
                    if metric.direction == "lower"
                    else nominal - mixed
                )
                paired_degradation.append(degradation)
            degradation_mean, degradation_low, degradation_high = mean_t_ci(
                paired_degradation
            )
            rows.append(
                {
                    "group": group,
                    "group_label": label,
                    "representative_method": representative,
                    "metric": metric.field,
                    "metric_label": metric.short_label,
                    "unit": metric.unit,
                    "direction": metric.direction,
                    "seeds": 5,
                    "nominal_mean": float(np.mean(nominal_values)),
                    "mixed_mean": float(np.mean(mixed_values)),
                    "mean_paired_degradation": degradation_mean,
                    "degradation_ci95_low": degradation_low,
                    "degradation_ci95_high": degradation_high,
                    "cell_text": "nominal mean → mixed mean",
                    "tint": "paired degradation normalized within metric column",
                }
            )
    result = pd.DataFrame(rows)
    if len(result) != 30:
        raise ValueError("Evidence matrix requires six groups by five metrics.")
    return result


def build_fig9_audit(
    runs: pd.DataFrame,
    identity: pd.DataFrame,
) -> pd.DataFrame:
    epi = identity[identity.pair == "episync_voi"]
    aoi = identity[identity.pair == "aoi_uncertainty"]
    epi_identity = int(
        (
            epi.trace_identical_excluding_method
            & epi.summary_identical_excluding_method
        ).sum()
    )
    aoi_identity = int(
        (
            aoi.trace_identical_excluding_method
            & aoi.summary_identical_excluding_method
        ).sum()
    )
    epi_runs = runs[runs.method == "episync"]
    epi_alarms = int(epi_runs.gate_alarmed.sum())
    reconciled = int(runs.packet_count_reconciled.astype(bool).sum())
    oracle = runs[runs.method == "oracle"]
    oracle_zero = int((oracle.mean_decision_regret == 0.0).sum())
    rows = [
        {
            "check": "EpiSync-E = Pure VoI trace identity",
            "observed": f"{epi_identity} / 10",
            "pass": epi_identity == 10,
            "evidence": "86 epochs × 10 workload/seed pairs",
        },
        {
            "check": "AoI = uncertainty trace identity",
            "observed": f"{aoi_identity} / 10",
            "pass": aoi_identity == 10,
            "evidence": "86 epochs × 10 workload/seed pairs",
        },
        {
            "check": "EpiSync-E alarms",
            "observed": f"{epi_alarms} / 10",
            "pass": epi_alarms == 0,
            "evidence": "summary gate_alarmed",
        },
        {
            "check": "Packet-count reconciliation",
            "observed": f"{reconciled} / 80",
            "pass": reconciled == 80,
            "evidence": "summary packet_count_reconciled",
        },
        {
            "check": "Oracle zero decision regret",
            "observed": f"{oracle_zero} / 10",
            "pass": oracle_zero == 10,
            "evidence": "nominal and mixed summaries",
        },
        {
            "check": "Inference scope",
            "observed": "n = 5 paired",
            "pass": True,
            "evidence": "descriptive pilot; no significance stars",
        },
    ]
    result = pd.DataFrame(rows)
    if not result["pass"].all():
        raise ValueError("5G-LENA identity or accounting audit failed.")
    return result


def load_fig9_data(root: Path) -> Fig9Data:
    pilot_candidates = [
        root / "baseline_runs" / "5glena_closed_loop" / "pilot_v2",
        root / "data" / "frozen" / "5glena_pilot",
        root
        / "external"
        / "baseline_runs"
        / "5glena_closed_loop"
        / "pilot_v2",
    ]
    pilot = next(
        (candidate for candidate in pilot_candidates if candidate.is_dir()),
        pilot_candidates[0],
    )
    runs, summary_paths = load_fig9_runs(pilot)
    identity, epoch_paths = build_fig9_trace_identity(runs, pilot)
    hero = build_fig9_hero_pairs(runs)
    matrix = build_fig9_evidence_matrix(runs)
    audit = build_fig9_audit(runs, identity)
    return Fig9Data(
        runs=runs,
        hero_pairs=hero,
        evidence_matrix=matrix,
        trace_identity=identity,
        audit=audit,
        input_paths=[*summary_paths, *epoch_paths],
    )


def draw_dual_identity_marker(
    ax: plt.Axes,
    x: float,
    y: float,
    group: str,
    *,
    filled: bool,
    size: float,
    zorder: float,
) -> None:
    if group == "episync_voi":
        outer, inner = BLUE, MAGENTA
    elif group == "aoi_uncertainty":
        outer, inner = BROWN, SKY
    else:
        _key, _methods, _label, color, marker = FIG9_GROUP_BY_KEY[group]
        ax.scatter(
            x,
            y,
            s=size,
            marker=marker,
            facecolor=color if filled else WHITE,
            edgecolor=color,
            linewidth=0.85,
            zorder=zorder,
        )
        return
    ax.scatter(
        x,
        y,
        s=size * 1.18,
        marker="o",
        facecolor=WHITE,
        edgecolor=outer,
        linewidth=1.0,
        zorder=zorder,
    )
    ax.scatter(
        x,
        y,
        s=size * 0.66,
        marker="o",
        facecolor=inner if filled else WHITE,
        edgecolor=inner,
        linewidth=0.8,
        zorder=zorder + 0.1,
    )


def plot_fig9_hero(ax: plt.Axes, pairs: pd.DataFrame) -> None:
    y_positions = np.arange(len(FIG9_GROUPS), dtype=float)
    seed_offsets = np.linspace(-0.105, 0.105, len(FIG9_EXPECTED_SEEDS))
    for row_index, (group, _methods, _label, color, marker) in enumerate(FIG9_GROUPS):
        if row_index % 2 == 0:
            ax.axhspan(
                row_index - 0.43,
                row_index + 0.43,
                color=PALE_GREY,
                zorder=0,
            )
        selected = pairs[pairs.group == group].sort_values("seed")
        for offset, row in zip(seed_offsets, selected.itertuples(index=False)):
            y = row_index + offset
            ax.plot(
                [row.nominal, row.mixed],
                [y, y],
                color=color,
                linewidth=0.65,
                alpha=0.42,
                zorder=1,
            )
            draw_dual_identity_marker(
                ax,
                float(row.nominal),
                y,
                group,
                filled=False,
                size=12.0,
                zorder=2,
            )
            draw_dual_identity_marker(
                ax,
                float(row.mixed),
                y,
                group,
                filled=True,
                size=12.0,
                zorder=2,
            )

        nominal = selected.nominal.to_numpy(float)
        mixed = selected.mixed.to_numpy(float)
        nom_mean, nom_low, nom_high = mean_t_ci(nominal)
        mix_mean, mix_low, mix_high = mean_t_ci(mixed)
        for mean, low, high, ypos, filled in (
            (nom_mean, nom_low, nom_high, row_index - 0.19, False),
            (mix_mean, mix_low, mix_high, row_index + 0.19, True),
        ):
            ax.errorbar(
                mean,
                ypos,
                xerr=[[mean - low], [high - mean]],
                fmt="none",
                color=color,
                ecolor=color,
                elinewidth=1.25,
                capsize=2.0,
                capthick=0.9,
                zorder=4,
            )
            draw_dual_identity_marker(
                ax,
                mean,
                ypos,
                group,
                filled=filled,
                size=34.0,
                zorder=5,
            )

    ax.axvline(0, color=GREY, linewidth=0.75, zorder=0)
    ax.set_yticks(
        y_positions,
        [item[2] for item in FIG9_GROUPS],
    )
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 12.65)
    ax.set_xticks(np.arange(0, 13, 2))
    ax.set_xlabel("Decision regret ↓")
    ax.margins(y=0.08)
    style_quant_axis(ax)
    handles = [
        Line2D(
            [],
            [],
            color=GREY,
            marker="o",
            markerfacecolor=WHITE,
            markeredgecolor=GREY,
            markersize=4.2,
            linewidth=0,
            label="Nominal",
        ),
        Line2D(
            [],
            [],
            color=GREY,
            marker="o",
            markerfacecolor=GREY,
            markeredgecolor=GREY,
            markersize=4.2,
            linewidth=0,
            label="Mixed",
        ),
        Line2D(
            [],
            [],
            color=GREY,
            linewidth=0.7,
            marker="",
            label="Seed pair",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        ncol=3,
        frameon=False,
        handlelength=1.3,
        handletextpad=0.3,
        columnspacing=0.65,
        borderaxespad=0.2,
    )
    ax.text(
        0.0,
        -0.080,
        "Small endpoints: five paired seeds; large endpoints: mean ± marginal t 95% CI.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        ha="left",
        va="top",
        clip_on=False,
    )
    panel_title(
        ax,
        "a",
        "Decision-regret shift — five paired seeds",
        label_x=-0.20,
    )


def matrix_value_text(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def plot_fig9_matrix(ax: plt.Axes, matrix: pd.DataFrame) -> None:
    groups = [item[0] for item in FIG9_GROUPS]
    metrics = [metric.field for metric in FIG9_METRICS]
    indexed = matrix.set_index(["group", "metric"])
    degradation = np.zeros((len(groups), len(metrics)), dtype=float)
    for column, metric in enumerate(metrics):
        values = np.asarray(
            [
                float(indexed.loc[(group, metric), "mean_paired_degradation"])
                for group in groups
            ],
            dtype=float,
        )
        low = float(values.min())
        high = float(values.max())
        if np.isclose(low, high):
            degradation[:, column] = 0.0
        else:
            degradation[:, column] = (values - low) / (high - low)

    cmap = LinearSegmentedColormap.from_list(
        "degradation_tint",
        [WHITE, "#F8E8DB", "#E6A06B"],
    )
    n_rows, n_columns = degradation.shape
    ax.pcolormesh(
        np.arange(n_columns + 1) - 0.5,
        np.arange(n_rows + 1) - 0.5,
        degradation,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="flat",
        edgecolors=WHITE,
        linewidth=0.8,
    )
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    for row, group in enumerate(groups):
        for column, spec in enumerate(FIG9_METRICS):
            entry = indexed.loc[(group, spec.field)]
            nominal = matrix_value_text(float(entry.nominal_mean), spec.decimals)
            mixed = matrix_value_text(float(entry.mixed_mean), spec.decimals)
            ax.text(
                column,
                row,
                f"{nominal}→{mixed}",
                ha="center",
                va="center",
                fontsize=6.8,
                color=CHARCOAL,
            )

    ax.set_xticks(
        np.arange(len(FIG9_METRICS)),
        [
            "Deadline miss\n(%) ↓",
            "Goodput\n(tasks/s) ↑",
            "Report RTT\n(p95 ms) ↓",
            "Task delay\n(p95 ms) ↓",
            "Flow loss\n(%) ↓",
        ],
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_yticks(
        np.arange(len(groups)),
        [
            "Oracle",
            "Round robin",
            "EFE proxy",
            "Fixed reserve-one",
            "EpiSync-E = VoI",
            "AoI = uncertainty",
        ],
    )
    ax.tick_params(axis="both", length=0, pad=2.0)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(FIG9_METRICS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(groups), 1), minor=True)
    ax.grid(which="minor", color=WHITE, linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.text(
        0.0,
        -0.11,
        "Cell = nominal→mixed 5-seed mean; tint = paired degradation.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        ha="left",
        va="top",
        clip_on=False,
    )
    panel_title(
        ax,
        "b",
        "Cross-layer workload degradation",
        label_x=-0.16,
        title_pad=8.5,
    )


def plot_fig9_audit(ax: plt.Axes, audit: pd.DataFrame) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.text(
        -0.16,
        1.94,
        "(c)",
        fontsize=8.7,
        fontweight="bold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.text(
        0.0,
        1.94,
        "Trace identity and execution audit",
        fontsize=8.35,
        fontweight="semibold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    for row in range(2):
        if row == 0:
            ax.axhspan(1.0, 1.82, color=PALE_GREY, zorder=0)
        else:
            ax.axhspan(0.08, 0.90, color=WHITE, zorder=0)
    for column in (1, 2):
        ax.axvline(column, ymin=0.06, ymax=0.91, color=LIGHT_GREY, linewidth=0.75)
    for index, item in audit.reset_index(drop=True).iterrows():
        row = 1 - index // 3
        column = index % 3
        x0 = column + 0.08
        y_center = row + 0.48
        ax.scatter(
            x0,
            y_center + 0.16,
            s=16,
            marker="o",
            facecolor=TEAL,
            edgecolor=WHITE,
            linewidth=0.5,
            zorder=3,
        )
        ax.text(
            x0 + 0.09,
            y_center + 0.16,
            str(item.observed),
            fontsize=7.4,
            fontweight="semibold",
            color=CHARCOAL,
            ha="left",
            va="center",
        )
        ax.text(
            x0,
            y_center - 0.09,
            str(item.check),
            fontsize=6.8,
            color=GREY,
            ha="left",
            va="center",
        )


def render_fig9(root: Path, out: Path) -> dict:
    data = load_fig9_data(root)
    configure_style()
    fig = plt.figure(figsize=FIG9_SIZE)
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(0.94, 1.34),
        height_ratios=(0.74, 0.26),
        left=0.125,
        right=0.985,
        bottom=0.095,
        top=0.860,
        wspace=0.38,
        hspace=0.42,
    )
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])
    plot_fig9_hero(ax_a, data.hero_pairs)
    plot_fig9_matrix(ax_b, data.evidence_matrix)
    plot_fig9_audit(ax_c, data.audit)

    stem = "fig_tnsm_5glena_system_atlas"
    outputs = save_vector_and_preview(fig, out, stem)

    source_dir = out / "source_data" / "fig9_v4"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_payload = {
        "decision_regret_seed_pairs.csv": data.hero_pairs,
        "five_metric_evidence_matrix.csv": data.evidence_matrix,
        "trace_identity_checks.csv": data.trace_identity,
        "execution_audit.csv": data.audit,
    }
    source_paths: dict[str, Path] = {}
    for name, frame in source_payload.items():
        path = source_dir / name
        frame.to_csv(path, index=False)
        source_paths[name] = path

    manifest = {
        "figure": stem,
        "renderer": Path(__file__).name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure_size_inches": list(FIG9_SIZE),
        "png_dpi": PNG_DPI,
        "minimum_font_pt": MIN_FONT_PT,
        "layout": "left decision-regret hero; right evidence matrix over identity/audit strip",
        "campaign": {
            "runs": 80,
            "methods_raw": 8,
            "display_rows_after_asserted_identity_merges": 6,
            "workloads": ["nominal", "mixed"],
            "paired_seeds": 5,
            "epochs_per_run": 86,
            "inference_scope": "descriptive five-seed execution pilot",
        },
        "identity_merges": {
            "episync_voi": {
                "trace_pairs_identical": 10,
                "summary_pairs_identical": 10,
                "episync_alarms": 0,
            },
            "aoi_uncertainty": {
                "trace_pairs_identical": 10,
                "summary_pairs_identical": 10,
            },
        },
        "matrix": {
            "metrics": [metric.field for metric in FIG9_METRICS],
            "cell_text": "nominal mean to mixed mean in original units",
            "color": "paired degradation normalized separately within each metric column",
            "significance_markers": False,
        },
        "input_sha256": {
            relative_key(path, root): sha256(path) for path in data.input_paths
        },
        "source_data_sha256": {
            relative_key(path, out): sha256(path)
            for path in source_paths.values()
        },
        "outputs_sha256": {
            relative_key(path, out): sha256(path) for path in outputs.values()
        },
        "script_sha256": sha256(Path(__file__)),
        "no_fabrication": (
            "Every plotted value is copied from or deterministically derived from "
            "the hashed frozen 5G-LENA summaries and epoch traces. Identity rows "
            "are merged only after exact per-seed summary and trace assertions."
        ),
    }
    manifest_path = out / f"{stem}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "figure": stem,
        "outputs": outputs,
        "source_paths": source_paths,
        "manifest": manifest_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render evidence-dense v4 TNSM Figs. 8 and 9."
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Read-only EpiTwin project root containing results/ and external/.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Writable output directory for figures, source CSVs, and manifests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    out.mkdir(parents=True, exist_ok=True)
    if out == root or root in out.parents:
        raise ValueError("--out must be outside the read-only project root.")

    fig8 = render_fig8(root, out)
    fig9 = render_fig9(root, out)
    summary = {
        "status": "pass",
        "root_read_only": True,
        "figures": {
            fig8["figure"]: {
                "outputs": {
                    key: relative_key(path, out)
                    for key, path in fig8["outputs"].items()
                },
                "manifest": relative_key(fig8["manifest"], out),
            },
            fig9["figure"]: {
                "outputs": {
                    key: relative_key(path, out)
                    for key, path in fig9["outputs"].items()
                },
                "manifest": relative_key(fig9["manifest"], out),
            },
        },
    }
    run_manifest = out / "render_fig89_v4_run_manifest.json"
    run_manifest.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

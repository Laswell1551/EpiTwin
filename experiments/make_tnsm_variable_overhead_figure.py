"""Render the TNSM variable-overhead management evidence and dense table."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "tnsm_variable_overhead"
DEFAULT_OUT = ROOT / "figures" / "tnsm_extension"
FIGSIZE_IN = (7.16, 4.90)
CONFIDENCE_LEVEL = 0.95
CI_METHOD = (
    "Two-sided marginal 95% Student-t interval across the same 20 seeds; "
    "computed separately for reports/slot and the panel metric."
)

LABEL = {
    "round_robin": "Round robin / AoI",
    "max_uncertainty": "Max uncertainty",
    "efe_proxy": "EFE proxy",
    "voi_only": "Pure VoI",
    "episync_egate": "EpiSync-E",
    "ttint_tau2": "TT threshold 2",
    "ttint_tau4": "TT threshold 4",
    "ttint_tau8": "TT threshold 8",
    "ttint_tau12": "TT threshold 12",
    "periodic_2": "Periodic 2",
    "periodic_4": "Periodic 4",
    "periodic_8": "Periodic 8",
    "periodic_16": "Periodic 16",
    "periodic_32": "Periodic 32",
}
SHORT = {
    "round_robin": "RR/AoI",
    "max_uncertainty": "Uncertainty",
    "efe_proxy": "EFE",
    "voi_only": "Pure VoI",
    "episync_egate": "EpiSync-E",
}
COLOR = {
    "round_robin": "#30343B",
    "max_uncertainty": "#56B4E9",
    "efe_proxy": "#E69F00",
    "voi_only": "#1F77B4",
    "episync_egate": "#C05A8A",
    "tt": "#2A788E",
    "periodic": "#009E73",
}
MARKER = {
    "round_robin": "s",
    "max_uncertainty": "^",
    "efe_proxy": "P",
    "voi_only": "o",
    "episync_egate": "*",
}
FULL = ("round_robin", "max_uncertainty", "efe_proxy", "voi_only", "episync_egate")
TT = ("ttint_tau12", "ttint_tau8", "ttint_tau4", "ttint_tau2")
PERIODIC = ("periodic_32", "periodic_16", "periodic_8", "periodic_4", "periodic_2")
ALL_METHODS = PERIODIC + TT + FULL

PANEL_SPECS = (
    ("a", "nominal", "decision_regret"),
    ("b", "load_interference_shift", "decision_regret"),
    ("c", "load_interference_shift", "mean_packet_delay_slots"),
    ("d", "load_interference_shift", "head_delay_sla_violation"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_ref(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return f"local:{path.name}"


def t_interval(values: np.ndarray) -> tuple[int, float, float, float]:
    clean = np.asarray(values, dtype=float)
    if not np.isfinite(clean).all():
        raise ValueError("A confidence interval input contains non-finite values.")
    n = len(clean)
    if n == 0:
        raise ValueError("A confidence interval input is empty.")
    mean = float(np.mean(clean))
    if n == 1 or np.allclose(clean, clean[0], rtol=0.0, atol=1e-15):
        return n, mean, mean, mean
    half = float(stats.t.ppf(0.975, n - 1) * stats.sem(clean))
    return n, mean, mean - half, mean + half


def method_family(method: str) -> str:
    if method.startswith("ttint_tau"):
        return "TT-INT-style threshold"
    if method.startswith("periodic_"):
        return "AIDITA-style periodic"
    return "full-report"


def method_parameter(method: str) -> tuple[str, int | None]:
    if method.startswith("ttint_tau"):
        return "tau", int(method.removeprefix("ttint_tau"))
    if method.startswith("periodic_"):
        return "T", int(method.removeprefix("periodic_"))
    return "", None


def build_frontier_source(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for panel, scenario, y_metric in PANEL_SPECS:
        for method in ALL_METHODS:
            group = runs[(runs.scenario == scenario) & (runs.method == method)].sort_values("seed")
            if len(group) != 20 or group.seed.nunique() != 20:
                raise ValueError(f"{scenario}/{method} does not contain 20 unique seeds.")
            nx, x_mean, x_low, x_high = t_interval(group.telemetry_reports_per_slot.to_numpy(float))
            ny, y_mean, y_low, y_high = t_interval(group[y_metric].to_numpy(float))
            if nx != ny:
                raise ValueError(f"{scenario}/{method} has mismatched x/y seed counts.")
            parameter_symbol, parameter_value = method_parameter(method)
            rows.append(
                {
                    "panel": panel,
                    "scenario": scenario,
                    "method": method,
                    "method_label": LABEL[method],
                    "method_family": method_family(method),
                    "parameter_symbol": parameter_symbol,
                    "parameter_value": parameter_value,
                    "paired_seeds": nx,
                    "x_metric": "telemetry_reports_per_slot",
                    "x_mean": x_mean,
                    "x_ci95_low": x_low,
                    "x_ci95_high": x_high,
                    "y_metric": y_metric,
                    "y_mean": y_mean,
                    "y_ci95_low": y_low,
                    "y_ci95_high": y_high,
                    "confidence_level": CONFIDENCE_LEVEL,
                    "ci_method": CI_METHOD,
                }
            )
    return pd.DataFrame(rows)


def validate_frontier_source(frontier: pd.DataFrame, summary: pd.DataFrame) -> None:
    for row in frontier.itertuples(index=False):
        x_summary = summary[
            (summary.scenario == row.scenario)
            & (summary.method == row.method)
            & (summary.metric == "telemetry_reports_per_slot")
        ]
        y_summary = summary[
            (summary.scenario == row.scenario)
            & (summary.method == row.method)
            & (summary.metric == row.y_metric)
        ]
        if len(x_summary) != 1 or len(y_summary) != 1:
            raise ValueError(f"Missing summary row for {row.scenario}/{row.method}/{row.y_metric}.")
        checks = (
            (row.x_mean, x_summary.iloc[0]["mean"]),
            (row.x_ci95_low, x_summary.iloc[0]["ci95_low"]),
            (row.x_ci95_high, x_summary.iloc[0]["ci95_high"]),
            (row.y_mean, y_summary.iloc[0]["mean"]),
            (row.y_ci95_low, y_summary.iloc[0]["ci95_low"]),
            (row.y_ci95_high, y_summary.iloc[0]["ci95_high"]),
        )
        if not all(np.isclose(a, b, rtol=1e-12, atol=1e-12) for a, b in checks):
            raise ValueError(f"Recomputed t interval disagrees with summary.csv for {row}.")


def panel_letter(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.18,
        1.065,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.6,
        weight="bold",
        va="bottom",
        clip_on=False,
    )
    ax.set_title(title, loc="left", pad=6.5, fontsize=8.35, weight="semibold")


def asymmetric_error(row: pd.Series, prefix: str) -> np.ndarray:
    mean = float(row[f"{prefix}_mean"])
    return np.asarray(
        [[mean - float(row[f"{prefix}_ci95_low"])], [float(row[f"{prefix}_ci95_high"]) - mean]]
    )


def annotate_curve_endpoints(
    ax: plt.Axes,
    panel_data: pd.DataFrame,
    methods: tuple[str, ...],
    color: str,
) -> None:
    endpoint_offsets = {
        "periodic_32": (4, -9, "left"),
        "periodic_2": (-4, 7, "right"),
        "ttint_tau12": (4, 7, "left"),
        "ttint_tau2": (-4, -10, "right"),
    }
    for method in (methods[0], methods[-1]):
        row = panel_data.set_index("method").loc[method]
        dx, dy, align = endpoint_offsets[method]
        symbol = r"\tau" if method.startswith("ttint_") else "T"
        value = int(row.parameter_value)
        ax.annotate(
            rf"${symbol}={value}$",
            xy=(row.x_mean, row.y_mean),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=align,
            va="center",
            fontsize=6.8,
            color=color,
            annotation_clip=False,
            bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=8,
        )


def frontier_panel(
    ax: plt.Axes,
    frontier: pd.DataFrame,
    panel: str,
    ylabel: str,
    *,
    anchor: bool,
    log_y: bool = False,
) -> None:
    panel_data = frontier[frontier.panel == panel].copy()
    indexed = panel_data.set_index("method")
    for methods, family, color, marker, linestyle in (
        (TT, "tt", COLOR["tt"], "D", "-"),
        (PERIODIC, "periodic", COLOR["periodic"], "o", (0, (4, 2))),
    ):
        rows = indexed.loc[list(methods)]
        x = rows.x_mean.to_numpy(float)
        y = rows.y_mean.to_numpy(float)
        line_width = 1.65 if anchor else 1.25
        marker_size = 4.2 if anchor else 3.7
        ax.plot(
            x,
            y,
            color=color,
            linewidth=line_width,
            linestyle=linestyle,
            zorder=3,
        )
        ax.errorbar(
            x,
            y,
            xerr=np.vstack([x - rows.x_ci95_low.to_numpy(float), rows.x_ci95_high.to_numpy(float) - x]),
            yerr=np.vstack([y - rows.y_ci95_low.to_numpy(float), rows.y_ci95_high.to_numpy(float) - y]),
            color=color,
            ecolor=color,
            marker=marker,
            markerfacecolor="white" if family == "tt" else color,
            markeredgecolor=color,
            markeredgewidth=0.85,
            markersize=marker_size,
            capsize=1.7,
            capthick=0.65,
            elinewidth=0.65,
            linestyle="none",
            alpha=0.96,
            zorder=4,
        )
        annotate_curve_endpoints(ax, panel_data, methods, color)

    for method in FULL:
        row = indexed.loc[method]
        marker_size = 7.2 if method == "episync_egate" else 4.8
        if not anchor:
            marker_size -= 0.35
        ax.errorbar(
            row.x_mean,
            row.y_mean,
            xerr=asymmetric_error(row, "x"),
            yerr=asymmetric_error(row, "y"),
            color=COLOR[method],
            ecolor=COLOR[method],
            marker=MARKER[method],
            markerfacecolor=COLOR[method],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=marker_size,
            capsize=1.8,
            capthick=0.7,
            elinewidth=0.72,
            linestyle="none",
            alpha=0.98,
            zorder=6,
        )

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.052, 2.38)
    ax.set_xticks([0.0625, 0.125, 0.25, 0.5, 1, 2], [".06", ".125", ".25", ".5", "1", "2"])
    if log_y:
        ax.set_yscale("log")
        ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("Telemetry reports per slot ($\\downarrow$)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", color="#D9D9D9", linewidth=0.48, which="major", zorder=0)
    ax.tick_params(axis="both", which="major", length=2.2, width=0.65, pad=1.7)
    ax.margins(y=0.13 if anchor else 0.16)


def add_pareto_rings(
    ax: plt.Axes,
    frontier: pd.DataFrame,
    pareto: pd.DataFrame,
    panel: str,
    scenario: str,
    *,
    anchor: bool,
) -> None:
    efficient = pareto[(pareto.scenario == scenario) & pareto.pareto_efficient]
    indexed = frontier[frontier.panel == panel].set_index("method")
    for method in efficient.method:
        row = indexed.loc[method]
        ax.scatter(
            row.x_mean,
            row.y_mean,
            s=44 if anchor else 34,
            facecolor="none",
            edgecolor="#30343B",
            linewidth=0.75,
            zorder=7,
        )


def write_table(summary: pd.DataFrame, pareto: pd.DataFrame, out: Path) -> None:
    scenario = "load_interference_shift"
    piv = summary[summary.scenario == scenario].pivot(index="method", columns="metric", values="mean")
    efficient = set(pareto[(pareto.scenario == scenario) & pareto.pareto_efficient].method)
    order = PERIODIC + TT + FULL
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Variable-overhead telemetry on the shifted trace-driven queue task. Values are means over 20 paired seeds. A dagger marks an empirically Pareto-efficient decision-regret/report operating point. TT-INT and AIDITA names denote timing adapters, not native reproductions. The byte conversion assumes 64 bytes per common telemetry bundle and is not an E2 wire capture.}",
        r"\label{tab:tnsm-variable-overhead}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Reports/slot $\downarrow$ & Bytes/slot $\downarrow$ & Regret $\downarrow$ & Mean delay $\downarrow$ & SLA viol. (\%) $\downarrow$ & Drop (\%) $\downarrow$ " + r"\\",
        r"\midrule",
    ]
    last_family = None
    for method in order:
        family = "periodic" if method.startswith("periodic") else "tt" if method.startswith("ttint") else "full"
        if last_family is not None and family != last_family:
            lines.append(r"\midrule")
        last_family = family
        row = piv.loc[method]
        dagger = r"$^{\dagger}$" if method in efficient else ""
        lines.append(
            f"{LABEL[method]}{dagger} & {row.telemetry_reports_per_slot:.3f} & "
            f"{row.telemetry_bytes_per_slot:.1f} & {row.decision_regret:.2f} & "
            f"{row.mean_packet_delay_slots:.2f} & {100 * row.head_delay_sla_violation:.2f} & "
            f"{100 * row.drop_rate:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out / "table_tnsm_variable_overhead.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_source_data(
    source: Path,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    pareto: pd.DataFrame,
    runs: pd.DataFrame,
    frontier: pd.DataFrame,
    input_paths: tuple[Path, ...],
) -> dict[str, str]:
    source.mkdir(parents=True, exist_ok=True)
    full_tests = tests[
        (tests.scenario == "load_interference_shift")
        & (tests.metric == "decision_regret")
        & tests.baseline.isin(("round_robin", "max_uncertainty", "efe_proxy", "voi_only"))
    ].copy()
    panel_f = runs[
        (runs.scenario == "load_interference_shift") & runs.method.isin(FULL)
    ][["scenario", "method", "seed", "decision_regret"]].sort_values(["method", "seed"])

    payloads = {
        "summary.csv": summary,
        "paired_tests.csv": tests,
        "pareto.csv": pareto,
        "shift_seed_runs.csv": runs[runs.scenario == "load_interference_shift"],
        "frontier_point_statistics.csv": frontier,
        "panel_e_paired_effects.csv": full_tests,
        "panel_f_seed_distributions.csv": panel_f,
    }
    for name, frame in payloads.items():
        frame.to_csv(source / name, index=False)

    hashes = {name: sha256(source / name) for name in payloads}
    source_manifest = {
        "artifact": "Fig. 4 variable-overhead source data",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_inputs_sha256": {project_ref(path): sha256(path) for path in input_paths},
        "statistics": {
            "frontier_points": CI_METHOD,
            "paired_effects": (
                "Baseline minus EpiSync-E paired-seed mean difference with two-sided "
                "95% Student-t CI; copied from the locked paired_tests.csv."
            ),
            "seed_distributions": (
                "All 20 load/interference-shift seed-level decision-regret observations "
                "for each full-report method; no smoothing or omission."
            ),
        },
        "frontier_rows": int(len(frontier)),
        "panel_f_rows": int(len(panel_f)),
        "source_files_sha256": hashes,
        "no_fabrication": "All plotted coordinates and intervals derive from the supplied CSV inputs.",
    }
    manifest_path = source / "source_data_manifest.json"
    manifest_path.write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    hashes[manifest_path.name] = sha256(manifest_path)
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "source_data" / "variable_overhead"

    summary_path = args.results / "summary.csv"
    tests_path = args.results / "paired_tests.csv"
    runs_path = args.results / "runs.csv"
    pareto_path = args.results / "pareto.csv"
    input_paths = (summary_path, tests_path, runs_path, pareto_path)
    summary = pd.read_csv(summary_path)
    tests = pd.read_csv(tests_path)
    runs = pd.read_csv(runs_path)
    pareto = pd.read_csv(pareto_path)

    required_run_columns = {
        "scenario",
        "method",
        "seed",
        "decision_regret",
        "mean_packet_delay_slots",
        "head_delay_sla_violation",
        "telemetry_reports_per_slot",
    }
    missing = required_run_columns - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv is missing required columns: {sorted(missing)}")
    if len(runs) != 560 or runs.seed.nunique() != 40:
        raise ValueError("Expected 560 run rows and 40 scenario-specific seed identifiers.")
    if not runs.groupby(["scenario", "method"]).seed.nunique().eq(20).all():
        raise ValueError("Every scenario/method cell must contain exactly 20 unique seeds.")
    if set(runs.method.unique()) != set(ALL_METHODS):
        raise ValueError("The method set in runs.csv does not match the locked figure method set.")

    frontier = build_frontier_source(runs)
    validate_frontier_source(frontier, summary)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.25,
            "axes.labelsize": 7.35,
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

    fig = plt.figure(figsize=FIGSIZE_IN)
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=(1.12, 1.12, 0.88),
        height_ratios=(1.06, 0.94),
        left=0.074,
        right=0.988,
        bottom=0.105,
        top=0.815,
        wspace=0.47,
        hspace=0.72,
    )
    axes = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(2)])

    frontier_panel(
        axes[0, 0],
        frontier,
        "a",
        "Decision regret ($\\downarrow$)",
        anchor=True,
        log_y=True,
    )
    panel_letter(axes[0, 0], "a", "Nominal management frontier")
    add_pareto_rings(axes[0, 0], frontier, pareto, "a", "nominal", anchor=True)

    frontier_panel(
        axes[0, 1],
        frontier,
        "b",
        "Decision regret ($\\downarrow$)",
        anchor=True,
        log_y=True,
    )
    panel_letter(axes[0, 1], "b", "Shifted management frontier")
    add_pareto_rings(
        axes[0, 1],
        frontier,
        pareto,
        "b",
        "load_interference_shift",
        anchor=True,
    )

    frontier_panel(
        axes[0, 2],
        frontier,
        "c",
        "Mean packet delay\n(slots, $\\downarrow$)",
        anchor=False,
    )
    panel_letter(axes[0, 2], "c", "Sparse-telemetry delay")

    frontier_panel(
        axes[1, 0],
        frontier,
        "d",
        "Head-delay SLA\nviolation ($\\downarrow$)",
        anchor=False,
    )
    axes[1, 0].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    panel_letter(axes[1, 0], "d", "SLA cost of sparse telemetry")

    full_tests = tests[
        (tests.scenario == "load_interference_shift") & (tests.metric == "decision_regret")
    ].set_index("baseline")
    forest_methods = ("round_robin", "max_uncertainty", "efe_proxy", "voi_only")
    y = np.arange(len(forest_methods))
    for yi, method in zip(y, forest_methods):
        row = full_tests.loc[method]
        axes[1, 1].errorbar(
            row.baseline_minus_target,
            yi,
            xerr=[
                [row.baseline_minus_target - row.ci95_low],
                [row.ci95_high - row.baseline_minus_target],
            ],
            color=COLOR[method],
            ecolor=COLOR[method],
            marker=MARKER[method],
            markerfacecolor=COLOR[method],
            markeredgecolor="white",
            markeredgewidth=0.45,
            capsize=2.0,
            capthick=0.72,
            elinewidth=0.9,
            markersize=5.0,
            zorder=4,
        )
    axes[1, 1].axvline(0, color="#666666", linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    axes[1, 1].set_yticks(y, [SHORT[m] for m in forest_methods])
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Baseline $-$ EpiSync-E regret\n(positive favours EpiSync-E)")
    axes[1, 1].grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
    axes[1, 1].tick_params(axis="both", length=2.2, width=0.65, pad=1.7)
    axes[1, 1].margins(x=0.12, y=0.24)
    panel_letter(axes[1, 1], "e", "Equal-overhead paired effects")

    shift_runs = runs[runs.scenario == "load_interference_shift"]
    box_methods = ("round_robin", "max_uncertainty", "episync_egate", "voi_only", "efe_proxy")
    arrays = [shift_runs[shift_runs.method == method].decision_regret.to_numpy() for method in box_methods]
    if not all(len(values) == 20 for values in arrays):
        raise ValueError("Panel (f) must show all 20 seeds for each full-report method.")
    positions = np.arange(len(box_methods))
    bp = axes[1, 2].boxplot(
        arrays,
        vert=False,
        positions=positions,
        showfliers=False,
        patch_artist=True,
        widths=0.44,
        manage_ticks=False,
        medianprops={"color": "#30343B", "linewidth": 1.0},
        whiskerprops={"color": "#7A7A7A", "linewidth": 0.75},
        capprops={"color": "#7A7A7A", "linewidth": 0.75},
    )
    rng = np.random.default_rng(20260727)
    for pos, values, patch, method in zip(positions, arrays, bp["boxes"], box_methods):
        patch.set_facecolor(COLOR[method])
        patch.set_alpha(0.13 if method != "episync_egate" else 0.20)
        patch.set_edgecolor(COLOR[method])
        patch.set_linewidth(1.15 if method == "episync_egate" else 0.85)
        jitter = rng.uniform(-0.105, 0.105, len(values))
        axes[1, 2].scatter(
            values,
            pos + jitter,
            s=8.0,
            color=COLOR[method],
            edgecolor="white",
            linewidth=0.25,
            alpha=0.50,
            zorder=3,
        )
    axes[1, 2].set_yticks(positions, [SHORT[m] for m in box_methods])
    axes[1, 2].invert_yaxis()
    axes[1, 2].set_xlabel("Per-seed decision regret ($\\downarrow$)")
    axes[1, 2].grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
    axes[1, 2].tick_params(axis="both", length=2.2, width=0.65, pad=1.7)
    axes[1, 2].margins(x=0.08, y=0.22)
    panel_letter(axes[1, 2], "f", "Full-report seed variability")

    family_handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=COLOR["tt"],
            marker="D",
            markerfacecolor="white",
            linewidth=1.5,
            label="TT-INT-style threshold",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color=COLOR["periodic"],
            marker="o",
            linestyle=(0, (4, 2)),
            linewidth=1.5,
            label="AIDITA-style periodic",
        ),
    ]
    method_handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=COLOR[method],
            marker=MARKER[method],
            linestyle="none",
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=6.3 if method == "episync_egate" else 4.8,
            label=SHORT[method],
        )
        for method in FULL
    ]
    pareto_handle = mpl.lines.Line2D(
        [],
        [],
        color="#30343B",
        marker="o",
        markerfacecolor="none",
        linestyle="none",
        markersize=5.3,
        label="Empirical Pareto point",
    )
    legend_handles = [
        family_handles[0],
        method_handles[2],
        family_handles[1],
        method_handles[3],
        method_handles[0],
        method_handles[4],
        method_handles[1],
        pareto_handle,
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        handletextpad=0.42,
        columnspacing=0.90,
        borderaxespad=0.0,
    )
    fig.text(
        0.5,
        0.866,
        "Whiskers: 95% Student-t CIs over 20 paired seeds for both axes; "
        "some report-rate intervals are smaller than the markers.",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#555555",
    )

    stem = args.out / "fig_tnsm_variable_overhead"
    pdf_path = stem.with_suffix(".pdf")
    svg_path = stem.with_suffix(".svg")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)

    write_table(summary, pareto, args.out)
    source_hashes = save_source_data(source, summary, tests, pareto, runs, frontier, input_paths)

    svg_text = svg_path.read_text(encoding="utf-8")
    with Image.open(png_path) as preview:
        png_size = list(preview.size)
        png_dpi = [float(value) for value in preview.info.get("dpi", (0.0, 0.0))]
    output_paths = (
        pdf_path,
        svg_path,
        png_path,
        args.out / "table_tnsm_variable_overhead.tex",
    )
    manifest = {
        "figure": stem.name,
        "paper_figure_number": "Fig. 4",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canvas_inches": {"width": FIGSIZE_IN[0], "height": FIGSIZE_IN[1]},
        "column_width_ratios": [1.12, 1.12, 0.88],
        "visual_hierarchy": "(a) and (b) are the wider anchor panels; (c)-(f) provide supporting evidence.",
        "paired_seeds_per_cell": 20,
        "run_rows": int(len(runs)),
        "panels": {
            "a": {"scenario": "nominal", "metric": "decision_regret", "role": "anchor frontier"},
            "b": {
                "scenario": "load_interference_shift",
                "metric": "decision_regret",
                "role": "anchor frontier",
            },
            "c": {
                "scenario": "load_interference_shift",
                "metric": "mean_packet_delay_slots",
                "role": "supporting cost",
            },
            "d": {
                "scenario": "load_interference_shift",
                "metric": "head_delay_sla_violation",
                "role": "supporting cost",
            },
            "e": {
                "scenario": "load_interference_shift",
                "metric": "paired decision-regret effect",
                "role": "equal-overhead comparison",
            },
            "f": {
                "scenario": "load_interference_shift",
                "metric": "per-seed decision regret",
                "role": "distribution and limitation",
            },
        },
        "statistics": {
            "frontier_x_and_y": CI_METHOD,
            "paired_effects": (
                "Baseline minus EpiSync-E paired-seed mean difference with two-sided "
                "95% Student-t CI from paired_tests.csv."
            ),
            "seed_distribution": "All 20 real seed values per full-report method; box shows median and IQR.",
            "joint_region_caveat": "The x/y whiskers are marginal intervals, not a joint confidence ellipse.",
        },
        "direct_curve_labels": {
            "TT-INT-style": ["tau=12", "tau=2"],
            "AIDITA-style": ["T=32", "T=2"],
        },
        "inputs_sha256": {project_ref(path): sha256(path) for path in input_paths},
        "source_data_sha256": source_hashes,
        "script_sha256": sha256(Path(__file__)),
        "outputs": {
            project_ref(path): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in output_paths
        },
        "render_contract": {
            "minimum_font_points": 6.8,
            "png_pixels": png_size,
            "png_metadata_dpi": png_dpi,
            "svg_editable_text": "<text" in svg_text,
            "svg_contains_raster_image": "<image" in svg_text.lower(),
            "pdf_and_svg_expected_vector": True,
        },
        "adapter_boundary": "TT-INT/AIDITA objective-level timing adapters; no native reproduction.",
        "byte_boundary": "64 bytes/bundle common accounting; no wire capture.",
        "no_fabrication": "Every point, interval, Pareto flag, paired effect, and seed mark traces to the supplied CSV inputs.",
    }
    (args.out / "fig_tnsm_variable_overhead_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

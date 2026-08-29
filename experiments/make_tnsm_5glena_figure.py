"""Build the standalone TNSM 12-UE 5G-LENA seed-level figure.

The script reads the locked ``pilot_v2`` CSV files only.  It does not rerun the
simulator or alter experimental results.  Small points and thin segments show
the five nominal-to-mixed seed pairs; large markers and whiskers show the
original marginal Student-t 95% confidence intervals.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT = (
    ROOT / "external" / "baseline_runs" / "5glena_closed_loop" / "pilot_v2"
)
DEFAULT_OUT = ROOT / "figures" / "tnsm_extension"

METHOD_ORDER = (
    "oracle",
    "rr",
    "efe",
    "uncertainty",
    "fixed",
    "episync",
    "voi",
    "aoi",
)
METHOD_LABEL = {
    "oracle": "Full-state oracle",
    "rr": "Round robin",
    "efe": "EFE proxy",
    "uncertainty": "Max uncertainty",
    "fixed": "Fixed reserve-one",
    "episync": "EpiSync-E",
    "voi": "Pure VoI",
    "aoi": "AoI / freshness",
}
METHOD_COLOR = {
    "oracle": "#222222",
    "rr": "#30343B",
    "efe": "#009E73",
    "uncertainty": "#56B4E9",
    "fixed": "#E69F00",
    "episync": "#C05A8A",
    "voi": "#1F77B4",
    "aoi": "#7E6148",
}
WORKLOAD_ORDER = ("nominal", "mixed")
EXPECTED_SEEDS = tuple(range(10150000, 10150005))


@dataclass(frozen=True)
class MetricSpec:
    field: str
    title: str
    scale: float
    xlabel: str
    xlim: tuple[float, float]
    xticks: tuple[float, ...]


METRICS = (
    MetricSpec(
        "deadline_miss_rate",
        "Deadline-miss rate",
        100.0,
        "Missed tasks (%) ↓",
        (66.5, 83.5),
        (68, 72, 76, 80),
    ),
    MetricSpec(
        "task_goodput_per_s",
        "Completed-task goodput",
        1.0,
        "Tasks/s ↑",
        (58.0, 131.0),
        (60, 80, 100, 120),
    ),
    MetricSpec(
        "mean_decision_regret",
        "Decision regret",
        1.0,
        "Decision regret ↓",
        (-0.35, 12.65),
        (0, 2, 4, 6, 8, 10, 12),
    ),
    MetricSpec(
        "p95_report_rtt_ms",
        "Report RTT tail",
        1.0,
        "p95 report RTT (ms) ↓",
        (-5.0, 250.0),
        (0, 50, 100, 150, 200, 250),
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def load_runs(pilot: Path) -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(pilot.glob("summary_*.csv"))
    assert len(paths) == 80, f"expected 80 raw summaries, found {len(paths)}"
    frames = [pd.read_csv(path) for path in paths]
    assert all(len(frame) == 1 for frame in frames)
    runs = pd.concat(frames, ignore_index=True)
    key = ["method", "workload", "seed"]
    required = {
        *key,
        "ue_count",
        "query_budget",
        "grant_budget",
        "epochs",
        "gate_alarmed",
        "reserve_rate",
        *(metric.field for metric in METRICS),
    }
    assert required.issubset(runs.columns)
    assert len(runs) == 80
    assert not runs.duplicated(key).any()
    assert set(runs.method) == set(METHOD_ORDER)
    assert set(runs.workload) == set(WORKLOAD_ORDER)
    assert tuple(sorted(runs.seed.unique())) == EXPECTED_SEEDS
    assert runs.groupby(["method", "workload"]).size().eq(5).all()
    assert runs.groupby(["method", "workload"]).seed.nunique().eq(5).all()
    assert runs.groupby(["method", "workload"]).seed.apply(
        lambda values: tuple(sorted(values)) == EXPECTED_SEEDS
    ).all()
    for field, expected in (
        ("ue_count", 12),
        ("query_budget", 3),
        ("grant_budget", 2),
        ("epochs", 86),
    ):
        assert runs[field].eq(expected).all()
    assert np.isfinite(runs[[metric.field for metric in METRICS]].to_numpy()).all()
    return runs, paths


def build_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for method in METHOD_ORDER:
        for workload in WORKLOAD_ORDER:
            group = runs[(runs.method == method) & (runs.workload == workload)]
            assert tuple(sorted(group.seed)) == EXPECTED_SEEDS
            for metric in METRICS:
                values = group[metric.field].to_numpy(float) * metric.scale
                mean, low, high = mean_ci(values)
                rows.append(
                    {
                        "method": method,
                        "method_label": METHOD_LABEL[method],
                        "workload": workload,
                        "metric": metric.field,
                        "scale": metric.scale,
                        "mean": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "seeds": len(values),
                        "ci_definition": "marginal Student-t 95% CI across five seeds",
                    }
                )
    summary = pd.DataFrame(rows)
    assert len(summary) == 64
    return summary


def build_paired_points(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for method in METHOD_ORDER:
        for seed in EXPECTED_SEEDS:
            pair = runs[(runs.method == method) & (runs.seed == seed)].set_index(
                "workload"
            )
            assert set(pair.index) == set(WORKLOAD_ORDER)
            for metric in METRICS:
                nominal = float(pair.loc["nominal", metric.field]) * metric.scale
                mixed = float(pair.loc["mixed", metric.field]) * metric.scale
                rows.append(
                    {
                        "method": method,
                        "method_label": METHOD_LABEL[method],
                        "seed": seed,
                        "metric": metric.field,
                        "raw_field": metric.field,
                        "scale": metric.scale,
                        "nominal": nominal,
                        "mixed": mixed,
                        "mixed_minus_nominal": mixed - nominal,
                    }
                )
    paired = pd.DataFrame(rows)
    assert len(paired) == 160
    assert not paired.duplicated(["method", "seed", "metric"]).any()
    return paired


def exact_series_equal(left: pd.Series, right: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(left):
        return bool(np.array_equal(left.to_numpy(), right.to_numpy(), equal_nan=True))
    return left.equals(right)


def build_trace_identity(
    runs: pd.DataFrame,
    pilot: Path,
) -> tuple[pd.DataFrame, list[Path]]:
    rows: list[dict] = []
    paths: list[Path] = []
    metric_fields = [metric.field for metric in METRICS]
    for workload in WORKLOAD_ORDER:
        for seed in EXPECTED_SEEDS:
            epi_path = pilot / f"epochs_episync_{workload}_b3_seed{seed}.csv"
            voi_path = pilot / f"epochs_voi_{workload}_b3_seed{seed}.csv"
            assert epi_path.exists() and voi_path.exists()
            paths.extend([epi_path, voi_path])
            epi = pd.read_csv(epi_path)
            voi = pd.read_csv(voi_path)
            assert len(epi) == len(voi) == 86
            assert list(epi.columns) == list(voi.columns)
            differing = [
                column
                for column in epi.columns
                if not exact_series_equal(epi[column], voi[column])
            ]
            summary_pair = runs[
                (runs.workload == workload)
                & (runs.seed == seed)
                & runs.method.isin(["episync", "voi"])
            ].set_index("method")
            metrics_identical = all(
                float(summary_pair.loc["episync", field])
                == float(summary_pair.loc["voi", field])
                for field in metric_fields
            )
            assert differing == ["method"]
            assert metrics_identical
            assert int(summary_pair.loc["episync", "gate_alarmed"]) == 0
            assert float(summary_pair.loc["episync", "reserve_rate"]) == 0.0
            rows.append(
                {
                    "workload": workload,
                    "seed": seed,
                    "epochs": len(epi),
                    "differing_epoch_columns": "method",
                    "trace_identical_excluding_method": True,
                    "plot_metrics_identical": True,
                    "episync_gate_alarmed": 0,
                    "episync_reserve_rate": 0.0,
                }
            )
    identity = pd.DataFrame(rows)
    assert len(identity) == 10
    return identity, paths


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.4,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.19,
        1.035,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        weight="bold",
        clip_on=False,
    )
    ax.set_title(title, loc="left", pad=5, weight="semibold")


def draw_identity_bracket(ax: plt.Axes) -> None:
    epi_y = METHOD_ORDER.index("episync")
    voi_y = METHOD_ORDER.index("voi")
    x = 1.05
    y_low, y_high = epi_y - 0.23, voi_y + 0.23
    ax.plot([x, x], [y_low, y_high], color="#6F747A", linewidth=0.7, zorder=0)
    ax.plot([x, x + 0.28], [y_low, y_low], color="#6F747A", linewidth=0.7)
    ax.plot([x, x + 0.28], [y_high, y_high], color="#6F747A", linewidth=0.7)
    ax.text(
        x + 0.43,
        0.5 * (y_low + y_high),
        "trace-identical;\nno alarm",
        ha="left",
        va="center",
        fontsize=6.8,
        color="#555B61",
    )


def plot_figure(
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    out: Path,
) -> tuple[Path, list[Path]]:
    configure_style()
    fig, axes_grid = plt.subplots(
        2,
        2,
        figsize=(7.16, 4.65),
        sharey=True,
    )
    axes = axes_grid.ravel()
    fig.subplots_adjust(
        left=0.158,
        right=0.986,
        bottom=0.105,
        top=0.865,
        wspace=0.205,
        hspace=0.420,
    )
    y = np.arange(len(METHOD_ORDER), dtype=float)
    seed_jitter = dict(
        zip(EXPECTED_SEEDS, (-0.052, -0.026, -0.008, 0.027, 0.052))
    )
    nominal_offset, mixed_offset = -0.145, 0.145
    summary_index = summary.set_index(["method", "workload", "metric"])

    for panel, (ax, metric) in enumerate(zip(axes, METRICS)):
        panel_points = paired[paired.metric == metric.field]
        for yi, method in zip(y, METHOD_ORDER):
            method_points = panel_points[panel_points.method == method].set_index("seed")
            color = METHOD_COLOR[method]
            for seed in EXPECTED_SEEDS:
                row = method_points.loc[seed]
                jitter = seed_jitter[seed]
                y_nominal = yi + nominal_offset + jitter
                y_mixed = yi + mixed_offset + jitter
                ax.plot(
                    [row.nominal, row.mixed],
                    [y_nominal, y_mixed],
                    color="#B6BBC1",
                    linewidth=0.42,
                    alpha=0.62,
                    zorder=1,
                )
                ax.scatter(
                    row.nominal,
                    y_nominal,
                    s=7.5,
                    marker="o",
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.55,
                    alpha=0.72,
                    zorder=2,
                )
                ax.scatter(
                    row.mixed,
                    y_mixed,
                    s=7.5,
                    marker="o",
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.55,
                    alpha=0.72,
                    zorder=2,
                )

            for workload, offset, filled in (
                ("nominal", nominal_offset, False),
                ("mixed", mixed_offset, True),
            ):
                aggregate = summary_index.loc[(method, workload, metric.field)]
                mean = float(aggregate["mean"])
                low = float(aggregate.ci95_low)
                high = float(aggregate.ci95_high)
                ax.errorbar(
                    mean,
                    yi + offset,
                    xerr=[[mean - low], [high - mean]],
                    fmt="o",
                    markersize=4.6,
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color,
                    markeredgewidth=1.0,
                    color=color,
                    ecolor=color,
                    elinewidth=0.95,
                    capsize=1.9,
                    capthick=0.85,
                    zorder=4,
                )

        ax.set_xlim(*metric.xlim)
        ax.set_xticks(metric.xticks)
        ax.set_xlabel(metric.xlabel)
        ax.grid(axis="x", color="#E0E3E6", linewidth=0.48)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color("#757B81")
        ax.spines["bottom"].set_color("#757B81")
        ax.spines["left"].set_linewidth(0.7)
        ax.spines["bottom"].set_linewidth(0.7)
        panel_label(ax, chr(ord("a") + panel), metric.title)
        if panel in (2, 3):
            ax.axvline(0.0, color="#8F959B", linewidth=0.65, zorder=0)

        visible = panel_points[["nominal", "mixed"]].to_numpy(float)
        aggregate = summary[summary.metric == metric.field]
        all_values = np.concatenate(
            [visible.ravel(), aggregate.ci95_low.to_numpy(), aggregate.ci95_high.to_numpy()]
        )
        assert float(np.min(all_values)) >= metric.xlim[0]
        assert float(np.max(all_values)) <= metric.xlim[1]

    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABEL[method] for method in METHOD_ORDER])
    for ax in (axes[1], axes[3]):
        ax.tick_params(axis="y", labelleft=False)
    # Set the shared direction exactly once; repeated inversions would toggle it.
    axes[0].set_ylim(len(METHOD_ORDER) - 0.5, -0.5)
    draw_identity_bracket(axes[2])

    handles = [
        mpl.lines.Line2D(
            [],
            [],
            color="#4B5058",
            marker="o",
            markerfacecolor="white",
            markeredgewidth=0.9,
            markersize=4.1,
            linestyle="none",
            label="Nominal (open)",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color="#4B5058",
            marker="o",
            markerfacecolor="#4B5058",
            markeredgewidth=0.9,
            markersize=4.1,
            linestyle="none",
            label="Mixed shift (filled)",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color="#B6BBC1",
            linewidth=0.7,
            label="Same-seed pair",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color="#4B5058",
            marker="o",
            markersize=4.5,
            linewidth=1.0,
            label="Mean ± marginal 95% CI",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.994),
        ncol=4,
        frameon=False,
        columnspacing=1.15,
        handletextpad=0.45,
    )

    stem = out / "fig_tnsm_5glena_system_atlas"
    output_paths = [stem.with_suffix(ext) for ext in (".pdf", ".svg", ".png")]
    fig.savefig(output_paths[0])
    fig.savefig(output_paths[1])
    fig.savefig(output_paths[2], dpi=600)
    plt.close(fig)
    return stem, output_paths


def portable_input_key(path: Path) -> str:
    return f"external/baseline_runs/5glena_closed_loop/pilot_v2/{path.name}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "source_data" / "5glena_system"
    source.mkdir(parents=True, exist_ok=True)

    runs, summary_paths = load_runs(args.pilot)
    summary = build_summary(runs)
    paired = build_paired_points(runs)
    identity, identity_paths = build_trace_identity(runs, args.pilot)

    source_paths = {
        "5glena_seed_runs.csv": source / "5glena_seed_runs.csv",
        "5glena_metric_summary.csv": source / "5glena_metric_summary.csv",
        "5glena_paired_seed_points.csv": source / "5glena_paired_seed_points.csv",
        "5glena_trace_identity.csv": source / "5glena_trace_identity.csv",
    }
    runs.to_csv(source_paths["5glena_seed_runs.csv"], index=False)
    summary.to_csv(source_paths["5glena_metric_summary.csv"], index=False)
    paired.to_csv(source_paths["5glena_paired_seed_points.csv"], index=False)
    identity.to_csv(source_paths["5glena_trace_identity.csv"], index=False)

    stem, output_paths = plot_figure(paired, summary, args.out)
    campaign_paths = [
        args.pilot / "run_manifest.csv",
        args.pilot / "QA_REPORT.md",
        args.pilot / "paired_comparisons.csv",
    ]
    assert all(path.exists() for path in campaign_paths)
    input_paths = [*summary_paths, *identity_paths, *campaign_paths]
    input_hashes = {
        portable_input_key(path): sha256(path)
        for path in sorted(input_paths, key=lambda item: item.name)
    }
    manifest = {
        "figure": stem.name,
        "script": "experiments/make_tnsm_5glena_figure.py",
        "figure_size_inches": [7.16, 4.65],
        "png_dpi": 600,
        "minimum_font_pt": 6.8,
        "raw_summary_files": len(summary_paths),
        "raw_run_rows": len(runs),
        "paired_seeds_per_cell": 5,
        "complete_nominal_mixed_pairs": 40,
        "method_order": list(METHOD_ORDER),
        "workloads": list(WORKLOAD_ORDER),
        "fixed_configuration": {
            "ue_count": 12,
            "query_budget": 3,
            "grant_budget": 2,
            "epochs": 86,
            "seeds": list(EXPECTED_SEEDS),
        },
        "axis_limits": {
            metric.field: list(metric.xlim) for metric in METRICS
        },
        "ci_definition": "marginal two-sided Student-t 95% CI across five seeds",
        "rtt_boundary": {
            "negative_ci_is_unbounded_t_interval_not_negative_measurement": True,
            "raw_seed_max_ms": float(runs.p95_report_rtt_ms.max()),
            "display_limit_ms": list(METRICS[3].xlim),
        },
        "trace_identity": {
            "rows": len(identity),
            "epochs_per_run": 86,
            "episync_voi_differing_epoch_columns": ["method"],
            "episync_alarm_count": int(runs[runs.method == "episync"].gate_alarmed.sum()),
            "annotation": "trace-identical; no alarm",
        },
        "inputs_sha256": input_hashes,
        "source_data_sha256": {
            name: sha256(path) for name, path in source_paths.items()
        },
        "outputs_sha256": {
            path.name: sha256(path) for path in output_paths
        },
        "script_sha256": sha256(Path(__file__)),
        "evidence_boundary": "12-UE execution pilot; descriptive execution-integrity evidence, not a superiority claim",
    }
    manifest_path = args.out / "fig_tnsm_5glena_system_atlas_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

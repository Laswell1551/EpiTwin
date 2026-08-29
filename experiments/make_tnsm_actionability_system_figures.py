"""Build TNSM 5G-LENA systems and actionability-falsification figures."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "tnsm_extension"
SOURCE = OUT / "source_data" / "actionability_system"
PILOT = ROOT / "external" / "baseline_runs" / "5glena_closed_loop" / "pilot_v2"

METHOD_ORDER = (
    "oracle", "rr", "efe", "uncertainty", "fixed", "episync", "voi", "aoi"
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
    "oracle": "#000000",
    "rr": "#30343B",
    "efe": "#009E73",
    "uncertainty": "#56B4E9",
    "fixed": "#E69F00",
    "episync": "#C05A8A",
    "voi": "#1F77B4",
    "aoi": "#7E6148",
}
PILOT_METRICS = (
    ("deadline_miss_rate", "Deadline-miss rate", 100.0, "Missed tasks (%, $\\downarrow$)"),
    ("task_goodput_per_s", "Completed-task goodput", 1.0, "Tasks/s ($\\uparrow$)"),
    ("mean_decision_regret", "Decision regret", 1.0, "Regret ($\\downarrow$)"),
    ("p95_report_rtt_ms", "Report RTT tail", 1.0, "p95 RTT (ms, $\\downarrow$)"),
)

ROUTES = {
    "inflation": {
        "label": "Variance inflation",
        "directory": ROOT / "results" / "actionable_inflation_dev",
        "target": "actionable",
    },
    "dual": {
        "label": "Dual-evidence gate",
        "directory": ROOT / "results" / "dual_evidence_dev",
        "target": "dual",
    },
    "shadow": {
        "label": "Disagreement shadow",
        "directory": ROOT / "results" / "disagreement_actionability_dev",
        "target": "shadow",
    },
}
ROUTE_COLOR = {
    "inflation": "#D55E00",
    "dual": "#4C78A8",
    "shadow": "#2A9D8F",
}
ROUTE_COMPACT = {
    "inflation": "Inflation",
    "dual": "Dual gate",
    "shadow": "Shadow",
}
ROUTE_GROUP_LABEL = {
    "inflation": "Variance\ninflation",
    "dual": "Dual-evidence\ngate",
    "shadow": "Disagreement\nshadow",
}

TASKS = (
    ("C-B2", "Controlled B=2"),
    ("C-B3", "Controlled B=3"),
    ("C-B4", "Controlled B=4"),
    ("RAN-T", "RAN throughput"),
    ("RAN-U", "RAN urgency"),
    ("Packet", "Packet shift"),
)
TASK_DOMAIN = {
    "C-B2": "Controlled",
    "C-B3": "Controlled",
    "C-B4": "Controlled",
    "RAN-T": "RAN",
    "RAN-U": "RAN",
    "Packet": "Packet",
}
TASK_MARKER = {
    "Controlled": "o",
    "RAN": "s",
    "Packet": "D",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_ref(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return f"local:{path.name}"


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, np.nan, np.nan
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def load_pilot_runs() -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(PILOT.glob("summary_*.csv"))
    frames = [pd.read_csv(path) for path in paths]
    runs = pd.concat(frames, ignore_index=True)
    keys = ["method", "workload", "seed"]
    assert len(paths) == 80
    assert len(runs) == 80
    assert not runs.duplicated(keys).any()
    assert set(runs.method) == set(METHOD_ORDER)
    assert set(runs.workload) == {"nominal", "mixed"}
    assert runs.groupby(["method", "workload"]).seed.nunique().eq(5).all()
    return runs, paths


def pilot_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, workload), group in runs.groupby(["method", "workload"]):
        for metric, _, scale, _ in PILOT_METRICS:
            mean, low, high = mean_ci(group[metric].to_numpy(float) * scale)
            rows.append(
                {
                    "method": method,
                    "workload": workload,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "paired_seeds": group.seed.nunique(),
                }
            )
    return pd.DataFrame(rows)


def panel_letter(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(-0.20, 1.06, f"({letter})", transform=ax.transAxes, weight="bold")
    ax.set_title(title, loc="left", weight="semibold", pad=5)


def plot_pilot(summary: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.65), constrained_layout=True, sharey=True)
    axes = axes.ravel()
    y = np.arange(len(METHOD_ORDER))
    for panel, (ax, (metric, title, _, xlabel)) in enumerate(zip(axes, PILOT_METRICS)):
        subset = summary[summary.metric == metric].set_index(["method", "workload"])
        for yi, method in zip(y, METHOD_ORDER):
            nominal = subset.loc[(method, "nominal")]
            mixed = subset.loc[(method, "mixed")]
            ax.plot([nominal["mean"], mixed["mean"]], [yi - 0.12, yi + 0.12],
                    color="#B7B7B7", linewidth=0.65, zorder=1)
            for row, offset, filled in ((nominal, -0.12, False), (mixed, 0.12, True)):
                ax.errorbar(
                    row["mean"], yi + offset,
                    xerr=[[row["mean"] - row.ci95_low], [row.ci95_high - row["mean"]]],
                    fmt="o", markersize=4.2,
                    markerfacecolor=METHOD_COLOR[method] if filled else "white",
                    markeredgecolor=METHOD_COLOR[method], markeredgewidth=0.9,
                    color=METHOD_COLOR[method], capsize=1.8, linewidth=0.8, zorder=3,
                )
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABEL[m] for m in METHOD_ORDER])
        ax.invert_yaxis()
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.5)
        ax.set_xlabel(xlabel)
        panel_letter(ax, chr(ord("a") + panel), title)
        if panel % 2 == 1:
            ax.tick_params(axis="y", labelleft=False)
    handles = [
        mpl.lines.Line2D([], [], color="#444444", marker="o", markerfacecolor="white", linestyle="none", label="Nominal"),
        mpl.lines.Line2D([], [], color="#444444", marker="o", markerfacecolor="#444444", linestyle="none", label="Mixed shift"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    fig.text(0.5, 0.995, "EpiSync-E never alarms and is exactly pure VoI in this pilot.",
             ha="center", va="top", fontsize=6.5, color="#555555")
    stem = OUT / "fig_tnsm_5glena_system_atlas"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    return stem

def write_pilot_table(runs: pd.DataFrame) -> None:
    mixed = runs[runs.workload == "mixed"].groupby("method").agg(
        miss=("deadline_miss_rate", "mean"),
        goodput=("task_goodput_per_s", "mean"),
        regret=("mean_decision_regret", "mean"),
        report_rtt=("p95_report_rtt_ms", "mean"),
        task_delay=("p95_task_delay_ms", "mean"),
        loss=("flow_loss_rate", "mean"),
        bytes=("control_tx_bytes", "mean"),
    )
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Corrected 12-UE 5G-LENA pilot under the mixed load/radio shift at query budget three. Values are means over five paired seeds. EpiSync-E never alarms and is exactly pure VoI; this execution/integrity pilot does not support a superiority claim.}",
        r"\label{tab:tnsm-5glena-pilot}", r"\scriptsize", r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"Method & Miss (\%) $\downarrow$ & Goodput/s $\uparrow$ & Regret $\downarrow$ & Report p95 (ms) $\downarrow$ & Task p95 (ms) $\downarrow$ & Flow loss (\%) $\downarrow$ & Control bytes $\downarrow$ \\",
        r"\midrule",
    ]
    for method in METHOD_ORDER:
        r = mixed.loc[method]
        lines.append(
            f"{METHOD_LABEL[method]} & {100*r.miss:.2f} & {r.goodput:.2f} & {r.regret:.3f} & "
            f"{r.report_rtt:.1f} & {r.task_delay:.1f} & {100*r.loss:.2f} & {r.bytes:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "table_tnsm_5glena_pilot.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def paired_relative(group: pd.DataFrame, target: str) -> np.ndarray:
    pure = group[group.method == "voi_only"][["seed", "decision_regret"]].rename(columns={"decision_regret": "pure"})
    method = group[group.method == target][["seed", "decision_regret"]].rename(columns={"decision_regret": "target"})
    paired = pure.merge(method, on="seed", validate="one_to_one")
    assert len(paired) == 5
    return 100.0 * (paired.pure.to_numpy() - paired.target.to_numpy()) / paired.pure.to_numpy()


def load_actionability() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    effects = []
    diagnostics = []
    gate_rows = []
    input_paths: list[Path] = []
    normalized = {
        "inflation": {"integrity": "G1_integrity", "null": "G2_null_identity", "activity": "G6_nontrivial_mechanism", "controlled": "G3_controlled_usefulness", "ran": "G4_ran_harm_avoidance", "packet": "G5_packet_benefit_retention", "separation": None},
        "dual": {"integrity": "G1_integrity", "null": "G2_null_identity", "activity": None, "controlled": "G3_controlled_usefulness", "ran": "G4_ran_harm_avoidance", "packet": "G5_packet_benefit_retention", "separation": "G6_actionability_separation"},
        "shadow": {"integrity": "G1_integrity", "null": "G2_null_identity", "activity": "G3_nontrivial_eligible_clock", "controlled": "G4_controlled_usefulness", "ran": "G5_ran_harm_avoidance", "packet": "G6_packet_benefit_retention", "separation": "G7_actionability_separation"},
    }
    for route, spec in ROUTES.items():
        directory = spec["directory"]
        paths = {name: directory / f"runs_{name}.csv" for name in ("controlled", "ran", "packet")}
        decision_path = directory / "gate_decision.json"
        input_paths.extend([*paths.values(), decision_path])
        controlled = pd.read_csv(paths["controlled"])
        ran = pd.read_csv(paths["ran"])
        packet = pd.read_csv(paths["packet"])
        assert (len(controlled), len(ran), len(packet)) == (180, 60, 60)
        target = spec["target"]
        task_groups = []
        for budget in (2, 3, 4):
            task_groups.append((f"C-B{budget}", controlled[(controlled.scenario == "shift") & (controlled.budget == budget)]))
        task_groups.extend([
            ("RAN-T", ran[ran.score_definition == "throughput_opportunity"]),
            ("RAN-U", ran[ran.score_definition == "service_urgency"]),
            ("Packet", packet[packet.scenario == "load_interference_shift"]),
        ])
        for task, group in task_groups:
            values = paired_relative(group, target)
            mean, low, high = mean_ci(values)
            effects.append(
                {
                    "route": route,
                    "route_label": spec["label"],
                    "task": task,
                    "task_label": dict(TASKS)[task],
                    "task_domain": TASK_DOMAIN[task],
                    "mean_pct": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "ci_includes_zero": bool(low <= 0.0 <= high),
                    "paired_seeds": len(values),
                }
            )
        target_frames = [d[d.method == target] for d in (controlled, ran, packet)]
        if route == "inflation":
            activity = int(sum(frame.get("robust_switches", pd.Series(dtype=float)).sum() for frame in target_frames))
            max_log_e = np.nan
        else:
            activity = int(sum(frame.get("reserve_slots", pd.Series(dtype=float)).sum() for frame in target_frames))
            max_log_e = float(max(frame.actionability_max_log_e.max() for frame in target_frames))
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        diagnostics.append(
            {
                "route": route,
                "route_label": spec["label"],
                "intervention_activity": activity,
                "activity_log10": float(np.log10(activity + 1)),
                "max_log_e": max_log_e,
                "locked_log_threshold": float(np.log(40.0)),
                "promotion_pass": bool(decision["promotion_pass"]),
                "passed_gates": sum(int(v["pass"]) for v in decision["gates"].values()),
                "total_gates": len(decision["gates"]),
            }
        )
        for category, gate_key in normalized[route].items():
            status = "na" if gate_key is None else ("pass" if decision["gates"][gate_key]["pass"] else "fail")
            gate_rows.append(
                {
                    "route": route,
                    "route_label": spec["label"],
                    "category": category,
                    "status": status,
                    "display_status": {"pass": "PASS", "fail": "FAIL", "na": "N/A"}[status],
                    "source_gate": gate_key or "not_applicable",
                }
            )
    return pd.DataFrame(effects), pd.DataFrame(diagnostics), pd.DataFrame(gate_rows), input_paths


def _plot_actionability_legacy(effects: pd.DataFrame, diagnostics: pd.DataFrame, gates: pd.DataFrame) -> Path:
    fig = plt.figure(figsize=(7.16, 4.80), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.55, 1.0), height_ratios=(1.05, 1.0))
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    route_order = list(ROUTES)
    matrix = effects.pivot(index="route", columns="task", values="mean_pct").loc[route_order, [t[0] for t in TASKS]]
    vmax = max(10.0, float(np.nanmax(np.abs(matrix.to_numpy()))))
    image = ax_a.pcolormesh(
        np.arange(matrix.shape[1] + 1) - 0.5,
        np.arange(matrix.shape[0] + 1) - 0.5,
        matrix.to_numpy(), cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        shading="flat",
    )
    ax_a.set_xlim(-0.5, matrix.shape[1] - 0.5)
    ax_a.set_ylim(matrix.shape[0] - 0.5, -0.5)
    for i, route in enumerate(route_order):
        for j, task in enumerate([t[0] for t in TASKS]):
            value = matrix.loc[route, task]
            ax_a.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=6.2, color="white" if abs(value) > 0.55*vmax else "#222222")
    ax_a.set_xticks(range(len(TASKS)), [t[0] for t in TASKS])
    ax_a.set_yticks(range(len(route_order)), [ROUTES[r]["label"] for r in route_order])
    ax_a.set_xlabel("Relative regret improvement over pure VoI (%)")
    panel_letter(ax_a, "a", "Task effect: positive favors the route")

    activity = diagnostics.set_index("route").loc[route_order]
    bars = ax_b.barh(np.arange(3), np.log10(activity.intervention_activity.to_numpy() + 1), color=["#D55E00", "#4C78A8", "#2A9D8F"])
    ax_b.set_yticks(np.arange(3), [ROUTES[r]["label"] for r in route_order])
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"$\log_{10}$(interventions + 1)")
    for bar, raw in zip(bars, activity.intervention_activity):
        ymid = bar.get_y() + bar.get_height() / 2
        ax_b.text(bar.get_width() + 0.05, ymid, f"{int(raw):,}", va="center", fontsize=6.2)
        if int(raw) == 0:
            ax_b.scatter(0, ymid, s=24, facecolor="white", edgecolor=bar.get_facecolor(), linewidth=1.0, zorder=4)
    ax_b.grid(axis="x", color="#D9D9D9", linewidth=0.55)
    panel_letter(ax_b, "b", "Actual response activity")

    evidence = activity.dropna(subset=["max_log_e"])
    x = np.arange(len(evidence))
    ax_c.scatter(x, evidence.max_log_e, s=28, color=["#56B4E9", "#009E73"], zorder=3)
    ax_c.axhline(np.log(40.0), color="#D55E00", linestyle="--", linewidth=1.0, label=r"Locked $\log(40)$ threshold")
    for xi, value in zip(x, evidence.max_log_e):
        ax_c.text(xi, value + 0.10, f"{value:.2f}", ha="center", fontsize=6.2)
    ax_c.set_xticks(x, evidence.route_label)
    ax_c.set_ylabel("Maximum actionability log-e")
    ax_c.set_ylim(0, np.log(40.0) * 1.18)
    ax_c.grid(axis="y", color="#D9D9D9", linewidth=0.55)
    ax_c.text(0.98, np.log(40.0) + 0.08, r"Locked $\log(40)$ threshold", ha="right", va="bottom", fontsize=6.2, color="#D55E00")
    panel_letter(ax_c, "c", "Evidence versus locked threshold")

    categories = ["integrity", "null", "activity", "controlled", "ran", "packet", "separation"]
    gate_matrix = gates.assign(code=gates.status.map({"fail": 0, "na": 1, "pass": 2})).pivot(index="route", columns="category", values="code").loc[route_order, categories]
    cmap = mpl.colors.ListedColormap(["#D55E00", "#D9D9D9", "#009E73"])
    ax_d.pcolormesh(
        np.arange(gate_matrix.shape[1] + 1) - 0.5,
        np.arange(gate_matrix.shape[0] + 1) - 0.5,
        gate_matrix.to_numpy(), cmap=cmap, vmin=-0.5, vmax=2.5,
        shading="flat",
    )
    ax_d.set_xlim(-0.5, gate_matrix.shape[1] - 0.5)
    ax_d.set_ylim(gate_matrix.shape[0] - 0.5, -0.5)
    symbols = {0: "FAIL", 1: "N/A", 2: "PASS"}
    for i in range(3):
        for j in range(len(categories)):
            code = int(gate_matrix.iloc[i, j])
            ax_d.text(j, i, symbols[code], ha="center", va="center", fontsize=5.0, color="white" if code != 1 else "#333333")
    ax_d.set_xticks(range(len(categories)), ["Integrity", "Null", "Activity", "Controlled", "RAN", "Packet", "Separation"], rotation=35, ha="right")
    ax_d.set_yticks(range(3), [ROUTES[r]["label"] for r in route_order])
    panel_letter(ax_d, "d", "Locked promotion gates")

    stem = OUT / "fig_tnsm_actionability_falsification"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    return stem


def action_panel_title(ax: plt.Axes, letter: str, title: str, x: float = -0.18) -> None:
    ax.text(
        x,
        1.06,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.5,
        weight="bold",
        va="bottom",
        clip_on=False,
    )
    ax.set_title(title, loc="left", fontsize=8.35, weight="semibold", pad=6.0)


def plot_actionability(effects: pd.DataFrame, diagnostics: pd.DataFrame, gates: pd.DataFrame) -> Path:
    route_order = list(ROUTES)
    task_order = [task for task, _ in TASKS]
    if not diagnostics.promotion_pass.eq(False).all():
        raise ValueError("Fig. 6 is locked to three failed development routes.")

    packet = effects[(effects.route == "inflation") & (effects.task == "Packet")].iloc[0]
    if not (
        np.isclose(packet.mean_pct, 8.118030, atol=1e-6)
        and packet.ci95_low < 0.0 < packet.ci95_high
        and bool(packet.ci_includes_zero)
    ):
        raise ValueError("The locked variance-inflation packet effect/CI no longer matches development data.")

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.15,
        "axes.labelsize": 7.3,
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
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(7.16, 4.80))
        grid = fig.add_gridspec(
            2,
            3,
            width_ratios=(1.70, 0.72, 0.72),
            height_ratios=(0.88, 1.12),
            left=0.195,
            right=0.988,
            bottom=0.135,
            top=0.885,
            wspace=0.62,
            hspace=0.82,
        )
        ax_a = fig.add_subplot(grid[:, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        ax_c = fig.add_subplot(grid[0, 2], sharey=ax_b)
        ax_d = fig.add_subplot(grid[1, 1:])

        positions: dict[tuple[str, str], float] = {}
        group_spans: dict[str, tuple[float, float, float]] = {}
        cursor = 0.0
        for route_index, route in enumerate(route_order):
            first = cursor
            for task in task_order:
                positions[(route, task)] = cursor
                cursor += 1.0
            last = cursor - 1.0
            group_spans[route] = (first, last, 0.5 * (first + last))
            if route_index < len(route_order) - 1:
                cursor += 2.0

        effects_indexed = effects.set_index(["route", "task"])
        y_ticks: list[float] = []
        y_labels: list[str] = []
        for route in route_order:
            first, last, center = group_spans[route]
            ax_a.axhspan(
                first - 0.45,
                last + 0.45,
                color=ROUTE_COLOR[route],
                alpha=0.032,
                linewidth=0,
                zorder=0,
            )
            ax_a.text(
                -0.20,
                center,
                ROUTE_GROUP_LABEL[route],
                transform=ax_a.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.8,
                weight="semibold",
                color=ROUTE_COLOR[route],
                clip_on=False,
            )
            for task in task_order:
                row = effects_indexed.loc[(route, task)]
                ypos = positions[(route, task)]
                includes_zero = bool(row.ci_includes_zero)
                marker = TASK_MARKER[TASK_DOMAIN[task]]
                ax_a.errorbar(
                    row.mean_pct,
                    ypos,
                    xerr=[[row.mean_pct - row.ci95_low], [row.ci95_high - row.mean_pct]],
                    color=ROUTE_COLOR[route],
                    ecolor=ROUTE_COLOR[route],
                    marker=marker,
                    markerfacecolor="white" if includes_zero else ROUTE_COLOR[route],
                    markeredgecolor=ROUTE_COLOR[route],
                    markeredgewidth=0.9,
                    markersize=4.6,
                    capsize=2.0,
                    capthick=0.7,
                    elinewidth=0.82,
                    linestyle="none",
                    zorder=4,
                )
                y_ticks.append(ypos)
                y_labels.append(task)

        ax_a.axvline(0.0, color="#555555", linewidth=0.85, linestyle=(0, (3, 2)), zorder=1)
        ax_a.set_xlim(-39.0, 39.0)
        ax_a.set_xticks([-30, -15, 0, 15, 30])
        ax_a.set_ylim(cursor - 0.35, -0.65)
        ax_a.set_yticks(y_ticks, y_labels)
        ax_a.set_xlabel(
            "Relative regret improvement over pure VoI (%)\n"
            "positive favours the route"
        )
        ax_a.grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
        ax_a.tick_params(axis="both", length=2.2, width=0.65, pad=1.6)
        ax_a.annotate(
            f"+{packet.mean_pct:.2f}%; CI [{packet.ci95_low:.2f}, {packet.ci95_high:.2f}] crosses 0",
            xy=(packet.mean_pct, positions[("inflation", "Packet")]),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=6.8,
            weight="semibold",
            color="#30343B",
            ha="left",
            va="top",
            bbox={
                "boxstyle": "square,pad=0.10",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.90,
            },
            zorder=7,
        )
        action_panel_title(ax_a, "a", "Task-level effects with 95% CI", x=-0.13)

        activity = diagnostics.set_index("route").loc[route_order]
        route_y = np.arange(len(route_order), dtype=float)
        for ypos, route in zip(route_y, route_order):
            value = float(activity.loc[route, "activity_log10"])
            raw = int(activity.loc[route, "intervention_activity"])
            ax_b.hlines(ypos, 0.0, value, color=ROUTE_COLOR[route], linewidth=2.0, zorder=2)
            ax_b.scatter(
                value,
                ypos,
                s=28,
                marker="o",
                facecolor=ROUTE_COLOR[route] if raw > 0 else "white",
                edgecolor=ROUTE_COLOR[route],
                linewidth=0.9,
                zorder=4,
            )
            ax_b.text(
                value + 0.12,
                ypos,
                f"{raw:,}",
                fontsize=6.8,
                va="center",
                ha="left",
                color="#30343B",
            )
        ax_b.set_xlim(-0.16, 4.25)
        ax_b.set_xticks([0, 1, 2, 3, 4])
        ax_b.set_ylim(2.55, -0.55)
        ax_b.set_yticks(route_y, [ROUTE_COMPACT[route] for route in route_order])
        for label, route in zip(ax_b.get_yticklabels(), route_order):
            label.set_color(ROUTE_COLOR[route])
        ax_b.set_xlabel("log10(interventions + 1)")
        ax_b.grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
        ax_b.tick_params(axis="both", length=2.2, width=0.65, pad=1.5)
        action_panel_title(ax_b, "b", "Response activity", x=-0.30)

        threshold = float(activity.locked_log_threshold.iloc[0])
        ax_c.axvline(
            threshold,
            color="#D55E00",
            linewidth=0.95,
            linestyle=(0, (3, 2)),
            zorder=1,
        )
        for ypos, route in zip(route_y, route_order):
            value = activity.loc[route, "max_log_e"]
            if pd.isna(value):
                ax_c.scatter(
                    0.12,
                    ypos,
                    s=27,
                    marker="s",
                    facecolor="white",
                    edgecolor="#8A8A8A",
                    linewidth=0.9,
                    zorder=4,
                )
                ax_c.text(0.34, ypos, "N/A", fontsize=6.8, va="center", color="#666666")
            else:
                ax_c.scatter(
                    value,
                    ypos,
                    s=29,
                    marker="o",
                    facecolor=ROUTE_COLOR[route],
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=4,
                )
                ax_c.text(
                    value + 0.12,
                    ypos,
                    f"{float(value):.2f}",
                    fontsize=6.8,
                    va="center",
                    color="#30343B",
                )
        ax_c.text(
            threshold - 0.05,
            0.97,
            "locked 3.69",
            transform=ax_c.get_xaxis_transform(),
            fontsize=6.8,
            color="#D55E00",
            ha="right",
            va="top",
        )
        ax_c.set_xlim(-0.08, 4.25)
        ax_c.set_xticks([0, 1, 2, 3, 4])
        ax_c.set_xlabel("Maximum actionability\nlog-e")
        ax_c.grid(axis="x", color="#D9D9D9", linewidth=0.48, zorder=0)
        ax_c.tick_params(axis="x", length=2.2, width=0.65, pad=1.5)
        ax_c.tick_params(axis="y", left=False, labelleft=False)
        action_panel_title(ax_c, "c", "Evidence level", x=-0.28)

        categories = ["integrity", "null", "activity", "controlled", "ran", "packet", "separation"]
        gate_matrix = (
            gates.assign(code=gates.status.map({"fail": 0, "na": 1, "pass": 2}))
            .pivot(index="route", columns="category", values="code")
            .loc[route_order, categories]
        )
        cmap = mpl.colors.ListedColormap(["#D55E00", "#D9D9D9", "#2A9D8F"])
        ax_d.pcolormesh(
            np.arange(gate_matrix.shape[1] + 1) - 0.5,
            np.arange(gate_matrix.shape[0] + 1) - 0.5,
            gate_matrix.to_numpy(),
            cmap=cmap,
            vmin=-0.5,
            vmax=2.5,
            shading="flat",
            edgecolors="white",
            linewidth=0.9,
        )
        ax_d.set_xlim(-0.5, gate_matrix.shape[1] - 0.5)
        ax_d.set_ylim(gate_matrix.shape[0] - 0.5, -0.5)
        symbols = {0: "FAIL", 1: "N/A", 2: "PASS"}
        for row_index in range(len(route_order)):
            for column_index in range(len(categories)):
                code = int(gate_matrix.iloc[row_index, column_index])
                ax_d.text(
                    column_index,
                    row_index,
                    symbols[code],
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    weight="semibold",
                    color="white" if code != 1 else "#333333",
                )
        ax_d.set_xticks(
            range(len(categories)),
            ["Integrity", "Null", "Activity", "Controlled", "RAN", "Packet", "Separation"],
            rotation=27,
            ha="right",
        )
        ax_d.set_yticks(
            range(len(route_order)),
            [ROUTE_COMPACT[route] for route in route_order],
        )
        ax_d.tick_params(axis="both", length=0, pad=2.0)
        for spine in ax_d.spines.values():
            spine.set_visible(False)
        action_panel_title(ax_d, "d", "Locked promotion gates: all routes fail", x=-0.16)

        fig.text(
            0.5,
            0.982,
            "Open markers: 95% CI includes zero. All three development routes failed their locked promotion gate.",
            ha="center",
            va="top",
            fontsize=6.8,
            color="#555555",
        )
        stem = OUT / "fig_tnsm_actionability_falsification"
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".svg"))
        fig.savefig(stem.with_suffix(".png"), dpi=600)
        plt.close(fig)
    return stem


def write_actionability_table(effects: pd.DataFrame, diagnostics: pd.DataFrame) -> None:
    matrix = effects.pivot(index="route", columns="task", values="mean_pct")
    diag = diagnostics.set_index("route")
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Post-result synthesis of three separately preregistered actionability development routes. Task entries are mean paired relative regret improvements over pure VoI in percent; positive is favorable. Intervals remain descriptive because each route has five development seeds and failed its locked promotion gate.}",
        r"\label{tab:tnsm-actionability-falsification}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
        r"Route & C-B2 & C-B3 & C-B4 & RAN-T & RAN-U & Packet & Interventions & Max log-e & Gates passed \\", r"\midrule",
    ]
    for route in ROUTES:
        values = [matrix.loc[route, task] for task, _ in TASKS]
        loge = diag.loc[route, "max_log_e"]
        loge_text = "--" if pd.isna(loge) else f"{loge:.2f}"
        lines.append(
            f"{ROUTES[route]['label']} & " + " & ".join(f"{v:+.2f}" for v in values) +
            f" & {int(diag.loc[route, 'intervention_activity']):,} & {loge_text} & {int(diag.loc[route, 'passed_gates'])}/{int(diag.loc[route, 'total_gates'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "table_tnsm_actionability_falsification.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(name: str, stem: Path, inputs: list[Path], extra: dict) -> None:
    manifest = {
        "figure": stem.name,
        "inputs_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in inputs},
        "script_sha256": sha256(Path(__file__)),
        "synthesis_protocol_sha256": sha256(ROOT / "research" / "TNSM_ACTIONABILITY_SYSTEM_SYNTHESIS_PROTOCOL.md"),
        **extra,
    }
    (OUT / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_actionability_source(
    effects: pd.DataFrame,
    diagnostics: pd.DataFrame,
    gates: pd.DataFrame,
    inputs: list[Path],
) -> dict[str, str]:
    SOURCE.mkdir(parents=True, exist_ok=True)
    payloads = {
        "actionability_relative_effects.csv": effects,
        "actionability_diagnostics.csv": diagnostics,
        "actionability_gate_matrix.csv": gates,
    }
    for name, frame in payloads.items():
        frame.to_csv(SOURCE / name, index=False)
    hashes = {name: sha256(SOURCE / name) for name in payloads}
    packet = effects[(effects.route == "inflation") & (effects.task == "Packet")].iloc[0]
    source_manifest = {
        "artifact": "Fig. 6 failed-actionability development source data",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_inputs_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in inputs
        },
        "statistics": {
            "task_effects": (
                "Pure-VoI minus route decision regret, divided seed-wise by Pure-VoI "
                "regret and expressed in percent; mean and two-sided 95% Student-t CI "
                "over five paired development seeds."
            ),
            "uncertainty_status": (
                "ci_includes_zero is true exactly when ci95_low <= 0 <= ci95_high."
            ),
            "diagnostics": "Activity and maximum log-e are descriptive locked-development diagnostics.",
        },
        "rows": {
            "task_effects": int(len(effects)),
            "route_diagnostics": int(len(diagnostics)),
            "gate_cells": int(len(gates)),
        },
        "locked_packet_check": {
            "route": "inflation",
            "task": "Packet",
            "mean_pct": float(packet.mean_pct),
            "ci95_low": float(packet.ci95_low),
            "ci95_high": float(packet.ci95_high),
            "ci_includes_zero": bool(packet.ci_includes_zero),
        },
        "all_routes_promotion_pass": bool(diagnostics.promotion_pass.all()),
        "source_files_sha256": hashes,
        "no_fabrication": "Only existing development runs and gate-decision JSON files are used.",
    }
    source_manifest_path = SOURCE / "actionability_source_manifest.json"
    source_manifest_path.write_text(
        json.dumps(source_manifest, indent=2),
        encoding="utf-8",
    )
    hashes[source_manifest_path.name] = sha256(source_manifest_path)
    return hashes


def render_actionability_artifacts() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    effects, diagnostics, gates, action_paths = load_actionability()
    source_hashes = write_actionability_source(
        effects,
        diagnostics,
        gates,
        action_paths,
    )
    stem = plot_actionability(effects, diagnostics, gates)
    write_actionability_table(effects, diagnostics)

    pdf_path = stem.with_suffix(".pdf")
    svg_path = stem.with_suffix(".svg")
    png_path = stem.with_suffix(".png")
    table_path = OUT / "table_tnsm_actionability_falsification.tex"
    svg_text = svg_path.read_text(encoding="utf-8")
    with Image.open(png_path) as preview:
        png_size = list(preview.size)
        png_dpi = [float(value) for value in preview.info.get("dpi", (0.0, 0.0))]
    packet = effects[(effects.route == "inflation") & (effects.task == "Packet")].iloc[0]
    promotion = {
        row.route: bool(row.promotion_pass)
        for row in diagnostics.itertuples(index=False)
    }
    extra = {
        "paper_figure_number": "Fig. 6",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canvas_inches": {"width": 7.16, "height": 4.80},
        "layout": {
            "a": "task-level forest spanning both rows",
            "b": "response-activity route track",
            "c": "evidence route track sharing panel-b rows",
            "d": "PASS/FAIL/N/A locked promotion matrix",
        },
        "routes": list(ROUTES),
        "task_columns": [task for task, _ in TASKS],
        "paired_development_seeds": 5,
        "statistics": {
            "task_effects": (
                "Paired relative regret effects with two-sided 95% Student-t intervals "
                "over five development seeds."
            ),
            "scope": "Descriptive development evidence; no confirmatory promotion claim.",
        },
        "locked_packet_check": {
            "mean_pct": float(packet.mean_pct),
            "ci95_low": float(packet.ci95_low),
            "ci95_high": float(packet.ci95_high),
            "ci_includes_zero": bool(packet.ci_includes_zero),
            "displayed_in_panel_a": True,
        },
        "promotion_pass_by_route": promotion,
        "all_routes_failed": not any(promotion.values()),
        "source_data_sha256": source_hashes,
        "outputs": {
            project_ref(path): {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in (pdf_path, svg_path, png_path, table_path)
        },
        "render_contract": {
            "minimum_font_points": 6.8,
            "png_pixels": png_size,
            "png_metadata_dpi": png_dpi,
            "svg_editable_text": "<text" in svg_text,
            "svg_contains_raster_image": "<image" in svg_text.lower(),
            "pdf_and_svg_expected_vector": True,
        },
        "evidence_boundary": (
            "Post-result synthesis of separately preregistered failed development routes; "
            "all three remain unpromoted."
        ),
        "no_fabrication": (
            "Every task effect, CI, activity value, evidence value, and gate cell traces "
            "to the locked development inputs."
        ),
    }
    write_manifest(
        "fig_tnsm_actionability_falsification",
        stem,
        action_paths,
        extra,
    )
    return stem


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.0, "axes.labelsize": 7.5,
        "axes.titlesize": 8.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
    })
    # Fig. 9 has a dedicated paired-seed generator. Legacy pilot helpers remain
    # above for provenance, but the default entry point must not overwrite it.
    action_stem = render_actionability_artifacts()
    print(action_stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

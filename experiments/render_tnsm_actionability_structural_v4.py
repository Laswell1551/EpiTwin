# Academic Figure Skill Asset Confirmation (verified against project renderers)
# Fig. 6 forest + audit ledger -> existing EpiTwin renderer/data contract -> visual adapt
# Fig. 7 routing + forest + seed strip + identity ledger -> existing EpiTwin renderer/data contract -> visual adapt
# RULE: every plotted value is deterministically derived from --root; no result is invented.

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats


# Academic Figure Skill Typography Baseline - COPY VERBATIM, place at TOP of script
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

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED = "#B2182B"
GREY = "#999999"
BLACK = "#222222"

# Academic Figure Skill Export Baseline - COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def save_cns_figure(fig: plt.Figure, filename: str) -> None:
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


FIG6_STEM = "fig_tnsm_actionability_falsification"
FIG7_STEM = "fig_tnsm_causal_reachability_confirmatory"
FIG6_SIZE = (7.16, 4.05)
FIG7_SIZE = (7.16, 4.65)
MIN_FONT_PT = 6.8

CHARCOAL = "#30343B"
MID_GREY = "#6F747A"
LIGHT_GREY = "#D8DADD"
PALE_GREY = "#F4F5F6"
TEAL = "#2A9D8F"
PALE_TEAL = "#E6F3F0"
ORANGE = "#D55E00"
PALE_ORANGE = "#FCEBDD"
BLUE = "#4C78A8"
PALE_BLUE = "#EAF1F7"
MAGENTA = "#C05A8A"
PALE_MAGENTA = "#F8EAF1"
RAN_ORANGE = "#E69F00"
PALE_RAN = "#FFF5DD"

ROUTE_ORDER = ("inflation", "dual", "shadow")
ROUTE_SPEC = {
    "inflation": {
        "label": "Variance inflation",
        "compact": "Inflation",
        "directory": "actionable_inflation_dev",
        "target": "actionable",
        "color": ORANGE,
        "pale": PALE_ORANGE,
    },
    "dual": {
        "label": "Dual-evidence gate",
        "compact": "Dual gate",
        "directory": "dual_evidence_dev",
        "target": "dual",
        "color": BLUE,
        "pale": PALE_BLUE,
    },
    "shadow": {
        "label": "Disagreement shadow",
        "compact": "Shadow",
        "directory": "disagreement_actionability_dev",
        "target": "shadow",
        "color": TEAL,
        "pale": PALE_TEAL,
    },
}

FIG6_TASKS = (
    ("C-B2", "Controlled B=2", "Controlled", "o"),
    ("C-B3", "Controlled B=3", "Controlled", "o"),
    ("C-B4", "Controlled B=4", "Controlled", "o"),
    ("RAN-T", "RAN throughput", "RAN", "s"),
    ("RAN-U", "RAN urgency", "RAN", "s"),
    ("Packet", "Packet shift", "Packet", "D"),
)

GATE_COLUMNS = (
    ("integrity", "Int."),
    ("null", "Null"),
    ("activity", "Act."),
    ("controlled", "Ctrl"),
    ("ran", "RAN"),
    ("packet", "Pkt"),
    ("separation", "Sep."),
)

GATE_SOURCE = {
    "inflation": {
        "integrity": "G1_integrity",
        "null": "G2_null_identity",
        "activity": "G6_nontrivial_mechanism",
        "controlled": "G3_controlled_usefulness",
        "ran": "G4_ran_harm_avoidance",
        "packet": "G5_packet_benefit_retention",
        "separation": None,
    },
    "dual": {
        "integrity": "G1_integrity",
        "null": "G2_null_identity",
        "activity": None,
        "controlled": "G3_controlled_usefulness",
        "ran": "G4_ran_harm_avoidance",
        "packet": "G5_packet_benefit_retention",
        "separation": "G6_actionability_separation",
    },
    "shadow": {
        "integrity": "G1_integrity",
        "null": "G2_null_identity",
        "activity": "G3_nontrivial_eligible_clock",
        "controlled": "G4_controlled_usefulness",
        "ran": "G5_ran_harm_avoidance",
        "packet": "G6_packet_benefit_retention",
        "separation": "G7_actionability_separation",
    },
}

FIG7_TASKS = (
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

DOMAIN_STYLE = {
    "controlled": {"label": "Controlled", "color": BLUE, "pale": PALE_BLUE, "marker": "o"},
    "ran": {"label": "RAN replay", "color": RAN_ORANGE, "pale": PALE_RAN, "marker": "s"},
    "packet": {"label": "Packet", "color": MAGENTA, "pale": PALE_MAGENTA, "marker": "D"},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("Cannot summarize an empty array")
    mean = float(np.mean(values))
    if len(values) == 1 or np.allclose(values, values[0]):
        return mean, mean, mean
    radius = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - radius, mean + radius


def panel_title(ax: plt.Axes, letter: str, title: str, x: float = -0.12) -> None:
    ax.text(
        x,
        1.025,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.6,
        weight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.set_title(title, loc="left", fontsize=8.35, weight="semibold", pad=5)


def project_ref(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _read_route_frames(
    root: Path, route: str
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], Path, dict[str, Any]]:
    spec = ROUTE_SPEC[route]
    directory = root / "results" / "reference" / spec["directory"]
    raw: dict[str, pd.DataFrame] = {}
    target: dict[str, pd.DataFrame] = {}
    for domain, expected in (("controlled", 180), ("ran", 60), ("packet", 60)):
        path = directory / f"runs_{domain}.csv"
        frame = pd.read_csv(path)
        if len(frame) != expected:
            raise AssertionError(f"{route}/{domain}: expected {expected} rows, found {len(frame)}")
        raw[domain] = frame
        target_frame = frame[frame.method.eq(spec["target"])].copy()
        if len(target_frame) != (30 if domain == "controlled" else 10):
            raise AssertionError(f"{route}/{domain}: unexpected target row count")
        target[domain] = target_frame
    decision_path = directory / "gate_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    return raw, target, decision_path, decision


def _fig6_task_groups(
    frames: dict[str, pd.DataFrame],
) -> list[tuple[str, pd.DataFrame]]:
    controlled = frames["controlled"]
    ran = frames["ran"]
    packet = frames["packet"]
    groups: list[tuple[str, pd.DataFrame]] = []
    for budget in (2, 3, 4):
        groups.append(
            (
                f"C-B{budget}",
                controlled[
                    controlled.scenario.eq("shift") & controlled.budget.eq(budget)
                ],
            )
        )
    groups.extend(
        [
            ("RAN-T", ran[ran.score_definition.eq("throughput_opportunity")]),
            ("RAN-U", ran[ran.score_definition.eq("service_urgency")]),
            ("Packet", packet[packet.scenario.eq("load_interference_shift")]),
        ]
    )
    return groups


def paired_relative_effect(group: pd.DataFrame, target_method: str) -> np.ndarray:
    pure = group[group.method.eq("voi_only")][["seed", "decision_regret"]].rename(
        columns={"decision_regret": "pure"}
    )
    target = group[group.method.eq(target_method)][["seed", "decision_regret"]].rename(
        columns={"decision_regret": "target"}
    )
    paired = pure.merge(target, on="seed", validate="one_to_one")
    if len(paired) != 5 or paired.seed.nunique() != 5:
        raise AssertionError("Fig. 6 requires five paired development seeds per task")
    if (paired.pure <= 0).any():
        raise AssertionError("Relative effects require positive Pure VoI regret")
    return 100.0 * (paired.pure.to_numpy() - paired.target.to_numpy()) / paired.pure.to_numpy()


def derive_fig6(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    effects: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    inputs: list[Path] = []
    locked_threshold = float(np.log(40.0))

    for route in ROUTE_ORDER:
        spec = ROUTE_SPEC[route]
        raw, target, decision_path, decision = _read_route_frames(root, route)
        inputs.extend(
            [
                root / "results" / "reference" / spec["directory"] / f"runs_{domain}.csv"
                for domain in ("controlled", "ran", "packet")
            ]
        )
        inputs.append(decision_path)

        for task, group in _fig6_task_groups(raw):
            values = paired_relative_effect(group, spec["target"])
            mean, low, high = mean_ci(values)
            task_meta = {key: (label, domain, marker) for key, label, domain, marker in FIG6_TASKS}
            label, domain, marker = task_meta[task]
            effects.append(
                {
                    "route": route,
                    "route_label": spec["label"],
                    "task": task,
                    "task_label": label,
                    "task_domain": domain,
                    "marker": marker,
                    "paired_seeds": 5,
                    "mean_pct": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "ci_includes_zero": bool(low <= 0.0 <= high),
                    "negative_mean": bool(mean < 0.0),
                }
            )

        if route == "inflation":
            domain_counts = {
                domain: int(target[domain]["robust_switches"].sum())
                for domain in ("controlled", "ran", "packet")
            }
            expected_counts = {"controlled": 4616, "ran": 210, "packet": 1415}
            if domain_counts != expected_counts:
                raise AssertionError(
                    f"Inflation activity decomposition changed: {domain_counts}"
                )
            for domain in ("controlled", "ran", "packet"):
                frame = target[domain]
                ledger.append(
                    {
                        "route": route,
                        "route_label": spec["label"],
                        "domain": domain,
                        "measure": "robust switches",
                        "event_count": int(frame.robust_switches.sum()),
                        "audit_count": np.nan,
                        "exposure_count": int(frame.post_alarm_decisions.sum()),
                        "alarm_count": np.nan,
                        "response_count": int(frame.robust_switches.sum()),
                        "denominator_definition": "post_alarm_decisions in the same domain and target route",
                    }
                )
            max_log_e = np.nan
            alarm_count = np.nan
            response_count = int(sum(domain_counts.values()))
        elif route == "dual":
            expected_audits = {"controlled": 6024, "ran": 2968, "packet": 16384}
            observed_audits = {
                domain: int(target[domain].actionability_audits.sum())
                for domain in ("controlled", "ran", "packet")
            }
            if observed_audits != expected_audits:
                raise AssertionError(f"Dual audit counts changed: {observed_audits}")
            for domain in ("controlled", "ran", "packet"):
                frame = target[domain]
                ledger.append(
                    {
                        "route": route,
                        "route_label": spec["label"],
                        "domain": domain,
                        "measure": "actionability audits",
                        "event_count": int(frame.actionability_audits.sum()),
                        "audit_count": int(frame.actionability_audits.sum()),
                        "exposure_count": np.nan,
                        "alarm_count": int(frame.actionability_alarm.sum()),
                        "response_count": int(frame.reserve_slots.sum()),
                        "denominator_definition": "raw actionability_audits; no separate exposure field",
                    }
                )
            max_log_e = float(
                max(frame.actionability_max_log_e.max() for frame in target.values())
            )
            alarm_count = int(sum(frame.actionability_alarm.sum() for frame in target.values()))
            response_count = int(sum(frame.reserve_slots.sum() for frame in target.values()))
        else:
            expected_eligible = {"controlled": 4121, "ran": 1125, "packet": 5341}
            observed_eligible = {
                domain: int(target[domain].eligible_disagreements.sum())
                for domain in ("controlled", "ran", "packet")
            }
            if observed_eligible != expected_eligible:
                raise AssertionError(f"Shadow eligible-audit counts changed: {observed_eligible}")
            for domain in ("controlled", "ran", "packet"):
                frame = target[domain]
                eligible = int(frame.eligible_disagreements.sum())
                skipped = int(frame.skipped_agreements.sum())
                audits = int(frame.actionability_audits.sum())
                if audits != eligible:
                    raise AssertionError("Shadow audits must equal eligible disagreements")
                ledger.append(
                    {
                        "route": route,
                        "route_label": spec["label"],
                        "domain": domain,
                        "measure": "eligible audits",
                        "event_count": eligible,
                        "audit_count": audits,
                        "exposure_count": eligible + skipped,
                        "alarm_count": int(frame.actionability_alarm.sum()),
                        "response_count": int(frame.reserve_slots.sum()),
                        "denominator_definition": "eligible_disagreements + skipped_agreements in the same domain",
                    }
                )
            max_log_e = float(
                max(frame.actionability_max_log_e.max() for frame in target.values())
            )
            alarm_count = int(sum(frame.actionability_alarm.sum() for frame in target.values()))
            response_count = int(sum(frame.reserve_slots.sum() for frame in target.values()))

        if route in {"dual", "shadow"}:
            if alarm_count != 0 or response_count != 0:
                raise AssertionError(f"{route}: expected zero actionability alarms/responses")
            if not max_log_e < locked_threshold:
                raise AssertionError(f"{route}: evidence unexpectedly crossed the locked threshold")

        diagnostics.append(
            {
                "route": route,
                "route_label": spec["label"],
                "max_log_e": max_log_e,
                "locked_log_threshold": locked_threshold,
                "alarm_count": alarm_count,
                "response_count": response_count,
                "promotion_pass": bool(decision["promotion_pass"]),
                "passed_native_gates": int(sum(bool(v["pass"]) for v in decision["gates"].values())),
                "native_gate_count": int(len(decision["gates"])),
            }
        )

        for category, _ in GATE_COLUMNS:
            source_gate = GATE_SOURCE[route][category]
            if source_gate is None:
                status = "na"
            else:
                status = "pass" if decision["gates"][source_gate]["pass"] else "fail"
            gates.append(
                {
                    "route": route,
                    "route_label": spec["label"],
                    "category": category,
                    "status": status,
                    "source_gate": source_gate or "not_applicable",
                    "promotion_pass": bool(decision["promotion_pass"]),
                }
            )

    effects_df = pd.DataFrame(effects)
    ledger_df = pd.DataFrame(ledger)
    diagnostics_df = pd.DataFrame(diagnostics)
    gates_df = pd.DataFrame(gates)
    if len(effects_df) != 18 or not effects_df.paired_seeds.eq(5).all():
        raise AssertionError("Fig. 6 must contain all 18 n=5 task effects")
    if len(ledger_df) != 9:
        raise AssertionError("Fig. 6 audit ledger must contain three domains per route")
    if len(gates_df) != 21:
        raise AssertionError("Fig. 6 must retain all 21 normalized gate cells")
    return effects_df, ledger_df, diagnostics_df, gates_df, inputs


def render_fig6(
    effects: pd.DataFrame,
    ledger: pd.DataFrame,
    diagnostics: pd.DataFrame,
    gates: pd.DataFrame,
    out: Path,
) -> Path:
    fig = plt.figure(figsize=FIG6_SIZE, facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.14, 0.86),
        left=0.125,
        right=0.988,
        bottom=0.145,
        top=0.915,
        wspace=0.15,
    )
    ax = fig.add_subplot(grid[0, 0])
    audit = fig.add_subplot(grid[0, 1])

    positions: dict[tuple[str, str], float] = {}
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    group_spans: dict[str, tuple[float, float, float]] = {}
    cursor = 0.0
    task_order = [row[0] for row in FIG6_TASKS]
    task_labels = {row[0]: row[1] for row in FIG6_TASKS}
    for route_index, route in enumerate(ROUTE_ORDER):
        first = cursor
        for task in task_order:
            positions[(route, task)] = cursor
            tick_positions.append(cursor)
            tick_labels.append(task_labels[task])
            cursor += 1.0
        last = cursor - 1.0
        group_spans[route] = (first, last, 0.5 * (first + last))
        if route_index < len(ROUTE_ORDER) - 1:
            cursor += 1.10

    x_low = float(effects.ci95_low.min())
    x_high = float(effects.ci95_high.max())
    span = x_high - x_low
    ax.set_xlim(x_low - 0.07 * span, x_high + 0.09 * span)
    ax.axvline(0.0, color=CHARCOAL, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.grid(axis="x", color="#E2E4E7", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)

    for route in ROUTE_ORDER:
        first, last, mid = group_spans[route]
        spec = ROUTE_SPEC[route]
        ax.axhspan(first - 0.42, last + 0.42, color=spec["pale"], alpha=0.55, zorder=-2)
        ax.text(
            0.01,
            first - 0.55,
            spec["label"],
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.8,
            weight="semibold",
            color=spec["color"],
            clip_on=False,
        )
        rows = effects[effects.route.eq(route)].set_index("task").loc[task_order]
        for task, row in rows.iterrows():
            y = positions[(route, task)]
            color = spec["color"]
            ax.errorbar(
                row.mean_pct,
                y,
                xerr=[[row.mean_pct - row.ci95_low], [row.ci95_high - row.mean_pct]],
                fmt=row.marker,
                markersize=4.3,
                markerfacecolor="white" if row.ci_includes_zero else color,
                markeredgecolor=color,
                markeredgewidth=0.85,
                ecolor=color,
                elinewidth=0.85,
                capsize=2.0,
                zorder=3,
            )

    ax.set_yticks(tick_positions, tick_labels)
    ax.set_ylim(cursor - 0.1, -1.0)
    ax.tick_params(axis="y", length=0, pad=2.5, labelsize=6.8)
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_xlabel("Pure VoI - route regret (% of Pure VoI; positive favors route)", fontsize=7.3)
    panel_title(ax, "a", "All 18 task effects (n=5 descriptive)", x=-0.18)
    ax.text(
        0.995,
        0.965,
        "open marker: 95% CI crosses zero",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=MID_GREY,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.8),
    )

    audit.set_xlim(0.0, 1.0)
    audit.set_ylim(0.0, 1.0)
    audit.axis("off")
    audit.text(
        -0.08,
        1.025,
        "(b)",
        transform=audit.transAxes,
        fontsize=8.6,
        weight="bold",
        ha="left",
        va="bottom",
    )
    audit.text(
        0.0,
        1.025,
        "Route audit ledger",
        transform=audit.transAxes,
        fontsize=8.35,
        weight="semibold",
        ha="left",
        va="bottom",
    )
    audit.text(
        1.0,
        1.025,
        "A / R = alarm / response",
        transform=audit.transAxes,
        fontsize=6.8,
        color=MID_GREY,
        ha="right",
        va="bottom",
    )

    audit.text(0.02, 0.925, "Route / clock", fontsize=6.8, weight="semibold", va="center")
    audit.text(0.28, 0.925, "Domain counts", fontsize=6.8, weight="semibold", va="center")
    audit.text(0.77, 0.925, "max log-e", fontsize=6.8, weight="semibold", ha="center", va="center")
    audit.text(0.91, 0.925, "A", fontsize=6.8, weight="semibold", ha="center", va="center")
    audit.text(0.992, 0.925, "R", fontsize=6.8, weight="semibold", ha="right", va="center")
    audit.plot([0.0, 1.0], [0.895, 0.895], color=LIGHT_GREY, linewidth=0.65)

    row_y = {"inflation": 0.79, "dual": 0.64, "shadow": 0.49}
    diagnostic_index = diagnostics.set_index("route")
    for index, route in enumerate(ROUTE_ORDER):
        y = row_y[route]
        spec = ROUTE_SPEC[route]
        if index % 2 == 0:
            audit.add_patch(
                patches.Rectangle(
                    (0.0, y - 0.063),
                    1.0,
                    0.126,
                    facecolor=PALE_GREY,
                    edgecolor="none",
                    zorder=-3,
                )
            )
        audit.add_patch(
            patches.Rectangle(
                (0.006, y - 0.053),
                0.012,
                0.106,
                facecolor=spec["color"],
                edgecolor="none",
            )
        )
        audit.text(0.03, y + 0.020, spec["compact"], fontsize=7.0, weight="semibold", va="center")

        route_ledger = ledger[ledger.route.eq(route)].set_index("domain")
        if route == "inflation":
            audit.text(0.03, y - 0.024, "switch / decision", fontsize=6.8, color=MID_GREY, va="center")
            count_lines = "\n".join(
                f"{prefix} {int(route_ledger.loc[domain, 'event_count']):,}/"
                f"{int(route_ledger.loc[domain, 'exposure_count']):,}"
                for prefix, domain in (("C", "controlled"), ("R", "ran"), ("P", "packet"))
            )
        elif route == "dual":
            audit.text(0.03, y - 0.024, "audits (raw)", fontsize=6.8, color=MID_GREY, va="center")
            count_lines = "\n".join(
                f"{prefix} {int(route_ledger.loc[domain, 'audit_count']):,}"
                for prefix, domain in (("C", "controlled"), ("R", "ran"), ("P", "packet"))
            )
        else:
            audit.text(0.03, y - 0.024, "eligible / clock", fontsize=6.8, color=MID_GREY, va="center")
            count_lines = "\n".join(
                f"{prefix} {int(route_ledger.loc[domain, 'audit_count']):,}/"
                f"{int(route_ledger.loc[domain, 'exposure_count']):,}"
                for prefix, domain in (("C", "controlled"), ("R", "ran"), ("P", "packet"))
            )
        audit.text(0.28, y, count_lines, fontsize=6.8, va="center", linespacing=0.92)

        diag = diagnostic_index.loc[route]
        if np.isnan(diag.max_log_e):
            evidence_text = "N/A"
            alarm_text = "--"
        else:
            evidence_text = f"{diag.max_log_e:.2f}\n< {diag.locked_log_threshold:.2f}"
            alarm_text = f"{int(diag.alarm_count)}"
        audit.text(0.77, y, evidence_text, fontsize=6.8, ha="center", va="center", linespacing=1.05)
        audit.text(0.91, y, alarm_text, fontsize=6.8, ha="center", va="center")
        audit.text(
            0.992,
            y,
            f"{int(diag.response_count):,}" if route == "inflation" else f"{int(diag.response_count)}",
            fontsize=6.8,
            ha="right",
            va="center",
        )

    audit.text(
        0.0,
        0.397,
        "Locked gates: all three routes fail",
        fontsize=7.2,
        weight="semibold",
        va="center",
    )
    audit.text(
        1.0,
        0.397,
        "P pass | F fail | -- N/A",
        fontsize=6.8,
        color=MID_GREY,
        ha="right",
        va="center",
    )

    gate_x = np.linspace(0.30, 0.82, len(GATE_COLUMNS))
    for x, (_, label) in zip(gate_x, GATE_COLUMNS):
        audit.text(x, 0.337, label, fontsize=6.8, ha="center", va="center", weight="semibold")
    audit.text(0.992, 0.337, "Final", fontsize=6.8, ha="right", va="center", weight="semibold")

    gate_y = {"inflation": 0.255, "dual": 0.165, "shadow": 0.075}
    gate_index = gates.set_index(["route", "category"])
    status_style = {
        "pass": ("P", PALE_TEAL, TEAL),
        "fail": ("F", PALE_ORANGE, ORANGE),
        "na": ("--", "#EEEEEE", MID_GREY),
    }
    for route in ROUTE_ORDER:
        y = gate_y[route]
        audit.text(
            0.02,
            y,
            ROUTE_SPEC[route]["compact"],
            fontsize=6.8,
            color=ROUTE_SPEC[route]["color"],
            weight="semibold",
            va="center",
        )
        for x, (category, _) in zip(gate_x, GATE_COLUMNS):
            status = gate_index.loc[(route, category), "status"]
            glyph, face, edge = status_style[status]
            audit.add_patch(
                patches.FancyBboxPatch(
                    (x - 0.027, y - 0.027),
                    0.054,
                    0.054,
                    boxstyle="round,pad=0.002,rounding_size=0.008",
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.65,
                )
            )
            audit.text(x, y, glyph, fontsize=6.8, ha="center", va="center", color=edge, weight="bold")
        audit.text(0.992, y, "FAIL", fontsize=6.8, color=ORANGE, weight="semibold", ha="right", va="center")

    fig.text(
        0.5,
        0.018,
        "Development evidence only (n=5 per task). Negative and null results are retained; promotion was not granted.",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=MID_GREY,
    )
    stem = out / FIG6_STEM
    save_exact_bundle(fig, stem)
    plt.close(fig)
    return stem


def load_fig7_runs(root: Path) -> tuple[dict[str, pd.DataFrame], list[Path], Path, dict[str, Any]]:
    directory = root / "results" / "reference" / "causal_reachability_final"
    frames: dict[str, pd.DataFrame] = {}
    paths: list[Path] = []
    for domain in ("controlled", "ran", "packet"):
        path = directory / f"runs_{domain}.csv"
        frames[domain] = pd.read_csv(path)
        paths.append(path)
    decision_path = directory / "final_gate_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    paths.append(decision_path)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        paths.append(manifest_path)
    return frames, paths, decision_path, decision


def select_fig7_cell(
    frame: pd.DataFrame, domain: str, condition: str, budget: int | None
) -> pd.DataFrame:
    if domain == "controlled":
        return frame[frame.scenario.eq(condition) & frame.budget.eq(budget)]
    if domain == "ran":
        return frame[frame.score_definition.eq(condition)]
    return frame[frame.scenario.eq(condition)]


def derive_fig7(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], list[Path]]:
    frames, inputs, _, decision = load_fig7_runs(root)
    seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for domain, condition, budget, task, edges, route in FIG7_TASKS:
        cell = select_fig7_cell(frames[domain], domain, condition, budget)
        pure = cell[cell.method.eq("voi_only")][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "pure_voi"}
        )
        causal = cell[cell.method.eq("causal")][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "epitwin_sr"}
        )
        paired = pure.merge(causal, on="seed", validate="one_to_one")
        if len(paired) != 20 or paired.seed.nunique() != 20:
            raise AssertionError(f"{task}: expected 20 paired seeds")
        if (paired.pure_voi <= 0).any():
            raise AssertionError(f"{task}: relative effect requires positive Pure VoI regret")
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
                    "task": task,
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
        rel_mean, rel_low, rel_high = mean_ci(paired.relative_improvement_pct.to_numpy())
        summary_rows.append(
            {
                "domain": domain,
                "condition": condition,
                "budget": budget,
                "task": task,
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

    seed_df = pd.DataFrame(seed_rows)
    summary_df = pd.DataFrame(summary_rows)
    coprimary_df = seed_df[
        seed_df.task.isin(["Controlled shift B4", "Packet shift"])
    ].copy()
    if len(seed_df) != 200 or len(summary_df) != 10 or len(coprimary_df) != 40:
        raise AssertionError("Fig. 7 source row counts changed")

    gates = decision["gates"]
    total_runs = int(sum(gates["F1_integrity"]["observed_rows"].values()))
    ran_checks = gates["F3_unreachable_abstention"]["ran_identity"]
    identity_rows = [
        {
            "check": "No-alarm = Pure VoI",
            "observed": f"{gates['F2_no_alarm_identity']['checked_runs']} / {gates['F2_no_alarm_identity']['checked_runs']}",
            "pass": bool(gates["F2_no_alarm_identity"]["pass"]),
        },
        {
            "check": "RAN zero-edge = Pure VoI",
            "observed": f"{sum(bool(v) for v in ran_checks.values())} / {len(ran_checks)}",
            "pass": bool(gates["F3_unreachable_abstention"]["pass"]),
        },
        {
            "check": "Reachable = EpiSync-E",
            "observed": "C + P",
            "pass": bool(gates["F5_reachable_implementation_identity"]["pass"]),
        },
        {
            "check": "Witness violations",
            "observed": f"{gates['F7_witness_consistency']['violations']} / {total_runs:,}",
            "pass": bool(gates["F7_witness_consistency"]["pass"]),
        },
        {
            "check": "Promotion gates",
            "observed": f"{sum(bool(v['pass']) for v in gates.values())} / {len(gates)}",
            "pass": bool(decision["final_promotion_pass"]),
        },
    ]
    identity_df = pd.DataFrame(identity_rows)
    if len(identity_df) != 5 or not identity_df["pass"].all():
        raise AssertionError("Fig. 7 identity/witness ledger changed")
    return seed_df, summary_df, coprimary_df, identity_df, decision, inputs


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    face: str,
    edge: str,
    fontsize: float = 7.0,
) -> None:
    x, y = xy
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            transform=ax.transAxes,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.75,
        )
    )
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        weight="semibold",
    )


def draw_fig7_route_band(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.04, "(a)", fontsize=8.6, weight="bold", va="bottom")
    ax.text(
        0.045,
        1.04,
        "Structural eligibility precedes response",
        fontsize=8.35,
        weight="semibold",
        va="bottom",
    )
    add_box(ax, (0.02, 0.40), 0.15, 0.36, "Mismatch alarm", PALE_GREY, CHARCOAL)
    add_box(ax, (0.235, 0.34), 0.27, 0.48, "Declared path?\nT -> B -> A -> S' -> L", PALE_BLUE, BLUE, 7.2)
    add_box(ax, (0.585, 0.47), 0.17, 0.28, "Reachable\nuse EpiSync-E", PALE_MAGENTA, MAGENTA)
    add_box(
        ax,
        (0.805, 0.47),
        0.17,
        0.28,
        "No declared path\nretain Pure VoI",
        PALE_RAN,
        RAN_ORANGE,
    )
    arrow = dict(arrowstyle="-|>", color=CHARCOAL, linewidth=0.8, mutation_scale=8)
    ax.annotate("", xy=(0.235, 0.58), xytext=(0.17, 0.58), xycoords=ax.transAxes, arrowprops=arrow)
    ax.annotate("", xy=(0.585, 0.61), xytext=(0.505, 0.61), xycoords=ax.transAxes, arrowprops=arrow)
    ax.plot(
        [0.44, 0.44, 0.89],
        [0.34, 0.27, 0.27],
        transform=ax.transAxes,
        color=CHARCOAL,
        linewidth=0.8,
    )
    ax.annotate("", xy=(0.89, 0.47), xytext=(0.89, 0.27), xycoords=ax.transAxes, arrowprops=arrow)
    ax.text(0.55, 0.68, "yes", fontsize=6.8, color=MAGENTA, ha="center")
    ax.text(0.64, 0.22, "no", fontsize=6.8, color=RAN_ORANGE, ha="center")

    chips = (
        (0.02, "Controlled: 2 edges", BLUE, PALE_BLUE),
        (0.19, "Packet: 1 edge", MAGENTA, PALE_MAGENTA),
        (0.34, "RAN replay: 0 edges", RAN_ORANGE, PALE_RAN),
    )
    for x, text, edge, face in chips:
        ax.text(
            x,
            0.11,
            text,
            fontsize=6.8,
            color=edge,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=face, edgecolor=edge, linewidth=0.55),
        )
    ax.text(
        0.985,
        0.11,
        "Declared-path eligibility only; reachability does not certify benefit.",
        fontsize=6.8,
        style="italic",
        color=MID_GREY,
        ha="right",
        va="center",
    )


def draw_fig7_forest(ax: plt.Axes, summary: pd.DataFrame) -> None:
    order = [row[3] for row in FIG7_TASKS]
    rows = summary.set_index("task").loc[order]
    y = np.arange(len(rows), dtype=float)
    spans = {
        "controlled": (-0.45, 5.45),
        "ran": (5.55, 7.45),
        "packet": (7.55, 9.45),
    }
    for domain, (low, high) in spans.items():
        ax.axhspan(low, high, color=DOMAIN_STYLE[domain]["pale"], alpha=0.70, zorder=-3)
    ax.axvline(0.0, color=CHARCOAL, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.grid(axis="x", color="#E2E4E7", linewidth=0.45)
    ax.set_axisbelow(True)
    for yi, row in zip(y, rows.itertuples()):
        style = DOMAIN_STYLE[row.domain]
        ax.errorbar(
            row.relative_improvement_pct,
            yi,
            xerr=[
                [row.relative_improvement_pct - row.relative_ci95_low],
                [row.relative_ci95_high - row.relative_improvement_pct],
            ],
            fmt=style["marker"],
            markersize=4.5,
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            ecolor=style["color"],
            elinewidth=0.9,
            capsize=2.0,
            zorder=3,
        )
    ax.set_yticks(y, order)
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_xlim(-1.5, max(28.5, float(rows.relative_ci95_high.max()) + 1.2))
    ax.tick_params(axis="y", length=0, labelsize=6.8, pad=3)
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_xlabel("Pure VoI - EpiTwin-SR (% of Pure VoI; positive favors EpiTwin-SR)", fontsize=7.3)
    panel_title(ax, "b", "Paired relative effect across ten tasks", x=-0.18)
    handles = [
        Line2D(
            [],
            [],
            marker=DOMAIN_STYLE[d]["marker"],
            color=DOMAIN_STYLE[d]["color"],
            linestyle="none",
            markersize=4.5,
            label=DOMAIN_STYLE[d]["label"],
        )
        for d in ("controlled", "ran", "packet")
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=3,
        fontsize=6.8,
        handletextpad=0.25,
        columnspacing=0.75,
        borderaxespad=0.1,
    )


def draw_fig7_seed_strip(
    ax: plt.Axes, coprimary: pd.DataFrame, decision: dict[str, Any]
) -> None:
    task_order = ["Controlled shift B4", "Packet shift"]
    y_base = {"Controlled shift B4": 0.0, "Packet shift": 1.0}
    colors = {"Controlled shift B4": BLUE, "Packet shift": MAGENTA}
    for task in task_order:
        group = coprimary[coprimary.task.eq(task)].sort_values("seed")
        jitter = np.linspace(-0.17, 0.17, len(group))
        base = y_base[task]
        ax.scatter(
            group.relative_improvement_pct,
            base + jitter,
            s=12,
            facecolor="white",
            edgecolor=colors[task],
            linewidth=0.65,
            alpha=0.85,
            zorder=2,
        )
        mean, low, high = mean_ci(group.relative_improvement_pct.to_numpy())
        ax.errorbar(
            mean,
            base,
            xerr=[[mean - low], [high - mean]],
            fmt="D",
            markersize=4.3,
            markerfacecolor=colors[task],
            markeredgecolor="white",
            markeredgewidth=0.45,
            ecolor=colors[task],
            elinewidth=1.1,
            capsize=2.2,
            zorder=4,
        )
        ax.text(
            min(mean + 1.3, 37.0),
            base - 0.23,
            f"mean {mean:.2f}%",
            fontsize=6.8,
            color=colors[task],
            ha="left",
            va="center",
        )
    tests = decision["gates"]["F4_co_primary_efficacy"]["tests"]
    p_control = tests["controlled_shift_b4"]["p_holm"]
    p_packet = tests["packet_shift"]["p_holm"]
    ax.text(41.5, 0.28, f"Holm p={p_control:.2e}", fontsize=6.8, ha="right", color=MID_GREY)
    ax.text(41.5, 1.28, f"Holm p={p_packet:.2e}", fontsize=6.8, ha="right", color=MID_GREY)
    ax.axvline(0.0, color=CHARCOAL, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.grid(axis="x", color="#E2E4E7", linewidth=0.45)
    ax.set_xlim(-1.5, 42.5)
    ax.set_ylim(1.42, -0.42)
    ax.set_yticks([0, 1], ["Controlled shift B4", "Packet shift"])
    ax.tick_params(axis="y", length=0, labelsize=6.8, pad=2)
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_xlabel("Paired relative regret reduction (%) ↑", fontsize=7.2)
    panel_title(ax, "c", "Locked co-primary seed effects", x=-0.20)


def draw_fig7_identity(ax: plt.Axes, identity: pd.DataFrame) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        -0.04,
        1.025,
        "(d)",
        transform=ax.transAxes,
        fontsize=8.6,
        weight="bold",
        ha="left",
        va="bottom",
    )
    ax.text(
        0.06,
        1.025,
        "Identity and witness ledger",
        transform=ax.transAxes,
        fontsize=8.35,
        weight="semibold",
        ha="left",
        va="bottom",
    )
    ax.text(0.02, 0.92, "Locked bitwise and structural checks", fontsize=6.8, color=MID_GREY, va="center")
    ys = np.linspace(0.77, 0.12, len(identity))
    for index, (y, (_, row)) in enumerate(zip(ys, identity.iterrows())):
        ax.add_patch(
            patches.Rectangle(
                (0.01, y - 0.057),
                0.98,
                0.114,
                facecolor=PALE_GREY if index % 2 == 0 else "white",
                edgecolor="none",
            )
        )
        passed = bool(row["pass"])
        ax.scatter(0.055, y, s=18, color=TEAL if passed else ORANGE, zorder=3)
        ax.text(0.095, y, row["check"], fontsize=6.8, va="center")
        ax.text(0.975, y, row["observed"], fontsize=6.8, weight="semibold", ha="right", va="center")


def render_fig7(
    summary: pd.DataFrame,
    coprimary: pd.DataFrame,
    identity: pd.DataFrame,
    decision: dict[str, Any],
    out: Path,
) -> Path:
    fig = plt.figure(figsize=FIG7_SIZE, facecolor="white")
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=(0.19, 0.81),
        left=0.13,
        right=0.988,
        bottom=0.115,
        top=0.955,
        hspace=0.24,
    )
    ax_route = fig.add_subplot(outer[0])
    lower = outer[1].subgridspec(1, 2, width_ratios=(0.63, 0.37), wspace=0.22)
    ax_forest = fig.add_subplot(lower[0])
    right = lower[1].subgridspec(2, 1, height_ratios=(0.47, 0.53), hspace=0.48)
    ax_seed = fig.add_subplot(right[0])
    ax_identity = fig.add_subplot(right[1])

    draw_fig7_route_band(ax_route)
    draw_fig7_forest(ax_forest, summary)
    draw_fig7_seed_strip(ax_seed, coprimary, decision)
    draw_fig7_identity(ax_identity, identity)

    stem = out / FIG7_STEM
    save_exact_bundle(fig, stem)
    plt.close(fig)
    return stem


def save_exact_bundle(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches=None)
        fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches=None)
        fig.savefig(stem.with_suffix(".png"), facecolor="white", bbox_inches=None, dpi=600)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.12g")


def output_record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def write_manifests(
    root: Path,
    out: Path,
    script_path: Path,
    fig6_inputs: list[Path],
    fig7_inputs: list[Path],
    source_paths: dict[str, list[Path]],
) -> None:
    fig6_outputs = [out / f"{FIG6_STEM}.{suffix}" for suffix in ("pdf", "svg", "png")]
    fig7_outputs = [out / f"{FIG7_STEM}.{suffix}" for suffix in ("pdf", "svg", "png")]
    fig6_manifest = {
        "figure": FIG6_STEM,
        "renderer": script_path.name,
        "canvas_inches": {"width": FIG6_SIZE[0], "height": FIG6_SIZE[1]},
        "layout": "all-18-effect forest + combined route/gate audit ledger",
        "minimum_font_points": MIN_FONT_PT,
        "statistics": "Paired relative regret mean and two-sided Student-t 95% CI; n=5 descriptive development seeds per task.",
        "required_counts": {
            "task_effect_rows": 18,
            "gate_cells": 21,
            "inflation_switches": {"controlled": 4616, "ran": 210, "packet": 1415},
            "dual_actionability_alarms": 0,
            "dual_responses": 0,
            "shadow_actionability_alarms": 0,
            "shadow_responses": 0,
        },
        "denominator_contract": {
            "inflation": "switches/post_alarm_decisions, within the same domain and target route",
            "dual": "raw actionability_audits; no separate exposure field is invented",
            "shadow": "eligible_disagreements/(eligible_disagreements+skipped_agreements), within the same domain",
        },
        "evidence_boundary": "All three routes failed promotion; n=5 intervals are descriptive.",
        "inputs": {project_ref(root, path): sha256(path) for path in fig6_inputs},
        "derived_source": {path.name: output_record(path) for path in source_paths["fig6"]},
        "outputs": {path.name: output_record(path) for path in fig6_outputs},
        "script_sha256": sha256(script_path),
        "no_fabrication": "All effects, intervals, counts, evidence ceilings, alarms, responses, and gate cells are derived from hashed raw runs/gate JSON.",
    }
    fig7_manifest = {
        "figure": FIG7_STEM,
        "renderer": script_path.name,
        "canvas_inches": {"width": FIG7_SIZE[0], "height": FIG7_SIZE[1]},
        "layout": "top structural route band; ten-task hero forest; shared-axis co-primary seed strip; identity/witness ledger",
        "minimum_font_points": MIN_FONT_PT,
        "paired_seeds_per_task": 20,
        "task_cells": 10,
        "co_primary_seed_rows": 40,
        "effect_estimand": "100*(Pure VoI seed regret - EpiTwin-SR seed regret)/Pure VoI seed regret",
        "evidence_boundary": "Structural reachability is a necessary gate on retained tasks, not a sufficient benefit certificate.",
        "inputs": {project_ref(root, path): sha256(path) for path in fig7_inputs},
        "derived_source": {path.name: output_record(path) for path in source_paths["fig7"]},
        "outputs": {path.name: output_record(path) for path in fig7_outputs},
        "script_sha256": sha256(script_path),
        "no_fabrication": "All task effects, seed points, identity counts, witness counts, and promotion status are derived from hashed raw runs/final gate JSON.",
    }
    (out / f"{FIG6_STEM}_manifest.json").write_text(
        json.dumps(fig6_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / f"{FIG7_STEM}_manifest.json").write_text(
        json.dumps(fig7_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render compact, publication-grade EpiTwin Fig. 6 and Fig. 7."
    )
    parser.add_argument("--root", type=Path, required=True, help="Read-only EpiTwin project root")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if not (root / "results" / "reference").is_dir():
        raise FileNotFoundError(f"Invalid project root: {root}")
    if root == out or root in out.parents:
        raise ValueError("--out must be outside --root; the project tree is read-only")
    out.mkdir(parents=True, exist_ok=True)
    source_dir = out / "source_data"

    effects6, ledger6, diagnostics6, gates6, inputs6 = derive_fig6(root)
    seed7, summary7, coprimary7, identity7, decision7, inputs7 = derive_fig7(root)

    fig6_source = [
        source_dir / "fig6_task_effects.csv",
        source_dir / "fig6_domain_audit_ledger.csv",
        source_dir / "fig6_route_diagnostics.csv",
        source_dir / "fig6_gate_cells.csv",
    ]
    fig7_source = [
        source_dir / "fig7_paired_seed_effects.csv",
        source_dir / "fig7_task_summary.csv",
        source_dir / "fig7_coprimary_relative_seed_effects.csv",
        source_dir / "fig7_identity_witness.csv",
    ]
    for frame, path in zip(
        (effects6, ledger6, diagnostics6, gates6),
        fig6_source,
    ):
        write_csv(frame, path)
    for frame, path in zip(
        (seed7, summary7, coprimary7, identity7),
        fig7_source,
    ):
        write_csv(frame, path)

    render_fig6(effects6, ledger6, diagnostics6, gates6, out)
    render_fig7(summary7, coprimary7, identity7, decision7, out)
    write_manifests(
        root,
        out,
        Path(__file__).resolve(),
        inputs6,
        inputs7,
        {"fig6": fig6_source, "fig7": fig7_source},
    )

    print(f"Rendered {FIG6_STEM} at {FIG6_SIZE[0]:.2f} x {FIG6_SIZE[1]:.2f} in")
    print(f"Rendered {FIG7_STEM} at {FIG7_SIZE[0]:.2f} x {FIG7_SIZE[1]:.2f} in")
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

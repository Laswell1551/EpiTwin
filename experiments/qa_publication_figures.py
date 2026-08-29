"""Mechanical QA for the publication-figure bundle."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "manuscript" / "figures"
QA = ROOT / "visual-composer" / "qa-grayscale"
STEMS = (
    "fig_architecture",
    "fig_closed_loop_tradeoff",
    "fig_recent_objectives",
    "fig_feature_evidence",
    "fig_extended_evidence",
    "fig_ran_trace_replay",
    "fig_trace_packet_emulator",
    "fig_feature_effect_compact",
    "fig_ran_trace_replay_compact",
    "fig_reviewer_assumption_stress",
)


def main() -> None:
    QA.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in STEMS:
        png = FIG / f"{stem}.png"
        pdf = FIG / f"{stem}.pdf"
        svg = FIG / f"{stem}.svg"
        missing = [
            suffix
            for suffix, path in (("png", png), ("pdf", pdf), ("svg", svg))
            if not path.exists()
        ]
        if missing:
            rows.append({"figure": stem, "status": "missing", "files": missing})
            continue
        image = Image.open(png).convert("RGB")
        gray = image.convert("L")
        gray.save(QA / f"{stem}_gray.png")
        font_output = subprocess.run(
            ["pdffonts", str(pdf)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        svg_text = svg.read_text(encoding="utf-8")
        rows.append(
            {
                "figure": stem,
                "status": "pass",
                "width_px": image.width,
                "height_px": image.height,
                "has_type3_font": "Type 3" in font_output,
                "svg_has_editable_text": "<text" in svg_text,
                "grayscale_dynamic_range": int(gray.getextrema()[1] - gray.getextrema()[0]),
            }
        )
    report = {
        "checks": rows,
        "all_pass": all(
            row.get("status") == "pass"
            and not row.get("has_type3_font", True)
            and row.get("svg_has_editable_text", False)
            and row.get("grayscale_dynamic_range", 0) >= 180
            for row in rows
        ),
        "manual_checks_required": [
            "panel labels do not collide with axes",
            "markers and line styles remain distinguishable in grayscale",
            "captions preserve negative and inconclusive effects",
        ],
    }
    (ROOT / "visual-composer" / "qa-report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mechanical QA for the nine-figure EpiTwin TNSM suite."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "tnsm_extension"

FIGURES = [
    (1, ROOT / "figures" / "fig_architecture", 7.16, 3.35),
    (2, OUT / "fig_tnsm_management_baselines", 7.16, 5.45),
    (3, OUT / "fig_tnsm_objective_baselines", 7.16, 5.02),
    (4, OUT / "fig_tnsm_variable_overhead", 7.16, 4.90),
    (5, OUT / "fig_tnsm_slice_service_atlas", 7.16, 7.20),
    (6, OUT / "fig_tnsm_actionability_falsification", 7.16, 4.80),
    (7, OUT / "fig_tnsm_causal_reachability_confirmatory", 7.16, 5.25),
    (8, OUT / "fig_tnsm_robustness_scaling", 7.16, 6.10),
    (9, OUT / "fig_tnsm_5glena_system_atlas", 7.16, 4.65),
]


def command_output(args: list[str]) -> str:
    proc = subprocess.run(args, check=True, text=True, capture_output=True, encoding="utf-8", errors="replace")
    return proc.stdout


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pdf_qa(path: Path, expected_w: float, expected_h: float) -> dict:
    info = command_output(["pdfinfo", str(path)])
    match = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info)
    if not match:
        raise AssertionError(f"Cannot parse PDF page size: {path}")
    width_pt, height_pt = map(float, match.groups())
    width_in, height_in = width_pt / 72.0, height_pt / 72.0

    font_text = command_output(["pdffonts", str(path)])
    font_rows = [line for line in font_text.splitlines()[2:] if line.strip()]
    unembedded = []
    for line in font_rows:
        flags = re.search(r"\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$", line)
        if flags and flags.group(1) != "yes":
            unembedded.append(line.strip())

    image_text = command_output(["pdfimages", "-list", str(path)])
    raster_rows = [line for line in image_text.splitlines() if re.match(r"\s*\d+\s+\d+\s+", line)]

    return {
        "width_inches": width_in,
        "height_inches": height_in,
        "size_matches": abs(width_in - expected_w) <= 0.015 and abs(height_in - expected_h) <= 0.015,
        "font_rows": len(font_rows),
        "unembedded_fonts": unembedded,
        "raster_objects": len(raster_rows),
        "sha256": sha256(path),
    }


def svg_qa(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    text_nodes = len(re.findall(r"<(?:svg:)?text\b", text))
    image_nodes = len(re.findall(r"<(?:svg:)?image\b", text))
    sizes = [float(value) for value in re.findall(r"font-size:\s*([0-9]+(?:\.[0-9]+)?)px", text)]
    sizes += [float(value) for value in re.findall(r"font:\s*[^;]*?([0-9]+(?:\.[0-9]+)?)px", text)]
    return {
        "editable_text_nodes": text_nodes,
        "raster_image_nodes": image_nodes,
        "minimum_declared_font_px": min(sizes) if sizes else None,
        "sha256": sha256(path),
    }


def png_qa(path: Path, expected_w: float, expected_h: float) -> dict:
    with Image.open(path) as image:
        width, height = image.size
        dpi = image.info.get("dpi", (None, None))
        rgb = image.convert("RGB")
        white = Image.new("RGB", rgb.size, "white")
        diff = ImageChops.difference(rgb, white)
        bbox = diff.getbbox()
    if bbox is None:
        margins = None
        min_margin = None
    else:
        left, top, right, bottom = bbox
        margins = [left, top, width - right, height - bottom]
        min_margin = min(margins)
    expected_px = [round(expected_w * 600), round(expected_h * 600)]
    dpi_ok = all(value is not None and abs(value - 600) <= 1.0 for value in dpi)
    return {
        "pixels": [width, height],
        "expected_600dpi_pixels": expected_px,
        "pixel_size_matches": abs(width - expected_px[0]) <= 2 and abs(height - expected_px[1]) <= 2,
        "dpi": list(dpi),
        "dpi_matches": dpi_ok,
        "nonwhite_bbox_margins_px": margins,
        "minimum_nonwhite_margin_px": min_margin,
        "edge_clearance_pass": min_margin is not None and min_margin >= 4,
        "sha256": sha256(path),
    }


def main() -> int:
    report = {
        "suite": "EpiTwin TNSM nine-figure suite",
        "contracts": {
            "authoritative_formats": ["PDF", "SVG"],
            "preview": "600 dpi PNG",
            "minimum_text_points": 6.8,
            "no_raster_in_vector_outputs": True,
        },
        "figures": [],
        "errors": [],
    }
    for number, stem, width, height in FIGURES:
        item = {
            "figure": number,
            "stem": str(stem.relative_to(ROOT)).replace("\\", "/"),
            "expected_inches": [width, height],
        }
        try:
            for suffix in (".pdf", ".svg", ".png"):
                path = stem.with_suffix(suffix)
                if not path.is_file():
                    raise FileNotFoundError(path)
            item["pdf"] = pdf_qa(stem.with_suffix(".pdf"), width, height)
            item["svg"] = svg_qa(stem.with_suffix(".svg"))
            item["png"] = png_qa(stem.with_suffix(".png"), width, height)
            item["pass"] = all(
                [
                    item["pdf"]["size_matches"],
                    not item["pdf"]["unembedded_fonts"],
                    item["pdf"]["raster_objects"] == 0,
                    item["svg"]["editable_text_nodes"] > 0,
                    item["svg"]["raster_image_nodes"] == 0,
                    item["svg"]["minimum_declared_font_px"] is not None,
                    item["svg"]["minimum_declared_font_px"] >= 6.79,
                    item["png"]["pixel_size_matches"],
                    item["png"]["dpi_matches"],
                    item["png"]["edge_clearance_pass"],
                ]
            )
            if not item["pass"]:
                report["errors"].append(f"Figure {number} failed one or more mechanical checks")
        except Exception as exc:  # explicit ledger entry is more useful than early exit
            item["pass"] = False
            item["error"] = f"{type(exc).__name__}: {exc}"
            report["errors"].append(f"Figure {number}: {item['error']}")
        report["figures"].append(item)

    report["status"] = "pass" if not report["errors"] else "fail"
    target = ROOT / "visual-composer" / "tnsm_figures_qa.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "errors": report["errors"], "report": str(target)}, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
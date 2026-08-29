"""Mechanical QA for the nine EpiTwin/TNSM main-text figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


EXPECTED = {
    "fig_architecture": (7.16, 3.35, "figures"),
    "fig_tnsm_management_baselines": (7.16, 3.15, "figures/tnsm_extension"),
    "fig_tnsm_objective_baselines": (7.16, 3.15, "figures/tnsm_extension"),
    "fig_tnsm_variable_overhead": (7.16, 4.05, "figures/tnsm_extension"),
    "fig_tnsm_slice_service_atlas": (7.16, 4.55, "figures/tnsm_extension"),
    "fig_tnsm_actionability_falsification": (
        7.16,
        3.70,
        "figures/tnsm_extension",
    ),
    "fig_tnsm_causal_reachability_confirmatory": (
        7.16,
        4.05,
        "figures/tnsm_extension",
    ),
    "fig_tnsm_robustness_scaling": (7.16, 4.05, "figures/tnsm_extension"),
    "fig_tnsm_5glena_system_atlas": (7.16, 4.15, "figures/tnsm_extension"),
}


def run(*args: str) -> str:
    result = subprocess.run(
        args,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",

        errors="replace",
    )
    return result.stdout


def portable_path(path: Path) -> str:
    """Serialize a useful path without recording a developer home."""

    resolved = path.resolve()
    working = Path.cwd().resolve()
    try:
        return resolved.relative_to(working).as_posix()
    except ValueError:
        return resolved.name


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pdf_size(pdf: Path) -> tuple[float, float]:
    info = run("pdfinfo", str(pdf))
    match = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info)
    if not match:
        raise RuntimeError(f"Cannot parse page size: {pdf}")
    return float(match.group(1)), float(match.group(2))


def pdf_font_audit(pdf: Path) -> dict:
    lines = run("pdffonts", str(pdf)).splitlines()[2:]
    data = [line for line in lines if line.strip()]
    not_embedded: list[str] = []
    for line in data:
        fields = line.split()
        if len(fields) < 7 or fields[-5] != "yes":
            not_embedded.append(line)
    return {"font_rows": len(data), "not_embedded": not_embedded}


def pdf_raster_count(pdf: Path) -> int:
    lines = run("pdfimages", "-list", str(pdf)).splitlines()[2:]
    return len([line for line in lines if line.strip()])


def pdf_bbox_audit(pdf: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="epitwin_bbox_") as tmp:
        html = Path(tmp) / "bbox.html"
        run("pdftotext", "-bbox", str(pdf), str(html))
        text = html.read_text(encoding="utf-8", errors="replace")
    page = re.search(r'<page width="([0-9.]+)" height="([0-9.]+)">', text)
    if not page:
        raise RuntimeError(f"Cannot parse bbox page: {pdf}")
    width, height = float(page.group(1)), float(page.group(2))
    words = [
        tuple(map(float, values))
        for values in re.findall(
            r'<word xMin="([^"]+)" yMin="([^"]+)" xMax="([^"]+)" yMax="([^"]+)">',
            text,
        )
    ]
    tolerance = 0.25
    outside = [
        box
        for box in words
        if box[0] < -tolerance
        or box[1] < -tolerance
        or box[2] > width + tolerance
        or box[3] > height + tolerance
    ]
    return {"words": len(words), "outside_count": len(outside), "outside": outside[:10]}


def svg_audit(svg: Path) -> dict:
    text = svg.read_text(encoding="utf-8", errors="strict")
    sizes = [
        float(value)
        for value in re.findall(
            r"(?:font:\s*(?:[0-9]+\s+)?|font-size:\s*)([0-9.]+)px", text
        )
    ]
    return {
        "text_nodes": len(re.findall(r"<text\b", text)),
        "image_nodes": len(re.findall(r"<image\b", text)),
        "min_font_px": min(sizes) if sizes else None,
        "max_font_px": max(sizes) if sizes else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    records: list[dict] = []
    failures: list[str] = []

    for stem, (width_in, height_in, folder) in EXPECTED.items():
        base = root / folder / stem
        pdf, svg, png = (base.with_suffix(ext) for ext in (".pdf", ".svg", ".png"))
        missing = [str(path) for path in (pdf, svg, png) if not path.exists()]
        if missing:
            failures.append(f"{stem}: missing {missing}")
            continue
        width_pt, height_pt = pdf_size(pdf)
        expected_width_pt, expected_height_pt = width_in * 72, height_in * 72
        size_pass = (
            abs(width_pt - expected_width_pt) <= 0.2
            and abs(height_pt - expected_height_pt) <= 0.2
        )
        fonts = pdf_font_audit(pdf)
        raster_count = pdf_raster_count(pdf)
        bbox = pdf_bbox_audit(pdf)
        svg_info = svg_audit(svg)
        with Image.open(png) as image:
            png_size = list(image.size)
            png_dpi = list(image.info.get("dpi", (0, 0)))
        expected_png = [round(width_in * 600), round(height_in * 600)]
        png_size_pass = all(abs(a - b) <= 1 for a, b in zip(png_size, expected_png))
        min_font = svg_info["min_font_px"]
        record = {
            "stem": stem,
            "expected_inches": [width_in, height_in],
            "pdf_points": [width_pt, height_pt],
            "size_pass": size_pass,
            "fonts": fonts,
            "pdf_raster_count": raster_count,
            "bbox": bbox,
            "svg": svg_info,
            "png_pixels": png_size,
            "expected_png_pixels_600dpi": expected_png,
            "png_size_pass": png_size_pass,
            "png_reported_dpi": png_dpi,
            "sha256": {ext: sha256(base.with_suffix(ext)) for ext in (".pdf", ".svg", ".png")},
        }
        records.append(record)
        checks = {
            "size": size_pass,
            "embedded_fonts": not fonts["not_embedded"],
            "pdf_vector": raster_count == 0,
            "bbox": bbox["outside_count"] == 0,
            "svg_vector": svg_info["image_nodes"] == 0,
            "editable_text": svg_info["text_nodes"] > 0,
            "min_font": min_font is not None and min_font >= 7.2 - 1e-9,
            "png_600dpi_size": png_size_pass,
        }
        for name, passed in checks.items():
            if not passed:
                failures.append(f"{stem}: {name} failed")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": portable_path(root),
        "figures_expected": len(EXPECTED),
        "figures_checked": len(records),
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{report['status']}: {len(records)}/{len(EXPECTED)} figures checked")
    print(args.output.resolve())
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

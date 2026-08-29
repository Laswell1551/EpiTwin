"""Regenerate and mechanically audit the nine main-paper figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=ROOT / "artifacts" / "generated" / "paper_figures",
        help="artifact root; figures/ and QA JSON are created underneath",
    )
    parser.add_argument(
        "--skip-qa",
        action="store_true",
        help="render without Poppler-based PDF/SVG/PNG checks",
    )
    return parser.parse_args()


def execute(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    args = parse_args()
    out_root = args.out_root.resolve()
    figure_dir = out_root / "figures"
    extension_dir = figure_dir / "tnsm_extension"
    figure_dir.mkdir(parents=True, exist_ok=True)
    extension_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    execute(
        [
            py,
            "experiments/make_world_model_architecture.py",
            "--out",
            str(figure_dir),
        ]
    )
    execute(
        [
            py,
            "experiments/render_tnsm_fig23_transactions_v5.py",
            "--root",
            str(ROOT),
            "--out",
            str(extension_dir),
        ]
    )
    execute(
        [
            py,
            "experiments/render_tnsm_transactions_v5.py",
            "--root",
            str(ROOT),
            "--out",
            str(extension_dir),
        ]
    )
    if not args.skip_qa:
        execute(
            [
                py,
                "experiments/qa_tnsm_figures_v5.py",
                "--root",
                str(out_root),
                "--output",
                str(out_root / "figure-qa.json"),
            ]
        )
    print(f"Figures written to {figure_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

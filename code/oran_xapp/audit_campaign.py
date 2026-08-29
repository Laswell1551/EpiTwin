"""Check O-RAN per-run evidence eligibility, paired seeds, and E2-byte fairness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def audit_manifest(manifest: dict[str, Any], base: Path) -> dict[str, Any]:
    errors: list[str] = []
    tolerance = float(manifest.get("byte_tolerance", 0.02))
    required_seeds = int(manifest.get("required_paired_seeds", 20))
    required_methods = tuple(manifest["required_methods"])
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entry in manifest["runs"]:
        key = (
            entry["scenario"],
            int(entry["budget"]),
            entry["method"],
            int(entry["seed"]),
        )
        if key in seen:
            errors.append(f"duplicate run key {key}")
        seen.add(key)
        report_path = base / entry["qa_report"]
        if not report_path.exists():
            errors.append(f"missing QA report {report_path}")
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report.get("paper_evidence_eligible", False):
            errors.append(f"ineligible run {key}")
        rows.append(
            {
                "scenario": entry["scenario"],
                "budget": int(entry["budget"]),
                "method": entry["method"],
                "seed": int(entry["seed"]),
                "total_e2_bytes": int(report.get("total_e2_bytes", 0)),
            }
        )

    seed_cells: dict[tuple[str, int, str], set[int]] = {}
    byte_groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        seed_cells.setdefault(
            (row["scenario"], row["budget"], row["method"]), set()
        ).add(row["seed"])
        byte_groups.setdefault(
            (row["scenario"], row["budget"], row["seed"]), []
        ).append(row)

    for scenario in {row["scenario"] for row in rows}:
        for budget in {row["budget"] for row in rows if row["scenario"] == scenario}:
            method_seeds = {
                method: seed_cells.get((scenario, budget, method), set())
                for method in required_methods
            }
            for method, seeds in method_seeds.items():
                if len(seeds) < required_seeds:
                    errors.append(
                        f"{scenario}/B{budget}/{method} has {len(seeds)} seeds; "
                        f"requires {required_seeds}"
                    )
            if method_seeds:
                common = set.intersection(*method_seeds.values())
                if len(common) < required_seeds:
                    errors.append(
                        f"{scenario}/B{budget} has only {len(common)} paired seeds"
                    )

    byte_audit: list[dict[str, Any]] = []
    for key, group in sorted(byte_groups.items()):
        methods = {row["method"] for row in group}
        if methods != set(required_methods):
            errors.append(f"byte group {key} has methods {sorted(methods)}")
            continue
        sizes = [row["total_e2_bytes"] for row in group]
        minimum = min(sizes)
        maximum = max(sizes)
        relative_spread = (
            (maximum - minimum) / minimum if minimum > 0 else float("inf")
        )
        passed = relative_spread <= tolerance
        if not passed:
            errors.append(
                f"byte group {key} spread {relative_spread:.6f} exceeds {tolerance:.6f}"
            )
        byte_audit.append(
            {
                "scenario": key[0],
                "budget": key[1],
                "seed": key[2],
                "minimum_bytes": minimum,
                "maximum_bytes": maximum,
                "relative_spread": relative_spread,
                "pass": passed,
            }
        )
    return {
        "status": "pass" if not errors else "fail",
        "run_count": len(rows),
        "unique_run_keys": len(seen) == len(manifest["runs"]),
        "required_paired_seeds": required_seeds,
        "byte_tolerance": tolerance,
        "byte_groups": byte_audit,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = audit_manifest(manifest, args.manifest.parent)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

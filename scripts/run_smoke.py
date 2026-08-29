"""Run portable EpiTwin integrity checks and an optional smoke experiment."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "smoke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tests-only",
        action="store_true",
        help="skip the paired controlled smoke experiment",
    )
    return parser.parse_args()


def run(label: str, command: list[str]) -> dict[str, object]:
    print(f"[smoke] {label}", flush=True)
    started = time.perf_counter()
    env = os.environ.copy()
    if label == "compileall":
        env["PYTHONPYCACHEPREFIX"] = str(OUT / "pycache")
    else:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        env=env,
    )
    elapsed = time.perf_counter() - started
    log = OUT / f"{label.replace(' ', '_')}.log"
    log.write_text(
        process.stdout + "\n--- STDERR ---\n" + process.stderr,
        encoding="utf-8",
    )
    status = "pass" if process.returncode == 0 else "fail"
    print(
        f"[smoke] {label}: {status} ({elapsed:.2f}s; "
        f"log={log.relative_to(ROOT)})",
        flush=True,
    )
    return {
        "label": label,
        "command": command,
        "returncode": process.returncode,
        "status": status,
        "wall_seconds": round(elapsed, 3),
        "log": str(log.relative_to(ROOT)),
    }


def main() -> int:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    commands = [
        (
            "compileall",
            [
                py,
                "-m",
                "compileall",
                "-q",
                "src",
                "tests",
                "experiments",
                "code",
                "scripts",
            ],
        ),
        (
            "public API tests",
            [
                py,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "tests",
            ],
        ),
        (
            "experiment tests",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "experiments",
                "-p",
                "test_*.py",
                "-v",
            ],
        ),
        (
            "oran offline tests",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "code/oran_xapp",
                "-p",
                "test_*.py",
                "-v",
            ],
        ),
        ("theory verification", [py, "code/theory/verify_theory.py"]),
        (
            "critic verification",
            [py, "code/theory/verify_calibrated_critic.py"],
        ),
    ]
    if not args.tests_only:
        commands.append(
            (
                "management smoke",
                [
                    py,
                    "experiments/run_tnsm_management_baselines.py",
                    "--smoke",
                    "--seeds",
                    "2",
                    "--workers",
                    "1",
                    "--out",
                    str(OUT / "management"),
                ],
            )
        )

    records: list[dict[str, object]] = []
    for label, command in commands:
        record = run(label, command)
        records.append(record)
        if record["status"] != "pass":
            break

    report = {
        "status": (
            "pass"
            if len(records) == len(commands)
            and all(item["status"] == "pass" for item in records)
            else "fail"
        ),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "tests_only": args.tests_only,
        "checks": records,
    }
    report_path = OUT / "smoke-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

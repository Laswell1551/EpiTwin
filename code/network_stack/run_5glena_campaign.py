"""Run a locked ns-3.48/5G-LENA 5.0 EpiTwin campaign.

Local ns-3 and toolchain paths are supplied through options or environment
variables; the public artifact never embeds a developer workstation path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_name("episync-nr-closed-loop.cc")
METHODS = (
    "episync_joint", "delivery_voi", "episync", "voi", "fixed",
    "rr", "aoi", "uncertainty", "efe", "oracle",
)

PHASES = {
    "dev": {
        "seeds": (10_100_000,), "workloads": ("nominal",),
        "budgets": (3,), "sim_seconds": 1.2,
    },
    "dev_shift": {
        "seeds": (10_100_001,), "workloads": ("mixed",),
        "budgets": (3,), "sim_seconds": 2.0,
    },
    "dev_shift_long": {
        "seeds": (10_100_002,), "workloads": ("mixed",),
        "budgets": (3,), "sim_seconds": 4.0,
    },
    "pilot": {
        "seeds": tuple(range(10_150_000, 10_150_005)),
        "workloads": ("nominal", "mixed"), "budgets": (3,),
        "sim_seconds": 2.0,
    },
    "pilot_v2": {
        "seeds": tuple(range(10_150_000, 10_150_005)),
        "workloads": ("nominal", "mixed"), "budgets": (3,),
        "sim_seconds": 2.0,
    },
    "joint_dev": {
        "seeds": tuple(range(10_100_003, 10_100_006)),
        "workloads": ("nominal", "mixed"), "budgets": (3,),
        "sim_seconds": 2.0,
    },
    "joint_dev_v1": {
        "seeds": tuple(range(10_100_006, 10_100_009)),
        "workloads": ("nominal", "mixed"), "budgets": (3,),
        "sim_seconds": 2.0,
    },
    "joint_pilot": {
        "seeds": tuple(range(10_160_000, 10_160_005)),
        "workloads": ("nominal", "mixed"), "budgets": (3,),
        "sim_seconds": 2.0,
    },
    "final": {
        "seeds": tuple(range(10_200_000, 10_200_020)),
        "workloads": ("nominal", "load_shift", "radio_shift", "mixed"),
        "budgets": (2, 3, 4), "sim_seconds": 2.0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, default="pilot")
    parser.add_argument("--force", action="store_true", help="rerun completed rows")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--ns3-root",
        type=Path,
        default=(
            Path(os.environ["EPITWIN_NS3_ROOT"])
            if os.environ.get("EPITWIN_NS3_ROOT") else None
        ),
        help="ns-3.48 root; alternatively set EPITWIN_NS3_ROOT",
    )
    parser.add_argument(
        "--ns3-python",
        type=Path,
        default=Path(os.environ.get("EPITWIN_NS3_PYTHON", sys.executable)),
        help="Python executable used by the ns3 launcher",
    )
    parser.add_argument(
        "--toolchain-bin",
        type=Path,
        default=(
            Path(os.environ["EPITWIN_TOOLCHAIN_BIN"])
            if os.environ.get("EPITWIN_TOOLCHAIN_BIN") else None
        ),
        help="optional toolchain bin directory prepended to PATH",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=PROJECT / "results" / "generated" / "5glena_closed_loop",
    )
    args = parser.parse_args()
    if args.ns3_root is None:
        parser.error("provide --ns3-root or set EPITWIN_NS3_ROOT")
    if not args.ns3_root.is_dir():
        parser.error(f"ns-3 root does not exist: {args.ns3_root}")
    if not args.ns3_python.is_file():
        parser.error(f"ns-3 Python executable does not exist: {args.ns3_python}")
    return args


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    """Atomically publish progress despite transient sync-client file locks."""

    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def main() -> int:
    args = parse_args()
    cfg = PHASES[args.phase]
    run_dir = args.out_root.resolve() / args.phase
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run_manifest.csv"
    source_sha256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    rows: list[dict[str, object]] = []
    failures = 0
    total = (
        len(cfg["seeds"]) * len(cfg["workloads"])
        * len(cfg["budgets"]) * len(METHODS)
    )
    completed = 0
    for workload in cfg["workloads"]:
        for budget in cfg["budgets"]:
            for seed in cfg["seeds"]:
                for method in METHODS:
                    completed += 1
                    stem = f"{method}_{workload}_b{budget}_seed{seed}"
                    summary = run_dir / f"summary_{stem}.csv"
                    epochs = run_dir / f"epochs_{stem}.csv"
                    log = run_dir / f"log_{stem}.txt"
                    if summary.exists() and not args.force:
                        status, elapsed, returncode = "skipped_existing", 0.0, 0
                    else:
                        run_spec = (
                            "episync-nr-closed-loop "
                            f"--method={method} --workload={workload} --seed={seed} "
                            f"--ueCount=12 --queryBudget={budget} --grantBudget=2 "
                            f"--simSeconds={cfg['sim_seconds']} "
                            f'--summaryCsv="{summary}" --epochCsv="{epochs}"'
                        )
                        started = time.perf_counter()
                        env = os.environ.copy()
                        if args.toolchain_bin is not None:
                            env["PATH"] = (
                                str(args.toolchain_bin) + os.pathsep
                                + env.get("PATH", "")
                            )
                        proc = subprocess.run(
                            [str(args.ns3_python), "ns3", "run", run_spec],
                            cwd=args.ns3_root, env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace",
                            check=False,
                        )
                        elapsed = time.perf_counter() - started
                        returncode = proc.returncode
                        log.write_text(
                            proc.stdout + "\n--- STDERR ---\n" + proc.stderr,
                            encoding="utf-8",
                        )
                        status = (
                            "pass" if returncode == 0 and summary.exists()
                            else "fail"
                        )
                        failures += int(status == "fail")
                    rows.append({
                        "phase": args.phase, "method": method,
                        "workload": workload, "budget": budget, "seed": seed,
                        "status": status, "returncode": returncode,
                        "wall_seconds": f"{elapsed:.3f}",
                        "source_sha256": source_sha256,
                        "summary": summary.name, "epochs": epochs.name,
                        "log": log.name,
                    })
                    print(
                        f"[{completed:>3}/{total}] {stem}: {status} "
                        f"({elapsed:.2f}s)", flush=True,
                    )
                    write_manifest(manifest_path, rows)
                    if failures and args.stop_on_error:
                        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

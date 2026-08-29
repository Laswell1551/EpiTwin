"""Cross-execute the official Age-Aware Remote MDP FPBI MATLAB code.

The official repository is not modified.  GNU Octave runs its FPBI_Main.m
entry point through a thin export wrapper, after which this script compares
the native workspace with the source-faithful Python port at the same default
configuration and iteration count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external_baselines" / "Age-Aware-Remote-MDP"
FPBI = UPSTREAM / "FPBI"
OUTPUT = ROOT / "baseline_runs" / "age_aware_native"
UPSTREAM_REVISION = "5ac287edfd7c755948fcae7f4b7cf45cb6460d3d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_octave(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for name in ("octave-cli", "octave"):
        resolved = shutil.which(name)
        if resolved:
            candidates.append(Path(resolved))
    candidates.extend(
        sorted(
            Path(r"C:\Program Files\GNU Octave").glob(
                r"Octave-*\mingw64\bin\octave-cli.exe"
            ),
            reverse=True,
        )
    )
    local_programs = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"
    candidates.extend(
        sorted(
            local_programs.glob(
                r"GNU Octave\Octave-*\mingw64\bin\octave-cli.exe"
            ),
            reverse=True,
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "GNU Octave was not found; pass --octave or install GNU.Octave"
    )


def octave_quote(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def scalar(workspace: dict[str, np.ndarray], key: str) -> float:
    return float(np.asarray(workspace[key]).reshape(-1)[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--octave")
    parser.add_argument("--skip-native-run", action="store_true")
    parser.add_argument("--tolerance-cost", type=float, default=1e-8)
    parser.add_argument("--tolerance-age", type=float, default=5e-5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    native_mat = OUTPUT / "official_fpbi_default.mat"
    stdout_path = OUTPUT / "native.stdout.log"
    stderr_path = OUTPUT / "native.stderr.log"

    octave = find_octave(args.octave)
    version = subprocess.run(
        [str(octave), "--version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.splitlines()[0]

    command = [
        str(octave),
        "--no-gui",
        "--quiet",
        "--eval",
        (
            f"addpath('{octave_quote(ROOT / 'adapters')}'); "
            "run_age_aware_native_octave();"
        ),
    ]
    if not args.skip_native_run:
        environment = os.environ.copy()
        environment["EPISYNC_PROJECT_ROOT"] = str(ROOT)
        environment["EPISYNC_NATIVE_OUT"] = str(native_mat)
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(
                f"official FPBI execution failed with {completed.returncode}; "
                f"see {stderr_path}"
            )

    workspace = loadmat(native_mat)
    probability = scalar(workspace, "p")
    if abs(probability - 0.5) > 1e-12:
        raise RuntimeError(f"unexpected official default p={probability}")

    sys.path.insert(0, str(ROOT / "experiments"))
    from port_age_aware_remote_mdp import (  # pylint: disable=import-outside-toplevel
        NativeConfig,
        analytic_aoi_age,
        analytic_zero_wait_age,
        average_age,
        solve_fpbi,
    )

    config = NativeConfig(iterations=140, tolerance=-1.0)
    distribution = np.asarray([probability, 1.0 - probability])
    delays = np.asarray(config.delays, dtype=int)
    rows: list[dict[str, object]] = []
    policies: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    corrected_optimal_age = np.nan
    for mode in ("optimal", "aoi", "zero_wait"):
        cost, waits, actions, _ = solve_fpbi(probability, config, mode)
        age, _ = average_age(waits, actions, distribution, delays)
        policies[mode] = (waits, actions)
        comparison_age = age
        if mode == "optimal":
            # Upstream hstar.m returns the 1-based row index as taustar at
            # the reference state, whereas ValueUpdate.m subtracts one.
            # FPBI_Main.m later treats that index as a waiting time in
            # age_hopt.m.  Reproduce that documented one-cell export bug
            # only for cross-executing the official reported age.
            upstream_compatible_waits = waits.copy()
            upstream_compatible_waits[0, 0, 0] += 1
            comparison_age, _ = average_age(
                upstream_compatible_waits,
                actions,
                distribution,
                delays,
            )
            corrected_optimal_age = age
        native_cost_key = {
            "optimal": "h_opt_p",
            "aoi": "h_opt_AoI_p",
            "zero_wait": "h_opt_zero_p",
        }[mode]
        native_age_key = {
            "optimal": "age_hoptvalue",
            "aoi": "age_opt",
            "zero_wait": "age_zero",
        }[mode]
        native_cost = scalar(workspace, native_cost_key)
        native_age = scalar(workspace, native_age_key)
        rows.append(
            {
                "quantity": f"{mode}.average_cost",
                "official_octave": native_cost,
                "python_port": cost,
                "absolute_error": abs(native_cost - cost),
                "tolerance": args.tolerance_cost,
                "pass": abs(native_cost - cost) <= args.tolerance_cost,
            }
        )
        rows.append(
            {
                "quantity": f"{mode}.average_age",
                "official_octave": native_age,
                "python_port": comparison_age,
                "absolute_error": abs(native_age - comparison_age),
                "tolerance": args.tolerance_age,
                "pass": (
                    abs(native_age - comparison_age) <= args.tolerance_age
                ),
            }
        )

    rows.extend(
        [
            {
                "quantity": "aoi.analytic_age",
                "official_octave": scalar(workspace, "age_opt"),
                "python_port": analytic_aoi_age(delays, distribution),
                "absolute_error": abs(
                    scalar(workspace, "age_opt")
                    - analytic_aoi_age(delays, distribution)
                ),
                "tolerance": args.tolerance_cost,
                "pass": abs(
                    scalar(workspace, "age_opt")
                    - analytic_aoi_age(delays, distribution)
                )
                <= args.tolerance_cost,
            },
            {
                "quantity": "zero_wait.analytic_age",
                "official_octave": scalar(workspace, "age_zero"),
                "python_port": analytic_zero_wait_age(delays, distribution),
                "absolute_error": abs(
                    scalar(workspace, "age_zero")
                    - analytic_zero_wait_age(delays, distribution)
                ),
                "tolerance": args.tolerance_cost,
                "pass": abs(
                    scalar(workspace, "age_zero")
                    - analytic_zero_wait_age(delays, distribution)
                )
                <= args.tolerance_cost,
            },
        ]
    )

    native_waits = np.asarray(workspace["taustar"], dtype=int)
    native_actions = np.asarray(workspace["aistar"], dtype=int) - 1
    port_waits, port_actions = policies["optimal"]
    upstream_compatible_waits = port_waits.copy()
    upstream_compatible_waits[0, 0, 0] += 1
    expected_export_delta = np.zeros_like(port_waits)
    expected_export_delta[0, 0, 0] = 1
    rows.append(
        {
            "quantity": "optimal.wait_policy_upstream_compatible_exact",
            "official_octave": np.nan,
            "python_port": np.nan,
            "absolute_error": float(
                np.max(np.abs(native_waits - upstream_compatible_waits))
            ),
            "tolerance": 0.0,
            "pass": bool(
                np.array_equal(native_waits, upstream_compatible_waits)
            ),
        }
    )
    rows.append(
        {
            "quantity": "optimal.reference_off_by_one_detected",
            "official_octave": np.nan,
            "python_port": np.nan,
            "absolute_error": float(
                np.max(
                    np.abs(
                        (native_waits - port_waits)
                        - expected_export_delta
                    )
                )
            ),
            "tolerance": 0.0,
            "pass": bool(
                np.array_equal(
                    native_waits - port_waits,
                    expected_export_delta,
                )
            ),
        }
    )
    rows.append(
        {
            "quantity": "optimal.action_policy_exact",
            "official_octave": np.nan,
            "python_port": np.nan,
            "absolute_error": float(
                np.max(np.abs(native_actions - port_actions))
            ),
            "tolerance": 0.0,
            "pass": bool(np.array_equal(native_actions, port_actions)),
        }
    )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUTPUT / "cross_execution.csv", index=False)
    passed = bool(comparison["pass"].all())
    manifest = {
        "status": "pass" if passed else "fail",
        "classification": "native-task cross-execution of official FPBI code",
        "official_repository": (
            "https://github.com/AiminLi-Hi/Age-Aware-Remote-MDP"
        ),
        "official_revision": UPSTREAM_REVISION,
        "octave_version": version,
        "command": command,
        "source_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in sorted(FPBI.glob("*.m"))
        },
        "comparison_rows": len(comparison),
        "all_checks_pass": passed,
        "upstream_export_note": (
            "hstar.m leaves the reference taustar as a 1-based row index; "
            "ValueUpdate.m exports waits after subtracting one. The official "
            "age_hopt.m therefore uses a reference wait one slot too large."
        ),
        "official_optimal_age_with_exported_index": scalar(
            workspace, "age_hoptvalue"
        ),
        "corrected_semantic_optimal_age": corrected_optimal_age,
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report = [
        "# Age-Aware Remote MDP native cross-execution",
        "",
        f"- Status: **{'PASS' if passed else 'FAIL'}**",
        f"- Runtime: {version}",
        f"- Official revision: `{UPSTREAM_REVISION}`",
        "- Entry point: unmodified `FPBI/FPBI_Main.m`",
        "- Comparison: official Octave workspace versus source-faithful Python port",
        "- Upstream disclosure: `hstar.m` exports the reference `taustar` as "
        "a 1-based candidate index while other states export zero-based waits. "
        "The validator reproduces this one-cell behavior for exact native "
        "comparison and records the corrected semantic age separately.",
        f"- Corrected semantic optimal age: {corrected_optimal_age:.12g}",
        "",
        comparison.to_markdown(index=False, floatfmt=".12g"),
        "",
        "This establishes a native-task reproduction only if all checks pass. "
        "It does not by itself establish a common-task EpiSync comparison.",
    ]
    (OUTPUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    if not passed:
        raise RuntimeError("native cross-execution did not pass")


if __name__ == "__main__":
    main()

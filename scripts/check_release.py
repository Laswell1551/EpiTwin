"""Audit a candidate EpiTwin source tree before public distribution."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKIP_ROOTS = {".git", ".venv", "artifacts", "build", "dist"}
FORBIDDEN_DIRS = {".git", ".venv", "__pycache__", "external", "baseline_runs"}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".bak",
    ".pcap",
    ".pcapng",
    ".zip",
    ".fdb_latexmk",
    ".fls",
    ".aux",
}
FORBIDDEN_WEIGHT_SUFFIXES = {
    ".ckpt",
    ".h5",
    ".hdf5",
    ".joblib",
    ".onnx",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".safetensors",
}
TEXT_SUFFIXES = {
    ".cc",
    ".cff",
    ".csv",
    ".in",
    ".json",
    ".lock",
    ".m",
    ".md",
    ".patch",
    ".ps1",
    ".py",
    ".sha256",
    ".sh",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SENSITIVE_PATTERNS = {
    "private_windows_user_path": re.compile(
        r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+", re.IGNORECASE
    ),
    "private_key": re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
    "credential_assignment": re.compile(
        r"(?i)(?:api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*"
        r"['\"][^'\"]{8,}['\"]"
    ),
}
PATCH_ABSOLUTE_PATH_PATTERNS = {
    "Windows absolute path": re.compile(
        r"(?i)(?<![A-Za-z0-9+.-])[A-Za-z]:[\\/]"
    ),
    "local Unix absolute path": re.compile(
        r"(?<![A-Za-z0-9])/(?:home|Users|tmp|var/tmp)/"
    ),
    "absolute diff header": re.compile(r"(?m)^(?:---|\+\+\+) /(?!dev/null)")
}

REQUIRED_COMPONENTS = {
    "aaco",
    "activeDT",
    "age-aware-remote-mdp",
    "costrl",
    "multiagent-active-inference",
    "oran-sc-ric",
    "sefa",
    "xai-rank",
}
REQUIRED_THIRD_PARTY_FILES = {
    Path("README.md"),
    Path("registry.yaml"),
    Path("revisions.lock"),
    Path("patches/SEFA-pytorch-reshape.patch"),
    Path("patches/oran-sc-ric-epitwin-compat.patch"),
}
ORAN_PATCH_TARGETS = [
    ("xApps/python/lib/e2sm_rc_module.py", "xApps/python/lib/e2sm_rc_module.py"),
    ("xApps/python/lib/xAppBase.py", "xApps/python/lib/xAppBase.py"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat release warnings, including the pending license, as errors",
    )
    parser.add_argument("--max-mib", type=float, default=25.0)
    return parser.parse_args()


def skipped(relative: Path) -> bool:
    """Skip generated roots, but never hide a nested Git or venv directory."""
    return bool(relative.parts) and relative.parts[0] in SKIP_ROOTS


def parse_lock(path: Path, errors: list[str]) -> dict[str, tuple[str, str, str]]:
    entries: dict[str, tuple[str, str, str]] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("|")
        if len(fields) != 5:
            errors.append(f"malformed third-party lock line {line_number}")
            continue
        component, url, revision, license_name, vendor = fields
        if component in entries:
            errors.append(f"duplicate third-party lock component: {component}")
            continue
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            errors.append(f"unlocked third-party revision: {component}")
        if not url.startswith("https://"):
            errors.append(f"non-HTTPS third-party URL: {component}")
        if not license_name:
            errors.append(f"missing third-party license field: {component}")
        if vendor != "no":
            errors.append(f"third-party component must use vendor=no: {component}")
        entries[component] = (url, revision, license_name)
    return entries


def registry_blocks(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"(?m)^  - id: ([^\r\n]+)\r?$", text))
    blocks: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        blocks[match.group(1).strip()] = text[start:end]
    return blocks


def audit_third_party(errors: list[str]) -> int:
    third_party = ROOT / "third_party"
    if not third_party.is_dir():
        errors.append("missing third_party directory")
        return 0

    actual_files = {
        path.relative_to(third_party)
        for path in third_party.rglob("*")
        if path.is_file()
    }
    for missing in sorted(REQUIRED_THIRD_PARTY_FILES - actual_files):
        errors.append(f"missing third-party release file: {missing.as_posix()}")
    for unexpected in sorted(actual_files - REQUIRED_THIRD_PARTY_FILES):
        errors.append(f"unexpected third-party payload: {unexpected.as_posix()}")

    lock_path = third_party / "revisions.lock"
    registry_path = third_party / "registry.yaml"
    if not lock_path.is_file() or not registry_path.is_file():
        return 0

    entries = parse_lock(lock_path, errors)
    actual_components = set(entries)
    for component in sorted(REQUIRED_COMPONENTS - actual_components):
        errors.append(f"missing third-party component: {component}")
    for component in sorted(actual_components - REQUIRED_COMPONENTS):
        errors.append(f"unexpected third-party component: {component}")

    registry_text = registry_path.read_text(encoding="utf-8")
    if "release_contains_upstream_source: false" not in registry_text:
        errors.append("registry does not assert a source-free release")
    blocks = registry_blocks(registry_text)
    if set(blocks) != REQUIRED_COMPONENTS:
        errors.append("registry component set does not match revisions.lock")
    for component, (url, revision, license_name) in entries.items():
        block = blocks.get(component, "")
        if f"url: {url}" not in block:
            errors.append(f"registry URL mismatch: {component}")
        if f"revision: {revision}" not in block:
            errors.append(f"registry revision mismatch: {component}")
        if "vendor: false" not in block:
            errors.append(f"registry must use vendor: false: {component}")
        license_match = re.search(r"(?m)^    license: (.+)\r?$", block)
        if license_match is None:
            errors.append(f"registry missing license field: {component}")
        elif license_match.group(1).strip().strip('"') != license_name:
            errors.append(f"registry license mismatch: {component}")

    for patch_relative in sorted(
        path for path in REQUIRED_THIRD_PARTY_FILES if path.suffix == ".patch"
    ):
        patch_path = third_party / patch_relative
        if not patch_path.is_file():
            continue
        patch_text = patch_path.read_text(encoding="utf-8")
        for label, pattern in PATCH_ABSOLUTE_PATH_PATTERNS.items():
            if pattern.search(patch_text):
                errors.append(f"{label} in patch: {patch_relative.as_posix()}")

    oran_patch = third_party / "patches/oran-sc-ric-epitwin-compat.patch"
    if oran_patch.is_file():
        targets = re.findall(
            r"(?m)^diff --git a/(\S+) b/(\S+)\r?$",
            oran_patch.read_text(encoding="utf-8"),
        )
        if targets != ORAN_PATCH_TARGETS:
            errors.append("O-RAN patch must contain exactly two approved targets")

    sefa_patch = third_party / "patches/SEFA-pytorch-reshape.patch"
    if sefa_patch.is_file():
        sefa_text = sefa_patch.read_text(encoding="utf-8")
        if ".view(batchsize, -1)" not in sefa_text or ".reshape(batchsize, -1)" not in sefa_text:
            errors.append("SEFA compatibility patch content is incomplete")

    return len(entries)


def main() -> int:
    args = parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    scanned_files = 0

    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if skipped(relative):
            continue
        if path.is_dir():
            if path.name in FORBIDDEN_DIRS:
                errors.append(f"forbidden directory: {relative.as_posix()}")
            continue

        scanned_files += 1
        if path.name == ".env" or path.name.startswith(".env."):
            errors.append(f"forbidden environment file: {relative.as_posix()}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden file type: {relative.as_posix()}")
        if path.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
            errors.append(f"forbidden model-weight candidate: {relative.as_posix()}")
        size_mib = path.stat().st_size / (1024 * 1024)
        if size_mib > args.max_mib:
            errors.append(
                f"file exceeds {args.max_mib:g} MiB: "
                f"{relative.as_posix()} ({size_mib:.2f} MiB)"
            )
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            ".gitignore",
            ".gitattributes",
            "LICENSE",
            "VERSION",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            warnings.append(f"non-UTF-8 text candidate: {relative.as_posix()}")
            continue
        for label, pattern in SENSITIVE_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label}: {relative.as_posix()}")

    third_party_components = audit_third_party(errors)

    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if "SELECTION PENDING" in license_text:
        warnings.append("open-source license selection is pending")
    elif re.search(r"(?m)^license\s*=", pyproject_text) is None:
        warnings.append(
            "project license metadata is not yet set in pyproject.toml"
        )
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if "LicenseRef-Pending" in citation:
        warnings.append("software citation license is still pending")
    if "repository-code:" not in citation:
        warnings.append("public repository URL is not yet set in CITATION.cff")
    if re.search(r"(?m)^\[project\.urls\]\s*$", pyproject_text) is None:
        warnings.append(
            "public repository URL is not yet set in pyproject.toml"
        )

    if args.strict and warnings:
        errors.extend(f"strict warning: {warning}" for warning in warnings)
    report = {
        "status": "pass" if not errors else "fail",
        "strict": args.strict,
        "scanned_files": scanned_files,
        "third_party_components": third_party_components,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
    }
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

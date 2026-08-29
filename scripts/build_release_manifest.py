"""Build or verify the deterministic SHA-256 manifest for a release tree."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "RELEASE_MANIFEST.sha256"
SKIP_DIRECTORY_NAMES = {
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
}
SKIP_PREFIXES = {
    ("artifacts", "generated"),
    ("artifacts", "smoke"),
    ("data", "generated"),
    ("figures", "generated"),
    ("results", "generated"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the existing manifest instead of rewriting it",
    )
    return parser.parse_args()


def skipped(relative: Path) -> bool:
    if relative.name == MANIFEST_NAME:
        return True
    if any(
        part in SKIP_DIRECTORY_NAMES or part.endswith(".egg-info")
        for part in relative.parts[:-1]
    ):
        return True
    return any(relative.parts[: len(prefix)] == prefix for prefix in SKIP_PREFIXES)


def render_manifest() -> str:
    records: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if skipped(relative):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(f"{digest}  {relative.as_posix()}")
    return "\n".join(sorted(records)) + "\n"


def main() -> int:
    args = parse_args()
    manifest = ROOT / MANIFEST_NAME
    expected = render_manifest()
    if args.check:
        if not manifest.is_file():
            print(f"missing {MANIFEST_NAME}")
            return 1
        actual = manifest.read_text(encoding="utf-8")
        if actual != expected:
            print(f"{MANIFEST_NAME} is stale")
            return 1
        print(f"{MANIFEST_NAME}: PASS")
        return 0

    temporary = manifest.with_suffix(manifest.suffix + ".tmp")
    temporary.write_text(expected, encoding="utf-8", newline="\n")
    temporary.replace(manifest)
    print(f"wrote {MANIFEST_NAME} with {len(expected.splitlines())} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

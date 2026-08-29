"""Write a minimal machine-readable environment record."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "Pillow",
    "tabulate",
    "scikit-learn",
    "joblib",
    "torch",
)


def main() -> None:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    record = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
    }
    out = ROOT / "artifacts" / "environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

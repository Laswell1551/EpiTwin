"""Check Python source syntax without writing bytecode caches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="files or directories to check")
    return parser.parse_args()


def iter_sources(paths: list[str]) -> list[Path]:
    sources: set[Path] = set()
    for raw_path in paths:
        path = (ROOT / raw_path).resolve()
        if path.is_file() and path.suffix == ".py":
            sources.add(path)
        elif path.is_dir():
            sources.update(candidate for candidate in path.rglob("*.py") if candidate.is_file())
        else:
            raise FileNotFoundError(f"Python source path does not exist: {raw_path}")
    return sorted(sources)


def main() -> int:
    args = parse_args()
    sources = iter_sources(args.paths)
    failures: list[tuple[Path, BaseException]] = []
    for path in sources:
        try:
            compile(path.read_bytes(), str(path), "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            failures.append((path, exc))

    if failures:
        for path, exc in failures:
            print(f"{path.relative_to(ROOT)}: {exc}", file=sys.stderr)
        return 1

    print(f"syntax-ok: {len(sources)} Python files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

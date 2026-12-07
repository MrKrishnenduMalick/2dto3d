#!/usr/bin/env python3
"""Build the single-ZIP SmartDepth3D release for direct Google Colab upload."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_FILES = [
    "app.py", "main.py", "config.yaml", "requirements.txt", "requirements-colab.txt",
    "requirements-dev.txt", "README.md", "README_COLAB.md", "launch_colab.sh",
    "scripts/download_models.py", "scripts/package_release.py",
]
INCLUDE_DIRS = ["smartdepth3d", "assets", "docs", "tests"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def release_files() -> list[Path]:
    files = [ROOT / name for name in INCLUDE_FILES if (ROOT / name).is_file()]
    for directory in INCLUDE_DIRS:
        base = ROOT / directory
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDE_PARTS for part in relative.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            files.append(path)
    return sorted(set(files), key=lambda p: p.relative_to(ROOT).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="SmartDepth3D_Final.zip")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    files = release_files()
    required = {"app.py", "launch_colab.sh", "requirements-colab.txt", "smartdepth3d/editor/ui.py"}
    included = {p.relative_to(ROOT).as_posix() for p in files}
    missing = required - included
    if missing:
        raise SystemExit(f"Release is missing required files: {', '.join(sorted(missing))}")
    if args.dry_run:
        print(f"Release manifest: {len(files)} files")
        for path in files:
            print(path.relative_to(ROOT).as_posix())
        return
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f"ZIP verification failed at {bad}")
    print(f"Created and verified {output} ({output.stat().st_size:,} bytes; {len(files)} files)")


if __name__ == "__main__":
    main()

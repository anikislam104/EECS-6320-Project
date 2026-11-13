"""
Fetch FOCUS images into data/focus/.

If data/focus/ already exists, leave it alone unless --force.
Otherwise (or with --force), shallow-clone REFLECT and keep only focus/.

Usage:
  python -m pipeline.setup_data
  python -m pipeline.setup_data --force
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from config import ROOT

TARGET = ROOT / "data" / "focus"
REFLECT_URL = "https://github.com/uocraW/REFLECT.git"


def count_images(path: Path) -> int:
    return sum(
        1 for p in path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def clone_focus() -> None:
    with tempfile.TemporaryDirectory(prefix="reflect_") as tmp:
        repo = Path(tmp) / "REFLECT"
        print(f"Cloning {REFLECT_URL} (shallow)...")
        subprocess.run(
            ["git", "clone", "--depth", "1", REFLECT_URL, str(repo)],
            check=True,
        )
        src = repo / "focus"
        if not src.is_dir():
            raise SystemExit(f"Clone succeeded but missing folder: {src}")
        if TARGET.exists():
            shutil.rmtree(TARGET)
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, TARGET)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download FOCUS images into data/focus/")
    ap.add_argument("--force", action="store_true", help="Replace existing data/focus/")
    args = ap.parse_args(argv)

    if TARGET.exists() and not args.force:
        print(
            f"Already set up: {TARGET} ({count_images(TARGET)} image files). "
            f"Use --force to refresh."
        )
        return

    clone_focus()
    print(f"Ready: {TARGET} ({count_images(TARGET)} image files)")


if __name__ == "__main__":
    main()

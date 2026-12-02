"""Refuse to commit or push anything that looks like dataset content.

The Waymo Open Dataset licence forbids redistributing the data, so this repository holds code,
configuration and aggregate results only. Run before every commit:

    python scripts/check_push.py            # checks staged files
    python scripts/check_push.py --all      # checks every tracked file
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FORBIDDEN_SUFFIXES = {".tfrecord", ".parquet", ".feather", ".npz", ".npy", ".pkl", ".pt", ".ckpt", ".h5", ".zarr"}
FORBIDDEN_DIRS = {"paper", "fast", "data", ".venv"}
MAX_BYTES = 5 * 1024 * 1024
# Column names that indicate per-frame trajectory content in a text table.
TRAJECTORY_COLUMNS = {"center_x", "center_y", "velocity_x", "velocity_y", "heading"}


def files(all_tracked: bool) -> list[str]:
    cmd = ["git", "ls-files"] if all_tracked else ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f]


def main() -> int:
    problems = []
    for f in files("--all" in sys.argv):
        p = Path(f)
        if not p.exists():
            continue
        if p.parts and p.parts[0] in FORBIDDEN_DIRS:
            problems.append(f"{f}: inside a directory that must not be published")
        if any(s in FORBIDDEN_SUFFIXES for s in p.suffixes) or ".tfrecord" in p.name:
            problems.append(f"{f}: data/model file type")
        size = p.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{f}: {size / 1e6:.1f} MB exceeds the 5 MB limit")
        if p.suffix in {".csv", ".tsv"}:
            with open(p, "r", errors="ignore") as fh:
                header = set(fh.readline().strip().replace("\t", ",").split(","))
            if len(header & TRAJECTORY_COLUMNS) >= 2:
                problems.append(f"{f}: looks like a per-frame trajectory table ({sorted(header & TRAJECTORY_COLUMNS)})")
    if problems:
        print("check_push: BLOCKED")
        for pr in problems:
            print("  -", pr)
        return 1
    print("check_push: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

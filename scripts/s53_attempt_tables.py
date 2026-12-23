"""Stage 53: pin the tables of scripts/s25_attempts.py that deviations D4 and V2 read. File names and hashes only, no data.

    python scripts/s53_attempt_tables.py --write     # write prereg/attempt_tables.json (refuses to change a hash it holds)
    python scripts/s53_attempt_tables.py             # compare the current files with it; exit code 1 on a difference

The manifests of the two frozen samples (womdcut.manifest) were written before these tables existed and stay as they are. This
file holds the sha256 of every part of `attempts` and `records` of the splits training_20s and validation_seg, and
scripts/s46_dev_cutin_checks.py reads a part for a frozen sample only if it has the hash written here. A split enters once it is
complete: one part per part of the opportunity table and no leftover temporary file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from womdcut import events

PINNED = Path(__file__).resolve().parents[1] / "prereg" / "attempt_tables.json"
TABLES, SPLITS = ("attempts", "records"), ("training_20s", "validation_seg")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def complete(root: Path, split: str) -> bool:
    """Every part of the opportunity table has its two parts, and there is nothing else beside them."""
    want = {p.name for p in (root / "opportunity" / split).glob("part-*.parquet")}
    return bool(want) and all({p.name for p in (root / t / split).glob("*")} == want for t in TABLES)


def current(root: Path) -> dict:
    """{"<table>/<split>": {part: sha256}} of the splits that are complete."""
    return {f"{t}/{s}": {p.name: sha256(p) for p in sorted((root / t / s).glob("part-*.parquet"))}
            for s in SPLITS if complete(root, s) for t in TABLES}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    then, now = json.loads(PINNED.read_text()) if PINNED.exists() else {}, current(events.default_root())
    changed = [k for k in then if then[k] != now.get(k)]
    if changed:
        print(f"differ from {PINNED.name}: {', '.join(changed)}")
        return 1
    new = [k for k in now if k not in then]
    if a.write and new:
        PINNED.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
    print(f"{len(then)} tables as pinned; {'written' if a.write else 'not pinned'}: {', '.join(new) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

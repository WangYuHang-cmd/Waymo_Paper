"""Stage 49: pin the inputs of the confirmatory run (womdcut.manifest). File names, sizes and hashes only, no data.

    python scripts/s49_data_manifest.py --write [--force]   # write prereg/data_manifest.json (before the freeze)
    python scripts/s49_data_manifest.py                     # compare the current files with it; exit 1 on a difference

womdcut.sample runs the same check before it lets a script read the confirmation part.
"""
from __future__ import annotations

import argparse
import sys

from womdcut import manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing manifest (only before the freeze)")
    a = ap.parse_args(argv)
    if a.write:
        now = manifest.write(force=a.force)
        n = sum(len(v) for v in now["derived"].values())
        print(f"wrote {manifest.MANIFEST}: {n} derived parts, {len(now['store'])} store entries")
        return 0
    diff = manifest.check()
    if diff:
        print(f"{len(diff)} input files differ from {manifest.MANIFEST.name}:", *diff[:20], sep="\n  ")
        return 1
    print(f"inputs match {manifest.MANIFEST.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

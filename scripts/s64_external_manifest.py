"""Stage 64: pin the inputs of the final run on the external datasets (womdcut.external). Names, sizes and hashes only, no data.

    python scripts/s64_external_manifest.py --write [--force]   # write prereg/data_manifest_external.json (before the tag)
    python scripts/s64_external_manifest.py                     # compare the current files with it; exit code 1 on a difference

The list of inputs is womdcut.external.INPUTS; another dataset adds its tables there. womdcut.external makes the same comparison
before a final run. This script itself does not go through that guard.
"""
from __future__ import annotations

import argparse
import sys

from womdcut import external


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing manifest (only before the freeze)")
    a = ap.parse_args(argv)
    file = external.manifest_file()
    if a.write:
        now = external.write_manifest(force=a.force)["inputs"]
        print(f"wrote {file}: {len(now)} files, {sum(v['size'] for v in now.values()) / 1e9:.2f} GB")
        return 0
    found = external.problems()
    if found:
        print(f"{len(found)} differences from {file.name}:", *found[:20], sep="\n  ")
        return 1
    print(f"inputs match {file.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

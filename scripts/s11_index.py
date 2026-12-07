"""Stage 11: build the index of the compact store of one split (one row per scenario).

    python scripts/s11_index.py --split training_20s

Writes $WOMD_DATA_ROOT/store/index/<split>.parquet from the parts that are on disk and copies it to
$WOMD_FAST_ROOT/store/index/ when the SSD budget allows (womdcut.paths.fast_ok). Run it again after every
s10_parse run: the index must describe the parts as they are.
"""
from __future__ import annotations

import argparse

from womdcut import ingest, paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=list(paths.SPLITS))
    a = ap.parse_args(argv)
    try:
        info = ingest.write_split_index(a.split)
    except FileNotFoundError as exc:
        print(f"[{a.split}] no index written: {exc}")
        return 1
    print(f"[{a.split}] index of {info['rows']} scenarios in {info['parts']} parts: {info['path']} "
          f"({info['bytes'] / 1e6:.2f} MB)")
    if info["fast_path"] is None:
        print(f"[{a.split}] not copied to the SSD (budget of {paths.FAST} exhausted)")
    else:
        print(f"[{a.split}] copied to {info['fast_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

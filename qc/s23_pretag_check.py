"""Check before the tag prereg-v1-validation (prereg/VALIDATION_PLAN.md, section 7, step 3): structure only.

    python qc/s23_pretag_check.py [--out results/validation/pretag_check.json]

(1) The link table recomputed by womdcut.stitch.groups(stitch.read_windows()) with the current code equals the pinned
    one (stitch.links_path()), row by row and column by column (rows sorted by window_uid).
(2) N pseudo-segments drawn with SEED from the kept groups of the pinned table, re-stitched from their windows
    (store.load_scenario, stitch.stitch_windows), equal the stored ones (store.load_scenario of the pseudo-segment)
    in every field of ScenarioArrays and of its map except `extra` (not stored): array values equal (NaN equal to
    NaN), whatever the dtype.
Writes the result with the provenance of the code (scripts/s23_stitch_validation.provenance: commit, files that differ
from it, sha256 of the code, library versions); exit status 1 if either check fails. Not one of the analysis scripts,
so it lives outside the guarded code paths.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import paths, stitch, store

N = 200
SEED = 20261217
_root = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s23", _root / "scripts" / "s23_stitch_validation.py")
s23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s23)


def same(a, b) -> bool:
    """Equal values: arrays by shape and value (NaN equal to NaN), dataclasses field by field, the rest by ==."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return a == b


def differing_fields(a, b) -> list[str]:
    return [f.name for f in dataclasses.fields(a) if f.name != "extra" and not same(getattr(a, f.name), getattr(b, f.name))]


def links_equal(table: pd.DataFrame, pinned: pd.DataFrame) -> bool:
    t1 = table.sort_values("window_uid").reset_index(drop=True)
    t2 = pinned.sort_values("window_uid").reset_index(drop=True)
    if list(t1.columns) != list(t2.columns) or len(t1) != len(t2):
        return False

    def values(s: pd.Series) -> list:
        return s.astype(object).where(s.notna(), None).tolist()
    return all(values(t1[c]) == values(t2[c]) for c in t1.columns)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "validation" / "pretag_check.json")
    a = ap.parse_args(argv)
    prov = s23.provenance()
    pinned = pd.read_parquet(stitch.links_path())
    table, _ = stitch.groups(stitch.read_windows())
    kept = pinned[pinned["kept"]]
    segs = np.random.default_rng(SEED).choice(np.sort(kept["seg_uid"].unique()), size=min(N, kept["seg_uid"].nunique()),
                                              replace=False)
    bad = []
    for su in segs:
        g = kept[kept["seg_uid"] == su].sort_values("offset")
        wins = [store.load_scenario(int(u)) for u in g["window_uid"]]
        s, _ = stitch.stitch_windows(wins, [int(o) for o in g["offset"]], [int(r) for r in g["role"]])
        diff = differing_fields(s, store.load_scenario(int(su)))
        if diff:
            bad.append({"seg_uid": int(su), "fields": diff})
    res = {"links_equal": links_equal(table, pinned), "rows": [len(table), len(pinned)], "n": int(len(segs)),
           "seed": SEED, "restitched_differing": len(bad), "examples": bad[:10], "provenance": prov}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1))
    return 0 if res["links_equal"] and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())

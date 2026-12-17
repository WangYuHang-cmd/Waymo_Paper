"""Structural facts cited by prereg/VALIDATION_PLAN.md and deviation D2 (no outcome, nothing about the SDC's partners).

    python qc/validation_structure.py [--out results/validation/structure_check.json]

shared_instants      distinct non-zero SDC-position fingerprints (fp_sdc) of the validation windows, and how many of
                     them occur among those of the training_20s segments and of the downloaded training windows (a
                     shared fingerprint is a shared instant of one drive);
training_20s_overlap segments of training_20s that share at least 20 steps of SDC pose with another segment
                     (womdcut.segments.link_by_fingerprint on fp_sdc, min_match 20, as womdcut.drives): pairs of
                     segments of one group that overlap in time, the segments in such pairs, the pairs by subset
                     (development / confirmation), quantiles of the overlap in steps, and womdcut.drives.summary;
objects_of_interest  scenarios by the number of listed ids, and those that list one id more than once: training_20s
                     segments, validation windows by their role in the pinned link table (womdcut.stitch.links_path();
                     1-3 by layout, 0 for a single window that lists none), stored validation_seg pseudo-segments.
Writes the counts with the provenance of the code (scripts/s23_stitch_validation.provenance). Outside the guarded code
paths: not an analysis script.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import drives, paths, splits, stitch, store
from womdcut.scenario import split_uid
from womdcut.segments import link_by_fingerprint

_root = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s23", _root / "scripts" / "s23_stitch_validation.py")
s23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s23)


def distinct(fps: dict[int, np.ndarray]) -> np.ndarray:
    v = np.concatenate(list(fps.values())) if fps else np.zeros(0, dtype=np.uint64)
    return np.unique(v[v != 0])


def shared_instants() -> dict:
    val = distinct(drives.fingerprints("validation"))
    out = {"validation_distinct_fp_sdc": int(val.size)}
    for split in ("training_20s", "training"):
        other = distinct(drives.fingerprints(split))
        out[f"{split}_distinct_fp_sdc"] = int(other.size)
        out[f"validation_values_found_in_{split}"] = int(np.isin(val, other, assume_unique=True).sum())
    return out


def training_20s_overlap() -> dict:
    fps = drives.fingerprints("training_20s")
    n = {u: len(a) for u, a in fps.items()}
    res = link_by_fingerprint(fps, min_match=drives.MIN_MATCH)
    pairs = []
    for members in res.groups().values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                d = res.offset[b] - res.offset[a]
                overlap = min(n[a], d + n[b]) - max(0, d)
                if overlap > 0:
                    pairs.append((a, b, overlap))

    def dev(u: int) -> bool:
        sp, shard, _ = split_uid(u)
        return splits.is_dev(sp, shard)
    by_subset = Counter("-".join(sorted(("dev" if dev(a) else "confirm", "dev" if dev(b) else "confirm")))
                        for a, b, _ in pairs)
    comp = drives.components_of(fps, dev)
    return {"segments": len(fps), "pairs": len(pairs), "segments_in_a_pair": len({u for p in pairs for u in p[:2]}),
            "pairs_by_subset": dict(by_subset),
            "overlap_steps_quantiles_0_25_50_75_100": np.quantile([o for *_, o in pairs], [0, .25, .5, .75, 1]).tolist(),
            "drives_dev": drives.summary(comp, comp["dev"].to_numpy()),
            "drives_confirm": drives.summary(comp, ~comp["dev"].to_numpy())}


def ooi_lists(split: str) -> dict[int, list[int]]:
    """uid -> the listed object ids of every scenario of `split` in the store."""
    out: dict[int, list[int]] = {}
    for p in store.list_parts(split):
        t = pq.read_table(store.part_path(split, p, "tracks"), columns=["uid", "objects_of_interest"]).to_pandas()
        out.update({int(u): [int(i) for i in x] if x is not None else [] for u, x in
                    zip(t["uid"], t["objects_of_interest"], strict=True)})
    return out


def counts(lists) -> dict:
    """Scenarios by the number of listed ids, and how many list one id more than once."""
    lists = list(lists)
    return {"by_n_listed": {int(k): v for k, v in sorted(Counter(len(x) for x in lists).items())},
            "repeating_an_id": sum(len(set(x)) < len(x) for x in lists)}


def objects_of_interest() -> dict:
    links = pd.read_parquet(stitch.links_path())
    win = ooi_lists("validation")
    by_role = {int(r): counts(win[int(u)] for u in g["window_uid"]) for r, g in links.groupby("role")}
    return {"training_20s_segments": counts(ooi_lists("training_20s").values()),
            "validation_windows_by_role": by_role,
            "validation_seg": counts(ooi_lists("validation_seg").values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "validation" / "structure_check.json")
    a = ap.parse_args(argv)
    prov = s23.provenance()
    res = {"shared_instants": shared_instants(), "training_20s_overlap": training_20s_overlap(),
           "objects_of_interest": objects_of_interest(), "provenance": prov}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=int) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1, default=int))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

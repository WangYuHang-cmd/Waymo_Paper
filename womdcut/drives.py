"""Segments of one drive that share instants (deviation D2, post hoc).

WOMD's 20 s segments are cut from longer drives, and some segments of one drive overlap in time: at the shared steps
the SDC's pose is bit-identical, while the object ids, boxes and maps differ (separate runs of the tracker). Found on
2026-12-17, after the confirmation run: 4,992 of the 70,541 segments of training_20s share at least 2 s with another
segment (2,620 pairs; median overlap 158 steps), and 672 of those pairs join a development segment to a confirmation
segment. A physical lane change in the shared time is then measured in two segments, and the two segments are not
independent clusters. The validation split has the same structure (womdcut.stitch) and shares no instant with
training_20s.

components(split) links the scenarios of `split` by the SDC-position fingerprint (womdcut.segments.link_by_fingerprint
on `fp_sdc`, min_match=MIN_MATCH steps of unique shared poses) and returns one row per scenario:
  uid          the scenario key;
  drive        the smallest uid of its connected component (segments linked directly or through others);
  n_drive      the number of scenarios in that component;
  dev          the scenario's subset flag (womdcut.splits.is_dev; False for splits without a development subset);
  other_subset its component holds scenarios of both subsets (a development and a confirmation segment);
  independent  its component holds no scenario of the other subset and it is the component's smallest uid: the
               independent segments share no instant with each other or with the other subset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import splits, store
from womdcut.scenario import split_uid
from womdcut.segments import link_by_fingerprint

MIN_MATCH = 20       # 2 s of shared instants, the default of link_by_fingerprint


def fingerprints(split: str) -> dict[int, np.ndarray]:
    """uid -> per-step SDC-position fingerprint of every scenario of `split` in the store (column projection)."""
    out: dict[int, np.ndarray] = {}
    for p in store.list_parts(split):
        tab = pq.read_table(store.part_path(split, p, "tracks"), columns=["uid", "fp_sdc"])
        uids = tab.column("uid").to_pylist()
        col = tab.column("fp_sdc").combine_chunks()
        vals, offs = col.values.to_numpy(), col.offsets.to_numpy()
        for i, u in enumerate(uids):
            out[int(u)] = vals[offs[i]:offs[i + 1]].copy()
    return out


def components_of(fps: dict[int, np.ndarray], dev_of=None) -> pd.DataFrame:
    """The table of components() for given fingerprints; `dev_of(uid) -> bool` gives the subset (default: none)."""
    res = link_by_fingerprint(fps, min_match=MIN_MATCH)
    uids = np.array(sorted(fps), dtype=np.int64)
    drive = np.array([res.segment_uid[int(u)] for u in uids], dtype=np.int64)
    dev = np.array([bool(dev_of(int(u))) if dev_of is not None else False for u in uids])
    d = pd.DataFrame({"uid": uids, "drive": drive, "dev": dev})
    g = d.groupby("drive")
    d["n_drive"] = g["uid"].transform("size").astype(np.int64)
    d["other_subset"] = (g["dev"].transform("max") != g["dev"].transform("min")).to_numpy()
    d["independent"] = (~d["other_subset"]) & (d["uid"] == g["uid"].transform("min"))
    return d[["uid", "drive", "n_drive", "dev", "other_subset", "independent"]]


def components(split: str) -> pd.DataFrame:
    """One row per scenario of `split`: its drive component and the flags of the module docstring."""
    def dev_of(u: int) -> bool:
        sp, shard, _ = split_uid(u)
        return splits.is_dev(sp, shard)
    return components_of(fingerprints(split), dev_of)


def summary(d: pd.DataFrame, in_sample: np.ndarray) -> dict:
    """Counts for the scenarios of the current sample (`in_sample`: boolean mask over the rows of `d`)."""
    s = d[np.asarray(in_sample, dtype=bool)]
    return {"segments": int(len(s)), "sharing_instants": int((s["n_drive"] > 1).sum()),
            "sharing_with_other_subset": int(s["other_subset"].sum()), "independent": int(s["independent"].sum()),
            "drives": int(s["drive"].nunique())}

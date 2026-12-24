"""Which recording cars of nuPlan came near each other: prereg/nuplan_cars_that_met.json, an input of scripts/s62_nuplan_h1.py.

    python qc/nuplan_cars_that_met.py            # nuPlan val + test, without the logs that mini holds too

Several of nuPlan's cars recorded in one city at the same time. Where two came within NEAR_M of each other, one cut-in can be in the logs of both,
and the one car is among the human-driven vehicles around the other. Read are the link table and the position of the recording car in each
segment, nothing else: no other vehicle, no lane change. Written are the pairs of drives with such a meeting and the numbers of the segments.
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq

from womdcut import nuplan, paths, store

ROOT = paths.FAST / "external" / "nuplan_valtest"
IN_MINI = paths.CODE / "prereg" / "nuplan_logs_in_mini.json"
OUT = paths.CODE / "prereg" / "nuplan_cars_that_met.json"
NEAR_M, BESIDE_M = 60.0, 15.0          # as H1's limit for the cutter, and as the limit of the followers beside the ego
SAME_S = 0.06                          # two frames of different logs at most this far apart are of one instant (one step is 0.1 s)


def overlapping(start: np.ndarray, vehicle: np.ndarray, city: np.ndarray, length_us: int = 20_000_000) -> list[tuple[int, int]]:
    """The pairs (i, j) of segments of two vehicles in one city that overlap in time. start: us, in ascending order."""
    pairs = []
    for i in range(len(start)):
        for j in range(i + 1, len(start)):
            if start[j] - start[i] >= length_us:
                break
            if vehicle[i] != vehicle[j] and city[i] == city[j]:
                pairs.append((i, j))
    return pairs


def closest(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """The smallest distance (m) of two paths (s [T], xy [T, 2]) at their common instants; inf without one."""
    (ta, xa), (tb, xb) = a, b
    k = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    k = np.where(np.abs(tb[k - 1] - ta) < np.abs(tb[k] - ta), k - 1, k)
    same = np.abs(tb[k] - ta) <= SAME_S
    d = np.hypot(*(xa[same] - xb[k[same]]).T)
    return float(np.nanmin(d)) if np.isfinite(d).any() else np.inf


def main() -> int:
    links = pq.read_table(ROOT / "links" / "nuplan_seg.parquet", columns=["uid", "log", "drive", "vehicle", "city", "start_us"]).to_pandas()
    mini = json.loads(IN_MINI.read_text())
    links = links[~links["log"].isin(mini["val"] + mini["test"])].sort_values("start_us", kind="stable").reset_index(drop=True)
    pairs = overlapping(links["start_us"].to_numpy(), links["vehicle"].to_numpy(), links["city"].to_numpy())
    wanted = set(links.loc[sorted({i for p in pairs for i in p}), "uid"].tolist())
    zero, start = int(links["start_us"].min()), dict(zip(links["uid"], links["start_us"], strict=True))
    path = {}
    for part in store.list_parts(nuplan.SPLIT, ROOT / "store"):
        for sc in store.read_part(nuplan.SPLIT, part, ROOT / "store", with_map=False):
            if int(sc.uid) in wanted:
                t = (start[int(sc.uid)] - zero) / 1e6 + np.asarray(sc.timestamps, dtype=float)
                path[int(sc.uid)] = t, np.asarray(sc.global_xy(int(sc.sdc_track_index)), dtype=float)
    uid, drive = links["uid"].to_numpy(), links["drive"].to_numpy()
    near = [(i, j, d) for i, j in pairs if (d := closest(path[int(uid[i])], path[int(uid[j])])) <= NEAR_M]
    out = {"what": f"pairs of drives whose recording cars came within {NEAR_M:g} m of each other at one instant (qc/nuplan_cars_that_met.py)",
           "segments": len(links), "pairs_of_segments_at_the_same_time": len(pairs), "pairs_of_segments_that_met": len(near),
           "segments_that_met": len({k for i, j, _ in near for k in (i, j)}),
           f"segments_within_{BESIDE_M:g}_m": len({k for i, j, d in near if d <= BESIDE_M for k in (i, j)}),
           "pairs_of_drives": sorted({tuple(sorted((drive[i], drive[j]))) for i, j, _ in near}),
           "uids": sorted({int(uid[k]) for i, j, _ in near for k in (i, j)})}
    print(json.dumps({k: v if not isinstance(v, list) else len(v) for k, v in out.items()}, indent=1))
    OUT.write_text(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

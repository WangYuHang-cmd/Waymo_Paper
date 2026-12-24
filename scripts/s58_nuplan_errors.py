"""Stage 58: what detection does to H3's measure on nuPlan (womdcut.seen_twice), an input of s62.

    python scripts/s58_nuplan_errors.py            # nuPlan val + test, without the logs that mini holds too

Read are the tracks of recording cars alone, each from its own log and as a detected vehicle in the log of another recording car that came near it
(prereg/nuplan_cars_that_met.json). No lane change, no gap and no response to one is read. Writes the windows (per-event data, not published) to
nuplan_valtest/derived/v1/cars_seen_twice.parquet, and to results/external/nuplan_cars_seen_twice.json the mean of seen - own in all, by the roughness of
the detected track, by distance, by direction and by how low the own value is; the same as it is foretold from the other half of the pairs of segments
(Detection.change, which knows roughness and direction but not the distance); and how late the detected boxes are (their offset along the car = that of a
standing car - delay x speed); and the same mean for H2's measure. Standard errors over pairs of segments. qc/nuplan_detection_check.py tests the correction
on followers whose answer is known.
"""
from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import external, nuplan, paths, store
from womdcut import seen_twice as st

ROOT = paths.FAST / "external" / "nuplan_valtest"
IN_MINI, MET = (paths.CODE / "prereg" / f"nuplan_{name}.json" for name in ("logs_in_mini", "cars_that_met"))
TABLE = ROOT / "derived" / "v1" / "cars_seen_twice.parquet"
OUT = paths.RESULTS / "external" / "nuplan_cars_seen_twice.json"
DISTANCES = (15.0, 30.0, 45.0, 60.0)           # m from the car that detects
BANDS = ("0_15_m", "15_30_m", "30_45_m", "45_60_m", "beyond_60_m")
MOVING = 0.5                                   # m/s
OWN = {"below_-1": (-np.inf, -1.0), "-1_to_-0.5": (-1.0, -0.5), "-0.5_to_-0.25": (-0.5, -0.25), "-0.25_to_0": (-0.25, 0.0), "above_0": (0.0, np.inf)}      # m/s2


def pairs(start: np.ndarray, uid: np.ndarray, vehicle: np.ndarray, city: np.ndarray, near: set[int], length_us: int = 20_000_000) -> list[tuple[int, int]]:
    """The pairs of segments of two vehicles in one city that overlap in time, among the segments `near`; start: us, in ascending order."""
    use, out = np.flatnonzero(np.isin(uid, list(near))), []
    for n, i in enumerate(use):
        for j in use[n + 1:]:
            if start[j] - start[i] >= length_us:
                break
            if vehicle[i] != vehicle[j] and city[i] == city[j]:
                out.append((int(i), int(j)))
    return out


def meetings() -> Iterator[tuple[int, pd.Series, pd.Series, tuple[store.ScenarioArrays, float, int, store.ScenarioArrays, float]]]:
    """Every recording car that another one detected: the number of the pair of segments, the rows of the link table of the segment that detected it and of its own,
    and the arguments of seen_twice.both_records."""
    links = pq.read_table(ROOT / "links" / "nuplan_seg.parquet", columns=["uid", "log", "drive", "vehicle", "city", "start_us"]).to_pandas()
    mini = json.loads(IN_MINI.read_text())
    links = links[~links["log"].isin(mini["val"] + mini["test"])].sort_values("start_us", kind="stable").reset_index(drop=True)
    uid, seconds = links["uid"].to_numpy(), (links["start_us"].to_numpy() - links["start_us"].min()) / 1e6
    root, index = ROOT / "store", store.read_index(nuplan.SPLIT, ROOT / "store")
    last: dict[int, store.ScenarioArrays] = {}

    def load(i: int) -> store.ScenarioArrays:
        if i not in last:
            if len(last) > 24:
                last.pop(next(iter(last)))
            last[i] = store.load_scenario(int(uid[i]), root=root, with_map=False, index=index)
        return last[i]

    found = pairs(links["start_us"].to_numpy(), uid, links["vehicle"].to_numpy(), links["city"].to_numpy(), set(json.loads(MET.read_text())["uids"]))
    for n, (i, j) in enumerate(found):
        for a, b in ((i, j), (j, i)):                                               # the car of b as a detected it
            k = st.track_of(load(a), seconds[a], load(b), seconds[b])
            if k is not None:
                yield n, links.loc[a], links.loc[b], (load(a), seconds[a], k, load(b), seconds[b])


def collect() -> pd.DataFrame:
    """The windows of every recording car that another one detected, with the number of the pair of segments."""
    rows = [x.assign(pair=n, vehicle=seen["vehicle"]) for n, _, seen, records in meetings() if len(x := st.windows(*records))]
    return pd.concat(rows, ignore_index=True)


def mean(v: np.ndarray, pair: np.ndarray) -> dict:
    if len(v) == 0:
        return {"windows": 0}
    code = np.unique(pair, return_inverse=True)[1]
    by = np.bincount(code, v - v.mean())
    return {"mean": round(float(v.mean()), 4), "se": round(float(np.sqrt((by ** 2).sum()) / len(v)), 4), "windows": len(v), "pairs_of_segments": int(code.max()) + 1}


def foretold(d: pd.DataFrame) -> np.ndarray:
    """seen - own of every window from the windows of the other half of the pairs (even and odd numbers), at its own roughness and direction."""
    out, half, kind = np.zeros(len(d)), d["pair"].to_numpy() % 2, st.kinds(d["rough"], d["same_way"])
    for h in (0, 1):
        i = half == h
        out[i] = st.Detection(d[~i]).change(d["own"].to_numpy()[i], np.eye(st.KINDS)[kind[i]])
    return out


def summary(d: pd.DataFrame) -> dict:
    v, other, pair, band = (d["seen"] - d["own"]).to_numpy(), foretold(d), d["pair"].to_numpy(), np.digitize(d["distance"], DISTANCES)
    moving, change, edges = (d["speed"] >= MOVING).to_numpy(), d["response"].to_numpy(float), (0.0, *st.ROUGH, np.inf)
    known = np.isfinite(change)
    of = {"all": moving, **{f"rough_{lo:g}_to_{hi:g}": moving & d["rough"].between(lo, hi, inclusive="left").to_numpy() for lo, hi in zip(edges[:-1], edges[1:], strict=True)},
          **{name: moving & (band == k) for k, name in enumerate(BANDS)},
          **{f"{'same' if w else 'other'}_way": moving & (d["same_way"] == w).to_numpy() for w in (True, False)},
          **{f"own_{name}": moving & d["own"].between(lo, hi, inclusive="left").to_numpy() for name, (lo, hi) in OWN.items()}}
    line = {name: np.polyfit(d["speed"][i], d["offset"][i], 1) for name, i in (("same_way", d["same_way"]), ("other_way", ~d["same_way"]))}
    return {"delay": {name: {"delay_s": round(float(-b), 4), "offset_of_a_standing_car_m": round(float(a), 3)} for name, (b, a) in line.items()}, "windows": len(d), "pairs_of_segments": int(d["pair"].nunique()), "vehicles": int(d["vehicle"].nunique()),
            "smallest_class": int(np.bincount(st.kinds(d["rough"], d["same_way"]), minlength=st.KINDS).min()),
            "seen_minus_own_of_moving_cars": {k: {**mean(v[i], pair[i]), "foretold_from_the_other_half": round(float(other[i].mean()), 4)} for k, i in of.items() if i.any()},
            "response_seen_minus_own": {k: mean(change[i & known], pair[i & known]) for k, i in of.items() if k in ("all", *BANDS)}}


def main() -> int:
    d = collect()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(d[["pair", "distance", "same_way", "rough", "speed", "own", "seen", "offset", "response"]], preserve_index=False), TABLE, compression="zstd")
    out = {"note": "nuPlan val + test: the lowest acceleration in 3 s (m/s2) of recording cars as others detected them less that by their own records", **summary(d)}
    print(json.dumps(out, indent=1))
    with open(OUT, "w") as fh:
        json.dump(external.stamp(out), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

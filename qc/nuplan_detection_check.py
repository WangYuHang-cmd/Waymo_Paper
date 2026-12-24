"""Does the correction of H3 on nuPlan (womdcut.seen_twice) add what detection takes away?

    python qc/nuplan_detection_check.py MINI            # results/external/nuplan_detection_check.json; MINI: the store root of nuPlan mini

Followers whose answer is known are made of the cars seen twice on val + test (scripts/s58_nuplan_errors.py): the car's own acceleration times one of DRIVING,
for other people may drive less smoothly than nuPlan's drivers, plus the error of its detection times one of ERRORS, for other cars may be detected less
well than the recording cars. Their windows are weighted to the distances, directions and speeds of the human followers of human cutters on mini, whose
responses are not looked at. What detection does to the lowest acceleration of these followers is known. The correction, made from the cars seen
twice of the other half of the pairs of drives, sees only their tracks, as it does those of real followers, and should add as much:

  left_over       what it adds less what detection does, m/s2: the error that H3 would have if nobody braked differently. `by_roughness` of the track and
                  direction, as the analysis does it, and `by_place` instead: classes of distance, direction and speed
  rougher         the roughness of the tracks against that of the cars seen twice as they are, at like places and speeds (ratio of geometric means): of the
                  made followers, and of the real followers of mini. It tells which rows of `left_over` are like nuPlan
  near            what detection adds to H3 by the ego's own track if nobody brakes differently, from the tracks of mini's followers within some distances of
                  the ego, both ways
No outcome of the ego and no lane change of val + test is read.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import external, paths, store
from womdcut import seen_twice as st


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s58, s62 = _script("s58_nuplan_errors"), _script("s62_nuplan_h1")
OUT = paths.RESULTS / "external" / "nuplan_detection_check.json"
DRIVING, ERRORS = (1.0, 1.3, 1.6), (0.9, 1.0, 1.1, 1.2, 1.3)
SPEEDS = len(st.SPEEDS) + 1
WHERE = (len(s58.DISTANCES) + 1) * 2                                                  # classes of distance and direction


def where(d: pd.DataFrame) -> np.ndarray:
    """The class of distance and direction."""
    return np.digitize(d["distance"], s58.DISTANCES) * 2 + d["same_way"].to_numpy(np.int64)


def speed(d: pd.DataFrame) -> np.ndarray:
    return np.digitize(d["speed"], st.SPEEDS)


def cars_seen_twice() -> tuple[pd.DataFrame, np.ndarray]:
    """The windows, and [windows, 4, steps]: own, own_more, seen, seen_more (seen_twice.both_records)."""
    rows, series = [], []
    for _, by, car, records in s58.meetings():
        d = st.both_records(*records)
        for a in np.flatnonzero(d["start"]):
            rows.append((" and ".join(sorted((str(by["drive"]), str(car["drive"])))), d["distance"][a], d["same_way"][a], d["speed"][a]))
            series.append(np.stack([d[k][a:a + st.STEPS] for k in ("own", "own_more", "seen", "seen_more")]).astype(np.float32))
    return pd.DataFrame(rows, columns=["drives", "distance", "same_way", "speed"]), np.stack(series)


def followers(root: Path) -> pd.DataFrame:
    """Distance, direction, speed and roughness of the track of the human followers of human cutters on mini, from the crossing on."""
    with s62.in_place_of_womd(root):
        ev = s62.s43.load()
        ev = s62.s44.measure(ev[~ev["is_sdc"] & ~ev["lag_is_sdc"]].reset_index(drop=True))
        ev, index = ev[ev["f_min_after"].notna()].reset_index(drop=True), store.read_index("nuplan_seg")
        track = st.as_detected(ev, lambda uid: store.load_scenario(uid, index=index, with_map=False))
    return track.assign(distance=ev["sdc_dist_lag_x"].to_numpy(float), speed=ev["lag_v_rear_x"].to_numpy(float), uid=ev["uid"].to_numpy())


def rough(more: np.ndarray) -> np.ndarray:
    return np.sqrt(np.nanmean(more.astype(float) ** 2, axis=1))


def like(d: pd.DataFrame, f: pd.DataFrame) -> np.ndarray:
    """Weights of the windows d that give them the places and speeds of the followers f; they add up to 1."""
    of, theirs = where(d) * SPEEDS + speed(d), where(f) * SPEEDS + speed(f)
    n, want = (np.bincount(x, minlength=WHERE * SPEEDS) for x in (of, theirs))
    w = (want / np.maximum(n, 1))[of]
    return w / w.sum()


def by_place(table: pd.DataFrame) -> st.Detection:
    """The correction by classes of distance, direction and speed."""
    return st.Detection(table, around=10, classes=(where(table) * SPEEDS + speed(table), WHERE * SPEEDS))


def of_places(share: np.ndarray, v: np.ndarray) -> np.ndarray:
    """[len(v), classes of by_place()]: the shares of distance and direction for cars in the classes of speed v."""
    return np.stack([(share[:, None] * (np.arange(SPEEDS) == s)).ravel() for s in range(SPEEDS)])[v]


def left_over(d: pd.DataFrame, series: np.ndarray, half: np.ndarray, f: pd.DataFrame, driving: float, errors: float) -> dict:
    """One row of the table: followers made of the windows of each half, corrected by the other half."""
    own, own_more, seen, seen_more = (series[:, k].astype(float) for k in range(4))
    low, detected = driving * own.min(1), (driving * own + errors * (seen - own)).min(1)
    track = rough(driving * own_more + errors * (seen_more - own_more))
    twice = d.assign(own=own.min(1), seen=seen.min(1), rough=rough(seen_more))
    out = []
    for h in (0, 1):
        i, others = half == h, twice[half != h]
        x, w = d[i], like(d[i], f)
        lowered, v = w @ (detected[i] - low[i]), speed(x)
        by_rough = st.Detection(others).change(low[i], st.shares(st.kinds(track[i], x["same_way"]), x["speed"].to_numpy(), x["speed"].to_numpy(), w))
        placed = by_place(others).change(low[i], of_places(np.bincount(where(x), w, minlength=WHERE), v))
        out.append((np.exp(w @ np.log(track[i] / twice["rough"].to_numpy()[i])), lowered, w @ by_rough - lowered, w @ placed - lowered))
    return dict(zip(("rougher", "detection_does", "by_roughness", "by_place"), (round(float(x), 4) for x in np.mean(out, axis=0)), strict=True))


def rougher(d: pd.DataFrame, track: np.ndarray, f: pd.DataFrame) -> dict:
    """The ratio of the geometric mean roughness of the followers f to that of the windows d at like places and speeds, with a 95% interval over segments."""
    of, theirs = where(d) * SPEEDS + speed(d), where(f) * SPEEDS + speed(f)
    mean = np.bincount(of, np.log(track), minlength=WHERE * SPEEDS) / np.maximum(np.bincount(of, minlength=WHERE * SPEEDS), 1)
    v = np.log(f["rough"].to_numpy()) - mean[theirs]
    se = float(np.sqrt((np.bincount(pd.factorize(f["uid"])[0], v - v.mean()) ** 2).sum()) / len(v))
    return {"followers": len(v), "ratio": round(float(np.exp(v.mean())), 3), "ci95": [round(float(np.exp(v.mean() + z * se)), 3) for z in (-1.96, 1.96)]}


def near(d: pd.DataFrame, series: np.ndarray, f: pd.DataFrame) -> dict:
    """The mean change() of cars that brake as the cars seen twice do at the places and speeds of the followers f within 15, 30, 45 m and of all, with these
    followers' roughness and with their places."""
    twice, out = d.assign(own=series[:, 0].min(1).astype(float), seen=series[:, 2].min(1).astype(float), rough=rough(series[:, 3])), {}
    for limit in (15.0, 30.0, 45.0, np.inf):
        x = f[f["distance"] <= limit] if np.isfinite(limit) else f
        w, own = like(d, x), twice["own"].to_numpy()
        rough_way = st.Detection(twice).change(own, st.shares(st.kinds(x["rough"], x["same_way"]), x["speed"].to_numpy(), d["speed"].to_numpy()))
        placed = by_place(twice).change(own, of_places(np.bincount(where(x), minlength=WHERE) / len(x), speed(d)))
        out["all" if np.isinf(limit) else f"within_{limit:g}_m"] = {"followers": len(x), "by_roughness": round(-float(w @ rough_way), 3), "by_place": round(-float(w @ placed), 3)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    a = ap.parse_args(argv)
    d, series = cars_seen_twice()
    f, half = followers(a.root), pd.factorize(d["drives"])[0] % 2
    out = {"note": "nuPlan: cars seen twice on val + test, followers of human cutters on mini", "windows": len(d), "pairs_of_drives": int(d["drives"].nunique()),
           "followers_of_mini": {"same_way": round(float(f["same_way"].mean()), 3), "rougher": rougher(d, rough(series[:, 3]), f)},
           "near": near(d, series, f),
           "left_over": {f"driving x {k:g}, errors x {e:g}": left_over(d, series, half, f, k, e) for k in DRIVING for e in ERRORS}}
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(external.stamp(out), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

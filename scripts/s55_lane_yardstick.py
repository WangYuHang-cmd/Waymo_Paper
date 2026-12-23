"""Stage 55: what deviation D4's control of the lane gives around human-driven vehicles, and how the SDC drives beside them. Development subset only.

    python scripts/s55_lane_yardstick.py            # results/dev/lane_yardstick.json

Post hoc, descriptive, for the reading of deviation D5 (womdcut.lane_match). Rows of the main comparison of D4: outside junctions, cutter
expected within 60 m of the SDC; no weights for lost records.

control    D4's control (womdcut.like_for_like.lane_control) sets the human followers 15 to 40 m ahead of the SDC in its lane against those in
           other lanes, within the instant. Here a vehicle H takes the place of the SDC: `the_sdc` itself (the control on file, without
           weights), `every_human_driver` that drives with the SDC, and those `beside_the_sdc`. Each H at each instant is a stratum of its own;
           places are measured along and across the SDC's heading; neither H nor its own cutters are among the followers. Vehicles count as H
           whether or not somebody could cut in ahead of them, as the control does not ask that of the SDC (`with_a_cutter` does).
           Standard errors over segments.
contrasts  Means over the instants with followers of both kinds, one value per follower: the speed of the follower and the room recorded ahead
           of the cutter in the target lane (ROOM m where no vehicle is on record there), for the SDC against the human followers beside it, and
           for human followers in the SDC's lane against those in the lane of a vehicle beside it, at the ranges of womdcut.lane_match (lanes told
           by the distance across the SDC's heading).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import clogit, paths, sample
from womdcut import lane_match as lm
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ROOM = 100.0
AROUND = ("the_sdc", "every_human_driver", "beside_the_sdc", "with_a_cutter")
OUTCOMES = ("completed", "attempts")
OUT = paths.CODE / "results" / "dev" / "lane_yardstick.json"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def vehicles(records: pd.DataFrame, at: pd.DataFrame) -> pd.DataFrame:
    """uid, step, object_id, is_sdc, lon, lat of the vehicles that drive with the SDC (the SDC too) at the instants `at` (uid, step)."""
    rec = records[records["uid"].isin(at["uid"].unique())]
    n = rec["grid_t"].map(len).to_numpy()
    f = {k: np.concatenate([np.asarray(v) for v in rec[k]]) if n.sum() else np.zeros(0) for k in ("grid_t", "with_sdc", "place_lon", "place_lat")}
    d = pd.DataFrame({**{k: np.repeat(rec[k].to_numpy(), n) for k in ("uid", "object_id", "is_sdc")}, "step": np.rint(f["grid_t"] * 10).astype(np.int64),
                      "lon": f["place_lon"].astype(float), "lat": f["place_lat"].astype(float)})
    return d[(f["with_sdc"] == 1)].merge(at.drop_duplicates(), on=["uid", "step"]).reset_index(drop=True)


def control(x: pd.DataFrame, h: pd.DataFrame, event: np.ndarray) -> dict | None:
    """The counted rows (like_for_like.table) of the control with each vehicle of h (uid, step, object_id, lon, lat) in the place of the SDC;
    x: rows of human followers with `now` (a code of segment x instant), event: which hold one. None without a useful stratum."""
    d = x.assign(event=event)[["now", "uid", "step", "cutter_id", "follower_id", "lon", "lat", "band", "event"]]
    m = d.merge(h.rename(columns={"object_id": "ref", "lon": "lon0", "lat": "lat0"})[["uid", "step", "ref", "lon0", "lat0"]], on=["uid", "step"])
    along = (m["lon"] - m["lon0"]).to_numpy()
    m = m[(m["cutter_id"] != m["ref"]).to_numpy() & (m["follower_id"] != m["ref"]).to_numpy() & (along > lfl.CONTROL[0]) & (along <= lfl.CONTROL[1])]
    if m.empty:
        return None
    own = np.abs((m["lat"] - m["lat0"]).to_numpy()) < rl.BESIDE_LAT
    stratum = m.groupby(["now", "ref"]).ngroup().to_numpy(np.int64)
    t = lfl.table(stratum, m["band"].to_numpy(np.int64) + lfl.BANDS * own, own, m["event"].to_numpy(), np.ones(len(m)), m["uid"].to_numpy(np.int64))
    return t if t["n"].size else None


def join(parts: list[dict]) -> dict:
    """Counted rows of parts without a common segment as one."""
    base = np.cumsum([0] + [int(t["stratum"].max()) + 1 for t in parts[:-1]])
    return {k: np.concatenate([t[k] + (b if k == "stratum" else 0) for t, b in zip(parts, base, strict=True)]) for k in parts[0]}


def ratio(t: dict) -> dict:
    own = t["kind"] >= lfl.BANDS
    r = lfl.coefficient(clogit.fit(np.column_stack([own, *lfl.band_columns(t["kind"] % lfl.BANDS)]), t["n"], t["d"], t["stratum"], t["unit"]))
    return {**r, "events_in_those_strata": {"in_its_lane": int(t["k"][own].sum()), "in_other_lanes": int(t["k"][~own].sum())},
            "segments_with_one": int(len(np.unique(t["unit"][t["k"] > 0])))}


def by_instant(x: pd.DataFrame, first: np.ndarray, second: np.ndarray, what: str) -> pd.DataFrame:
    """uid, a, b: the means of `what` over the followers `first` and `second` at each instant with both."""
    d = x.loc[first | second, ["uid", "now", "follower_id", what]].assign(first=first[first | second])
    d = d.groupby(["uid", "now", "first", "follower_id"])[what].mean().groupby(["uid", "now", "first"]).mean().unstack("first")
    return d.dropna().rename(columns={True: "a", False: "b"}).reset_index("uid") if d.shape[1] == 2 else pd.DataFrame({"uid": [], "a": [], "b": []})


def difference(d: pd.DataFrame) -> dict:
    """The mean difference a - b over the instants, standard error over segments."""
    v = d["a"].to_numpy() - d["b"].to_numpy()
    r = pd.Series(v - v.mean()).groupby(d["uid"].to_numpy()).sum().to_numpy()
    se = float(np.sqrt((r ** 2).sum()) / len(v))
    return {"first": round(float(d["a"].mean()), 3), "second": round(float(d["b"].mean()), 3), "difference": round(float(v.mean()), 3), "se": round(se, 3),
            "ci95": [round(float(v.mean() - 1.96 * se), 3), round(float(v.mean() + 1.96 * se), 3)], "instants": len(v), "segments": int(d["uid"].nunique())}


def main() -> int:
    if sample.name() != "dev":
        raise SystemExit("for the development subset")
    s46 = _script("s46_dev_cutin_checks")
    files, filters = s46.s45._paths()
    counts: dict = {o: {a: [] for a in AROUND} for o in OUTCOMES}
    means: dict = {}
    for path, d in zip(files, s46.s45.parts(), strict=True):
        h1 = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither")]
        raw, att, rec = s46.companions(path, filters)
        x = s46.alike(h1, raw, att, rec, s46.lane_changes(path)).assign(follower_id=h1["follower_id"].to_numpy(), speed=h1["v_f"].to_numpy(),
                                                                       room=h1["lead_gap"].fillna(ROOM).clip(upper=ROOM).to_numpy())
        x = x[((x["junction"] == 0) & (x["near"] == 1) & (x["group"] <= 2)).to_numpy()].reset_index(drop=True)
        if x.empty:
            continue
        x = x.assign(step=np.rint(x["t"].to_numpy(float) * 10).astype(np.int64), band=x["gb"] * lfl.SPEEDS + x["vb"])
        x["now"] = x.groupby(["uid", "step"]).ngroup()
        human, tried = (x["sdc"] == 0).to_numpy(), np.isfinite(x["touch"].to_numpy(float))
        for outcome, event, risk in (("completed", (x["y"] == 1).to_numpy(), human), ("attempts", tried, human & ~x["inside"].to_numpy(bool))):
            at = x.loc[risk & event, "now"].unique()
            rows = x[risk & x["now"].isin(at).to_numpy()]
            if rows.empty:
                continue
            v = vehicles(rec, rows[["uid", "step"]])
            people = v[~v["is_sdc"].to_numpy(bool)]
            who = {"the_sdc": v[v["is_sdc"].to_numpy(bool)], "every_human_driver": people,
                   "beside_the_sdc": people[(np.abs(people["lon"]) <= rl.BESIDE) & (np.abs(people["lat"]) >= rl.BESIDE_LAT)],
                   "with_a_cutter": people.merge(rows[["uid", "step", "follower_id"]].drop_duplicates().rename(columns={"follower_id": "object_id"}))}
            for name, h in who.items():
                t = control(rows, h, event[rows.index])
                if t is not None:
                    counts[outcome][name].append(t)
        lon, own, beside = x["lon"].to_numpy(), np.abs(x["lat"].to_numpy()) < rl.BESIDE_LAT, lfl.followers(x, "beside_sdc") & human
        lane = np.full(len(x), lm.UNTOLD)
        lane[human] = lm.tell_by_place(x[human], lm.beside_the_sdc(rec, x[["uid", "step"]]))
        sets = {"the_sdc_against_those_beside_it": (~human, beside)}
        for name, (low, high) in lm.RANGES.items():
            here = human & (lon > low) & (lon <= high)
            sets[f"its_lane_against_a_neighbours_{name}"] = here & own & (lane == 0), here & (lane == 1)
        for name, (a, b) in sets.items():
            for what in ("speed", "room"):
                means.setdefault(name, {}).setdefault(what, []).append(by_instant(x, a, b, what))
    res = {"note": sample.describe() + "; post hoc, descriptive, for the reading of deviation D5",
           "control": {o: {a: ratio(join(parts)) if parts else None for a, parts in c.items()} for o, c in counts.items()},
           "contrasts": {name: {what: difference(pd.concat(parts)) for what, parts in v.items()} for name, v in means.items()}}
    print(json.dumps(res, indent=1))
    with open(paths.CODE / "results" / "dev" / "cutin_checks.json") as fh:
        d4 = json.load(fh)["post_hoc_h1_like_for_like"]["lane_control"]["outside_junctions"]["completed_unweighted"]["conditional_logit"]
    if abs(res["control"]["completed"]["the_sdc"]["log_odds_ratio"] - d4["log_odds_ratio"]) > 1e-6:
        raise SystemExit(f"around the SDC this is not the control on file: {d4}")
    with open(OUT, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

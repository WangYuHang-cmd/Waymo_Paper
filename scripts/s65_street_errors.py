"""Stage 65: do segments of one street go together, and do drivers cut in ahead of the SDC, or into the lanes that it takes on every trip, or ahead of any
vehicle that is slower and has more room ahead of it? Deviations D6 and V4.

    python scripts/s65_street_errors.py --link SPLIT                  # where the segments lie and the SDC drives, in common coordinates: derived/streets/SPLIT*.parquet
    python scripts/s65_street_errors.py [--parts N]                   # development subset: results/dev/street_errors.json
    WOMD_SAMPLE=confirm WOMD_ALLOW_DEVIATION=D6 python scripts/s46_dev_cutin_checks.py        # held-out data: the guard reads them only from a
    WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V4 python scripts/s46_dev_cutin_checks.py     # script of the tag, which hands over to this one

Post hoc. All standard errors so far take the segments as independent, but WOMD's vehicles pass the same streets on many trips (womdcut.streets), and what
drivers like about a street they like on each. Here H1 to H5 and the comparisons of followers that are recorded alike (D4's main one and by place, D5's
lane model) are computed again as they are, with standard errors over
  segment         as on file, which every estimate and standard error must equal (to TOL); otherwise nothing is shown or written;
  street_<m>_m    stretches of street: squares of that size, by the quarter of the compass (CELLS; MAIN is the one that is read).
No estimate changes.

`explained`: what is left of the excess ahead of the SDC (womdcut.other_trips), in three sets of rows: D4's main comparison (`added`), all followers with their
place along the road (`by_place`), and D5's model of the lane (`lane`)
  habit    at equal habit: how often the SDC takes the lane of a follower on its other trips past that place
  speeds   at equal speeds: H1's bands hold the gap and the cutter's speed, not the follower's, and a driver who passes a slower vehicle may move in
           ahead of it whoever drives there
  room     with equal room ahead of the followers: a vehicle that wants to drive slower has more of it, and drivers move into room (s66)
  speeds_and_room, and all, which is read. Each comes with its change against the model without them; `case`: the reading of each set of rows, for the
           outcome READ (not on the validation split, where the habit is known too badly)
  nothing  the model before anything is held, which must equal those on file
  habit_in_classes, all_in_curves  other forms of the covariates
  apart, all_apart                 in `by_place`: the SDC at the instants with a human beside it and at the others by itself
  remains  development subset: how much of a liking for the lanes of the SDC stays in the odds ratios at equal habit, by simulated cut-ins
`streets_of_the_development_subset`: how many segments of the confirmation part lie on streets that the development subset has too
`driving`: how the SDC drives
  between     its speed and the room ahead of it, and those of the human followers beside it, over all instants with both (near rows outside junctions); a
              vehicle that is not on record cannot be ahead, so also the share with nobody on record within beside.FAR, and the room where both have somebody
  registered  `added` with the covariates of the registered hazard model (s45): those of its total model, as on file, and those of its direct one, which
              holds the closing speed and both accelerations as well (FASTER)

The tables of --link must be those of prereg/street_tables.json, for every sample.
--parts N: only the first N stored parts, a trial that writes nothing (development subset only).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import beside, clogit, drives, kerb, lane_match, other_trips, paths, sample, store, streets
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ON_FILE = {"dev": ("confirmatory.json", "lane_match.json", "cutin_checks.json"), "confirm": ("confirmatory.json", "lane_match.D5.json", "cutin_checks.D4.json"),
           "validation": ("confirmatory.json", "lane_match.V3.json", "cutin_checks.V2.json")}
SPLIT = sample.split() if hasattr(sample, "split") else "training_20s"        # the guard of the confirmation part (tag prereg-v1) has no split()
CELLS, MAIN = (100, 250, 500, 1000), 250                                    # m
TOL = 1e-6                                                                   # of an estimate and of a standard error, against those on file
PINNED = paths.CODE / "prereg" / "street_tables.json"                        # the sha256 of the tables of --link
OUTCOMES = ("completed", "attempts")
LANE = ("lane", "beyond_the_lane", "sdc_vs_beside")
READ = "completed"                                                           # the outcome by which `explained` is read
READS = {"added": ("added", "sdc"), "by_place": ("by_place", "sdc"), "lane": ("lane", "lane"), "beyond_the_lane": ("lane", "beyond_the_lane")}       # rows and ratio
FASTER = ("closing_lag", "a_f", "a_c_f")                                     # of s45: v_F - v_C and the accelerations of F and C, in DIRECT but not in TOTAL


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def link_file(split: str) -> Path:
    return paths.DERIVED / "streets" / f"{split}.parquet"


def pinned(split: str) -> dict[str, str]:
    """The sha256 of the two tables of a split; SystemExit if they are not those of PINNED: a wrong table would show in no estimate over segments."""
    out, want = {}, json.loads(PINNED.read_text())
    for p in (link_file(split), link_file(f"{split}_path")):
        with open(p, "rb") as fh:
            out[p.name] = hashlib.file_digest(fh, "sha256").hexdigest()
    if out != {k: want.get(k) for k in out}:
        raise SystemExit(f"{', '.join(out)} are not the tables that {PINNED.name} holds")
    return out


def units(split: str, uids: np.ndarray) -> dict[str, pd.Series]:
    """name -> (uid -> unit of the standard errors) for the segments of the sample."""
    d = pd.read_parquet(link_file(split)).set_index("uid").reindex(uids)
    if d["frame"].isna().any():
        raise SystemExit(f"{int(d['frame'].isna().sum())} segments are not in {link_file(split)}: run --link again")
    d = d.reset_index()
    return {"segment": pd.Series(np.arange(len(uids)), index=uids), **{f"street_{c}_m": streets.stretches(d, float(c)) for c in CELLS}}


def of_the_streets(unit: pd.Series, uids: np.ndarray) -> dict:
    """How the segments with rows of H1 are spread over the units."""
    n = unit.reindex(uids).value_counts().to_numpy()
    return {"units": len(n), "others_on_the_unit_of_a_segment": round(float((n ** 2).sum() / n.sum() - 1), 2), "largest": int(n.max())}


def shared_streets(known: pd.DataFrame) -> dict | None:
    """Of the segments of training_20s outside the development subset, the share whose stretch of street also holds development segments, by CELLS, and the median
    number of those. From the tables of the streets alone. known: drives.components()."""
    if SPLIT != "training_20s":
        return None
    d, dev = pd.read_parquet(link_file(SPLIT)), known.set_index("uid")["dev"]
    dev, out = dev.reindex(d["uid"]).to_numpy(bool), {}
    for c in CELLS:
        there = streets.stretches(d, float(c)).reindex(d["uid"]).to_numpy()
        n = pd.Series(dev.astype(int)).groupby(there).sum().reindex(there[~dev]).to_numpy()
        out[f"street_{c}_m"] = {"share": round(float((n > 0).mean()), 4), "median": float(np.median(n))}
    return out


def registered(s50, h1: list[tuple[np.ndarray, dict]], events: dict[str, pd.DataFrame], unit: pd.Series) -> dict:
    """H1 to H5 as s50 has them, clustered by unit: H1 by a bootstrap over the units, H2 to H5 by least squares."""
    uids, parts = np.concatenate([u for u, _ in h1]), [p for _, p in h1]
    code = pd.factorize(unit.reindex(uids))[0]
    if (code < 0).any():
        raise ValueError("a segment of the rows has no unit")
    whole = {k: sum(p[k] for p in parts) for k in ("strata_with_both", "segments_with_both", "e1_both", "e0_both")}
    whole |= {k: np.bincount(code, weights=np.concatenate([p[k] for p in parts])) for k in ("num", "den")}
    draws: list[float] = []
    r = s50.s46.mh_combine([whole], s50.BOOT, draws_out=draws)
    lb = np.log(np.asarray(draws))
    inf = whole["num"] / whole["num"].sum() - whole["den"] / whole["den"].sum()                         # what each unit adds to the log, to first order
    cutter, headway, follower = (events[k].assign(uid=events[k]["uid"].astype(np.int64).map(unit)) for k in ("human_cutter", "hc", "human_follower"))
    first = {"se_linear": math.sqrt(len(inf) / (len(inf) - 1) * np.square(inf).sum())}
    return s50.decide({"H1": {"estimate": r["log_odds_ratio"], "se": float(np.std(lb[np.isfinite(lb)], ddof=1)), **first},
                       "H2": s50.ols(cutter, "follower_is_sdc", "response"), "H3": s50.ols(cutter, "follower_is_sdc", "f_min_after"),
                       "H4": s50.ols(headway, "follower_is_sdc", "open_3", thw0="thw_0"), "H5": s50.ols(follower, "cutter_is_sdc", "response")})


def alike(acc: dict, near: dict, unit: pd.Series) -> dict:
    """The comparisons of followers that are recorded alike."""
    rows, weigh = lane_match.frames(acc, unit), {k: lane_match.curves(acc["records"], k) for k in lane_match.SOURCES}
    by_place = beside.Comparison(near, unit)
    out = {}
    for o in OUTCOMES:
        q = lane_match.together(rows["together"], weigh, lane_match.ALONG["ahead"], "map", o)
        out[o] = {"added": lane_match.alone(rows["main"], weigh["main"], o), "by_place": by_place.odds("along_the_road", o), **{k: q[k] for k in LANE}}
    return out


def with_both(s55, x: pd.DataFrame, column: str) -> pd.DataFrame:
    """uid, a, b: a column (`speed`, `gap`) of the SDC and the mean of those of the human followers beside it at each instant of a part with both."""
    d = x[((x["junction"] == 0) & (x["near"] == 1)).to_numpy()]
    d = d.assign(step=np.rint(d["t"].to_numpy(float) * 10).astype(np.int64))
    d["now"], sdc = d.groupby(["uid", "step"]).ngroup(), (d["sdc"] == 1).to_numpy()
    return s55.by_instant(d, sdc, lfl.followers(d, "beside_sdc") & ~sdc, column)


def with_covariates(main: pd.DataFrame, weigh: tuple[np.ndarray, np.ndarray], outcome: str) -> dict:
    """D4's main comparison, every row by itself, with the covariates of the total model of s45 and with those of its direct one."""
    event, w, risk = lfl.outcomes(main, *rl.weights(main, *weigh))[outcome]
    now, sdc = lfl.instants(main), (main["sdc"] == 1).to_numpy()
    i = np.flatnonzero(risk)[lfl.useful(now[risk], sdc[risk], event[risk])]
    d = main.iloc[i]
    x = np.column_stack([sdc[i], *lfl.band_columns(d["band"].to_numpy(np.int64)), d[[*lfl.COVARIATES, *FASTER]].to_numpy(float)]).astype(float)
    fits = [clogit.fit(z, np.ones(len(i)), (event * w)[i], now[i], d["unit"].to_numpy(), each=True) for z in (x[:, :-len(FASTER)], x)]
    return {**{k: other_trips.level(f, 0) for k, f in zip(("total", "direct"), fits, strict=True)}, "above_the_total": other_trips.change(*fits[::-1], 0, 0)}


def explained(c: other_trips.Trips, unit: dict[str, pd.Series], lane: dict[str, pd.DataFrame], weigh: dict) -> dict:
    """What is left of the excess at equal habit, speeds and room, over each of the units, in D4's main comparison, by place and in D5's model of the lane, and
    the cases of the reading, by the model that is read and by its companion. lane: the rows of the last by unit; weigh: their curves."""
    over = {k: {o: {**{rows: c.models(rows, o, u) for rows in other_trips.ROWS}, "lane": other_trips.lane_models(lane[k], weigh, o)} for o in OUTCOMES} for k, u in unit.items()}
    cases = {k: {m: other_trips.case([v[READ][rows] for v in over.values()], of, m) for m in (other_trips.READ, "all_in_curves")} for k, (rows, of) in READS.items()}
    return {"habits": c.habits(), "over": over, **({} if sample.name() == "validation" else {"case": cases})}


def off(r: dict, old: dict, names: tuple[str, str] = ("log_odds_ratio", "se")) -> bool:
    """Whether the estimate or the standard error of r is missing or not that of `old`."""
    return any(r.get(k) is None or not abs(r[k] - old[k]) <= TOL for k in names)


def differs(res: dict, h: dict, lane: dict, before: dict) -> list[str]:
    """What is not as on file when the segments are the units. h: s50's hypotheses; lane: s54's result; before: of explained(), over segments."""
    bad = [k for k, r in res["registered"].items() if off(r, h[k], ("estimate", "se"))]
    for o in OUTCOMES:
        old = {"added": lane["main"][o], "by_place": lane["lanes_to_the_kerb"][o]["along_the_road"], **{k: lane["together"]["ahead"]["map"][o][k] for k in LANE}}
        new = [*res["alike"][o].items(), *((k, before[o][k]["nothing"]["sdc"]) for k in ("added", "by_place")), *((k, before[o]["lane"]["nothing"][k]) for k in LANE)]
        bad += [f"{k} ({o})" for k, r in new if off(r, old[k])]
    return bad


def total_differs(registered: dict, checks: dict) -> list[str]:
    """The outcomes for which `added` with the covariates of the total model is not as in s46's file (D4's conditional_logit_adjusted)."""
    old = checks["post_hoc_h1_like_for_like"]["designs"]["outside_junctions"]["beside_sdc"]
    return [f"added with covariates ({o})" for o, r in registered.items() if off(r["total"], old[o]["conditional_logit_adjusted"])]


def write(out_file: Path, res: dict) -> None:
    """The whole file or none: one that is cut off would stand in the way of a frozen run that is started again."""
    part = out_file.with_suffix(".part")
    part.write_text(json.dumps(sample.stamp(res), indent=1))
    part.replace(out_file)


def growth(by_unit: dict) -> dict:
    """The standard errors over each unit against those over segments; for H1 the linear ones, because the bootstrap has a noise of its own (some 2%)."""
    def errors(r: dict) -> dict:
        return {**{k: v.get("se_linear", v["se"]) for k, v in r["registered"].items()}, **{f"{k} ({o})": v["se"] for o in OUTCOMES for k, v in r["alike"][o].items()}}

    one = errors(by_unit["segment"])
    return {name: {k: round(v / one[k], 3) for k, v in errors(r).items() if v and one[k] and math.isfinite(v)} for name, r in by_unit.items() if name != "segment"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=None)
    ap.add_argument("--link", default=None)
    a = ap.parse_args(argv)
    if a.link:                                                              # maps and the SDC's own place alone, of every segment of the split
        if link_file(a.link).exists():
            raise SystemExit(f"{link_file(a.link)} exists")
        link_file(a.link).parent.mkdir(parents=True, exist_ok=True)
        d = streets.table(a.link)
        d.to_parquet(link_file(a.link))
        print(len(d), "segments in", d["frame"].nunique(), "frames; the largest", d["frame"].value_counts().head(8).tolist())
        q = streets.path_table(a.link, d)
        q.to_parquet(link_file(f"{a.link}_path"))
        print(len(q), "points of the SDC's paths")
        return 0
    if a.parts is not None and sample.name() != "dev":
        raise SystemExit("--parts is for the development subset")
    out_file, tables = sample.output_file("street_errors.json"), pinned(SPLIT)          # refuses before any work if a frozen result exists
    s50 = _script("s50_confirmatory")
    s46, index, known = s50.s46, store.read_index(SPLIT), drives.components(SPLIT)
    unit = units(SPLIT, known.loc[sample.keep(known["dev"].to_numpy()), "uid"].to_numpy(np.int64))
    tell, count = lane_match.from_store(index), kerb.from_store(index)
    s55 = _script("s55_lane_yardstick")
    acc, near, h1, driving = {}, {}, [], {k: [] for k in ("speed_m_s", "room_ahead_m", "nobody_ahead_on_record", "room_ahead_where_both_have_somebody_m")}
    files, filters = s46.s45._paths()
    if isinstance(filters, bool):                                           # the branch of the frozen code: the flag of the subset, not the filter
        filters = [("dev", "==", filters)]
    for path, d in zip(files[:a.parts], s46.s45.parts(), strict=False):
        rows = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither")]
        h1.append((pd.unique(rows["uid"]).astype(np.int64), s46.mh_segments(rows)))
        raw, att, rec = s46.companions(path, filters)
        x = s46.alike(rows, raw, att, rec, s46.lane_changes(path))
        more = {"follower_id": rows["follower_id"].to_numpy(), "speed": rows["v_f"].to_numpy(float), "gap": beside.room_ahead(rows, rec), **{k: rows[k].to_numpy(float) for k in FASTER}}
        wide = x.assign(**more)
        lane_match.collect(acc, wide, rec, tell)
        nobody = wide["gap"] >= beside.FAR
        for v, (of, column) in zip(driving.values(), ((wide, "speed"), (wide, "gap"), (wide.assign(nobody=nobody.astype(float)), "nobody"), (wide[~nobody], "gap")), strict=True):
            v.append(with_both(s55, of, column))
        beside.collect(near, rows, x, rec, count)
    ev = s50.s44.measure(s50.s43.load())
    cutter = ev[~ev["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    events = {"human_cutter": cutter, "human_follower": ev[~ev["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"]),
              "hc": s50.s48.measure(cutter[[c for c in cutter.columns if c not in ("a_before", "a_during", "response")]])}
    by_unit = {name: {"registered": registered(s50, h1, events, u), "alike": alike(acc, near, u)} for name, u in unit.items()}
    uids, driving, main_unit = np.concatenate([u for u, _ in h1]), {k: pd.concat(v) for k, v in driving.items()}, f"street_{MAIN}_m"
    two = {k: unit[k] for k in ("segment", main_unit)}
    weigh, frames = {k: lane_match.curves(acc["records"], k) for k in lane_match.SOURCES}, {k: lane_match.frames(acc, u) for k, u in two.items()}
    between = {name: {k: {"units" if m == "segments" else m: v for m, v in s55.difference(d.assign(uid=d["uid"].map(u))).items()} for k, u in two.items()} for name, d in driving.items()}
    registered_ones = {k: {o: with_covariates(f["main"], weigh["main"], o) for o in OUTCOMES} for k, f in frames.items()}
    trips = other_trips.Trips(near, pd.read_parquet(link_file(f"{SPLIT}_path")), pd.read_parquet(link_file(SPLIT)), known.set_index("uid")["drive"])
    lane = trips.held(frames["segment"]["together"])
    what = explained(trips, two, {k: lane.assign(unit=f["together"]["unit"]) for k, f in frames.items()}, weigh)
    if sample.name() == "dev":                                             # simulated cut-ins: how much of a liking for the lanes of the SDC the habit takes out
        what["remains"] = {o: {**{rows: trips.remains(rows, o) for rows in other_trips.ROWS}, **trips.remains_in_the_lane(lane, weigh, o)} for o in OUTCOMES}
    res = {"note": sample.describe() + "; post hoc, deviations D6 and V4", "main_unit": main_unit,
           "units": {name: of_the_streets(u, uids) for name, u in unit.items()}, "streets_of_the_development_subset": shared_streets(known),
           "growth_of_the_standard_errors": growth(by_unit), "over": by_unit, "explained": what,
           "driving": {"between": between, "registered": registered_ones}, "street_tables_sha256": tables}
    if a.parts is None:
        here = paths.CODE / "results" / sample.name()
        files = [json.loads((here / name).read_text()) for name in ON_FILE[sample.name()]]
        if bad := differs(by_unit["segment"], files[0]["hypotheses"], files[1], what["over"]["segment"]) + total_differs(registered_ones["segment"], files[2]):
            raise SystemExit(f"not as on file: {', '.join(bad)}. Nothing is shown or written.")
        write(out_file, res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 63: by how much does the viewpoint of a recording vehicle inflate H1's odds ratio, do the corrections for lost records
remove that, and is an effect of known size still there afterwards? A bench on TGSIM (prereg/EXTERNAL_PLAN.md, section 4).

    python scripts/s63_tgsim_bench.py [--workers 3] [--max-cars 2500]

TGSIM films every vehicle from outside by one method, so nothing distinguishes one car from another. A scene is 20 s around one
human-driven car, the reference, which takes the place of WOMD's SDC (womdcut/tgsim.py, radius SCENE_M). The same scene is
analysed as TGSIM shows it (`complete`) and as the reference would have recorded it (womdcut/vantage.py, SETTINGS; DRAWS draws
of the random parts), with the code of the WOMD analyses. WOMD_EXTERNAL (womdcut/external.py): dev, the default, reads the
development site only; final reads all sites and takes no arguments.

Runs      those that tgsim.usable() accepts, from the road files alone.
Windows   womdcut/window_design.py: every car once at random and once per cut-in ahead of it, with weights; at most --max-cars
          cars per site; seed SEED.
Rows      H1's: one row per opportunity as scripts/s22_opportunity.py builds and scripts/s45_dev_cutin_hazard.py selects them,
          cutter C not the reference, follower F fully behind, C within 60 m of the reference. In every setting alike a row
          is dropped if C or F is one of the project's automated cars or touches a marked row of the clean scene
          (tgsim.MASKS) between MARKS_FROM and MARKS_TO about the row's instant t: that covers a lane change that starts at the
          row, and rows with and without one are treated alike. A row (C, side, t) is also dropped in every setting if this holds
          for its C or F in `complete`: hiding a follower that is left out must not hand its row to the vehicle behind it.
          Every follower should drive with the reference here (womdcut.attempts.WITH_SDC); rows for which that fails are counted.
Loss      the columns of womdcut/record_loss.py for these rows: how long the cutter stays on record, what its cut-in needed, when
          it touches the line; near rows and cells.
Truth     every cut-in of a setting is looked up in `complete` by vehicle, side and crossing time (MATCH_S): was the follower
          there the reference? Without a match the setting's own follower counts. The planted effect of the read-outs uses it.
Responses for every lane change of `complete` with one human-driven follower at onset and crossing, or the reference as follower
          (the events of s43 and s44: outside junctions, onset observed, gap at onset 0-40 m; cutter not the reference; no marked
          row from the first to the last instant that s44 reads): the follower's a_before, a_during, response (H2) and
          f_min_after (H3) of s44 from the clean track; from its track in RESPONSE_SETTINGS at the same t_on and t_x; and from
          there at the t_on and t_x of the lane change as that setting shows it, if it shows it with the same follower.

Scenes are computed in chunks by worker processes; their tables (TABLES) are stored under WOMD_FAST_ROOT/external/tgsim/bench/<mode>/
<key>/ with their sha256. The key is a hash of the code of the scenes, of what it reads and of the windows, so a run resumes where
it stopped and never mixes versions; a chunk is used again only if its tables have the recorded sha256. The results are computed
by womdcut/bench_results.py, which documents them, and written to tgsim_bench.json.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import bench_results, external, gaps, ingest, manifest, opportunity, paths, tgsim, vantage, window_design
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import record_loss as rl
from womdcut.scenario import ScenarioArrays


def _script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s44 = _script("s44", "s44_dev_response_dynamics.py")
s46 = _script("s46", "s46_dev_cutin_checks.py")
s45 = s46.s45

SEED = 20261221
MAX_CARS = 2500                    # per site
SCENE_M = 150.0                    # m: a cutter 60 m from the reference, its follower 60 m behind it, and their next seconds
DRAWS = 5
CHUNK = 24                         # windows per task
MARKS_FROM, MARKS_TO = -1.0, 6.0   # s about the instant of a row
MATCH_S = 2.0                      # s between the crossings of one lane change in two views
RANDOM = tuple(q.name for q in vantage.SETTINGS.values() if q.random)
VIEWS = (("complete", 0), ("range", 0), *((name, k) for k in range(DRAWS) for name in RANDOM))      # the first is the clean scene
RESPONSE_SETTINGS = ("errors", "womd", vantage.STRESS_ERRORS.name)
MEASURES = ("a_before", "a_during", "response", "f_min_after")
STATES = ("kept",                  # a cut-in of H1 in both views, ahead of the same kind of follower
          "other_follower_kind",   # in both views, ahead of the reference in only one
          "not_a_row",             # the lane change is found, but no row of H1 has it (no follower, onset unseen, too far ...)
          "not_found",             # the lane change is not found
          "gained_real",           # only in this setting; the lane change exists in the clean view, outside H1's rows
          "gained_spurious")       # only in this setting; the clean view has no such lane change
STEP_BANDS = (15.0, 30.0, 45.0, 60.0)     # m, distance bands of the vehicle-steps (the last one open)
COUNTED = ("rows", "near_rows", "cut_ins", "other_direction")
LOST = ("in_range", "absent", "occluded", "lost")
TABLES = ("scenes", "moves", "strata", "ends", "counts", "cut_ins", "losses", "responses")


# ---- one scene in one setting ---------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """One scene as one setting shows it, through the pipeline of the WOMD analyses."""

    s: ScenarioArrays
    k: km.Kinematics
    changes: list[dict]        # valid lane changes of womdcut.lanechange.detect with the measures of womdcut.gaps
    tables: dict[str, pd.DataFrame]      # COLUMNS of: `rows`, womdcut.opportunity.rows, the full risk set; `events`, all lane changes
    #                                      of detect; `attempts` and `records` of womdcut.attempts; uid = the number of the view


COLUMNS = {"rows": [c for c in s45.LEAN if c not in ("uid", "dev")], "events": ["object_id", "t_on", "t_x", "valid"],
           "attempts": ["cutter_id", "side", "corridor_b", "t_on", "t_reach"],
           "records": ["object_id", "length", "run_start", "run_end", "t_last", "grid_t", "with_sdc", "expected_dist"]}


def see(s: ScenarioArrays, g: lg.LaneGraph, number: int = 0) -> View:
    """Kinematics, lanes, lane changes, opportunity rows, attempts and records: the calls of s20, s22 and s25."""
    k = km.smooth(s)
    a = la.associate(s, g, k)
    events = lc.detect(s, g, k, a)
    changes = [{**ev, **gaps.measure(s, g, k, a, ev)} for ev in events if ev["valid"] and np.isfinite(ev["t_x"])]
    found = {"rows": opportunity.rows(s, g, k, a, changes, keep_other=1.0), "events": events, "attempts": at.attempts(s, g, k, a, events),
             "records": at.vehicle_records(s, k)}
    return View(s, k, changes, {what: pd.DataFrame([(number, *(r[c] for c in columns)) for r in found[what]], columns=["uid", *columns])
                                for what, columns in COLUMNS.items()})


class Marks:
    """What must not count in a scene: the project's automated cars at any time, any vehicle while it touches a marked row."""

    def __init__(self, s: ScenarioArrays) -> None:
        marked = np.any([s.extra[c] for c in tgsim.MASKS], axis=0)
        order = np.argsort(s.object_id)
        self.ids, self.automated = s.object_id[order], s.extra["automated"][order]
        self.before = np.concatenate([np.zeros((s.n_tracks, 1), int), np.cumsum(marked, axis=1)], axis=1)[order]

    def hit(self, vehicles, t_from, t_to) -> np.ndarray:
        """For each vehicle (its number in the clean scene) whether it is automated or has a marked row between the times t_from
        and t_to of the scene (s, both included; parts outside the scene do not count)."""
        i = np.searchsorted(self.ids, vehicles)
        n = self.before.shape[1] - 1
        a = np.clip(np.ceil(np.asarray(t_from) / tgsim.STEP_S - 1e-6).astype(int), 0, n)
        b = np.clip(np.floor(np.asarray(t_to) / tgsim.STEP_S + 1e-6).astype(int) + 1, 0, n)
        return self.automated[i] | (self.before[i, np.maximum(a, b)] > self.before[i, a])


# ---- rows -----------------------------------------------------------------------------------------

def opportunities(raw: pd.DataFrame, marks: Marks) -> pd.DataFrame:
    """One row per opportunity of all views, every lag gap, with cutter and follower (vehicles of the clean scene) and `out`: the row
    must not count (module docstring, Rows). raw: the opportunity rows of the views, uid 0 being `complete`."""
    if not (raw["weight"] == 1.0).all():
        raise ValueError("expected the full risk set: every weight 1")
    ok = (raw["lag_gap"] > 0) & np.isfinite(raw["v_c"].astype(float)) & np.isfinite(raw["v_f"].astype(float))
    d = opportunity.one_row_per_opportunity(raw, prefer=ok) if len(raw) else raw
    t = d["t"].to_numpy(float)
    d = d.assign(cutter=vantage.source_id(d["cutter_id"].to_numpy(int)), follower=vantage.source_id(d["follower_id"].to_numpy(int)),
                 step=np.rint(t / tgsim.STEP_S).astype(int))
    hit = marks.hit(d["cutter"], t + MARKS_FROM, t + MARKS_TO) | marks.hit(d["follower"], t + MARKS_FROM, t + MARKS_TO)
    place = pd.MultiIndex.from_frame(d[["cutter", "side", "step"]])
    return d.assign(out=hit | place.isin(place[hit & (d["uid"] == 0).to_numpy()]))


def h1_rows(d: pd.DataFrame) -> pd.DataFrame:
    """The rows of H1 among opportunities(): those that s45._part, s45._derive and s50 would keep, without the rows that must not
    count; with the bands of H1's strata (gb lag gap, vb cutter speed) and db (cutter's distance from the reference)."""
    d = d[~d["cutter_is_sdc"].astype(bool) & (d["lag_gap"] > 0) & np.isfinite(d["v_c"].astype(float)) & np.isfinite(d["v_f"].astype(float))]
    d = s45._derive(d.copy(), lean=True)
    d = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither") & ~d["out"]].reset_index(drop=True)
    return d.assign(gb=np.digitize(d["lag_gap"], s46.GAP_CUTS), vb=np.digitize(d["v_c"], s46.SPEED_CUTS),
                    db=np.digitize(d["sdc_dist"].to_numpy(float), s46.DIST_BANDS))


def same_change(d: pd.DataFrame, among: pd.DataFrame) -> np.ndarray:
    """For each row of d the position in `among` of the same lane change (cutter, side, crossing t_x within MATCH_S; the nearest in
    time), -1 if there is none."""
    out = np.full(len(d), -1)
    c, t, side = among["cutter"].to_numpy(), among["t_x"].to_numpy(float), among["side"].to_numpy()
    for i, r in enumerate(d.itertuples()):
        gap = np.where((c == r.cutter) & (side == r.side), np.abs(t - r.t_x), np.inf)
        if gap.size and gap.min() <= MATCH_S:
            out[i] = int(gap.argmin())
    return out


def lane_changes(v: View) -> pd.DataFrame:
    """cutter (vehicle of the clean scene), t_x and side of every valid lane change of a view."""
    return pd.DataFrame([(int(vantage.source_id(ev["object_id"])), float(ev["t_x"]), str(ev["side"])) for ev in v.changes],
                        columns=["cutter", "t_x", "side"])


def ahead_of_ref(cuts: pd.DataFrame, everything: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """For the rows with a cut-in `cuts` whether the reference is the follower of the same lane change in `complete` (Truth in the module
    docstring): among all rows with a cut-in there, whatever their gap or distance; without a match, of the row itself."""
    first = everything[(everything["uid"] == 0) & everything["y_on"].astype(bool)].assign(y=1)
    first = first.assign(t_x=rl.needed(first, events) - lc.DWELL_S + first["t"])
    match = same_change(cuts, first)
    return pd.Series(np.where(match >= 0, np.append(first["follower_is_sdc"].astype(int), -1)[match], cuts["sdc"]) == 1, index=cuts.index)


def compare(clean: pd.DataFrame, clean_changes: pd.DataFrame, seen: pd.DataFrame, seen_changes: pd.DataFrame) -> pd.DataFrame:
    """state (STATES), sdc and db of every cut-in of H1 in the clean view (`clean`, those of the clean view) and of those that only
    another view (`seen`) has (its own sdc and db)."""
    at_, changed = same_change(clean, seen), same_change(clean, seen_changes) >= 0
    kind = np.append(seen["sdc"].to_numpy(int), -1)[at_]         # -1 (the appended entry) where it is not found
    state = np.where(at_ >= 0, np.where(kind == clean["sdc"].to_numpy(int), "kept", "other_follower_kind"),
                     np.where(changed, "not_a_row", "not_found"))
    gained = seen[same_change(seen, clean) < 0]
    real = same_change(gained, clean_changes) >= 0
    return pd.concat([clean.assign(state=state), gained.assign(state=np.where(real, "gained_real", "gained_spurious"))]
                     )[["state", "sdc", "db"]].astype({"state": str, "sdc": int, "db": int})


# ---- responses of the followers -------------------------------------------------------------------

def follower_measures(k: km.Kinematics, t: np.ndarray, f: int, t_on: float, t_x: float) -> dict[str, float]:
    """a_before, a_during, response and f_min_after of the follower on track f, as s44.measure computes them; NaN where the track
    does not cover the time a measure needs or where there is none (f < 0)."""
    out = dict.fromkeys(MEASURES, float("nan"))
    if f < 0:
        return out
    d, v = t_x - t_on, k.speed[f]
    if s44.covered(t, v, t_on - d, t_x):
        v0, v1, v2 = (s44.speed_at(t, v, time) for time in (t_on - d, t_on, t_x))
        out |= {"a_before": (v1 - v0) / d, "a_during": (v2 - v1) / d}
        out["response"] = out["a_during"] - out["a_before"]
    if s44.covered(t, v, t_x, t_x + s44.AFTER):
        acc = s44.long_acc(k, f)[(t >= t_x - 1e-9) & (t <= t_x + s44.AFTER + 1e-9)]
        if np.isfinite(acc).any():
            out["f_min_after"] = float(np.nanmin(acc))
    return out


def response_events(v: View, marks: Marks | None = None) -> pd.DataFrame:
    """The lane changes of a view that s43.load would keep and whose cutter is not the reference: cutter and follower (vehicles of the
    clean scene), follower_track, side, t_on, t_x. marks: without those in which one of the two must not count from the first to
    the last instant that s44 reads."""
    out = []
    for ev in v.changes:
        if (not ev["junction"] and not ev["t_on_censored"] and ev["lag_track"] >= 0 and ev["lag_id_on"] == ev["lag_id"]
                and 0 < ev["lag_gap_path_on"] <= 40 and ev["track_index"] != v.s.sdc_track_index
                and np.isfinite([ev[c] for c in ("lag_v_rear_on", "lag_v_rear_x", "lag_closing_on", "t_x", "t_on")]).all()):
            out.append((*vantage.source_id([ev["object_id"], ev["lag_id"]]).tolist(), int(ev["lag_track"]), str(ev["side"]),
                        float(ev["t_on"]), float(ev["t_x"])))
    d = pd.DataFrame(out, columns=["cutter", "follower", "follower_track", "side", "t_on", "t_x"])
    if marks is None:
        return d
    a, b = 2 * d["t_on"] - d["t_x"], d["t_x"] + s44.AFTER
    return d[~(marks.hit(d["cutter"], a, b) | marks.hit(d["follower"], a, b))]


def track_at(s: ScenarioArrays, vehicle: int, time: float) -> int:
    """The track of a vehicle of the clean scene that has a state at the step nearest to `time`, -1 if none has."""
    u = int(np.argmin(np.abs(s.timestamps - time)))
    i = np.flatnonzero((vantage.source_id(s.object_id) == vehicle) & s.valid[:, u])
    return int(i[0]) if i.size else -1


def responses(clean: View, events: pd.DataFrame, setting: str, v: View) -> list[dict]:
    """The followers' measures from their clean tracks (clean_*), from their tracks in view v at the same times (seen_*) and at the
    times of the same lane change as v shows it (own_*; found: v has it among its response_events with this follower)."""
    t, ref = clean.s.timestamps.astype(float), clean.s.sdc_track_index
    theirs = response_events(v)
    where = same_change(events, theirs)
    out = []
    for r, j in zip(events.itertuples(), where, strict=True):
        apart = np.hypot(*(clean.k.pos[r.follower_track] - clean.k.pos[ref]).T)
        ok = np.isfinite(apart)
        found = j >= 0 and theirs["follower"].iloc[j] == r.follower
        on, x = (theirs["t_on"].iloc[j], theirs["t_x"].iloc[j]) if found else (np.nan, np.nan)
        measured = {"clean": follower_measures(clean.k, t, r.follower_track, r.t_on, r.t_x),
                    "seen": follower_measures(v.k, t, track_at(v.s, r.follower, r.t_x), r.t_on, r.t_x),
                    "own": follower_measures(v.k, t, theirs["follower_track"].iloc[j] if found else -1, on, x)}
        out.append({"setting": setting, "sdc": int(r.follower_track == ref), "distance": float(np.interp(r.t_x, t[ok], apart[ok])),
                    "found": bool(found), "t_on_error": on - r.t_on, "t_x_error": x - r.t_x,
                    **{f"{of}_{m}": value for of, q in measured.items() for m, value in q.items()}})
    return out


# ---- a scene --------------------------------------------------------------------------------------

def steps_lost(s: ScenarioArrays) -> np.ndarray:
    """[5, 4] vehicle-steps by distance band: within the range, and of those absent, occluded and either (vantage V3, V4)."""
    v = s.extra["vantage"]
    m = v["in_range"]
    band = np.digitize(v["distance"][m], STEP_BANDS)
    return np.stack([np.bincount(band, w, minlength=5) for w in (None, v["absent"][m], v["occluded"][m], (v["absent"] | v["occluded"])[m])], axis=1)


def compact(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """What the results need of the rows of one scene in all its views (`x`: rl.columns with setting, draw, sdc_dist, ahead_of_ref):
    moves      the rows with a cut-in or an attempt
    strata     rows without a cut-in in the strata of H1 that hold both kinds of follower and a cut-in, by setting, draw, stratum (gb,
               vb), db, near and sdc: no other stratum adds to a Mantel-Haenszel sum, nor to one over fewer rows or finer strata
    ends       rl.counts of the rows by setting and cell, all (lost = 0) and lost records (lost = 1), draws added up; zeros left out
    counts     COUNTED by setting, sdc and db, draws added up: rows, near rows, cut-ins, rows whose follower does not drive with the
               reference"""
    by = x.groupby(["uid", "gb", "vb"])
    both = (by["y"].transform("max") == 1) & (by["sdc"].transform("max") > by["sdc"].transform("min"))
    ends = []
    for (name, cell), q in x.groupby(["setting", "cell"]):
        n = rl.counts(q["left"].to_numpy(), q["lost"].to_numpy())
        lost, k = np.nonzero(n)
        ends.append(pd.DataFrame({"setting": name, "cell": int(cell), "lost": lost, "k": k, "n": n[lost, k]}))
    counted = x.assign(rows=1, near_rows=x["near"], cut_ins=x["y"], other_direction=~x["with_sdc"].astype(bool))
    return {"moves": x.loc[(x["y"] == 1) | np.isfinite(x["touch"]),
                           [*(c for c in rl.KEPT if c not in ("uid", "with_sdc")), "setting", "draw", "sdc_dist", "ahead_of_ref"]],
            "strata": x[both & (x["y"] == 0)].groupby(["setting", "draw", "gb", "vb", "db", "near", "sdc"]).size().rename("n").reset_index(),
            "ends": pd.concat(ends, ignore_index=True) if ends else pd.DataFrame(),
            "counts": counted.groupby(["setting", "sdc", "db"])[list(COUNTED)].sum().reset_index()}


def scene_work(s: ScenarioArrays, inputs: vantage.Inputs) -> dict[str, pd.DataFrame]:
    """What one clean scene (tgsim.scene) adds to the tables: compact() of the rows of H1 in all VIEWS; and
    cut_ins    compare() of every other view with `complete`, by setting and draw
    losses     steps_lost by setting and band, draws added up
    responses  responses() of draw 0 in RESPONSE_SETTINGS"""
    g, marks, p = lg.build(s.map), Marks(s), vantage.Viewpoint(s, inputs)
    views = [see(p.view(vantage.SETTINGS[name], draw), g, n) for n, (name, draw) in enumerate(VIEWS)]
    setting, draw = (np.array(q) for q in zip(*VIEWS, strict=True))
    raw, events, tries, records = (pd.concat([q for v in views if len(q := v.tables[what])] or [views[0].tables[what]], ignore_index=True)
                                   for what in COLUMNS)
    everything = opportunities(raw, marks)
    rows = h1_rows(everything)
    x = rl.columns(rows, records, events, ar.touch(rows, raw, tries))
    x = x.assign(setting=setting[x["uid"]], draw=draw[x["uid"]], sdc_dist=rows["sdc_dist"].to_numpy(float), cutter=rows["cutter"],
                 side=rows["side"], t_x=x["need"] - lc.DWELL_S + rows["t"])
    cuts = x[x["y"] == 1]
    x = x.assign(ahead_of_ref=ahead_of_ref(cuts, everything, events).reindex(x.index, fill_value=False))

    changes = [lane_changes(v) for v in views]
    of_view = {n: cuts[cuts["uid"] == n] for n in range(len(views))}
    answered = []
    ask = response_events(views[0], marks)
    if len(ask):
        for name in RESPONSE_SETTINGS:
            v = views[VIEWS.index((name, 0))] if (name, 0) in VIEWS else see(p.view(vantage.STRESS_ERRORS), g)
            answered += responses(views[0], ask, name, v)
    lost = {name: sum(steps_lost(v.s) for v, n in zip(views, setting, strict=True) if n == name) for name in vantage.SETTINGS}
    return {**compact(x),
            "cut_ins": pd.concat([compare(of_view[0], changes[0], of_view[n], changes[n]).assign(setting=name, draw=k)
                                  for n, (name, k) in enumerate(VIEWS) if n], ignore_index=True),
            "losses": pd.concat([pd.DataFrame(m, columns=list(LOST)).assign(setting=name, band=range(5)) for name, m in lost.items()],
                                ignore_index=True),
            "responses": pd.DataFrame(answered)}


# ---- chunks ---------------------------------------------------------------------------------------

def stored(folder: Path, chunk: str) -> dict | None:
    """What was recorded about a chunk (its scenes, seconds and the sha256 of its tables), None if it must be computed: not all of its
    tables are there as they were written."""
    record = folder / f"{chunk}.json"
    if not record.exists():
        return None
    r = json.loads(record.read_text())
    good = all((folder / f).exists() and manifest._sha256(folder / f) == h for f, h in r["sha256"].items())
    return r if good and set(r["sha256"]) == {f"{name}-{chunk}.parquet" for name in TABLES} else None


def work(task: tuple) -> dict:
    """One chunk: scenes of one run, computed and stored. task = (folder, name of the chunk, DataFrame of windows, tables' root)."""
    folder, chunk, windows, root = task
    before = stored(folder, chunk)
    if before is not None:
        return before | {"chunk": chunk, "status": "found"}
    start, inputs = time.perf_counter(), vantage.read_inputs()
    (folder / f"{chunk}.json").unlink(missing_ok=True)
    first = windows.iloc[0]
    r = tgsim.load_run(first["site"], int(first["run"]), root, steps=(int(windows["step0"].min()), int(windows["step0"].max()) + tgsim.STEPS))
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    for w in windows.itertuples():
        t0 = time.perf_counter()
        s = tgsim.scene(r, int(w.vehicle), w.step0 / 10, radius=SCENE_M, shard=int(w.site_no), rec=int(w.number))
        for name, d in scene_work(s, inputs).items():
            tables[name].append(d.assign(uid=int(s.uid)))
        ahead, behind = tgsim.cover(r, int(w.vehicle), w.step0 / 10)
        tables["scenes"].append(pd.DataFrame([{"uid": int(s.uid), "site": w.site, "run": int(w.run), "vehicle": int(w.vehicle), "t0": w.step0 / 10,
                                               "weight": float(w.weight), "random": bool(w.random), "cover_ahead": ahead, "cover_behind": behind,
                                               "vehicles": s.n_tracks, "seconds": time.perf_counter() - t0}]))
    hashes = {}
    for name, parts in tables.items():
        file = folder / f"{name}-{chunk}.parquet"
        tmp = file.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pandas(pd.concat([d for d in parts if len(d)] or parts[:1], ignore_index=True), preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, file)
        hashes[file.name] = manifest._sha256(file)
    record = {"scenes": len(windows), "seconds": round(time.perf_counter() - start, 1), "sha256": hashes,
              "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    tmp = folder / f"{chunk}.tmp"
    tmp.write_text(json.dumps(record))
    os.replace(tmp, folder / f"{chunk}.json")                    # written last: the chunk is complete
    return record | {"chunk": chunk, "status": "done"}


def survey(task: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(where windows can start, entries) of one run; task = (site, run, tables' root)."""
    r = tgsim.load_run(*task)
    out = tgsim.candidate_windows(r), window_design.entries(r).assign(run=int(task[1]))
    tgsim.load_run.cache_clear()                                 # the worker does not keep the run in memory
    return out


def chunks(windows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Windows of one run, in the order of time, CHUNK at a time."""
    out = []
    for (site, run), g in windows.sort_values(["site_no", "run", "step0", "vehicle"]).groupby(["site", "run"], sort=False):
        out += [(f"{site}-{run}-{k // CHUNK:03d}", g.iloc[k:k + CHUNK]) for k in range(0, len(g), CHUNK)]
    return out


CODE = (*(f"womdcut/{name}.py" for name in ("vantage", "tgsim", "kinematics", "laneassoc", "lanechange", "lanegraph", "gaps", "opportunity", "attempts",
                                            "attempt_rows", "record_loss", "scenario", "fphash")),
        *(f"scripts/{name}.py" for name in ("s43_dev_interactions", "s44_dev_response_dynamics", "s45_dev_cutin_hazard", "s46_dev_cutin_checks",
                                            "s63_tgsim_bench")))


def code_of(path: Path) -> str:
    """The code of a module without comments and docstrings: what it computes, not how it is described."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef) and ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:]
    return ast.dump(tree)


def run_key(tables: list[Path], windows: pd.DataFrame) -> str:
    """Hash of the code of the scenes (CODE), of the numbers of vantage.read_inputs, of TGSIM's tables and of the windows."""
    h = hashlib.sha256()
    model, calibration = json.loads(vantage.MODEL.read_text()), json.loads(vantage.CALIBRATION.read_text())
    for part in (*(code_of(paths.CODE / rel) for rel in CODE), json.dumps([model["error_model"], calibration["womd_losses"], calibration["heights"]], sort_keys=True),
                 *(manifest._sha256(p) for p in tables), windows.to_csv(index=False)):
        h.update(part.encode())
    return h.hexdigest()[:16]


# ---- the run --------------------------------------------------------------------------------------

def load_tables(folder: Path, names: list[str]) -> dict[str, pd.DataFrame]:
    return {t: pd.concat([d for n in names if len(d := pq.read_table(folder / f"{t}-{n}.parquet").to_pandas())] or [pd.DataFrame()], ignore_index=True) for t in TABLES}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-cars", type=int, default=MAX_CARS, help="per site")
    a = ap.parse_args(argv)
    mode = external.name()
    out_file = external.output_file("tgsim_bench.json")          # refuses before any work if a final result exists
    sites = [tgsim.DEV_SITE] if mode == "dev" else list(tgsim.SITES)
    files = [f(site) for site in sites for f in (tgsim.table_path, tgsim.road_path)]
    confirmed = paths.RESULTS / "confirm" / "confirmatory.json"
    external.require([vantage.MODEL, vantage.CALIBRATION, confirmed, *files])
    ingest.lower_priority()
    start = time.perf_counter()
    roads = [road for site in sites for road in tgsim.read_roads(site).values()]
    runs = [{"site": q.site, "run": q.run, "spread_m": q.spread_m, "lane_spacing_m": round(q.spacing_m(), 3), "used": tgsim.usable(q)} for q in roads]
    with mp.get_context("forkserver").Pool(max(1, min(a.workers, 3))) as pool:
        used = [(q["site"], q["run"], None) for q in runs if q["used"]]
        surveyed = dict(zip([u[:2] for u in used], pool.map(survey, used, chunksize=1), strict=True))
        windows = []
        for n, site in enumerate(tgsim.SITES):
            of_site = [v for (name, _), v in surveyed.items() if name == site]
            if sum(len(c) for c, _ in of_site):
                w = window_design.draw_site(*(pd.concat(q, ignore_index=True) for q in zip(*of_site, strict=True)), a.max_cars, SEED)
                windows.append(w.assign(site_no=n, number=np.arange(len(w))))
        windows = pd.concat(windows, ignore_index=True)
        folder = paths.FAST / "external" / "tgsim" / "bench" / mode / run_key(files, windows)
        paths.assert_not_in_repo(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tasks = [(folder, name, w, None) for name, w in chunks(windows)]
        print(f"[{mode}] {len(windows)} windows of {len(used)} runs in {len(tasks)} chunks, {folder}", flush=True)
        done, recorded = 0, {}
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            done, recorded[r["chunk"]] = done + r["scenes"], r
            print(f"[{mode}] {r['chunk']} {r['status']}: {r['scenes']} scenes, {r['seconds']:.0f} s, worker {r['rss_mb']} MB; {done}/{len(windows)} scenes after "
                  f"{time.perf_counter() - start:.0f} s", flush=True)
    calibration = json.loads(vantage.CALIBRATION.read_text())
    h1 = json.loads(confirmed.read_text())["hypotheses"]["H1"]
    result = {"note": external.describe(), "runs": runs,
              **bench_results.read_out(load_tables(folder, [t[1] for t in tasks]), h1, calibration, DRAWS, tgsim.DEV_SITE),
              "run": {"seconds": round(time.perf_counter() - start), "worker_seconds": round(sum(r["seconds"] for r in recorded.values())),
                      "peak_worker_mb": max(r["rss_mb"] for r in recorded.values()), "tables": folder.relative_to(paths.FAST).as_posix()}}
    tables = {name: hashlib.sha256(json.dumps(recorded[name]["sha256"], sort_keys=True).encode()).hexdigest() for name in sorted(recorded)}
    out_file.write_text(json.dumps(external.stamp(result, sha256_of_the_tables_by_chunk=tables), indent=1) + "\n")
    print(json.dumps(bench_results.headlines(result), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

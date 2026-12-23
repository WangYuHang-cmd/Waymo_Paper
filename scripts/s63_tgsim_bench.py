"""Stage 63: what does the viewpoint of a recording vehicle do to H1, and is the comparison of deviation D4 free of it?
A bench on TGSIM (prereg/EXTERNAL_PLAN.md, section 4).

    python scripts/s63_tgsim_bench.py [--workers 2]          to be started again until no chunk is left

TGSIM films every vehicle from outside by one method, so nothing distinguishes one car from another. A scene is 20 s
around one human-driven car, the reference, which takes the place of WOMD's SDC (womdcut/tgsim.py, radius SCENE_M). The
same scene is analysed as TGSIM shows it (`complete`) and as the reference would have recorded it (the other settings of
womdcut/vantage.py; DRAWS draws of the random parts), with the code of the WOMD analyses. WOMD_EXTERNAL
(womdcut/external.py): dev, the default, reads the development site only; final reads all sites, without arguments.

Runs      those that tgsim.usable() accepts, from the road files alone.
Windows   womdcut/window_design.py: every car once at random and once per cut-in ahead of it, with weights; at most
          MAX_CARS cars per site; seed SEED.
Rows      H1's, with the columns of deviation D4: opportunities as in scripts/s22_opportunity.py, selected as in s45 and
          H1 (cutter C not the reference, follower F fully behind, C within 60 m of the reference), completed by
          s46.alike. In every setting alike a row is dropped if C or F is one of the project's automated cars or touches
          a marked row of the clean scene (tgsim.MASKS) between MARKS_FROM and MARKS_TO about the row's instant t: that
          covers a lane change that starts at the row, and rows with and without one are treated alike. A row (C, side,
          t) is also dropped in every setting if this holds for its C or F in `complete`: hiding a follower that is left
          out must not hand its row to the vehicle behind it. Stored with everything that like_for_like reads (STORED):
          a comparison can change without new scenes. A road of TGSIM has no junctions and one direction of travel.
Truth     every cut-in and every attempt of a setting is looked up in `complete` by vehicle, side and time (of the
          crossing, of touching the line; MATCH_S): is the reference its follower there? One that `complete` does not
          have keeps the follower of its row.
Responses for every lane change of `complete` with one human-driven follower at onset and crossing, or the reference as
          follower (the events of s43 and s44: outside junctions, onset observed, gap at onset 0-40 m; cutter not the
          reference; no marked row from the first to the last instant that s44 reads), the follower within
          tgsim.RECORD_M of the reference at the crossing: its `response` (H2) and `f_min_after` (H3) of s44 from the
          clean track (clean); from its track in the first draw of `womd` at the same t_on and t_x (seen); and from
          there at the t_on and t_x of the lane change as that view shows it, if it shows it with the same follower
          (own).

Scenes are computed in chunks by worker processes; their tables (TABLES) are stored under
WOMD_FAST_ROOT/external/tgsim/bench/<mode>/<key>/ with their sha256. The key is a hash of the code that the tables
depend on (CODE), of what it reads and of the windows, so a run resumes where it stopped and never mixes versions; a
chunk is used again only if its tables have the recorded sha256. No chunk is begun later than JOB_S after the start.
When none is left, womdcut/bench_results.py computes the results, written to tgsim_bench.json.

The final run takes several starts, and every one is refused if the code of its checkout differs from the tag, be it by a
comment. So it gets a worktree of its own that nobody works in: git worktree add <folder> prereg-v1-external, a link to
.venv in it, REPO_DIR and WOMD_CODE set to <folder> and WOMD_FAST_ROOT to the folder of the shared tables.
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
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut.scenario import ScenarioArrays


def _script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s44 = _script("s44", "s44_dev_response_dynamics.py")
s46 = _script("s46", "s46_dev_cutin_checks.py")

SEED = 20261221
MAX_CARS = 2500                    # per site
SCENE_M = 150.0                    # m: a cutter 60 m from the reference, its follower 60 m behind it, and some room
CHUNK = 24                         # windows per task
JOB_S = 300.0
MARKS_FROM, MARKS_TO = -1.0, 6.0   # s about the instant of a row
MATCH_S = 2.0                      # s between the times of one lane change in two views
DRAWS = {name: 5 if q.random else 1 for name, q in vantage.SETTINGS.items()}
VIEWS = tuple((name, k) for name, n in DRAWS.items() for k in range(n))      # the first is the clean scene
MEASURED = VIEWS.index(("womd", 0))                                          # the view of the responses
MEASURES = ("response", "f_min_after")
TABLES = ("scenes", "rows", "responses")


# ---- one scene in one setting ---------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """One scene as one setting shows it, through the pipeline of the WOMD analyses."""

    s: ScenarioArrays
    k: km.Kinematics
    changes: list[dict]                  # valid lane changes of womdcut.lanechange.detect, measures of womdcut.gaps
    tables: dict[str, pd.DataFrame]      # COLUMNS, uid = the number of the view


# `rows`: womdcut.opportunity.rows, the full risk set; `events`: all lane changes of detect; `attempts` and `records` of
# womdcut.attempts
COLUMNS = {
    "rows": [c for c in s46.s45.FULL if c not in ("uid", "dev")],
    "events": ["object_id", "t_on", "t_touch", "t_x", "valid"],
    "attempts": ["cutter_id", "side", "corridor_b", "t_on", "t_reach", "t_end", "reach_max"],
    "records": ["object_id", "length", "run_start", "run_end", "t_last", "grid_t", "with_sdc", "expected_dist",
                "place_lon", "place_lat"]}


def see(s: ScenarioArrays, g: lg.LaneGraph, number: int = 0) -> View:
    """Kinematics, lanes, lane changes, opportunity rows, attempts and records: the calls of s20, s22 and s25."""
    k = km.smooth(s)
    a = la.associate(s, g, k)
    events = lc.detect(s, g, k, a)
    changes = [{**ev, **gaps.measure(s, g, k, a, ev)} for ev in events if ev["valid"] and np.isfinite(ev["t_x"])]
    found = {"rows": opportunity.rows(s, g, k, a, changes, keep_other=1.0), "events": events,
             "attempts": at.attempts(s, g, k, a, events), "records": at.vehicle_records(s, k)}
    return View(s, k, changes, {what: pd.DataFrame([(number, *(r[c] for c in columns)) for r in found[what]],
                                                   columns=["uid", *columns]) for what, columns in COLUMNS.items()})


class Marks:
    """What must not count in a scene: the project's automated cars at any time, any vehicle while it touches a marked
    row."""

    def __init__(self, s: ScenarioArrays) -> None:
        marked = np.any([s.extra[c] for c in tgsim.MASKS], axis=0)
        order = np.argsort(s.object_id)
        self.ids, self.automated = s.object_id[order], s.extra["automated"][order]
        self.before = np.concatenate([np.zeros((s.n_tracks, 1), int), np.cumsum(marked, axis=1)], axis=1)[order]

    def hit(self, vehicles, t_from, t_to) -> np.ndarray:
        """For each vehicle (its number in the clean scene) whether it is automated or has a marked row between the
        times t_from and t_to of the scene (s, both included; parts outside the scene do not count)."""
        i = np.searchsorted(self.ids, vehicles)
        n = self.before.shape[1] - 1
        a = np.clip(np.ceil(np.asarray(t_from) / tgsim.STEP_S - 1e-6).astype(int), 0, n)
        b = np.clip(np.floor(np.asarray(t_to) / tgsim.STEP_S + 1e-6).astype(int) + 1, 0, n)
        return self.automated[i] | (self.before[i, np.maximum(a, b)] > self.before[i, a])


# ---- rows -----------------------------------------------------------------------------------------

def fully_behind(d: pd.DataFrame) -> pd.Series:
    """The follower is fully behind the cutter and both speeds are known: the condition of s45."""
    return (d["lag_gap"] > 0) & np.isfinite(d["v_c"].astype(float)) & np.isfinite(d["v_f"].astype(float))


def opportunities(raw: pd.DataFrame, marks: Marks) -> pd.DataFrame:
    """One row per opportunity of all views, every lag gap, with the columns that s45 derives (y, sdc, covariates),
    cutter and follower (vehicles of the clean scene) and `out`: the row must not count (module docstring, Rows). raw:
    the opportunity rows of the views, uid 0 being `complete`."""
    if not (raw["weight"] == 1.0).all():
        raise ValueError("expected the full risk set: every weight 1")
    d = s46.s45._derive(opportunity.one_row_per_opportunity(raw, prefer=fully_behind(raw)), lean=False)
    t, (cutter, follower) = d["t"].to_numpy(float), (vantage.source_id(d[c]) for c in ("cutter_id", "follower_id"))
    hit = marks.hit(cutter, t + MARKS_FROM, t + MARKS_TO) | marks.hit(follower, t + MARKS_FROM, t + MARKS_TO)
    place = pd.MultiIndex.from_arrays([cutter, d["side"], np.rint(t / tgsim.STEP_S).astype(int)])
    return d.assign(cutter=cutter, follower=follower, out=hit | place.isin(place[hit & (d["uid"] == 0).to_numpy()]))


def same_change(d: pd.DataFrame, among: pd.DataFrame, time: str) -> np.ndarray:
    """For each row of d the position in `among` of the row of the same cutter and side whose `time` is nearest, -1 if
    none is within MATCH_S."""
    out = np.full(len(d), -1)
    c, side, t = among["cutter"].to_numpy(), among["side"].to_numpy(), among[time].to_numpy(float)
    for i, (cutter, which, when) in enumerate(zip(d["cutter"], d["side"], d[time], strict=True)):
        apart = np.where((c == cutter) & (side == which) & np.isfinite(t), np.abs(t - when), np.inf)
        if apart.size and apart.min() <= MATCH_S:
            out[i] = int(apart.argmin())
    return out


def bench_rows(raw: pd.DataFrame, events: pd.DataFrame, tries: pd.DataFrame, records: pd.DataFrame, marks: Marks
               ) -> pd.DataFrame:
    """The rows of H1 of all views: the columns of s46.alike (uid: the number of the view), cutter, follower, side, t_x
    and t_touch (when its cut-in crosses the line, when its attempt touches it), and by the Truth of the module
    docstring cut_in_ahead and attempt_ahead."""
    d = opportunities(raw, marks)
    first = d[d["uid"] == 0].reset_index(drop=True)      # every opportunity of `complete`, whatever its gap or distance
    first = first.assign(t_x=first["t"] + rl.needed(first, events)[0] - lc.DWELL_S,
                         t_touch=first["t"] + ar.tries(first, raw, tries)["touch"])
    h1 = d[fully_behind(d) & ~d["cutter_is_sdc"].astype(bool) & (d["sdc_dist"] <= s46.NEAR) & ~d["out"]]
    h1 = h1.reset_index(drop=True)
    x = s46.alike(h1, raw, tries, records, events)
    x = x.assign(**{c: h1[c] for c in ("cutter", "follower", "side")}, t_x=x["t"] + x["need"] - lc.DWELL_S,
                 t_touch=x["t"] + x["touch"])
    for flag, when in (("cut_in_ahead", "t_x"), ("attempt_ahead", "t_touch")):
        ahead, i = x["sdc"].to_numpy() == 1, np.flatnonzero(np.isfinite(x[when]))
        there = same_change(x.iloc[i], first, when)
        ahead[i[there >= 0]] = first["sdc"].to_numpy()[there[there >= 0]] == 1
        x[flag] = ahead
    return x


STORED = {"cutter_id": np.int32, "step": np.int16, **dict.fromkeys(("gb", "vb", "group", "cell"), np.int8),
          **dict.fromkeys(("lon", "lat", "left", "need", "line", "touch", "reach", *lfl.COVARIATES), np.float32),
          **dict.fromkeys(("sdc", "y", "near", "inside", "lost", "cut_in_ahead", "attempt_ahead"), bool)}


def compact(x: pd.DataFrame) -> pd.DataFrame:
    """The columns STORED of bench_rows(), step being its instant in steps, with setting and draw."""
    name, draw = (np.array(v)[x["uid"]] for v in zip(*VIEWS, strict=True))
    x = x.assign(step=np.rint(x["t"] / tgsim.STEP_S))[list(STORED)].astype(STORED)
    return x.assign(setting=name.astype(object), draw=draw.astype(np.int8))


# ---- responses of the followers -------------------------------------------------------------------

def follower_measures(k: km.Kinematics, t: np.ndarray, f: int, t_on: float, t_x: float) -> dict[str, float]:
    """MEASURES of the follower on track f, as s44.measure computes them; NaN where the track does not cover the time a
    measure needs or where there is none (f < 0)."""
    out = dict.fromkeys(MEASURES, float("nan"))
    if f < 0:
        return out
    d, v = t_x - t_on, k.speed[f]
    if s44.covered(t, v, t_on - d, t_x):
        v0, v1, v2 = (s44.speed_at(t, v, time) for time in (t_on - d, t_on, t_x))
        out["response"] = (v2 - v1) / d - (v1 - v0) / d
    if s44.covered(t, v, t_x, t_x + s44.AFTER):
        acc = s44.long_acc(k, f)[(t >= t_x - 1e-9) & (t <= t_x + s44.AFTER + 1e-9)]
        if np.isfinite(acc).any():
            out["f_min_after"] = float(np.nanmin(acc))
    return out


def response_events(v: View, marks: Marks | None = None) -> pd.DataFrame:
    """The lane changes of a view that s43.load would keep and whose cutter is not the reference: cutter and follower
    (vehicles of the clean scene), follower_track, side, t_on, t_x. marks: without those in which one of the two must
    not count from the first to the last instant that s44 reads."""
    out = []
    for ev in v.changes:
        known = np.isfinite([ev[c] for c in ("lag_v_rear_on", "lag_v_rear_x", "lag_closing_on", "t_x", "t_on")]).all()
        if (not ev["junction"] and not ev["t_on_censored"] and ev["lag_track"] >= 0 and ev["lag_id_on"] == ev["lag_id"]
                and 0 < ev["lag_gap_path_on"] <= 40 and ev["track_index"] != v.s.sdc_track_index and known):
            out.append((*vantage.source_id([ev["object_id"], ev["lag_id"]]).tolist(), int(ev["lag_track"]),
                        str(ev["side"]), float(ev["t_on"]), float(ev["t_x"])))
    d = pd.DataFrame(out, columns=["cutter", "follower", "follower_track", "side", "t_on", "t_x"])
    if marks is None or d.empty:
        return d
    a, b = 2 * d["t_on"] - d["t_x"], d["t_x"] + s44.AFTER
    return d[~(marks.hit(d["cutter"], a, b) | marks.hit(d["follower"], a, b))]


def track_at(s: ScenarioArrays, vehicle: int, time: float) -> int:
    """The track of a vehicle of the clean scene that has a state at the step nearest to `time`, -1 if none has."""
    u = int(np.argmin(np.abs(s.timestamps - time)))
    i = np.flatnonzero((vantage.source_id(s.object_id) == vehicle) & s.valid[:, u])
    return int(i[0]) if i.size else -1


def responses(clean: View, events: pd.DataFrame, v: View) -> pd.DataFrame:
    """The followers' MEASURES for the response_events of the clean view (module docstring, Responses): clean_*, seen_*,
    own_*; found: v has the lane change among its response_events with this follower; distance from the reference at the
    crossing."""
    t, ref = clean.s.timestamps.astype(float), clean.s.sdc_track_index
    theirs = response_events(v)
    out = []
    for r, j in zip(events.itertuples(), same_change(events, theirs, "t_x"), strict=True):
        apart = np.hypot(*(clean.k.pos[r.follower_track] - clean.k.pos[ref]).T)
        ok = np.isfinite(apart)
        distance = float(np.interp(r.t_x, t[ok], apart[ok]))
        if distance > tgsim.RECORD_M:
            continue
        found = j >= 0 and theirs["follower"].iloc[j] == r.follower
        own = theirs.iloc[j][["follower_track", "t_on", "t_x"]] if found else (-1, 0.0, 0.0)
        measured = {"clean": follower_measures(clean.k, t, r.follower_track, r.t_on, r.t_x),
                    "seen": follower_measures(v.k, t, track_at(v.s, r.follower, r.t_x), r.t_on, r.t_x),
                    "own": follower_measures(v.k, t, *own)}
        out.append({"cutter": r.cutter, "sdc": r.follower_track == ref, "distance": distance, "found": bool(found),
                    **{f"{of}_{m}": x for of, q in measured.items() for m, x in q.items()}})
    return pd.DataFrame(out)


# ---- a scene and a chunk ----------------------------------------------------------------------------

def joined(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """The parts as one table; those without rows, whose columns have no type, are left out if others have some."""
    return pd.concat([d for d in parts if len(d)] or parts[:1], ignore_index=True)


def scene_work(s: ScenarioArrays, inputs: vantage.Inputs) -> dict[str, pd.DataFrame]:
    """The tables `rows` (compact) and `responses` of one clean scene (tgsim.scene) in all VIEWS."""
    g, marks, p = lg.build(s.map), Marks(s), vantage.Viewpoint(s, inputs)
    views = [see(p.view(vantage.SETTINGS[name], draw), g, n) for n, (name, draw) in enumerate(VIEWS)]
    raw, events, tries, records = (joined([v.tables[what] for v in views]) for what in COLUMNS)
    return {"rows": compact(bench_rows(raw, events, tries, records, marks)) if len(raw) else pd.DataFrame(),
            "responses": responses(views[0], response_events(views[0], marks), views[MEASURED])}


def stored(folder: Path, chunk: str) -> dict | None:
    """What was recorded about a chunk (its scenes, seconds and the sha256 of its tables), None if it must be computed:
    not all of its tables are there as they were written."""
    record = folder / f"{chunk}.json"
    if not record.exists():
        return None
    r = json.loads(record.read_text())
    good = all((folder / f).exists() and manifest._sha256(folder / f) == h for f, h in r["sha256"].items())
    return r if good and set(r["sha256"]) == {f"{name}-{chunk}.parquet" for name in TABLES} else None


def work(task: tuple) -> dict:
    """One chunk: scenes of one run, computed and stored. task = (folder, name of the chunk, its windows, the time after
    which nothing is begun)."""
    folder, chunk, windows, until = task
    before = stored(folder, chunk)
    if before is not None:
        return before | {"chunk": chunk, "status": "found"}
    if time.time() > until:
        return {"chunk": chunk, "status": "left"}
    start, inputs, step0 = time.perf_counter(), vantage.read_inputs(), windows["step0"]
    (folder / f"{chunk}.json").unlink(missing_ok=True)
    r = tgsim.load_run(windows["site"].iloc[0], int(windows["run"].iloc[0]),
                       steps=(int(step0.min()), int(step0.max()) + tgsim.STEPS))
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    for w in windows.itertuples():
        t0 = time.perf_counter()
        s = tgsim.scene(r, int(w.vehicle), w.step0 / 10, radius=SCENE_M, shard=int(w.site_no), rec=int(w.number))
        for name, d in scene_work(s, inputs).items():
            tables[name].append(d.assign(uid=int(s.uid)))
        ahead, behind = tgsim.cover(r, int(w.vehicle), w.step0 / 10)
        tables["scenes"].append(pd.DataFrame([{
            "uid": int(s.uid), "site": w.site, "run": int(w.run), "vehicle": int(w.vehicle), "t0": w.step0 / 10,
            "weight": float(w.weight), "random": bool(w.random), "cover_ahead": ahead, "cover_behind": behind,
            "vehicles": s.n_tracks, "seconds": time.perf_counter() - t0}]))
    hashes = {}
    for name, parts in tables.items():
        file = folder / f"{name}-{chunk}.parquet"
        tmp = file.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pandas(joined(parts), preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, file)
        hashes[file.name] = manifest._sha256(file)
    record = {"scenes": len(windows), "seconds": round(time.perf_counter() - start, 1), "sha256": hashes,
              "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    tmp = folder / f"{chunk}.tmp"
    tmp.write_text(json.dumps(record))
    os.replace(tmp, folder / f"{chunk}.json")            # written last: the chunk is complete
    return record | {"chunk": chunk, "status": "done"}


# ---- the run --------------------------------------------------------------------------------------

def draw_windows(sites: list[str]) -> tuple[list[dict], pd.DataFrame]:
    """(every run of the sites and whether it is used, the windows of the used ones)."""
    runs, windows = [], []
    for site in sites:
        found = []
        for run, road in tgsim.read_roads(site).items():
            used = tgsim.usable(road)
            runs.append({"site": site, "run": int(run), "spread_m": round(float(road.spread_m), 3),
                         "lane_spacing_m": round(float(road.spacing_m()), 3), "used": used})
            if used:
                r = tgsim.load_run(site, run)
                found.append((tgsim.candidate_windows(r), window_design.entries(r).assign(run=run)))
        candidates, entries = (joined([f[k] for f in found]) if found else pd.DataFrame() for k in (0, 1))
        if len(candidates):
            w = window_design.draw_site(candidates, entries, MAX_CARS, SEED)
            windows.append(w.assign(site_no=list(tgsim.SITES).index(site), number=np.arange(len(w))))
    tgsim.load_run.cache_clear()
    return runs, pd.concat(windows, ignore_index=True)


def chunks(windows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Windows of one run, in the order of time, CHUNK at a time."""
    out = []
    windows = windows.sort_values(["site_no", "run", "step0", "vehicle"])
    for (site, run), g in windows.groupby(["site", "run"], sort=False):
        out += [(f"{site}-{run}-{k // CHUNK:03d}", g.iloc[k:k + CHUNK]) for k in range(0, len(g), CHUNK)]
    return out


# What the stored tables depend on: whole modules, or definitions of a module with those of it that they use. The
# columns of like_for_like that enter are in STORED; that module, like clogit and bench_results, works on the tables.
CODE = {**{f"womdcut/{name}.py": () for name in (
            "vantage", "tgsim", "kinematics", "laneassoc", "lanechange", "lanegraph", "gaps", "opportunity", "attempts",
            "attempt_rows", "scenario", "fphash")},
        "womdcut/record_loss.py": ("columns", "needed"),
        "scripts/s44_dev_response_dynamics.py": ("covered", "speed_at", "long_acc", "AFTER"),
        "scripts/s45_dev_cutin_hazard.py": ("FULL", "_derive"),
        "scripts/s46_dev_cutin_checks.py": ("alike", "NEAR"),
        "scripts/s63_tgsim_bench.py": ("work", "chunks")}


def defines(node: ast.stmt) -> list[str]:
    """The names that a statement of a module defines, imports left out."""
    if hasattr(node, "name"):
        return [node.name]
    targets = getattr(node, "targets", [node.target] if hasattr(node, "target") else [])
    return [q.id for t in targets for q in ast.walk(t) if isinstance(q, ast.Name)]


def code_of(path: Path, names: tuple[str, ...] = ()) -> str:
    """The code of a module without comments and docstrings; with `names` only these definitions and those of the
    module that they use, directly or not."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
    if names:
        where = {name: node for node in tree.body for name in defines(node)}
        used, new = set(), set(names)
        while new:
            used |= new
            uses = {q.id for name in new for q in ast.walk(where[name]) if isinstance(q, ast.Name)}
            new = uses & set(where) - used
        tree.body = [node for node in tree.body if used & set(defines(node))]
    return ast.dump(tree)


def run_key(tables: list[Path], windows: pd.DataFrame) -> str:
    """Hash of the code that the stored tables depend on (CODE), of their columns, of the numbers that
    vantage.read_inputs takes, of TGSIM's tables and of the windows."""
    h = hashlib.sha256()
    model, calibration = (json.loads(p.read_text()) for p in (vantage.MODEL, vantage.CALIBRATION))
    numbers = [*(model["error_model"][k] for k in ("bands", "time_structure", "drift_time_constant_s")),
               calibration["womd_losses"], calibration["heights"], list(STORED)]
    code = (code_of(paths.CODE / file, names) for file, names in CODE.items())
    for part in (*code, json.dumps(numbers, sort_keys=True), *(manifest._sha256(p) for p in tables),
                 windows.to_csv(index=False)):
        h.update(part.encode())
    return h.hexdigest()[:16]


def confirmed(hypotheses: Path, checks: Path) -> dict[str, dict]:
    """Name of a statement (womdcut/bench_results.py) -> the estimate of WOMD's confirmation part that it is about.
    hypotheses: the result of s50 (H2, H3); checks: that of s46 under deviation D4 (H1 as registered for the followers
    that drive with the SDC outside junctions, and the main comparison)."""
    d4 = json.loads(checks.read_text())["post_hoc_h1_like_for_like"]
    ratios = {"registered": d4["steps"]["registered"]["outside_junctions"]["with_sdc"],
              "main": d4["designs"]["outside_junctions"]["beside_sdc"]["completed"]["conditional_logit"]}
    of = json.loads(hypotheses.read_text())["hypotheses"]
    return {**{name: {"estimate": q["log_odds_ratio"], "se": q["se"]} for name, q in ratios.items()},
            **{name: {"estimate": of[name]["estimate"]} for name in bench_results.HYPOTHESES.values()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    mode = external.name()
    out_file = external.output_file("tgsim_bench.json")          # refuses before any work if a final result exists
    until = time.time() + JOB_S
    sites = [tgsim.DEV_SITE] if mode == "dev" else list(tgsim.SITES)
    files = [f(site) for site in sites for f in (tgsim.table_path, tgsim.road_path)]
    of_womd = [paths.RESULTS / name for name in ("confirm/confirmatory.json", "confirm/cutin_checks.D4.json")]
    d4 = paths.RESULTS / "dev" / "cutin_checks.json"
    external.require([vantage.MODEL, vantage.CALIBRATION, *of_womd, d4, *files])
    ingest.lower_priority()
    runs, windows = draw_windows(sites)
    folder = paths.FAST / "external" / "tgsim" / "bench" / mode / run_key(files, windows)
    paths.assert_not_in_repo(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [(folder, name, w, until) for name, w in chunks(windows)]
    print(f"[{mode}] {len(windows)} windows of {sum(q['used'] for q in runs)} runs in {len(tasks)} chunks, {folder}")
    recorded: dict[str, dict] = {}
    with mp.get_context("forkserver").Pool(max(1, min(a.workers, 3))) as pool:
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            recorded[r["chunk"]] = r
            if r["status"] == "done":
                print(f"{r['chunk']}: {r['scenes']} scenes, {r['seconds']:.0f} s, worker {r['rss_mb']} MB", flush=True)
    left = sum(r["status"] == "left" for r in recorded.values())
    if left:
        print(f"[{mode}] {left} of {len(tasks)} chunks left: start again")
        return 1

    def table(name: str):
        return (pq.read_table(folder / f"{name}-{chunk}.parquet").to_pandas() for chunk in sorted(recorded))

    def rows(setting: str):
        return (x[x["setting"] == setting] for x in table("rows") if len(x))

    scenes, answers = (joined(list(table(name))) for name in ("scenes", "responses"))
    calibration, checks = (json.loads(p.read_text()) for p in (vantage.CALIBRATION, d4))
    womd = {what: checks["post_hoc_h1_like_for_like"][what]["outside_junctions"] for what in ("records", "by_place")}
    result = bench_results.read_out(rows, scenes, answers, confirmed(*of_womd),
                                    calibration["human_followers_in_womd"]["share_by_distance"], womd, DRAWS,
                                    tgsim.DEV_SITE)
    result = {"note": external.describe(), "runs": runs, "draws": DRAWS, **result,
              "run": {"worker_seconds": round(sum(r["seconds"] for r in recorded.values())),
                      "peak_worker_mb": max(r["rss_mb"] for r in recorded.values()),
                      "tables": folder.relative_to(paths.FAST).as_posix()}}
    tables = {name: hashlib.sha256(json.dumps(recorded[name]["sha256"], sort_keys=True).encode()).hexdigest()
              for name in sorted(recorded)}
    out_file.write_text(json.dumps(external.stamp(result, sha256_of_the_tables_by_chunk=tables), indent=1) + "\n")
    print(json.dumps(bench_results.headlines(result), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

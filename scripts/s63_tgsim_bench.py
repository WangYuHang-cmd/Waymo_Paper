"""Stage 63: how large an odds ratio can the viewpoint of a recording vehicle create? A test bench for H1, H2 and H3 on TGSIM
(prereg/EXTERNAL_PLAN.md, section 4).

    python scripts/s63_tgsim_bench.py [--workers 2] [--max-windows 2500] [--replicate-scenes 300]

TGSIM films every vehicle by one method, so nothing distinguishes one car from another. A scene is 20 s around one human-driven
car, the reference, which takes the place of WOMD's SDC (womdcut/tgsim.py). In the clean scene the odds of a cut-in are the
same ahead of the reference as ahead of any other vehicle, up to chance. The same scene is then seen from the reference
(womdcut/vantage.py), and the odds ratio of H1 is computed again. WOMD_EXTERNAL (womdcut/external.py): dev, the default, reads
the development site only; final reads all sites and takes no arguments.

Settings  B0 clean (range only), B1 errors, B2 viewpoint, B3 stress (vantage.SETTINGS), and B4, the clean rows with the outcome
          multiplied by 1 - p, p = 0 up to 30 m from the reference, 0.45 at 30-60 m, 0.83 beyond (PROFILE): the whole fall of
          WOMD's cut-in rate with distance (results/confirm/cutin_checks.D1.json) read as missed lane changes.
Windows   tgsim.draw_windows, every car at most once, at most --max-windows per site, seed SEED; runs whose positions spread
          more than SPREAD_MAX about the lane centrelines (tgsim.lateral_quality) are left out.
Rows      as scripts/s22_opportunity.py builds them and scripts/s45_dev_cutin_hazard.py selects them: one row per opportunity,
          cutter C not the reference, follower F fully behind, C within 60 m of the reference (H1). In every setting alike a row
          is dropped if C or F is one of the project's automated cars, or if one of the two touches a marked row of the clean
          scene (tgsim.MASKS) between 1 s before the row's instant t and 6 s after it. That covers a lane change that starts at
          the row, and rows with and without one are treated alike.
Sums      Mantel-Haenszel numerator and denominator per scene (s46.mh_segments) within H1's strata (scene x lag-gap band x
          cutter-speed band) and within these x the distance of C from the reference (0-15-30-45-60 m); rows and cut-ins by
          follower kind and distance; vehicle-steps lost.
Cut-ins   every cut-in of H1 in the clean view is looked up in the other view, and vice versa, by vehicle, side and crossing
          time (MATCH_S): STATES.
Responses for every lane change with one human follower F at onset and crossing (the events of s43 and s44: outside junctions,
          onset observed, gap at onset 0-40 m, neither vehicle the reference), F's a_before, a_during, response (H2) and
          f_min_after (H3) of s44, from its clean track and from its track under the errors alone of B1 and of B3, at the same
          onset and crossing times.
The scenes are computed in chunks by worker processes; what they return is stored under WOMD_FAST_ROOT/external/tgsim/bench/
<mode>/<key>/, where the key is a hash of the inputs and of the code of the scenes (everything above "read-outs" in this file and
the modules it calls), so a run resumes where it stopped and never mixes versions. A run of the site is computed by one process
at a time, so that it is in memory once.

Read-outs (tgsim_bench.json)
  odds_ratios     odds ratio per setting and inflation B = OR(setting) / OR(B0) over the same scenes; percentile intervals from
                  BOOT draws of blocks (site, run, 60 s of the window's start), the same draws for all settings
  h1_over_b       H1 of the confirmation part divided by B, both uncertainties, normal on the log scale
  statements      the pre-set statements of the plan, evaluated literally
  cut_ins         clean cut-ins lost and cut-ins gained, by follower kind and distance
  sensitivity     scenes weighted by 1 + f x (their clean cut-ins ahead of the reference), f such that the clean odds ratio is
                  1.67: the odds ratio left in each setting and the share of log(1.67) that is kept
  responses       error of the followers' measures by distance, its mean at the distances of WOMD's human followers
                  (results/external/dev/vantage_calibration.json), and minus that mean: the difference "SDC - human" that
                  measurement alone creates, since the SDC's own motion has no such error
  monte_carlo     (dev) spread of log B over REPLICATES draws of the random errors in the first --replicate-scenes scenes, and
                  the SE of log B in these scenes with one draw per scene and with the draws averaged
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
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

from womdcut import external, gaps, ingest, opportunity, paths, tgsim, vantage
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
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
MAX_WINDOWS = 2500                 # per site
SPREAD_MAX = 0.6                   # m, robust SD of the positions about the lane centrelines of a run
CHUNK = 30                         # windows per task
MARKS_FROM, MARKS_TO = -1.0, 6.0   # s about the instant of a row
MATCH_S = 2.0                      # s between the crossings of one lane change in two views
PROFILE = ((30.0, 0.0), (60.0, 0.45), (np.inf, 0.83))     # upper end of the distance band (m), share of cut-ins missed
SEEN = ("B1", "B2", "B3")          # settings with a view of their own
RESPONSE_SETTINGS = ("B1", "B3")
MEASURES = ("a_before", "a_during", "response", "f_min_after")
KINDS = ("other", "ref")           # follower: another vehicle (0), the reference (1)
STATES = ("kept",                  # a cut-in of H1 in both views, ahead of the same kind of follower
          "other_follower_kind",   # in both views, ahead of the reference in only one
          "not_a_row",             # the lane change is found, but no row of H1 has it (no follower, onset unseen, too far ...)
          "not_found",             # the lane change is not found
          "gained_real",           # only in the degraded view; the lane change exists in the clean one, outside H1's rows
          "gained_spurious")       # only in the degraded view; the clean one finds no such lane change. An upper bound on the false
                                   # ones: a real one is not found either if the cutter leaves the range soon after crossing
STEP_BANDS = (15.0, 30.0, 45.0, 60.0)     # m, distance bands of the vehicle-steps and of the responses (the last one open)


# ---- one scene in one setting ---------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """One scene as one setting shows it, through the pipeline of the WOMD analyses."""

    s: ScenarioArrays
    k: km.Kinematics
    changes: list[dict]        # valid lane changes (womdcut.lanechange.detect) with the measures of womdcut.gaps
    rows: list[dict]           # womdcut.opportunity.rows, the full risk set


def see(s: ScenarioArrays, g: lg.LaneGraph) -> View:
    """Kinematics, lanes, lane changes and opportunity rows: the calls of scripts/s22_opportunity.py (scenario_rows)."""
    k = km.smooth(s)
    a = la.associate(s, g, k)
    changes = [{**ev, **gaps.measure(s, g, k, a, ev)} for ev in lc.detect(s, g, k, a) if ev["valid"] and np.isfinite(ev["t_x"])]
    return View(s, k, changes, opportunity.rows(s, g, k, a, changes, keep_other=1.0))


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


def h1_rows(v: View, marks: Marks) -> pd.DataFrame:
    """The rows of H1 in a view: those that s45._part, s45._derive and s50 would keep of its opportunity rows, without the rows
    of marked and automated vehicles; with db (distance band of the cutter), cutter and follower (vehicles of the clean scene)."""
    d = pd.DataFrame(v.rows, columns=None if v.rows else [c for c in s45.LEAN if c not in ("uid", "dev")] + ["cutter_track"])
    d = d.assign(uid=int(v.s.uid))
    if not (d["weight"] == 1.0).all():
        raise ValueError("expected the full risk set: every weight 1")
    ok = (d["lag_gap"] > 0) & np.isfinite(d["v_c"].astype(float)) & np.isfinite(d["v_f"].astype(float))
    if len(d):
        d = opportunity.one_row_per_opportunity(d, prefer=ok)
    d = d[~d["cutter_is_sdc"].astype(bool) & (d["lag_gap"] > 0) & np.isfinite(d["v_c"].astype(float))
          & np.isfinite(d["v_f"].astype(float))]
    d = s45._derive(d.copy(), lean=True)
    d = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither")]
    d = d.assign(cutter=vantage.source_id(d["cutter_id"].to_numpy(int)), follower=vantage.source_id(d["follower_id"].to_numpy(int)),
                 db=np.digitize(d["sdc_dist"].to_numpy(float), s46.DIST_BANDS))
    t = d["t"].to_numpy(float)
    drop = [marks.hit(d[c].to_numpy(), t + MARKS_FROM, t + MARKS_TO) for c in ("cutter", "follower")]
    return d[~(drop[0] | drop[1])].reset_index(drop=True)


def missed(distance: np.ndarray) -> np.ndarray:
    """Share of cut-ins missed at a distance (m) of the cutter from the reference in setting B4 (PROFILE)."""
    upper, share = (np.array(v) for v in zip(*PROFILE, strict=True))
    return share[np.searchsorted(upper, distance)]


def sums(d: pd.DataFrame) -> dict:
    """What the rows of H1 of one scene contribute: Mantel-Haenszel sums within H1's strata (num, den) and within these x distance
    band (num_d, den_d), cut-ins in the strata that hold both kinds of follower (e1, e0), and per follower kind and distance
    band the rows and the cut-ins (y may be fractional)."""
    out = {}
    for suffix, keys in (("", ()), ("_d", ("db",))):
        m = s46.mh_segments(d, keys)
        out |= {f"num{suffix}": float(m["num"].sum()), f"den{suffix}": float(m["den"].sum()), f"e1{suffix}": m["e1_both"],
                f"e0{suffix}": m["e0_both"]}
    cell = d["sdc"].to_numpy(int) * 4 + d["db"].to_numpy(int)
    n, y = np.bincount(cell, minlength=8), np.bincount(cell, d["y"].to_numpy(float), minlength=8)
    for k, kind in enumerate(KINDS):
        for b in range(4):
            out |= {f"rows_{kind}_{b}": int(n[4 * k + b]), f"cuts_{kind}_{b}": float(y[4 * k + b])}
    return out


def steps_lost(s: ScenarioArrays) -> dict:
    """Vehicle-steps within the range by distance band, and those of them that are absent and occluded (vantage V3, V4)."""
    v = s.extra["vantage"]
    band = np.digitize(v["distance"][v["in_range"]], STEP_BANDS)
    out = {}
    for name, m in (("in_range", None), ("absent", v["absent"]), ("occluded", v["occluded"]), ("lost", v["absent"] | v["occluded"])):
        n = np.bincount(band, None if m is None else m[v["in_range"]], minlength=5)
        out |= {f"steps_{name}_{b}": int(n[b]) for b in range(5)}
    return out


# ---- cut-ins of one view in the other -------------------------------------------------------------

def cut_ins(v: View, rows: pd.DataFrame) -> pd.DataFrame:
    """The cut-ins among the rows of H1, with the crossing time t_x and the side of the lane change that starts at the row."""
    d = rows.loc[rows["y"] == 1, ["cutter", "cutter_track", "t", "sdc", "db"]].copy()
    found = [next(ev for ev in v.changes if ev["track_index"] == r.cutter_track and np.isfinite(ev["t_on"])
                  and r.t <= ev["t_on"] < r.t + opportunity.HORIZON) for r in d.itertuples()]
    return d.assign(t_x=[ev["t_x"] for ev in found], way=[str(ev["side"]) for ev in found])


def lane_changes(v: View) -> pd.DataFrame:
    """Vehicle (of the clean scene), crossing time and side of every valid lane change of a view."""
    return pd.DataFrame({"cutter": [int(vantage.source_id(ev["object_id"])) for ev in v.changes],
                         "t_x": [float(ev["t_x"]) for ev in v.changes], "way": [str(ev["side"]) for ev in v.changes]})


def find(d: pd.DataFrame, among: pd.DataFrame) -> np.ndarray:
    """For each row of d the position in `among` of the same lane change (vehicle, side, crossing within MATCH_S; the nearest in
    time), -1 if there is none."""
    out = np.full(len(d), -1)
    c, t, w = among["cutter"].to_numpy(), among["t_x"].to_numpy(float), among["way"].to_numpy()
    for i, r in enumerate(d.itertuples()):
        gap = np.where((c == r.cutter) & (w == r.way), np.abs(t - r.t_x), np.inf)
        if gap.size and gap.min() <= MATCH_S:
            out[i] = int(gap.argmin())
    return out


def compare(clean: View, clean_rows: pd.DataFrame, seen: View, seen_rows: pd.DataFrame) -> pd.DataFrame:
    """One row per cut-in of H1 in either view: state (STATES), follower kind (sdc) and distance band (db), those of the clean
    view, for gained cut-ins those of the degraded one."""
    a, b = cut_ins(clean, clean_rows), cut_ins(seen, seen_rows)
    at, changed = find(a, b), find(a, lane_changes(seen)) >= 0
    kind = np.append(b["sdc"].to_numpy(int), -1)[at]             # -1 (the appended entry) where a is not found in b
    state = np.where(at >= 0, np.where(kind == a["sdc"].to_numpy(int), "kept", "other_follower_kind"),
                     np.where(changed, "not_a_row", "not_found"))
    gained = b[find(b, a) < 0]
    real = find(gained, lane_changes(clean)) >= 0
    return pd.concat([a.assign(state=state), gained.assign(state=np.where(real, "gained_real", "gained_spurious"))]
                     )[["state", "sdc", "db"]].astype({"state": str, "sdc": int, "db": int})


# ---- responses of the followers -------------------------------------------------------------------

def follower_measures(k: km.Kinematics, t: np.ndarray, f: int, t_on: float, t_x: float) -> dict[str, float]:
    """a_before, a_during, response and f_min_after of the follower on track f, as s44.measure computes them; NaN where the track
    does not cover the time a measure needs."""
    d, v = t_x - t_on, k.speed[f]
    out = dict.fromkeys(MEASURES, float("nan"))
    if s44.covered(t, v, t_on - d, t_x):
        v0, v1, v2 = (s44.speed_at(t, v, time) for time in (t_on - d, t_on, t_x))
        out |= {"a_before": (v1 - v0) / d, "a_during": (v2 - v1) / d}
        out["response"] = out["a_during"] - out["a_before"]
    if s44.covered(t, v, t_x, t_x + s44.AFTER):
        acc = s44.long_acc(k, f)[(t >= t_x - 1e-9) & (t <= t_x + s44.AFTER + 1e-9)]
        if np.isfinite(acc).any():
            out["f_min_after"] = float(np.nanmin(acc))
    return out


def response_events(clean: View, marks: Marks) -> list[dict]:
    """The lane changes of the clean view that s43.load would keep, between two human-driven vehicles other than the reference,
    neither of which touches a marked row from the first to the last instant that s44 reads."""
    out = []
    ref = clean.s.sdc_track_index
    for ev in clean.changes:
        f, d = ev["lag_track"], ev["t_x"] - ev["t_on"]
        if (ev["junction"] or ev["t_on_censored"] or f < 0 or ev["lag_id_on"] != ev["lag_id"] or not 0 < ev["lag_gap_path_on"] <= 40
                or not np.isfinite([ev[c] for c in ("lag_v_rear_on", "lag_v_rear_x", "lag_closing_on", "t_x", "t_on")]).all()):
            continue
        pair = vantage.source_id([ev["object_id"], ev["lag_id"]])
        if ref in (f, ev["track_index"]) or marks.hit(pair, ev["t_on"] - d, ev["t_x"] + s44.AFTER).any():
            continue
        out.append(ev)
    return out


def at_time(s: ScenarioArrays, vehicle: int, time: float) -> int:
    """The track of a vehicle of the clean scene that has a state at the step nearest to `time`, -1 if none has."""
    u = int(np.argmin(np.abs(s.timestamps - time)))
    i = np.flatnonzero((vantage.source_id(s.object_id) == vehicle) & s.valid[:, u])
    return int(i[0]) if i.size else -1


def responses(clean: View, events: list[dict], name: str, s: ScenarioArrays, k: km.Kinematics) -> list[dict]:
    """The followers' measures from their clean tracks (clean_*) and from the tracks of the view (s, k) called `name` (seen_*)."""
    t = clean.s.timestamps.astype(float)
    pos = clean.k.pos
    out = []
    for ev in events:
        f = ev["lag_track"]
        apart = np.hypot(*(pos[f] - pos[clean.s.sdc_track_index]).T)
        ok = np.isfinite(apart)
        row = {"setting": name, "distance": float(np.interp(ev["t_x"], t[ok], apart[ok]))}
        j = at_time(s, int(vantage.source_id(ev["lag_id"])), ev["t_x"])
        for prefix, kin, i in (("clean", clean.k, f), ("seen", k, j)):
            m = follower_measures(kin, t, i, ev["t_on"], ev["t_x"]) if i >= 0 else dict.fromkeys(MEASURES, float("nan"))
            row |= {f"{prefix}_{c}": v for c, v in m.items()}
        out.append(row)
    return out


# ---- scenes and chunks ----------------------------------------------------------------------------

def scene_work(s: ScenarioArrays, models: dict[str, vantage.ErrorModel], replicates: int) -> dict[str, list]:
    """The rows one clean scene (tgsim.scene) adds to the tables `sums`, `cut_ins` and `responses`: every setting once, and B1-B3
    with `replicates` further draws of their random parts."""
    g, marks = lg.build(s.map), Marks(s)
    out: dict[str, list] = {"sums": [], "cut_ins": [], "responses": []}

    def add(setting: str, replicate: int, rows: pd.DataFrame, since: float, more: dict) -> None:
        out["sums"].append({"setting": setting, "replicate": replicate, **sums(rows), **more, "seconds": time.perf_counter() - since})

    t0 = time.perf_counter()
    clean = see(vantage.degrade(s, vantage.SETTINGS["B0"], models), g)
    clean_rows = h1_rows(clean, marks)
    add("B0", 0, clean_rows, t0, steps_lost(clean.s))
    t0 = time.perf_counter()
    add("B4", 0, clean_rows.assign(y=clean_rows["y"] * (1.0 - missed(clean_rows["sdc_dist"].to_numpy(float)))), t0, {})
    events = response_events(clean, marks)
    for r in range(1 + replicates):
        for name in SEEN:
            t0 = time.perf_counter()
            view = see(vantage.degrade(s, vantage.SETTINGS[name], models, r), g)
            rows = h1_rows(view, marks)
            add(name, r, rows, t0, steps_lost(view.s))
            if r == 0:
                out["cut_ins"].append(compare(clean, clean_rows, view, rows).assign(setting=name))
            if r == 0 and events and name in RESPONSE_SETTINGS:
                e = vantage.degrade(s, vantage.errors_only(vantage.SETTINGS[name]), models)
                out["responses"] += responses(clean, events, name, e, km.smooth(e))
    return out


TABLES = ("cut_ins", "responses", "sums")       # the last one is written last: its file says that the chunk is complete


def work(task: tuple) -> dict:
    """One chunk: scenes of one run, computed and stored. task = (folder, chunk name, DataFrame of windows, tables' root)."""
    folder, chunk, windows, root = task
    files = {name: folder / f"{name}-{chunk}.parquet" for name in TABLES}
    if files["sums"].exists():
        return {"chunk": chunk, "scenes": len(windows), "seconds": 0.0, "status": "found"}
    t0 = time.perf_counter()
    models = vantage.read_models()
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    for w in windows.itertuples():
        s = tgsim.build_scene(w.site, int(w.run), int(w.vehicle), float(w.t0), shard=int(w.site_no), rec=int(w.number), root=root)
        key = {"uid": int(s.uid), "site": w.site, "run": int(w.run), "t0": float(w.t0), "number": int(w.number)}
        for name, rows in scene_work(s, models, int(w.replicates)).items():
            frames = rows if name == "cut_ins" else [pd.DataFrame(rows)]
            tables[name] += [f.assign(**key) for f in frames if len(f)]
    for name in TABLES:
        d = pd.concat(tables[name], ignore_index=True) if tables[name] else pd.DataFrame()
        tmp = files[name].with_suffix(".tmp")
        pq.write_table(pa.Table.from_pandas(d, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, files[name])
    return {"chunk": chunk, "scenes": len(windows), "seconds": time.perf_counter() - t0, "status": "done",
            "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def survey(task: tuple) -> tuple[dict, pd.DataFrame]:
    """(spread of one run, windows that could start in it), task = (site, run, tables' root)."""
    site, run, root = task
    r = tgsim.load_run(site, run, root)
    spread = tgsim.lateral_quality(pd.DataFrame(r.rows), r.road)["spread_m"]
    c = tgsim.candidate_windows(r) if spread <= SPREAD_MAX else pd.DataFrame()
    return {"site": site, "run": int(run), "spread_m": spread, "kept": bool(spread <= SPREAD_MAX),
            "seconds": round(float(np.ptp(r.rows["step"]) + 1) * tgsim.STEP_S, 1), "cars": int(c["vehicle"].nunique()) if len(c) else 0}, c


def plan(sites: list[str], candidates: pd.DataFrame, max_windows: int, replicate_scenes: int, replicates: int) -> pd.DataFrame:
    """The windows of all sites: tgsim.draw_windows per site, numbered in the order drawn; the first `replicate_scenes` of a site
    get `replicates` further draws."""
    out = []
    for site in sites:
        c = candidates[candidates["site"] == site]
        if len(c):
            w = tgsim.draw_windows(c, max_windows, SEED)
            out.append(w.assign(number=np.arange(len(w)), site_no=list(tgsim.SITES).index(site),
                                replicates=np.where(np.arange(len(w)) < replicate_scenes, replicates, 0)))
    return pd.concat(out, ignore_index=True)


def chunks(windows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Windows of one run, in the order of time, CHUNK at a time."""
    out = []
    for (site, run), g in windows.sort_values(["site_no", "run", "t0", "vehicle"]).groupby(["site", "run"], sort=False):
        out += [(f"{site}-{run}-{k // CHUNK:03d}", g.iloc[k:k + CHUNK]) for k in range(0, len(g), CHUNK)]
    return out


# ---- read-outs ------------------------------------------------------------------------------------
# Nothing below this line changes what is stored per scene: run_key() hashes the file only up to here.

BOOT = 2000
BLOCK_S = 60.0
SETTINGS = ("B0", "B1", "B2", "B3", "B4")
H1_LOWER, NEGLIGIBLE, H1_VALUE, KEPT_MIN = 1.52, 1.25, 1.67, 0.90      # the numbers of the pre-set statements
REPLICATES = 5
CALIBRATION = "vantage_calibration.json"
CODE = ("womdcut/vantage.py", "womdcut/tgsim.py", "womdcut/kinematics.py", "womdcut/laneassoc.py", "womdcut/lanechange.py",
        "womdcut/lanegraph.py", "womdcut/gaps.py", "womdcut/opportunity.py", "womdcut/scenario.py", "womdcut/fphash.py",
        "scripts/s43_dev_interactions.py", "scripts/s44_dev_response_dynamics.py", "scripts/s45_dev_cutin_hazard.py",
        "scripts/s46_dev_cutin_checks.py")


def run_key(inputs: list[Path], windows: pd.DataFrame) -> str:
    """Hash of the code of the scenes, of the inputs (name, size, time of change) and of the windows."""
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    h.update(Path(__file__).read_text().split("# ---- read-outs")[0].encode())
    for rel in CODE:
        h.update((root / rel).read_bytes())
    for p in inputs:
        h.update(f"{p.name} {p.stat().st_size} {p.stat().st_mtime_ns}".encode())
    h.update(windows.to_csv(index=False).encode())
    return h.hexdigest()[:16]


def ci(draws: np.ndarray) -> list[float]:
    ok = draws[np.isfinite(draws)]
    return [round(float(v), 4) for v in np.percentile(ok, [2.5, 97.5])] if ok.size else [float("nan")] * 2


def block_of(d: pd.DataFrame) -> np.ndarray:
    """Number of the block of each row: site, run and BLOCK_S of the window's start."""
    return d.groupby(["site", "run", np.floor(d["t0"] / BLOCK_S)], sort=True).ngroup().to_numpy()


def draw_sums(values: np.ndarray, block: np.ndarray, n_blocks: int, n_boot: int) -> np.ndarray:
    """[n_boot, m] column sums of `values` [n, m] over blocks 0 .. n_blocks - 1 drawn with replacement. The draws depend only on
    n_blocks and SEED, so that quantities of the same blocks can be paired."""
    per = np.zeros((n_blocks, values.shape[1]))
    np.add.at(per, block, values)
    return np.random.default_rng(SEED).multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot) @ per


def wide(d: pd.DataFrame, columns: tuple[str, ...], settings: tuple[str, ...] = SETTINGS) -> dict[str, pd.DataFrame]:
    """setting -> rows of the scenes, in the same order of scenes for every setting; ValueError if a scene lacks a setting."""
    scenes = d.loc[d["setting"] == "B0", ["uid", "site", "run", "t0"]].sort_values("uid").reset_index(drop=True)
    out = {}
    for name in settings:
        x = d[d["setting"] == name].sort_values("uid").reset_index(drop=True)
        if not np.array_equal(x["uid"], scenes["uid"]):
            raise ValueError(f"setting {name} does not hold the scenes of B0")
        out[name] = x[["uid", "site", "run", "t0", *columns]]
    return out


def with_log(est: float, draws: np.ndarray) -> dict:
    """An odds ratio (or a ratio of two) with its percentile interval, and the SE of its logarithm over the usable draws."""
    lb = np.log(draws[np.isfinite(draws) & (draws > 0)])
    return {"value": round(float(est), 4), "ci95": ci(draws), "log": float(np.log(est)) if est > 0 else float("nan"),
            "se_log": round(float(lb.std(ddof=1)), 5) if lb.size > 1 else float("nan"), "unusable_draws": int(draws.size - lb.size)}


def inflation(d: pd.DataFrame, n_boot: int, suffix: str = "", settings: tuple[str, ...] = SETTINGS, weight: np.ndarray | None = None
              ) -> tuple[dict, dict[str, np.ndarray]]:
    """({setting: odds ratio, B}, {setting: draws of the odds ratio}) from per-scene Mantel-Haenszel sums (replicate 0).
    weight: optional weight per scene (in the order of uid)."""
    cols = (f"num{suffix}", f"den{suffix}")
    x = wide(d, cols, settings)
    block = block_of(x["B0"])
    w = np.ones(len(x["B0"])) if weight is None else weight
    flat = np.concatenate([x[name][list(cols)].to_numpy(float) * w[:, None] for name in settings], axis=1)
    total, draws = flat.sum(axis=0), draw_sums(flat, block, int(block.max()) + 1, n_boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = {name: total[2 * i] / total[2 * i + 1] for i, name in enumerate(settings)}
        ors = {name: draws[:, 2 * i] / draws[:, 2 * i + 1] for i, name in enumerate(settings)}
        out = {name: {"odds_ratio": with_log(est[name], ors[name])} | (
            {} if name == "B0" else {"inflation": with_log(est[name] / est["B0"], ors[name] / ors["B0"])}) for name in settings}
    return out, ors


def counts(d: pd.DataFrame) -> dict:
    """Rows and cut-ins of H1 by setting, follower kind and distance band; cut-ins in strata with both kinds."""
    out = {}
    for name in SETTINGS:
        x = d[d["setting"] == name]
        out[name] = {f"{what}_{kind}": [round(float(x[f"{what}_{kind}_{b}"].sum()), 1) for b in range(4)]
                     for what in ("rows", "cuts") for kind in KINDS} | {
                         "cuts_in_strata_with_both": {"ref": round(float(x["e1"].sum()), 1), "other": round(float(x["e0"].sum()), 1)}}
    return out


def h1_over(b: dict, log_h1: float, se_h1: float) -> dict:
    """H1 divided by an inflation (with_log), independent uncertainties, normal on the log scale."""
    est, se = log_h1 - b["log"], math.hypot(se_h1, b["se_log"])
    return {"value": round(math.exp(est), 4), "ci95": [round(math.exp(est + q * se), 4) for q in (-1.96, 1.96)], "se_log": round(se, 5)}


def statements(ratios: dict, over: dict, sensitivity: dict) -> dict:
    """The pre-set statements of prereg/EXTERNAL_PLAN.md, section 4."""
    upper = {name: ratios[name]["inflation"]["ci95"][1] for name in ("B2", "B3")}
    lower, kept = over["B2"]["ci95"][0], (sensitivity.get("settings") or {}).get("B2", {}).get("share_of_log_kept")
    return {"viewpoint_as_modelled_does_not_explain_H1": {
                "rule": f"upper 95% limit of B below {H1_LOWER} in B2 and in B3", "upper_limits": upper,
                "holds": bool(all(v < H1_LOWER for v in upper.values()))},
            "excess_stays_outside_the_negligible_range": {
                "rule": f"H1 / B has a lower 95% limit above {NEGLIGIBLE} in B2", "lower_limit": lower, "holds": bool(lower > NEGLIGIBLE)},
            "bench_detects_an_effect": {
                "rule": f"with a clean odds ratio of {H1_VALUE}, B2 keeps at least {KEPT_MIN:.0%} of its logarithm",
                "share_kept": kept, "holds": None if kept is None else bool(kept >= KEPT_MIN)}}


def effect_weights(clean: pd.DataFrame, target: float = H1_VALUE) -> np.ndarray | None:
    """Weights 1 + f k per scene, k its clean cut-ins ahead of the reference, such that the weighted clean odds ratio is `target`.
    The odds ratio is a ratio of two linear functions of f, so f is solved for. None if no f with weights >= 0 exists."""
    k = clean[[f"cuts_ref_{b}" for b in range(4)]].sum(axis=1).to_numpy(float)
    num, den = clean["num"].to_numpy(float), clean["den"].to_numpy(float)
    below = (k * num).sum() - target * (k * den).sum()
    if below == 0.0 or not k.any():
        return None
    w = 1.0 + (target * den.sum() - num.sum()) / below * k
    return w if (w >= 0.0).all() else None


def sensitivity(d: pd.DataFrame, n_boot: int) -> dict:
    """What is left of an odds ratio of 1.67 in every setting (effect_weights)."""
    clean = d[d["setting"] == "B0"].sort_values("uid")
    w = effect_weights(clean)
    if w is None:
        return {"error": f"no weights give a clean odds ratio of {H1_VALUE}"}
    ratios, ors = inflation(d, n_boot, weight=w)
    k = clean[[f"cuts_ref_{b}" for b in range(4)]].sum(axis=1).to_numpy(float)
    out = {}
    for name in SETTINGS:
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.log(ors[name]) / np.log(ors["B0"])
        out[name] = {"odds_ratio": ratios[name]["odds_ratio"], "share_of_log_kept": round(ratios[name]["odds_ratio"]["log"] / math.log(H1_VALUE), 4),
                     "share_ci95": ci(share)}
    return {"weight_per_cut_in": round(float((w[k > 0][0] - 1.0) / k[k > 0][0]), 4), "scenes_with_a_cut_in_ahead_of_the_reference": int((k > 0).sum()),
            "settings": out}


def lost_and_gained(c: pd.DataFrame, scenes: pd.DataFrame, n_boot: int) -> dict:
    """Shares of the clean cut-ins by what becomes of them, and gained cut-ins relative to the clean ones, by setting, follower kind
    and distance band; block intervals for the bands together."""
    block, uid = block_of(scenes), scenes["uid"].to_numpy()
    n_blocks = int(block.max()) + 1
    out: dict = {}
    for name in SEEN:
        for k, kind in enumerate(KINDS):
            x = c[(c["setting"] == name) & (c["sdc"] == k)]
            n = {st: np.bincount(x.loc[x["state"] == st, "db"], minlength=4) for st in STATES}
            clean = sum(n[st] for st in STATES[:4])
            flat = np.stack([(x["state"].isin(STATES[:4])), x["state"].isin(STATES[2:4]), x["state"].isin(STATES[1:4]),
                             x["state"].isin(STATES[4:])], axis=1).astype(float)
            dr = draw_sums(flat, block[np.searchsorted(uid, x["uid"])], n_blocks, n_boot)
            t = flat.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                share = {q: {"value": round(float(t[i] / t[0]), 4) if t[0] else None, "ci95": ci(dr[:, i] / dr[:, 0])}
                         for i, q in ((1, "lost"), (2, "lost_or_other_kind"), (3, "gained"))}
            out.setdefault(name, {})[kind] = {"clean": int(clean.sum()), "clean_by_band": clean.tolist(),
                                              "by_band": {st: v.tolist() for st, v in n.items()}, "share_of_clean": share}
    return out


def steps(d: pd.DataFrame) -> dict:
    """Share of the vehicle-steps within the range that each setting loses, by distance band."""
    out = {}
    for name in SEEN:
        x = d[d["setting"] == name]
        n = np.array([x[f"steps_in_range_{b}"].sum() for b in range(5)], float)
        out[name] = {q: [round(float(v), 4) for v in np.array([x[f"steps_{q}_{b}"].sum() for b in range(5)]) / n]
                     for q in ("absent", "occluded", "lost")} | {"lost_in_all": round(float(sum(x[f"steps_lost_{b}"].sum() for b in range(5)) / n.sum()), 4)}
    return out


def response_errors(e: pd.DataFrame, scenes: pd.DataFrame, share: np.ndarray, n_boot: int) -> dict:
    """Mean and SD of the error (seen - clean) of the followers' measures by distance of the follower from the reference; the mean
    weighted with `share` [5], the distances of WOMD's human followers, and minus that mean: the difference "SDC - human" that
    measurement alone creates."""
    block, uid = block_of(scenes), scenes["uid"].to_numpy()
    n_blocks = int(block.max()) + 1
    out: dict = {"distance_share_in_womd": [round(float(v), 4) for v in share]}
    for name in RESPONSE_SETTINGS:
        x = e[e["setting"] == name]
        band = np.digitize(x["distance"], STEP_BANDS)
        for m in MEASURES:
            err = (x[f"seen_{m}"] - x[f"clean_{m}"]).to_numpy(float)
            ok = np.isfinite(err)
            one = np.eye(5)[band[ok]]
            t = np.concatenate([one * err[ok][:, None], one], axis=1)
            dr = draw_sums(t, block[np.searchsorted(uid, x["uid"].to_numpy()[ok])], n_blocks, n_boot)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean, means = t.sum(0)[:5] / t.sum(0)[5:], dr[:, :5] / dr[:, 5:]
            bias, biases = float(mean @ share), means @ share
            out.setdefault(name, {})[m] = {
                "n": one.sum(0).astype(int).tolist(), "mean_error": [round(float(v), 4) for v in mean],
                "sd_error": [round(float(np.std(err[ok][band[ok] == b], ddof=1)), 4) if (band[ok] == b).sum() > 1 else None for b in range(5)],
                "sd_clean": round(float(np.nanstd(x[f"clean_{m}"])), 4), "lost": int((np.isfinite(x[f"clean_{m}"]) & ~ok).sum()),
                "bias_of_human_followers": {"value": round(bias, 4), "ci95": ci(biases)},
                "difference_sdc_minus_human_created": {"value": round(-bias, 4), "ci95": ci(-biases)}}
    return out


def monte_carlo(d: pd.DataFrame, main_ratios: dict, n_all: int, n_boot: int) -> dict:
    """Spread of log B over the replicates of the random errors, in the scenes that have them and scaled to all scenes; and what
    more draws per scene would gain: the block SE of log B in these scenes with one draw per scene (the mean over the draws) and
    with the Mantel-Haenszel sums of a scene averaged over its draws."""
    uids = d.loc[d["replicate"] > 0, "uid"].unique()
    if uids.size == 0:
        return {}
    x = d[d["uid"].isin(uids)]
    b0 = x[x["setting"] == "B0"]
    clean = b0[["num", "den"]].sum()

    def se(seen: pd.DataFrame, name: str) -> float:
        return inflation(pd.concat([b0, seen]), n_boot, settings=("B0", name))[0][name]["inflation"]["se_log"]

    out: dict = {"scenes": int(uids.size), "replicates": int(x["replicate"].max()) + 1}
    for name in SEEN:
        seen = x[x["setting"] == name]
        num, den = seen.groupby("replicate")[["num", "den"]].sum().to_numpy(float).T
        with np.errstate(divide="ignore", invalid="ignore"):
            log_b = np.log((num / den) / (clean["num"] / clean["den"]))
            sd = float(np.std(log_b, ddof=1))
        out[name] = {"B": [round(float(v), 4) for v in np.exp(log_b)], "sd_log_B": round(sd, 5),
                     "sd_log_B_scaled_to_all_scenes": round(sd * math.sqrt(uids.size / n_all), 5),
                     "se_log_B_of_the_main_run": main_ratios[name]["inflation"]["se_log"],
                     "se_log_B_in_these_scenes": {
                         "one_draw": round(float(np.mean([se(g, name) for _, g in seen.groupby("replicate")])), 5),
                         "draws_averaged": se(seen.groupby(["uid", "site", "run", "t0", "setting"], as_index=False)[["num", "den"]].mean(), name)}}
    return out


def read_out(tables: dict[str, pd.DataFrame], h1: dict, share: np.ndarray, n_boot: int = BOOT) -> dict:
    """All results from the stored tables. h1: estimate (log odds ratio) and se of H1; share [5]: distances of WOMD's human
    followers. Parts for which no scene holds a cut-in or an event are empty."""
    everything, cuts, followed = tables["sums"], tables["cut_ins"], tables["responses"]
    d = everything[everything["replicate"] == 0]
    scenes = d[d["setting"] == "B0"].sort_values("uid").reset_index(drop=True)
    ratios, _ = inflation(d, n_boot)
    by_distance, _ = inflation(d, n_boot, "_d")
    over = {name: h1_over(ratios[name]["inflation"], h1["estimate"], h1["se"]) for name in SETTINGS[1:]}
    effect = sensitivity(d, n_boot)
    out = {"scenes": len(scenes), "blocks": int(block_of(scenes).max()) + 1, "statements": statements(ratios, over, effect),
           "odds_ratios": ratios, "odds_ratios_within_distance_bands": by_distance, "h1_over_b": over, "counts": counts(d),
           "cut_ins": lost_and_gained(cuts, scenes, n_boot) if len(cuts) else {}, "vehicle_steps_lost": steps(d), "sensitivity": effect,
           "responses": response_errors(followed, scenes, share, n_boot) if len(followed) else {},
           "monte_carlo": monte_carlo(everything, ratios, len(scenes), n_boot),
           "seconds_per_scene": {name: round(float(g["seconds"].mean()), 3) for name, g in d.groupby("setting")}}
    if scenes["site"].nunique() > 1:
        out["by_site"] = {site: inflation(g, n_boot)[0] | {"scenes": int((g["setting"] == "B0").sum()), "counts": counts(g)}
                          for site, g in d.groupby("site")}
    return out


# ---- the run --------------------------------------------------------------------------------------

def load_tables(folder: Path, names: list[str]) -> dict[str, pd.DataFrame]:
    return {t: pd.concat([pq.read_table(folder / f"{t}-{n}.parquet").to_pandas() for n in names], ignore_index=True) for t in TABLES}


def survey_run(task: tuple) -> tuple[dict, pd.DataFrame]:
    """survey(), after which the worker does not keep the run in memory."""
    out = survey(task)
    tgsim.load_run.cache_clear()
    return out


def by_run(tasks: list[tuple]) -> list[list[tuple]]:
    """The tasks of work() grouped by run, the run with the most scenes first."""
    groups: dict[tuple, list[tuple]] = {}
    for t in tasks:
        groups.setdefault((t[2]["site"].iloc[0], int(t[2]["run"].iloc[0])), []).append(t)
    return sorted(groups.values(), key=lambda g: -sum(len(t[2]) for t in g))


def work_run(tasks: list[tuple]) -> dict:
    """The chunks of one run, one after the other in one process: no run is in memory twice (that of I-395 takes 1.5 GB while it
    is loaded). Prints a line per chunk."""
    done, peak, start = 0, 0.0, time.perf_counter()
    for task in tasks:
        r = work(task)
        done, peak = done + r["scenes"], max(peak, r.get("rss_mb", 0.0))
        print(f"{r['chunk']} {r['status']}: {r['scenes']} scenes, {r['seconds']:.0f} s, worker {peak:.0f} MB", flush=True)
    tgsim.load_run.cache_clear()
    return {"run": tasks[0][1].rsplit("-", 1)[0], "scenes": done, "rss_mb": peak, "seconds": time.perf_counter() - start}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-windows", type=int, default=MAX_WINDOWS, help="per site")
    ap.add_argument("--replicate-scenes", type=int, default=300, help="scenes with further draws of the errors (dev only)")
    ap.add_argument("--out", default="tgsim_bench.json", help="name of the result (dev only)")
    a = ap.parse_args(argv)
    mode = external.name()
    out_file = external.output_file(a.out)                       # refuses before any work if a final result exists
    sites = [tgsim.DEV_SITE] if mode == "dev" else list(tgsim.SITES)
    calibration = paths.RESULTS / "external" / "dev" / CALIBRATION
    confirmed = paths.RESULTS / "confirm" / "confirmatory.json"
    inputs = [vantage.MODEL, calibration, confirmed, *(f(site) for site in sites for f in (tgsim.table_path, tgsim.road_path))]
    external.require(inputs)
    ingest.lower_priority()
    start = time.perf_counter()
    context = mp.get_context("forkserver")
    with context.Pool(max(1, min(a.workers, 2))) as pool:
        surveyed = pool.map(survey_run, [(site, run, None) for site in sites for run in tgsim.read_roads(site)], chunksize=1)
        runs = [q for q, _ in surveyed]
        windows = plan(sites, pd.concat([c for _, c in surveyed], ignore_index=True), a.max_windows,
                       a.replicate_scenes if mode == "dev" else 0, REPLICATES - 1)
        folder = paths.FAST / "external" / "tgsim" / "bench" / mode / run_key([vantage.MODEL, *inputs[3:]], windows)
        paths.assert_not_in_repo(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tasks = [(folder, name, w, None) for name, w in chunks(windows)]
        print(f"[{mode}] {len(windows)} windows of {len(runs)} runs in {len(tasks)} chunks, {folder}", flush=True)
        done, peak = 0, 0.0
        for r in pool.imap_unordered(work_run, by_run(tasks), chunksize=1):
            done, peak = done + r["scenes"], max(peak, r["rss_mb"])
            print(f"[{mode}] run {r['run']} complete after {r['seconds']:.0f} s; {done}/{len(windows)} scenes after "
                  f"{time.perf_counter() - start:.0f} s", flush=True)
    h1 = json.loads(confirmed.read_text())["hypotheses"]["H1"]
    share = np.array(json.loads(calibration.read_text())["human_followers_in_womd"]["share_by_distance"], float)
    result = {"note": external.describe(), "runs": runs, "windows": windows.groupby("site").size().to_dict(),
              **read_out(load_tables(folder, [t[1] for t in tasks]), h1, share),
              "run": {"seconds": round(time.perf_counter() - start), "peak_worker_mb": round(peak),
                      "tables": folder.relative_to(paths.FAST).as_posix()}}      # below WOMD_FAST_ROOT
    out_file.write_text(json.dumps(external.stamp(result), indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("scenes", "blocks", "statements", "odds_ratios", "h1_over_b")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

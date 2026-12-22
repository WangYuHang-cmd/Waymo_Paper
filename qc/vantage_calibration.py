"""How WOMD's tracks lose vehicles, and whether the measurement bench loses at least as much (prereg/EXTERNAL_PLAN.md, section 4).

    python qc/vantage_calibration.py [--parts 40] [--scenes 300]

Sets the two constants of womdcut/vantage.py that no publication gives: ID_GAP_S, the longest gap after which a vehicle keeps its
track, and ABSENT_MEAN_S, the mean length of an absence. Statistics of tracks only; nothing here looks at lane changes or at who
follows whom. The same function, tally(), describes
  womd      development segments of training_20s (womdcut.splits.is_dev) from --parts store parts drawn with SEED; `freeway` holds
            the segments whose SDC drives at FAST or more on average, the traffic closest to TGSIM's;
  settings  --scenes scenes of TGSIM's development site as the reference sees them in B0-B3 (vantage.SETTINGS);
  grid      the same scenes in B2 with other mean lengths of an absence.
All numbers are for moving vehicles (MOVING), by distance from the SDC or the reference (0-15-30-45-60 m and beyond):
  missing_share       share of the steps without a state between a vehicle's first and last state
  gaps                lengths (in steps) of the gaps inside tracks
  ends_per_100_s      tracks that end although the segment goes on for REST_S or more, per 100 s in which a vehicle is seen
  back                share of these ends after which, within BACK_S, a new track begins where the vehicle should be (on its line,
                      ACROSS_M to the side at most, and as far ahead as its speed takes it, plus or minus 2 m + 0.75 m/s^2 x t^2),
                      and how long nothing is seen in between; in the bench also the share of these pairs that are the same vehicle
Rules
  ID_GAP_S        the longest gap inside WOMD's tracks.
  ABSENT_MEAN_S   an absence that ends within ID_GAP_S is a gap inside a track, a longer one ends the track. For absences with a
                  constant rate of ending, mean M, the share of the longer ones is (1 - 0.1 s / M)^n, n the steps of ID_GAP_S. In
                  WOMD this share is ends / (ends + gaps) within 60 m; ends of other causes (a vehicle turns off, stops being
                  labelled) are in it, so M comes out too long rather than too short.
human_followers_in_womd: distance from the SDC at the crossing (sdc_dist_lag_x of the events table) of the human followers in the
events of H2 and H3 (s43.load, both vehicles human-driven, neither mined), the weights of the responses in
scripts/s63_tgsim_bench.py.
Writes results/external/dev/vantage_calibration.json (aggregates only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import external, ingest, sample, splits, store, tgsim, vantage
from womdcut.scenario import FLAG_LEN_MISMATCH, ScenarioArrays, split_uid

SEED = 20261221
BANDS = (15.0, 30.0, 45.0, 60.0)
NAMES = ("0-15 m", "15-30 m", "30-45 m", "45-60 m", "over 60 m")       # lists by band end with "all within 60 m"
MOVING = 2.0           # m/s
FAST = 15.0            # m/s, mean speed of the SDC in `freeway`
REST_S = 1.0           # s
BACK_S = 5.0           # s
ACROSS_M = 1.5         # m
GRID = (0.2, 0.3, 0.5, 1.0, 2.0, 4.0)     # s, mean length of an absence
MAX_GAP = 200          # steps


# ---- statistics of one scene ----------------------------------------------------------------------

def empty() -> dict[str, np.ndarray]:
    return {"scenes": np.zeros(1), **{c: np.zeros(5) for c in ("span", "missing", "at_risk", "ends", "back_same")},
            "gaps": np.zeros((5, MAX_GAP)), "back": np.zeros((5, MAX_GAP))}


def tally(s: ScenarioArrays, vehicle: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Additive counts of one scene (module docstring): vehicle-steps in span, missing and at_risk, ends, gaps and back by missing
    steps. vehicle: the true vehicle of every track, if known (counts back_same)."""
    out = empty()
    out["scenes"][0] = 1
    ref, n_steps = int(s.sdc_track_index), s.n_steps
    xy = s.xyz[..., :2].astype(float)
    distance = np.hypot(*np.moveaxis(xy - xy[ref], -1, 0))
    speed = np.hypot(s.vel[..., 0], s.vel[..., 1]).astype(float)
    rest = round(REST_S / tgsim.STEP_S)
    begins, ends = [], []
    for i in np.flatnonzero(s.is_vehicle & s.valid.any(axis=1)):
        if i == ref:
            continue
        at = np.flatnonzero(s.valid[i])
        span = np.arange(at[0], at[-1] + 1)
        d, v = np.interp(span, at, distance[i, at]), np.interp(span, at, speed[i, at])
        band, moving, ok = np.digitize(d, BANDS), v >= MOVING, s.valid[i, span]
        out["span"] += np.bincount(band[moving], minlength=5)
        out["missing"] += np.bincount(band[moving & ~ok], minlength=5)
        out["at_risk"] += np.bincount(band[moving & ok & (span < n_steps - rest)], minlength=5)
        for a, b in zip(at[:-1], at[1:], strict=True):
            if b > a + 1 and min(speed[i, a], speed[i, b]) >= MOVING:
                out["gaps"][band[(a + b) // 2 - at[0]], b - a - 1] += 1
        begins.append((i, at[0]))
        if at[-1] < n_steps - rest and v[-1] >= MOVING:
            out["ends"][band[-1]] += 1
            ends.append((i, at[-1], band[-1]))
    taken: set[int] = set()
    for i, u, b in sorted(ends, key=lambda e: e[1]):
        k, missing = _continuation(xy, s.vel[i, u].astype(float), i, u, [q for q in begins if q[0] not in taken])
        if k >= 0:
            taken.add(k)
            out["back"][b, missing] += 1
            out["back_same"][b] += vehicle is not None and vehicle[i] == vehicle[k]
    return out


def _continuation(xy: np.ndarray, velocity: np.ndarray, i: int, u: int, begins: list[tuple[int, int]]) -> tuple[int, int]:
    """(track, missing steps) of the first track that begins where the vehicle of track i, last seen at step u, should be; -1, 0
    if there is none within BACK_S."""
    ahead = velocity / np.hypot(*velocity)
    for k, w in sorted(begins, key=lambda q: q[1]):
        t = (w - u) * tgsim.STEP_S
        if k == i or not 0 < t <= BACK_S:
            continue
        off = xy[k, w] - xy[i, u] - velocity * t
        if abs(off @ ahead) <= 2.0 + 0.75 * t * t and abs(ahead[0] * off[1] - ahead[1] * off[0]) <= ACROSS_M:
            return int(k), int(w - u - 1)
    return -1, 0


def add(total: dict[str, np.ndarray], one: dict[str, np.ndarray]) -> None:
    for c in total:
        total[c] += one[c]


def _quantiles(hist: np.ndarray, q=(0.5, 0.9, 0.99, 1.0)) -> dict[str, float]:
    """Quantiles (s) of a histogram over missing steps."""
    n = hist.sum()
    return {f"q{100 * p:g}_s": round(float(np.searchsorted(np.cumsum(hist), p * n - 1e-9) * tgsim.STEP_S), 1) for p in q} if n else {}


def summary(t: dict[str, np.ndarray], same: bool = False) -> dict:
    """The numbers of the module docstring from the counts of many scenes."""
    def share(a: np.ndarray, b: np.ndarray) -> list[float]:
        """a / b by band, and over the bands within 60 m."""
        a, b = (np.append(v, v[:4].sum()) for v in (a, b))
        return [round(float(v), 5) for v in a / np.maximum(b, 1e-9)]

    gaps, back = t["gaps"][:4].sum(axis=0), t["back"][:4].sum(axis=0)
    seconds = t["at_risk"] * tgsim.STEP_S
    out = {"scenes": int(t["scenes"][0]), "vehicle_hours_within_60_m": round(float(t["span"][:4].sum()) * tgsim.STEP_S / 3600, 1),
           "missing_share": share(t["missing"], t["span"]), "gaps_per_100_s": share(100 * t["gaps"].sum(axis=1), t["span"] * tgsim.STEP_S),
           "gaps_within_60_m": {"number": int(gaps.sum()), "by_missing_steps": {str(k): int(gaps[k]) for k in range(1, 11)}
                                | {"over 10": int(gaps[11:].sum())}, **_quantiles(gaps)},
           "ends_per_100_s": share(100 * t["ends"], seconds), "ends_within_60_m": int(t["ends"][:4].sum()),
           "back_share_of_ends": share(t["back"].sum(axis=1), t["ends"]),
           "back_within_60_m": {"number": int(back.sum()), "missing": _quantiles(back)}}
    if same:
        out["back_within_60_m"]["same_vehicle_share"] = round(float(t["back_same"][:4].sum() / max(back.sum(), 1)), 4)
    return out


def mean_absence(t: dict[str, np.ndarray], id_gap_steps: int) -> float:
    """ABSENT_MEAN_S by the rule of the module docstring, from the counts within 60 m."""
    gaps, ends = t["gaps"][:4].sum(), t["ends"][:4].sum()
    longer = ends / (ends + gaps)
    return float(tgsim.STEP_S / (1.0 - longer ** (1.0 / id_gap_steps)))


# ---- WOMD -----------------------------------------------------------------------------------------

def womd(n_parts: int) -> dict[str, dict[str, np.ndarray]]:
    """Counts of the development segments in n_parts store parts, all of them and the fast ones."""
    split = "training_20s"
    index = store.read_index(split)
    shard = pd.Series(index.column("uid").to_numpy()).map(lambda u: split_uid(int(u))[1]).to_numpy()
    dev = np.isin(shard, sorted(splits.dev_shards(split)))
    parts = np.unique(index.column("part").to_numpy()[dev])
    parts = np.sort(np.random.default_rng(SEED).choice(parts, size=min(n_parts, parts.size), replace=False))
    out = {"all": empty(), "freeway": empty()}
    t0 = time.perf_counter()
    for n, part in enumerate(parts):
        for s in store.read_part(split, int(part), with_map=False):
            ref = s.sdc_track_index
            if not splits.is_dev(split, s.shard) or s.flags & FLAG_LEN_MISMATCH or ref < 0 or not s.valid[ref].all():
                continue
            one = tally(s)
            add(out["all"], one)
            if np.hypot(*s.vel[ref].T).mean() >= FAST:
                add(out["freeway"], one)
        print(f"womd part {n + 1}/{len(parts)}: {int(out['all']['scenes'][0])} segments after {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def human_followers() -> dict:
    """Distances of WOMD's human followers in the events of H2 and H3, development subset."""
    if sample.name() != "dev":
        raise ValueError("the distances come from the development subset: unset WOMD_SAMPLE")
    spec = importlib.util.spec_from_file_location("s43", Path(__file__).resolve().parents[1] / "scripts" / "s43_dev_interactions.py")
    s43 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s43)
    s43.COLS = [*s43.COLS, "sdc_dist_lag_x"]
    ev = s43.load()
    d = ev.loc[~ev["is_sdc"] & ~ev["lag_is_sdc"] & (ev["mining"] == "neither"), "sdc_dist_lag_x"].to_numpy(float)
    d = d[np.isfinite(d)]
    n = np.bincount(np.digitize(d, BANDS), minlength=5)
    return {"events": int(d.size), "bands": list(NAMES), "share_by_distance": [round(float(v), 5) for v in n / d.size]}


# ---- the bench ------------------------------------------------------------------------------------

def bench(n_scenes: int) -> tuple[dict[str, dict], dict[float, dict]]:
    """(counts per setting, counts of B2 per mean length of an absence in GRID) on scenes of the development site."""
    site = tgsim.DEV_SITE
    windows = pd.concat([tgsim.candidate_windows(tgsim.load_run(site, run)) for run in tgsim.read_roads(site)], ignore_index=True)
    windows = tgsim.draw_windows(windows, n_scenes, SEED).sort_values(["run", "t0"])
    models = vantage.read_models()
    settings = {name: empty() for name in vantage.SETTINGS}
    grid = {m: empty() for m in GRID}
    t0 = time.perf_counter()
    for n, w in enumerate(windows.itertuples()):
        s = tgsim.build_scene(site, int(w.run), int(w.vehicle), float(w.t0))
        for total, q in [*((settings[name], q) for name, q in vantage.SETTINGS.items()),
                         *((grid[m], replace(vantage.SETTINGS["B2"], absent_mean_s=m)) for m in GRID)]:
            d = vantage.degrade(s, q, models)
            add(total, tally(d, vantage.source_id(d.object_id)))
        if (n + 1) % 50 == 0:
            print(f"bench scene {n + 1}/{len(windows)} after {time.perf_counter() - t0:.0f} s", flush=True)
    return settings, grid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=40, help="store parts of WOMD")
    ap.add_argument("--scenes", type=int, default=300, help="scenes of the development site")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    out_file = external.output_file("vantage_calibration.json")
    w = womd(a.parts)
    longest = max(int(np.flatnonzero(t["gaps"][:4].sum(axis=0)).max()) for t in w.values())
    settings, grid = bench(a.scenes)
    result = {"note": external.describe(), "bands": [*NAMES, "all within 60 m"],
              "constants": {"ID_GAP_S": vantage.ID_GAP_S, "ABSENT_MEAN_S": vantage.ABSENT_MEAN_S},
              "by_the_rules": {"ID_GAP_S": round(longest * tgsim.STEP_S, 1),
                               "ABSENT_MEAN_S": {name: round(mean_absence(t, longest), 3) for name, t in w.items()}},
              "womd": {name: summary(t) for name, t in w.items()}, "settings": {name: summary(t, True) for name, t in settings.items()},
              "grid_of_B2_by_mean_absence_s": {str(m): summary(t, True) for m, t in grid.items()},
              "human_followers_in_womd": human_followers()}
    out_file.write_text(json.dumps(external.stamp(result), indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

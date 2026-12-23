"""What the measurement bench takes from WOMD's development tracks (prereg/EXTERNAL_PLAN.md, section 4), and whether its settings
lose vehicles as WOMD does.

    python qc/vantage_calibration.py [--parts 0] [--scenes 300] [--checks results/dev/cutin_checks.json]

All development segments of training_20s (womdcut.splits.is_dev; --parts limits the store parts, 0 = all). Statistics of tracks and
boxes, and the rate of cut-ins with the distance; nothing here is chosen by a result of the bench.

womd_losses   how records of vehicles that move (MOVING) in the SDC's direction (headings less than attempts.WITH_SDC apart) are
              interrupted, by distance from the SDC (BANDS), from tally():
                gap    missing steps inside a track, per second in which such a vehicle is on record, and their number of steps
                back   the track ends although the vehicle is expected within tgsim.RECORD_M of the SDC a second later (its
                       velocity and the SDC's recorded path) and within BACK_S a new track begins where the vehicle should be
                       (on its line, ACROSS_M to the side at most, and as far ahead as its speed takes it, plus or minus
                       2 m + 0.75 m/s^2 x t^2); per second on record, and the missing steps in between
                gone   such an end without such a beginning
                late   a track begins although the vehicle was expected within the range a second earlier, and no track ended
                       that it continues; per second on record
              Ends in the last BACK_S of a segment and beginnings in the first BACK_S are not judged and not at risk.
              on_record_by_time: vehicles on record every 2 s of the segments, relative to their mean: constant, i.e. as many
              vehicles appear within the range as are lost for good. `fast` is the same for the segments whose SDC drives at FAST or
              more on average, the traffic closest to TGSIM's (for comparison only).
heights       median height of the vehicle tracks by median length, over their steps within HEIGHT_M of the SDC.
profile       cut-ins per opportunity row (rows of H1's development subset: s45.parts, neither vehicle mined, cutter within 60 m of
              the SDC, human follower) by the cutter's distance from the SDC in bands of PROFILE_M, relative to the nearest band.
human_followers_in_womd   distance from the SDC at the crossing (sdc_dist_lag_x) of the human followers in the events of H2 and
              H3 (s43.load, both vehicles human-driven, neither mined): the weights of the responses in the bench.
still_on_record_in_womd   how long cutters stay on record in WOMD, copied from the result of scripts/s46_dev_cutin_checks.py
              (--checks, block post_hoc_h1_record_loss, group human_with_sdc); shown beside the bench's, nothing is tuned to it.
settings      tally() and the shares of missing vehicle-steps on --scenes scenes of TGSIM's development site in every setting of
              womdcut/vantage.py, with the losses and heights measured here.
constants     two constants of womdcut/vantage.py by their rules:
                ID_GAP_S        the longest gap inside WOMD's tracks (all but a share of 1e-4 of the gaps)
                ABSENT_MEAN_S   an absence that ends within ID_GAP_S is a gap inside a track, a longer one ends it. For absences
                                with a constant rate of ending, mean M, the share of the longer ones is (1 - 0.1 s / M)^n, n the
                                steps of ID_GAP_S. In WOMD this share is ends / (ends + gaps) within 60 m; ends of other
                                causes (a vehicle turns off) are in it, so M comes out too long rather than too short.
Writes results/external/dev/vantage_calibration.json (aggregates only), an input of the bench.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from womdcut import external, ingest, paths, sample, splits, store, tgsim, vantage
from womdcut.attempts import WITH_SDC
from womdcut.scenario import FLAG_LEN_MISMATCH, ScenarioArrays, split_uid, wrap_angle

SEED = 20261221
BANDS = (15.0, 30.0, 45.0, 60.0)
NAMES = ("0-15 m", "15-30 m", "30-45 m", "45-60 m", "over 60 m")
MOVING = 2.0           # m/s
FAST = 15.0            # m/s, mean speed of the SDC in `fast`
BACK_S = vantage.BREAK_STEPS * tgsim.STEP_S        # 5 s
ACROSS_M = 1.5         # m
EXPECT_S = 1.0         # s
HEIGHT_M = 30.0        # m
LENGTHS = (4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 9.0, 12.0, 16.0)     # m, limits between the classes of length
PROFILE_M = 10.0       # m
MAX_GAP = 20           # steps, the last entry holds longer ones
EVERY = 20             # steps between the instants of on_record_by_time
RANKS = (np.arange(40) + 0.5) / 40      # of the equally likely values that stand for a distribution
K = len(NAMES)


# ---- losses ---------------------------------------------------------------------------------------

def empty(n_times: int = 10) -> dict[str, np.ndarray]:
    return {"scenes": np.zeros(1), **{c: np.zeros(K) for c in ("seen", "far", "at_risk", "ends", "at_risk_back", "late", "same")},
            "gaps": np.zeros((K, MAX_GAP + 1)), "back": np.zeros((K, vantage.BREAK_STEPS)), "present": np.zeros((K, n_times))}


def tally(s: ScenarioArrays, vehicle: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Additive counts of one scene by distance band (module docstring): vehicle-steps on record (seen; far, their summed
    distance), at risk of ending and, back in time, of beginning; gaps by missing steps (index 1 and up); ends, back by missing
    steps (index 0 and up), late; vehicles on record every 2 s. vehicle: the true vehicle of every track, if known (same: how
    many of the back are the same vehicle)."""
    out, ref = empty(), int(s.sdc_track_index)
    out["scenes"][0] = 1
    who = np.flatnonzero(s.is_vehicle & s.valid.any(axis=1) & (np.arange(s.n_tracks) != ref))
    if who.size == 0:
        return out
    valid, steps, last_step = s.valid[who], np.arange(s.n_steps), s.n_steps - 1
    path = s.xyz[ref, :, :2].astype(float)
    xy, vel = s.xyz[who, :, :2].astype(float), s.vel[who].astype(float)
    distance = np.hypot(*np.moveaxis(xy - path, -1, 0))
    turn = wrap_angle(s.heading[who].astype(float) - s.heading[ref].astype(float))
    with np.errstate(invalid="ignore"):
        ok = valid & (np.hypot(*np.moveaxis(vel, -1, 0)) >= MOVING) & (np.abs(turn) < WITH_SDC)
    band = np.digitize(np.nan_to_num(distance, nan=np.inf), BANDS)
    first, last = np.where(valid, steps, s.n_steps).min(axis=1), np.where(valid, steps, -1).max(axis=1)

    def count(mask: np.ndarray) -> np.ndarray:
        return np.bincount(band[mask], minlength=K)

    def expected(shift: int) -> np.ndarray:
        """Whether the vehicle should be within the range `shift` steps later."""
        then = np.clip(steps + shift, 0, last_step)
        with np.errstate(invalid="ignore"):
            return np.hypot(*np.moveaxis(xy + vel * ((then - steps) * tgsim.STEP_S)[:, None] - path[then], -1, 0)) <= tgsim.RECORD_M

    rest, ahead = vantage.BREAK_STEPS, round(EXPECT_S / tgsim.STEP_S)
    before_last = ok & (steps < last[:, None])
    out["seen"] += count(before_last)
    out["far"] += np.bincount(band[before_last], distance[before_last], minlength=K)
    i, k = np.nonzero(before_last[:, :-1] & ~valid[:, 1:])                       # the last state before a gap
    following = np.minimum.accumulate(np.where(valid, steps, s.n_steps)[:, ::-1], axis=1)[:, ::-1]
    np.add.at(out["gaps"], (band[i, k], np.minimum(following[i, k + 1] - k - 1, MAX_GAP)), 1)
    end, begin = ok & expected(ahead) & (steps <= last_step - rest), ok & expected(-ahead) & (steps >= rest)
    out["at_risk"] += count(end)
    out["at_risk_back"] += count(begin)
    is_last, is_first = steps == last[:, None], steps == first[:, None]
    out["ends"] += count(end & is_last)
    taken = np.zeros(who.size, dtype=bool)
    for q in sorted(np.flatnonzero((last < last_step) & ok[np.arange(who.size), last]), key=lambda v: last[v]):
        u = last[q]
        k = _continuation(xy, vel[q, u], q, u, first, taken)
        if k >= 0:
            taken[k] = True
            if end[q, u]:
                out["back"][band[q, u], first[k] - u - 1] += 1
                out["same"][band[q, u]] += vehicle is not None and vehicle[who[q]] == vehicle[who[k]]
    out["late"] += count(begin & is_first & ~taken[:, None])
    for n in range(out["present"].shape[1]):
        if n * EVERY <= last_step:
            at = ok[:, n * EVERY] & (distance[:, n * EVERY] <= tgsim.RECORD_M)
            out["present"][:, n] += np.bincount(band[at, n * EVERY], minlength=K)
    return out


def _continuation(xy: np.ndarray, velocity: np.ndarray, i: int, u: int, first: np.ndarray, taken: np.ndarray) -> int:
    """The first track that begins, within BACK_S after step u, where the vehicle of track i, last seen then, should be; -1 if
    there is none."""
    t = (first - u) * tgsim.STEP_S
    near = np.flatnonzero((t > 0) & (t <= BACK_S + 1e-9) & ~taken & (np.arange(first.size) != i))
    along = velocity / np.hypot(*velocity)
    for k in near[np.argsort(first[near], kind="stable")]:
        off = xy[k, first[k]] - xy[i, u] - velocity * t[k]
        if abs(off @ along) <= 2.0 + 0.75 * t[k] ** 2 and abs(along[0] * off[1] - along[1] * off[0]) <= ACROSS_M:
            return int(k)
    return -1


def add(total: dict[str, np.ndarray], one: dict[str, np.ndarray]) -> None:
    for c in total:
        total[c] += one[c]


def ranked(counts: np.ndarray) -> list[int]:
    """The numbers with ranks RANKS among 0, 1, 2, ..., each present `counts` times."""
    c = np.cumsum(counts)
    return np.searchsorted(c, RANKS * c[-1]).tolist() if c[-1] > 0 else []


def losses(t: dict[str, np.ndarray], same: bool = False) -> dict:
    """womd_losses (module docstring) from the counts of many scenes, in the form that womdcut.vantage.read_calibration takes."""
    def rate(n: np.ndarray, steps: np.ndarray) -> list[float]:
        return [round(float(v), 6) for v in n / np.maximum(steps * tgsim.STEP_S, 1e-9)]

    gaps, back = t["gaps"][:, 1:].sum(axis=1), t["back"].sum(axis=1)
    lengths = np.arange(1, MAX_GAP + 1)
    short = t["gaps"][:, 1:vantage.GAP_STEPS + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_gap, mean_back = t["gaps"][:, 1:] @ lengths / gaps * tgsim.STEP_S, t["back"] @ np.arange(vantage.BREAK_STEPS) / back * tgsim.STEP_S
        out = {
            "scenes": int(t["scenes"][0]), "bands": list(NAMES), "band_limits_m": list(BANDS),
            "mean_distance_m": np.round(t["far"] / t["seen"], 2).tolist(),
            "vehicle_hours_on_record": np.round(t["seen"] * tgsim.STEP_S / 3600, 2).tolist(),
            "per_second_on_record": {"gap": rate(gaps, t["seen"]), "back": rate(back, t["at_risk"]), "gone": rate(t["ends"] - back, t["at_risk"]),
                                     "late": rate(t["late"], t["at_risk_back"])},
            "numbers": {"gap": gaps.astype(int).tolist(), "back": back.astype(int).tolist(), "gone": (t["ends"] - back).astype(int).tolist(),
                        "late": t["late"].astype(int).tolist()},
            "gap_mean_s": np.round(mean_gap, 3).tolist(), "back_mean_s": np.round(mean_back, 3).tolist(),
            "share_of_time_missing": {"gap": np.round(gaps / (t["seen"] * tgsim.STEP_S) * mean_gap, 5).tolist(),
                                      "back": np.round(back / (t["at_risk"] * tgsim.STEP_S) * mean_back, 5).tolist()},
            "gap_share_by_steps": np.round(short / short.sum(axis=1, keepdims=True), 4).tolist(),
            "back_after_steps": [ranked(b) for b in t["back"]],
            "back_after_at_most_the_longest_gap": round(float(t["back"][:, :vantage.GAP_STEPS + 1].sum() / max(back.sum(), 1)), 4),
            "on_record_by_time": np.round(t["present"] / t["present"].mean(axis=1, keepdims=True), 3).tolist()}
    if same:
        out["back_is_the_same_vehicle"] = np.round(t["same"] / np.maximum(back, 1), 3).tolist()
    return out


def longest_gap(t: dict[str, np.ndarray]) -> int:
    """Steps of the longest gap within 60 m, all but a share of 1e-4 of the gaps."""
    n = t["gaps"][:4].sum(axis=0)
    return int(np.searchsorted(np.cumsum(n), (1.0 - 1e-4) * n.sum()))


def mean_absence(t: dict[str, np.ndarray], id_gap_steps: int) -> float:
    """ABSENT_MEAN_S by the rule of the module docstring, from the counts within 60 m."""
    gaps, ends = t["gaps"][:4].sum(), t["ends"][:4].sum()
    return float(tgsim.STEP_S / (1.0 - (ends / (ends + gaps)) ** (1.0 / id_gap_steps)))


# ---- boxes ----------------------------------------------------------------------------------------

def boxes(s: ScenarioArrays) -> np.ndarray:
    """[n, 2] median length and height (m) of every vehicle track but the SDC over its steps within HEIGHT_M of the SDC."""
    ref = int(s.sdc_track_index)
    with np.errstate(invalid="ignore"):
        near = s.valid & (np.hypot(*np.moveaxis(s.xyz[..., :2] - s.xyz[ref, :, :2], -1, 0)) <= HEIGHT_M)
    near[ref] = False
    return np.array([np.median(s.size[i, near[i]][:, [0, 2]], axis=0) for i in np.flatnonzero(s.is_vehicle & near.any(axis=1))]).reshape(-1, 2)


def heights(size: np.ndarray) -> dict:
    """heights (module docstring) from the boxes [n, 2] of many tracks."""
    c = np.digitize(size[:, 0], LENGTHS)
    return {"length_limits_m": list(LENGTHS), "vehicles": np.bincount(c, minlength=len(LENGTHS) + 1).tolist(),
            "heights_m": [np.round(np.quantile(size[c == k, 1], RANKS), 3).tolist() for k in range(len(LENGTHS) + 1)]}


# ---- WOMD -----------------------------------------------------------------------------------------

def womd(n_parts: int) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    """({"all", "fast": counts}, boxes) of the development segments, from all store parts or n_parts of them drawn with SEED."""
    split = "training_20s"
    index = store.read_index(split)
    shard = np.array([split_uid(int(u))[1] for u in index.column("uid").to_numpy()])
    parts = np.unique(index.column("part").to_numpy()[np.isin(shard, sorted(splits.dev_shards(split)))])
    if n_parts:
        parts = np.sort(np.random.default_rng(SEED).choice(parts, size=min(n_parts, parts.size), replace=False))
    out, size, t0 = {"all": empty(), "fast": empty()}, [], time.perf_counter()
    for n, part in enumerate(parts):
        for s in store.read_part(split, int(part), with_map=False):
            ref = s.sdc_track_index
            if not splits.is_dev(split, s.shard) or s.flags & FLAG_LEN_MISMATCH or ref < 0 or not s.valid[ref].all():
                continue
            one = tally(s)
            add(out["all"], one)
            if np.hypot(*s.vel[ref].T).mean() >= FAST:
                add(out["fast"], one)
            size.append(boxes(s))
        print(f"womd part {n + 1}/{len(parts)}: {int(out['all']['scenes'][0])} segments after {time.perf_counter() - t0:.0f} s", flush=True)
    return out, np.concatenate(size)


def script(name: str) -> ModuleType:
    """A script of the analyses, for its selection of rows; they must be those of the development subset."""
    if sample.name() != "dev":
        raise ValueError("the bench is calibrated on the development subset: unset WOMD_SAMPLE")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile() -> dict:
    """profile (module docstring)."""
    n, y, edges = np.zeros(6), np.zeros(6), PROFILE_M * np.arange(1, 6)
    for d in script("s45_dev_cutin_hazard").parts(lean=True):
        d = d[(d["sdc"] == 0) & (d["mining"] == "neither") & (d["sdc_dist"] <= 60.0)]
        band = np.digitize(d["sdc_dist"], edges)
        n += np.bincount(band, minlength=6)
        y += np.bincount(band, d["y"], minlength=6)
    return {"band_limits_m": edges.tolist(), "rows": n.astype(int).tolist(), "cut_ins": y.astype(int).tolist(),
            "cut_ins_per_1000_rows": np.round(1000 * y / n, 3).tolist(), "relative_to_the_nearest": np.round((y / n) / (y[0] / n[0]), 4).tolist()}


def human_followers() -> dict:
    """human_followers_in_womd (module docstring)."""
    s43 = script("s43_dev_interactions")
    s43.COLS = [*s43.COLS, "sdc_dist_lag_x"]
    ev = s43.load()
    d = ev.loc[~ev["is_sdc"] & ~ev["lag_is_sdc"] & (ev["mining"] == "neither"), "sdc_dist_lag_x"].to_numpy(float)
    d = d[np.isfinite(d)]
    n = np.bincount(np.digitize(d, BANDS), minlength=K)
    return {"events": int(d.size), "bands": list(NAMES), "share_by_distance": [round(float(v), 5) for v in n / d.size]}


def still_on_record(path: Path) -> dict:
    """still_on_record_in_womd (module docstring)."""
    q = json.loads(path.read_text())["post_hoc_h1_record_loss"]
    if "near_weighted" not in q["odds_ratio"]["all_followers"]:
        raise ValueError(f"{path}: written by another version of womdcut/record_loss.py")
    return {"seconds_shown": q["seconds_shown"], "human_with_sdc": q["still_on_record"]["human_with_sdc"], "sdc": q["still_on_record"]["sdc"],
            "checks": q["checks"]}


# ---- the bench ------------------------------------------------------------------------------------

def bench(n_scenes: int, inputs: vantage.Inputs) -> dict[str, dict]:
    """settings (module docstring) on scenes of the development site."""
    site = tgsim.DEV_SITE
    runs = [r.run for r in tgsim.read_roads(site).values() if tgsim.usable(r)]
    windows = pd.concat([tgsim.candidate_windows(tgsim.load_run(site, run)) for run in runs], ignore_index=True)
    windows = tgsim.draw_windows(windows, n_scenes, SEED).sort_values(["run", "t0"])
    counts = {name: empty() for name in vantage.SETTINGS}
    lost = {name: np.zeros((3, K)) for name in vantage.SETTINGS}               # vehicle-steps in range, of them absent, occluded
    for w in windows.itertuples():
        p = vantage.Viewpoint(tgsim.build_scene(site, int(w.run), int(w.vehicle), float(w.t0)), inputs)
        for name, setting in vantage.SETTINGS.items():
            v = p.view(setting)
            add(counts[name], tally(v, vantage.source_id(v.object_id)))
            q = v.extra["vantage"]
            band = np.digitize(np.nan_to_num(q["distance"], nan=np.inf), BANDS)
            lost[name] += [np.bincount(band[m], minlength=K) for m in (q["in_range"], q["absent"], q["occluded"] & ~q["absent"])]
    return {name: losses(counts[name], same=True) | {"share_of_vehicle_steps_absent": np.round(lost[name][1] / lost[name][0], 4).tolist(),
                                                     "share_of_vehicle_steps_occluded_only": np.round(lost[name][2] / lost[name][0], 4).tolist()}
            for name in vantage.SETTINGS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=0, help="store parts of WOMD (0: all)")
    ap.add_argument("--scenes", type=int, default=300, help="scenes of the development site")
    ap.add_argument("--checks", type=Path, default=paths.RESULTS / "dev" / "cutin_checks.json")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    out_file = external.output_file(vantage.CALIBRATION.name)
    shares = still_on_record(a.checks)
    w, size = womd(a.parts)
    longest = longest_gap(w["all"])
    result = {"note": external.describe(),
              "constants": {"ID_GAP_S": vantage.ID_GAP_S, "ABSENT_MEAN_S": vantage.ABSENT_MEAN_S,
                            "by_the_rules": {"ID_GAP_S": round(longest * tgsim.STEP_S, 1),
                                             "ABSENT_MEAN_S": {name: round(mean_absence(t, longest), 3) for name, t in w.items()}}},
              "womd_losses": losses(w["all"]), "womd_losses_fast": losses(w["fast"]), "heights": heights(size), "profile": profile(),
              "human_followers_in_womd": human_followers(), "still_on_record_in_womd": shares}
    result["settings"] = bench(a.scenes, vantage.Inputs(vantage.read_models(), *vantage.read_calibration(result)))
    out_file.write_text(json.dumps(external.stamp(result), indent=1) + "\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

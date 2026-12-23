"""What the measurement bench takes from WOMD's development tracks (prereg/EXTERNAL_PLAN.md, section 4).

    python qc/vantage_calibration.py [--parts 0]

All development segments of training_20s (womdcut.splits.is_dev; --parts limits the store parts, 0 = all). Statistics of
tracks and boxes; nothing here is chosen by a result of the bench.

womd_losses   how the records of vehicles that move (MOVING) in the SDC's direction (headings less than
              attempts.WITH_SDC apart) are interrupted, by distance from the SDC (BANDS), from tally():
                gap    missing steps inside a track, per second in which such a vehicle is on record, and their number
                back   the track ends although the vehicle is expected within tgsim.RECORD_M of the SDC a second later
                       (its velocity and the SDC's recorded path) and within BACK_S a new track begins where the
                       vehicle should be (on its line, ACROSS_M to the side at most, and as far ahead as its speed
                       takes it, plus or minus 2 m + 0.75 m/s^2 x t^2); per second on record, and the missing steps in
                       between
                gone   such an end without such a beginning
                late   a track begins although the vehicle was expected within the range a second earlier, and no track
                       ended that it continues; per second on record
              Ends in the last BACK_S of a segment and beginnings in the first BACK_S are not judged and not at risk.
heights       median height of the vehicle tracks by median length, over their steps within HEIGHT_M of the SDC.
human_followers_in_womd   distance from the SDC at the crossing (sdc_dist_lag_x) of the human followers in the events of
              H2 and H3 (s43.load, both vehicles human-driven, neither mined): the weights of the bench's responses.
still_on_record_in_womd   how long cutters stay on record in WOMD: the block post_hoc_h1_like_for_like.records of
              results/dev/cutin_checks.json (scripts/s46_dev_cutin_checks.py); shown beside the bench's.
constants     two constants of womdcut/vantage.py by their rules:
                ID_GAP_S        the longest gap inside WOMD's tracks (all but a share of 1e-4 of the gaps)
                ABSENT_MEAN_S   an absence that ends within ID_GAP_S is a gap inside a track, a longer one ends it. For
                                absences with a constant rate of ending, mean M, the share of the longer ones is
                                (1 - 0.1 s / M)^n, n the steps of ID_GAP_S. In WOMD this share is e / (e + g), e and g
                                the ends and the gaps per second within 60 m; ends of other causes (a vehicle turns
                                off) are in it, so M comes out too long rather than too short.
Writes results/external/dev/vantage_calibration.json (aggregates only), an input of the bench.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from womdcut import external, ingest, paths, sample, splits, store, tgsim, vantage
from womdcut.attempts import WITH_SDC
from womdcut.scenario import FLAG_LEN_MISMATCH, ScenarioArrays, split_uid, wrap_angle

SEED = 20261221
BANDS = (15.0, 30.0, 45.0, 60.0)
NAMES = ("0-15 m", "15-30 m", "30-45 m", "45-60 m", "over 60 m")
MOVING = 2.0           # m/s
BACK_S = vantage.BREAK_STEPS * tgsim.STEP_S        # 5 s
ACROSS_M = 1.5         # m
EXPECT_S = 1.0         # s
HEIGHT_M = 30.0        # m
LENGTHS = (4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 9.0, 12.0, 16.0)     # m, limits between the classes of length
MAX_GAP = 20           # steps, the last entry holds longer ones
RANKS = (np.arange(40) + 0.5) / 40      # of the equally likely values that stand for a distribution
K = len(NAMES)


# ---- losses ---------------------------------------------------------------------------------------

def empty() -> dict[str, np.ndarray]:
    by_band = ("seen", "far", "at_risk", "ends", "at_risk_back", "late")
    return {"scenes": np.zeros(1), **{c: np.zeros(K) for c in by_band}, "gaps": np.zeros((K, MAX_GAP + 1)),
            "back": np.zeros((K, vantage.BREAK_STEPS))}


def tally(s: ScenarioArrays) -> dict[str, np.ndarray]:
    """Additive counts of one scene by distance band (module docstring): vehicle-steps on record (seen; far, their
    summed distance), at risk of ending and, back in time, of beginning; gaps by missing steps (index 1 and up); ends,
    back by missing steps (index 0 and up), late."""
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
        there = xy + vel * ((then - steps) * tgsim.STEP_S)[:, None]
        with np.errstate(invalid="ignore"):
            return np.hypot(*np.moveaxis(there - path[then], -1, 0)) <= tgsim.RECORD_M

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
    out["late"] += count(begin & is_first & ~taken[:, None])
    return out


def _continuation(xy: np.ndarray, velocity: np.ndarray, i: int, u: int, first: np.ndarray, taken: np.ndarray) -> int:
    """The first track that begins, within BACK_S after step u, where the vehicle of track i, last seen then, should be;
    -1 if there is none."""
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


def losses(t: dict[str, np.ndarray]) -> dict:
    """womd_losses (module docstring) from the counts of many scenes, as womdcut.vantage.read_calibration takes it."""
    gaps, back = t["gaps"].sum(axis=1), t["back"].sum(axis=1)
    short = t["gaps"][:, 1:vantage.GAP_STEPS + 1]
    n = {"gap": gaps, "back": back, "gone": t["ends"] - back, "late": t["late"]}
    at_risk = {"gap": t["seen"], "back": t["at_risk"], "gone": t["at_risk"], "late": t["at_risk_back"]}
    return {"segments": int(t["scenes"][0]), "bands": list(NAMES), "band_limits_m": list(BANDS),
            "mean_distance_m": np.round(t["far"] / t["seen"], 2).tolist(),
            "per_second_on_record": {c: np.round(n[c] / (at_risk[c] * tgsim.STEP_S), 6).tolist() for c in n},
            "numbers": {c: n[c].astype(int).tolist() for c in n},
            "hours_at_risk": {c: np.round(at_risk[c] * tgsim.STEP_S / 3600, 2).tolist() for c in n},
            "gap_share_by_steps": np.round(short / short.sum(axis=1, keepdims=True), 4).tolist(),
            "back_after_steps": [ranked(b) for b in t["back"]]}


def longest_gap(t: dict[str, np.ndarray]) -> int:
    """Steps of the longest gap within 60 m, all but a share of 1e-4 of the gaps."""
    n = t["gaps"][:4].sum(axis=0)
    return int(np.searchsorted(np.cumsum(n), (1.0 - 1e-4) * n.sum()))


def mean_absence(t: dict[str, np.ndarray], id_gap_steps: int) -> float:
    """ABSENT_MEAN_S by the rule of the module docstring, from the counts within 60 m."""
    e, g = (t[n][:4].sum() / t[at][:4].sum() for n, at in (("ends", "at_risk"), ("gaps", "seen")))
    return float(tgsim.STEP_S / (1.0 - (e / (e + g)) ** (1.0 / id_gap_steps)))


# ---- boxes ----------------------------------------------------------------------------------------

def boxes(s: ScenarioArrays) -> np.ndarray:
    """[n, 2] median length and height (m) of every vehicle track but the SDC, over its steps within HEIGHT_M of it."""
    ref = int(s.sdc_track_index)
    with np.errstate(invalid="ignore"):
        near = s.valid & (np.hypot(*np.moveaxis(s.xyz[..., :2] - s.xyz[ref, :, :2], -1, 0)) <= HEIGHT_M)
    near[ref] = False
    found = np.flatnonzero(s.is_vehicle & near.any(axis=1))
    return np.array([np.median(s.size[i, near[i]][:, [0, 2]], axis=0) for i in found]).reshape(-1, 2)


def heights(size: np.ndarray) -> dict:
    """heights (module docstring) from the boxes [n, 2] of many tracks."""
    c = np.digitize(size[:, 0], LENGTHS)
    return {"length_limits_m": list(LENGTHS), "vehicles": np.bincount(c, minlength=len(LENGTHS) + 1).tolist(),
            "heights_m": [np.round(np.quantile(size[c == k, 1], RANKS), 3).tolist() for k in range(len(LENGTHS) + 1)]}


# ---- WOMD -----------------------------------------------------------------------------------------

def womd(n_parts: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(counts of tally(), boxes) of the development segments, from all store parts or n_parts of them, drawn."""
    split = "training_20s"
    index = store.read_index(split)
    shard = np.array([split_uid(int(u))[1] for u in index.column("uid").to_numpy()])
    parts = np.unique(index.column("part").to_numpy()[np.isin(shard, sorted(splits.dev_shards(split)))])
    if n_parts:
        parts = np.sort(np.random.default_rng(SEED).choice(parts, size=min(n_parts, parts.size), replace=False))
    out, size, t0 = empty(), [], time.perf_counter()
    for n, part in enumerate(parts):
        for s in store.read_part(split, int(part), with_map=False):
            ref = s.sdc_track_index
            if not splits.is_dev(split, s.shard) or s.flags & FLAG_LEN_MISMATCH or ref < 0 or not s.valid[ref].all():
                continue
            add(out, tally(s))
            size.append(boxes(s))
        print(f"part {n + 1}/{len(parts)}, {time.perf_counter() - t0:.0f} s", flush=True)
    return out, np.concatenate(size)


def human_followers() -> dict:
    """human_followers_in_womd (module docstring)."""
    if sample.name() != "dev":
        raise ValueError("the bench is calibrated on the development subset: unset WOMD_SAMPLE")
    path = Path(__file__).resolve().parents[1] / "scripts" / "s43_dev_interactions.py"
    spec = importlib.util.spec_from_file_location("s43", path)
    s43 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s43)
    s43.COLS = [*s43.COLS, "sdc_dist_lag_x"]
    ev = s43.load()
    d = ev.loc[~ev["is_sdc"] & ~ev["lag_is_sdc"] & (ev["mining"] == "neither"), "sdc_dist_lag_x"].to_numpy(float)
    d = d[np.isfinite(d)]
    n = np.bincount(np.digitize(d, BANDS), minlength=K)
    return {"events": int(d.size), "bands": list(NAMES), "share_by_distance": np.round(n / d.size, 5).tolist()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=0, help="store parts of WOMD (0: all)")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    out_file = external.output_file(vantage.CALIBRATION.name)
    checks = json.loads((paths.RESULTS / "dev" / "cutin_checks.json").read_text())
    counts, size = womd(a.parts)
    longest = longest_gap(counts)
    rules = {"ID_GAP_S": round(longest * tgsim.STEP_S, 1), "ABSENT_MEAN_S": round(mean_absence(counts, longest), 3)}
    result = {"note": external.describe(),
              "constants": {**{c: getattr(vantage, c) for c in rules}, "by_the_rules": rules},
              "womd_losses": losses(counts), "heights": heights(size), "human_followers_in_womd": human_followers(),
              "still_on_record_in_womd": checks["post_hoc_h1_like_for_like"]["records"]}
    out_file.write_text(json.dumps(external.stamp(result), indent=1) + "\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

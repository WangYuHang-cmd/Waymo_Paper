"""Structure of the nuPlan segments against WOMD development segments (prereg/EXTERNAL_PLAN.md, section 5, steps 2 and 3).

    python qc/nuplan_structure.py [--root DIR] [--derived DIR] [--m5-derived DIR] [--womd-sample 600]
                                  [--out results/external/nuplan_structure.json]

Reads the store, links and part logs written by scripts/s60_nuplan_ingest.py (--root, default $WOMD_DATA_ROOT/external/
nuplan), the tables that s20 and s22 made from that store (--derived, default $WOMD_FAST_ROOT/external/nuplan/derived/v1)
and, for WOMD, the development segments only (womdcut.splits.is_dev): the scene and event tables of all of them and a fixed
random sample of the store. --m5-derived: the same tables made from a store with rule M5 of womdcut/nuplan.py (s60
--connector-neighbours: rows between parallel connectors, only turning connectors marked `interpolating`).

No outcome is compared: nothing here splits vehicles, lane changes or opportunities by the kind of follower. The counts of
`ego_yield` are totals for the ego as follower, the input of the sample-size decision of the plan; they are set against
recorded hours only, never against opportunities or against other followers.

logs            per city: logs, hours, segments; native lidar step, missing steps, share of the recorded time not used
segments        steps and flags; vehicles per segment (quantiles) by city and in WOMD development
ego_reference   which point of the ego does not slip sideways. `offset_of_no_slip_point_m`: the a that minimises the mean square of
                the lateral velocity v_lat + a * yaw_rate (body frame, steps above 3 m/s that turn at 0.05 rad/s or more), as
                a position ahead of the stored point: about -1.4 m for a box centre (WOMD), 0 for a rear axle; `from_pose_m` is
                the same relative to the pose of ego_pose. `p8_m`: the test of pilot P8 (womdcut.pilot), distance of the
                stored point ahead of the no-slip point, for the ego and for the other vehicles.
overlaps        vehicle boxes whose centre lies inside the ego's box (duplicates of the ego would look like followers)
tracks          the other vehicles: valid steps per track, tracks with a gap, spread of the box length, distance from the
                ego, distance of the raw position from the smoothed one while moving (noise)
lanes           length of the drivable centrelines in connectors (nuPlan) or interpolating lanes (WOMD), in the segments' maps
                and, for nuPlan, in the city maps; vehicle-steps on a lane, all and at 3 m/s or more; of the moving
                steps on a lane, the shares on a connector / interpolating lane (nuPlan: also by turn and traffic light),
                with a lateral neighbour beside the vehicle (m5: counting parallel connectors), and the offset from the
                centreline outside connectors
lane_changes    (geometry) of the valid lane changes in the same segments (nuPlan: those of --m5-derived), the shares that touch
                a lane marked `interpolating` and that lead between two lanes with a common predecessor or successor; changes
                per vehicle-km by speed, and what the rates of the WOMD sample give at nuPlan's speeds
junction_lanes  the lanes inside junctions (nuPlan: connectors, under rule M5; WOMD: lanes marked `interpolating`), straight
                and turning (JUNCTION_TURN): how many have a neighbour, how many a parallel one (no common predecessor or
                successor), and the share of their length beside one
m5_on_womd      the test of rule M5 on WOMD's own maps. pairs: lanes that the rule would make neighbours (a predecessor of the
                one is a neighbour of a predecessor of the other, the same holds for two successors, no common end), each seen
                from both lanes; how many WOMD lists, and, over the points abreast, the share listed, the share closer than
                CONNECTOR_REACH, and the share on which the two agree. marked: of the lanes inside junctions (with a signal
                state, or crossed by another lane), by change of direction in degrees, the share marked `interpolating`
lane_changes    switches and valid lane changes of all vehicles per 1,000 vehicle-seconds, per 1,000 s on a lane, per
                vehicle-km; the share of the valid ones that touch a junction lane, and of those that do so and belong to a pair
                there and back (RETURN_S): vehicles that leave the drawn path of a turn for the next one and return
opportunities   rows of the risk set after the cleaning of the frozen analysis (one row per opportunity, cutter not the
                reference vehicle, lag gap > 0) and the share of them on junction lanes
ego_yield       those rows with the ego as follower and the cutter within 60 m (the H1 sample), the lane-change onsets among
                them, and the events of the H2-H4 sample (s43) with the ego as follower: in total, by city, and the two
                event counts scaled to the hours of val + test, city by city (the interval is the exact Poisson 95% interval
                of the total count on mini, scaled by the same factor)
cost            time and memory of s60 per log, and the projection to val + test from the hours and bytes of their logs
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.stats import chi2

from womdcut import events, nuplan, opportunity, paths, pilot, splits, store
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut.scenario import FLAG_LEN_MISMATCH, SIDE_RIGHT, ScenarioArrays, split_uid, wrap_angle

WOMD = "training_20s"
SEED = 20261221
MOVING = 3.0             # m/s, speed of candidate cutters (womdcut.opportunity.MIN_SPEED)
TURNING = 0.05           # rad/s
NEAR = 60.0              # m, H1: the cutter within this distance of the reference vehicle
CROSSING = np.radians(30.0)
MARK_BINS = (10.0, 20.0, 30.0, 45.0, 60.0)       # deg, change of direction of a lane, for the block m5_on_womd
SPEEDS = (5.0, 10.0, 15.0)                       # m/s, bands of the lane changes per vehicle-km
RETURN_S = 10.0          # s, two lane changes of a vehicle in opposite directions this close are one there and one back
# val + test from the listings of the v1.1 zips (2026-12-21): logs, hours, GB of databases
VAL_TEST = {"logs": 2730, "hours": 193.73, "gb_databases": 324.8}
VAL_TEST_HOURS = {"las_vegas": 123.6, "singapore": 30.6, "pittsburgh": 22.0, "boston": 17.4}


def quantiles(x: Iterable[float], qs: tuple = (5, 25, 50, 75, 95)) -> dict:
    x = np.asarray(list(x), dtype=np.float64)
    return {"n": int(x.size), **({f"p{q}": round(float(np.percentile(x, q)), 3) for q in qs} if x.size else {})}


# ---- one segment ---------------------------------------------------------------------------------
def probe(s: ScenarioArrays, city: nuplan.CityMap | None = None, m5_map: Callable | None = None,
          changes: Iterable[tuple[int, int, float]] = ()) -> dict:
    """Sums and samples of one segment for the blocks of `summary`. nuPlan: its city map and a function that makes the
    segment's map with rule M5. changes: the segment's entry in the result of valid_changes."""
    k, g = km.smooth(s), lg.build(s.map)
    a = la.associate(s, g, k)
    sdc, dt = int(s.sdc_track_index), 0.1
    others = s.is_vehicle.copy()
    others[sdc] = False
    est = k.ok & s.is_vehicle[:, None]
    moving = est & (k.speed >= MOVING)
    on = a.lane >= 0
    out: dict = {"sums": Counter(), "ref": pilot._kinematic_sums(s, sdc)}
    c = out["sums"]

    # ego: lateral velocity of the stored point against the yaw rate, from the smoothed positions and box headings
    h = np.unwrap(s.heading[sdc].astype(np.float64))
    _, rate, _, ok = km.local_quadratic(s.timestamps, h[None, :, None], s.valid[sdc][None], km.BANDWIDTH, km.WINDOW)
    w, ok = rate[0, :, 0], ok[0] & k.ok[sdc] & ~k.edge[sdc] & (k.speed[sdc] >= MOVING)
    v = k.vel[sdc]
    with np.errstate(invalid="ignore"):
        use = ok & (np.abs(w) >= TURNING)
    lat = -v[:, 0] * np.sin(h) + v[:, 1] * np.cos(h)
    c.update(slip_n=int(use.sum()), slip_vw=float((lat[use] * w[use]).sum()), slip_ww=float((w[use] ** 2).sum()),
             slip_vv=float((lat[use] ** 2).sum()))

    # boxes inside the ego's box
    d = s.xyz[..., :2].astype(np.float64) - s.xyz[sdc, :, :2]
    lon = d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h)
    side = -d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h)
    with np.errstate(invalid="ignore"):
        inside = others[:, None] & (np.abs(lon) < 0.5 * k.length[sdc]) & (np.abs(side) < 0.5 * k.width[sdc])
    c.update(inside_steps=int(inside.sum()), inside_tracks=int(inside.any(axis=1).sum()))

    # tracks of the other vehicles
    r = np.hypot(d[..., 0], d[..., 1])[others]
    noise = np.hypot(*(s.xyz[..., :2] - k.pos).transpose(2, 0, 1))[moving & others[:, None] & ~k.edge]
    spans = [np.flatnonzero(v) for v in s.valid[others]]
    c.update(tracks=int(others.sum()), tracks_with_gap=sum(x.size < x[-1] - x[0] + 1 for x in spans if x.size),
             tracks_length_varies=int((k.length_iqr[others] > 0.05).sum()))
    out.update(valid_steps=k.n_valid[others].tolist(), distance=r[np.isfinite(r)][::97].tolist(), noise=noise[::13].tolist())

    # lanes
    lane = a.lane[on & est]
    c.update(length_m=float(g.length.sum()), length_connector_m=float(g.length[g.interpolating].sum()), lanes=g.n_lanes,
             seconds=dt * int(est.sum()), seconds_on_lane=dt * int(lane.size), moving=dt * int(moving.sum()),
             moving_on_lane=dt * int((moving & on).sum()))
    speed = k.speed[on & est]
    c.update({f"km_{b}": dt * float(speed[np.digitize(speed, SPEEDS) == b].sum()) / 1e3 for b in range(len(SPEEDS) + 1)})
    i, t = np.nonzero(moving & on)
    lane, at = a.lane[i, t], a.s[i, t]
    c.update(moving_on_connector=dt * int(g.interpolating[lane].sum()),
             moving_with_neighbour=dt * int(beside(g, lane, at).sum()))
    g5 = g if city is None else lg.build(m5_map(s))
    for before, after, speed_x in changes:
        a5, b5 = g5.lane_index(before), g5.lane_index(after)
        c.update({"changes": 1, f"changes_{np.digitize(speed_x, SPEEDS)}": 1,
                  "changes_marked": int(g5.interpolating[[a5, b5]].any()), "changes_common_end": int(common_end(g5, a5, b5))})
    if city is not None:
        assert np.array_equal(g5.lane_id, g.lane_id)
        f = np.searchsorted(city.feat_id, g.lane_id, sorter=(by_id := np.argsort(city.feat_id)))
        turn, signal = city.turn[by_id[f]][lane], city.signal[by_id[f]][lane]
        c.update(junction_lanes(g5, city.connector[by_id[f]]))
        c.update(moving_with_neighbour_m5=dt * int(beside(g5, lane, at).sum()),
                 moving_on_marked_lane_m5=dt * int(g5.interpolating[lane].sum()),
                 moving_on_straight_connector_no_signal=dt * int(((turn == 0) & ~signal).sum()),
                 moving_on_straight_connector_signal=dt * int(((turn == 0) & signal).sum()),
                 moving_on_turning_connector=dt * int((turn > 0).sum()))
    else:
        c.update(junction_lanes(g, g.interpolating))
        c.update(m5_on_womd(g, np.isin(g.lane_id, s.map.sig_lane) | crossed(g)))
    plain = ~g.interpolating[lane]
    out["offset"] = np.abs(a.d[i, t][plain])[::13].tolist()
    out["angle"] = np.abs(wrap_angle(k.heading[i, t] - a.lane_heading[i, t])[plain])[::13].tolist()
    return out


def beside(g: lg.LaneGraph, lane: np.ndarray, at: np.ndarray) -> np.ndarray:
    """True where the position at arc length `at` of `lane` lies in the index range of one of the lane's neighbour rows, by
    the rule of womdcut.opportunity (two points of tolerance)."""
    out = np.zeros(lane.size, dtype=bool)
    for ln in np.unique(lane):
        rows = g.neighbours(int(ln))
        if rows.size:
            m = lane == ln
            first, n = int(g.pt_start[ln]), int(g.n_pts[ln])
            j = np.clip(np.searchsorted(g.s[first:first + n], at[m]) - 1, 0, n - 1)
            out[m] = ((j[:, None] >= g.nb_self_start[rows] - 2) & (j[:, None] <= g.nb_self_end[rows] + 2)).any(axis=1)
    return out


def turned(g: lg.LaneGraph) -> np.ndarray:
    """Angle [L] between the first and the last piece of every lane, as nuplan.CityMap.turned."""
    u, v = g.tangent[g.pt_start], g.tangent[g.pt_start + g.n_pts - 1]
    return np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(axis=1)))


def common_end(g: lg.LaneGraph, a: int, b: int) -> bool:
    """Whether two lanes share a predecessor or a successor: they fan out of one lane or merge into one."""
    return bool(np.intersect1d(g.pred[a], g.pred[b]).size or np.intersect1d(g.succ[a], g.succ[b]).size)


def junction_lanes(g: lg.LaneGraph, inside: np.ndarray) -> Counter:
    """Sums over the lanes `inside` [L] junctions for the block junction_lanes."""
    c: Counter = Counter()
    bends = turned(g) >= nuplan.JUNCTION_TURN
    for a in np.flatnonzero(inside):
        rows = g.neighbours(int(a))
        near = np.zeros(int(g.n_pts[a]), dtype=bool)
        for r in rows:
            near[g.nb_self_start[r]:g.nb_self_end[r] + 1] = True
        k = f"jl_{'turning' if bends[a] else 'straight'}_"
        c.update({k + "lanes": 1, k + "m": float(g.length[a]), k + "with_neighbour": int(rows.size > 0),
                  k + "with_parallel_neighbour": int(any(not common_end(g, int(a), int(b)) for b in g.nb_other[rows])),
                  k + "m_beside": float(g.length[a] * near.mean())})
    return c


def crossed(g: lg.LaneGraph) -> np.ndarray:
    """Lanes [L] that another lane crosses at more than CROSSING, other than one that follows them or shares an end."""
    line = np.array([shapely.LineString(g.xy[a:a + n]) for a, n in zip(g.pt_start, g.n_pts, strict=True)])
    i, j = shapely.STRtree(line).query(line, predicate="crosses")
    i, j = i[i < j], j[i < j]
    out = np.zeros(g.n_lanes, dtype=bool)
    for a, b, p in zip(i, j, shapely.get_coordinates(shapely.centroid(shapely.intersection(line[i], line[j]))), strict=True):
        if b in g.succ[a] or a in g.succ[b] or common_end(g, a, b):
            continue
        u, v = (g.tangent[k + np.argmin(np.hypot(*(g.xy[k:k + g.n_pts[x]] - p).T))] for x in (a, b) for k in (g.pt_start[x],))
        out[[a, b]] |= abs(u[0] * v[1] - u[1] * v[0]) > np.sin(CROSSING)
    return out


def m5_on_womd(g: lg.LaneGraph, inside: np.ndarray) -> Counter:
    """Sums over the lanes of one WOMD map for the block m5_on_womd. inside [L]: lanes inside junctions."""
    c: Counter = Counter()
    angle = turned(g)
    for a in np.flatnonzero(inside):
        k = f"mark_{int(np.searchsorted(MARK_BINS, np.degrees(angle[a]), side='right'))}_"
        c.update({k + "lanes": 1, k + "marked": int(g.interpolating[a])})
    right = defaultdict(set)
    rows = defaultdict(list)
    for r, (a, b, side) in enumerate(zip(g.nb_lane.tolist(), g.nb_other.tolist(), g.nb_side.tolist(), strict=True)):
        left, other = (a, b) if side == SIDE_RIGHT else (b, a)
        right[left].add(other)
        rows[a, b].append(r)
    for a in range(g.n_lanes):
        ends = set().union(*(right[q] for q in g.succ[a].tolist()))
        others = {b for p in g.pred[a].tolist() for q in right[p] for b in g.succ[q].tolist() if ends.intersection(g.succ[b].tolist())}
        for b in others - {a}:
            if common_end(g, a, b):
                continue
            for own, other in ((a, b), (b, a)):
                i, j = (slice(int(g.pt_start[x]), int(g.pt_start[x] + g.n_pts[x])) for x in (own, other))
                along, offset = nuplan.foot_points(g.xy[i], g.xy[j])
                abreast = (along >= -nuplan.END_TOL) & (along <= g.length[other] + nuplan.END_TOL)
                listed = np.zeros(abreast.size, dtype=bool)
                for r in rows[own, other]:
                    listed[g.nb_self_start[r]:g.nb_self_end[r] + 1] = True
                close = np.abs(offset) < nuplan.CONNECTOR_REACH
                k = f"m5_{'turning' if angle[own] >= nuplan.JUNCTION_TURN else 'straight'}_"
                c.update({k + "pairs": 1, k + "pairs_listed": int(listed.any()), k + "points": int(abreast.sum()),
                          k + "listed": int(listed[abreast].sum()), k + "close": int(close[abreast].sum()),
                          k + "agree": int((listed == close)[abreast].sum())})
    return c


def summary(probes: Iterator[dict]) -> dict:
    """The blocks ego_reference, overlaps, tracks, lanes, lane_changes, junction_lanes and m5_on_womd of a set of segments."""
    c: Counter = Counter()
    pools: dict[str, list] = {k: [] for k in ("valid_steps", "distance", "noise", "offset", "angle")}
    ref: Counter = Counter()
    n = 0
    for p in probes:
        n += 1
        c.update(p["sums"])
        ref.update({k: v for k, v in p["ref"].items() if not k.endswith("sample")})
        for k, pool in pools.items():
            pool += p[k]
    offset = -c["slip_vw"] / c["slip_ww"]
    rms = {str(x): round(float(np.sqrt((c["slip_vv"] + 2 * x * c["slip_vw"] + x * x * c["slip_ww"]) / c["slip_n"])), 4)
           for x in (0.0, -nuplan.REAR_AXLE_TO_CENTRE)}
    share = {k.removeprefix("moving_"): round(c[k] / c["moving_on_lane"], 4) for k in
             ("moving_on_connector", "moving_on_straight_connector_no_signal", "moving_on_straight_connector_signal",
              "moving_on_turning_connector", "moving_on_marked_lane_m5", "moving_with_neighbour",
              "moving_with_neighbour_m5") if k in c}
    junction, rule = {}, {}
    for k in ("straight", "turning"):
        n_lanes, metres = c[f"jl_{k}_lanes"], c[f"jl_{k}_m"]
        if n_lanes:
            junction[k] = {"lanes": n_lanes, "length_share": round(metres / (c["jl_straight_m"] + c["jl_turning_m"]), 4),
                           "share_with_neighbour": round(c[f"jl_{k}_with_neighbour"] / n_lanes, 4),
                           "share_with_parallel_neighbour": round(c[f"jl_{k}_with_parallel_neighbour"] / n_lanes, 4),
                           "share_of_length_beside_one": round(c[f"jl_{k}_m_beside"] / metres, 4)}
        if points := c[f"m5_{k}_points"]:
            rule[k] = {"pairs": c[f"m5_{k}_pairs"], "share_listed": round(c[f"m5_{k}_pairs_listed"] / c[f"m5_{k}_pairs"], 4),
                       "points": points, **{f"share_of_points_{x}": round(c[f"m5_{k}_{x}"] / points, 4) for x in ("listed", "close", "agree")}}
    changes: dict = {}
    if c["changes"]:
        changes = {"valid": c["changes"], **{f"share_{k}": round(c[f"changes_{k}"] / c["changes"], 4) for k in ("marked", "common_end")}}
        changes["by_speed_mps"] = {f"{lo}-{hi}": {"vehicle_km": round(c[f"km_{b}"], 3), "per_km": round(c[f"changes_{b}"] / c[f"km_{b}"], 4)}
                                   for b, (lo, hi) in enumerate(pairwise(("0", *(f"{x:g}" for x in SPEEDS), "inf"))) if c[f"km_{b}"]}
    edges = ("0", *(f"{x:g}" for x in MARK_BINS), "180")
    marked = {f"{lo}-{hi}": {"lanes": m, "share_marked": round(c[f"mark_{i}_marked"] / m, 4)}
              for i, (lo, hi) in enumerate(pairwise(edges)) if (m := c[f"mark_{i}_lanes"])}
    return {
        "segments": n,
        "ego_reference": {"steps": c["slip_n"], "offset_of_no_slip_point_m": round(offset, 3),
                          "rms_lateral_velocity_mps_at_offset_m": rms,
                          "p8_m": {who: round(ref[f"ref_{key}_sxy"] / ref[f"ref_{key}_sxx"], 3)
                                   for who, key in (("ego", "sdc"), ("other_vehicles", "oth"))}},
        "overlaps": {"tracks_inside_the_ego": c["inside_tracks"], "steps": c["inside_steps"]},
        "tracks": {"per_segment": round(c["tracks"] / n, 1), "valid_steps": quantiles(pools["valid_steps"]),
                   "share_with_gap": round(c["tracks_with_gap"] / c["tracks"], 4),
                   "share_length_iqr_over_5cm": round(c["tracks_length_varies"] / c["tracks"], 4),
                   "distance_from_ego_m": quantiles(pools["distance"], (50, 90, 99, 100)),
                   "raw_minus_smoothed_position_m": quantiles(pools["noise"], (50, 90, 99))},
        "lanes": {"lanes_per_segment": round(c["lanes"] / n, 1),
                  "length_share_connector": round(c["length_connector_m"] / c["length_m"], 4),
                  "share_of_vehicle_time_on_a_lane": round(c["seconds_on_lane"] / c["seconds"], 4),
                  "share_of_moving_time_on_a_lane": round(c["moving_on_lane"] / c["moving"], 4),
                  "of_moving_time_on_a_lane": share, "offset_from_centreline_m": quantiles(pools["offset"], (50, 90, 99)),
                  "angle_to_lane_rad": quantiles(pools["angle"], (50, 90, 99))},
        "lane_changes": changes, "junction_lanes": junction, **({"m5_on_womd": {"pairs": rule, "marked": marked}} if rule or marked else {})}


def valid_changes(root: Path, split: str, dev: bool = False) -> dict[int, list[tuple[int, int, float]]]:
    """uid -> (lane before, lane after, speed at the crossing) of the valid lane changes in the event table."""
    ev = table(root, "events", split, ["uid", "dev", "valid", "lane_from", "lane_to", "speed_x"], dev=dev)
    ev = ev[ev["valid"]]
    return {int(u): list(zip(*(d[k].tolist() for k in ("lane_from", "lane_to", "speed_x")), strict=True)) for u, d in ev.groupby("uid")}


def at_rates_of(other: dict, own: dict) -> float:
    """Lane changes per vehicle-km that the rates by speed of one block lane_changes give at the speeds of another."""
    km = {k: v["vehicle_km"] for k, v in own["by_speed_mps"].items()}
    return round(sum(x * other["by_speed_mps"][k]["per_km"] for k, x in km.items()) / sum(km.values()), 3)


def nuplan_probes(root: Path, m5_derived: Path | None = None) -> Iterator[dict]:
    changes = {} if m5_derived is None else valid_changes(m5_derived, nuplan.SPLIT)
    cities: dict[str, nuplan.CityMap] = {p.stem: nuplan.load_city(p) for p in (root / "maps").glob("*.npz")}
    names = {v: k for k, v in nuplan.CITIES.items()}
    links = pq.read_table(root / "links" / f"{nuplan.SPLIT}.parquet").to_pandas().set_index("uid")
    settings = {}
    for path in (root / "logs").glob("part-*.json"):
        settings.update({json.loads(path.read_text())["part"]: json.loads(path.read_text())["settings"]})
    for part in store.list_parts(nuplan.SPLIT, root / "store"):
        for s in store.read_part(nuplan.SPLIT, part, root / "store"):
            city = cities[names[links.loc[s.uid, "city"]]]

            def m5(s: ScenarioArrays, city: nuplan.CityMap = city):
                xy = s.global_xy(0)[s.valid[0]]
                return nuplan.segment_map(city, xy, s.origin, settings[s.shard]["margin"], connector_neighbours=True)
            yield probe(s, city, m5, changes.get(s.uid, ()))


def womd_probes(n: int) -> Iterator[dict]:
    """n development segments of training_20s, drawn once with SEED."""
    index = store.read_index(WOMD)
    changes = valid_changes(events.default_root(), WOMD, dev=True)
    uid = np.array([u for u, f in zip(index["uid"].to_pylist(), index["flags"].to_pylist(), strict=True)
                    if splits.is_dev(WOMD, split_uid(u)[1]) and not f & FLAG_LEN_MISMATCH])
    for u in np.sort(np.random.default_rng(SEED).choice(uid, min(n, uid.size), replace=False)):
        yield probe(store.load_scenario(int(u), index=index), changes=changes.get(int(u), ()))


# ---- tables --------------------------------------------------------------------------------------
def table(root: Path, name: str, split: str, columns: list[str] | None = None, dev: bool = False) -> pd.DataFrame:
    parts = sorted((root / name / split).glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parts under {root / name / split}")
    out = [pq.read_table(p, columns=columns, filters=[("dev", "==", True)] if dev else None).to_pandas() for p in parts
           if pq.read_metadata(p).num_columns > 1]
    return pd.concat(out, ignore_index=True)


def there_and_back(valid: pd.DataFrame) -> pd.Series:
    """True for the valid lane changes (rows, in any order) whose vehicle makes its previous or next one in the other
    direction, less than RETURN_S away."""
    ev = valid.sort_values(["uid", "object_id", "t_x"])
    after = ev.shift(-1)
    pair = (after["uid"] == ev["uid"]) & (after["object_id"] == ev["object_id"]) & (after["side"] != ev["side"]) \
        & (after["t_x"] - ev["t_x"] < RETURN_S)
    return (pair | pair.shift(fill_value=False)).reindex(valid.index)


def lane_changes(root: Path, split: str, dev: bool = False) -> dict:
    """Lane changes of all vehicles together, with their exposure."""
    sc = table(root, "scenes", split, dev=dev)
    sc = sc[~sc["excluded"]]
    ev = table(root, "events", split, ["uid", "dev", "valid", "object_id", "t_x", "side", "junction", "via_joint", "t_on_censored"], dev=dev)
    v = ev[ev["valid"]]
    s, on, vkm = (float(sc[c].sum()) for c in ("veh_seconds", "veh_seconds_on_lane", "veh_km"))
    return {"segments": len(sc), "vehicle_seconds": round(s), "share_of_vehicle_time_on_a_lane": round(on / s, 4),
            "vehicle_km": round(vkm, 1), "switches": len(ev), "valid": len(v),
            "valid_per_1000_vehicle_s": round(1000 * len(v) / s, 3), "valid_per_1000_vehicle_s_on_a_lane": round(1000 * len(v) / on, 3),
            "valid_per_vehicle_km": round(len(v) / vkm, 3), "valid_share_junction": round(float(v["junction"].mean()), 4),
            "valid_share_junction_there_and_back": round(float((v["junction"] & there_and_back(v)).mean()), 4),
            "valid_share_across_a_joint": round(float(v["via_joint"].mean()), 4),
            "valid_share_onset_not_observed": round(float(v["t_on_censored"].mean()), 4),
            "reference_vehicle_mean_speed_mps": round(float(sc["sdc_mean_speed"].mean()), 2)}


def risk_set(root: Path, split: str) -> Iterator[pd.DataFrame]:
    """The opportunity rows of each part after the cleaning of the frozen analysis (s45): one row per opportunity, cutter not
    the reference vehicle, lag gap > 0, finite speeds."""
    for p in sorted((root / split).glob("part-*.parquet")):
        if pq.read_metadata(p).num_columns <= 1:
            continue
        d = pq.read_table(p, columns=["uid", "t", "cutter_id", "side", "follower_id", "lane_b", "cutter_is_sdc",
                                      "follower_is_sdc", "lag_gap", "lag_dist", "v_c", "v_f", "y_on", "ev_lag_is_f", "weight",
                                      "sdc_dist", "junction"]).to_pandas()
        if not (d["weight"] == 1.0).all():
            raise ValueError("expected the full risk set (s22 --keep-other 1.0)")
        ok = (d["lag_gap"] > 0) & np.isfinite(d["v_c"]) & np.isfinite(d["v_f"])
        d = opportunity.one_row_per_opportunity(d, prefer=ok)
        yield d[~d["cutter_is_sdc"] & (d["lag_gap"] > 0) & np.isfinite(d["v_c"]) & np.isfinite(d["v_f"])]


def opportunities(root: Path, split: str) -> dict:
    """Rows of the risk set and the share on junction lanes, over all followers together."""
    n = junction = 0
    for d in risk_set(root, split):
        n, junction = n + len(d), junction + int(d["junction"].sum())
    return {"rows": n, "share_junction": round(junction / n, 4) if n else None}


def ego_yield(root: Path, city: pd.Series, hours: dict[str, float]) -> dict:
    """Counts with the ego as follower: H1 rows, their lane-change onsets, and events of the H2-H4 sample (filter of s43).
    root: derived tables; city: uid -> city; hours: recorded hours per city."""
    rows, onsets = [], []
    for d in risk_set(root / "opportunity", nuplan.SPLIT):
        mine = d[d["follower_is_sdc"] & (d["sdc_dist"] <= NEAR)]
        rows += mine["uid"].tolist()
        onsets += mine.loc[mine["y_on"], "uid"].tolist()
    ev = table(root, "events", nuplan.SPLIT)
    ev = ev[ev["valid"] & ~ev["junction"] & ~ev["t_on_censored"] & ev["lag_is_sdc"] & ~ev["is_sdc"]
            & (ev["lag_id_on"] == ev["lag_id"]) & (ev["lag_gap_path_on"] > 0) & (ev["lag_gap_path_on"] <= 40)]
    ev = ev[np.isfinite(ev[["lag_v_rear_on", "lag_v_rear_x", "lag_closing_on", "t_x", "t_on"]]).all(axis=1)]
    out: dict = {}
    for name, uids in (("opportunity_rows", rows), ("cut_ins", onsets), ("response_events", ev["uid"].tolist())):
        by = Counter(city.loc[u] for u in uids)
        out[name] = {"total": len(uids), "by_city": {c: by[c] for c in sorted(hours)}}
        if name != "opportunity_rows":
            expected = sum(by[c] * VAL_TEST_HOURS[c] / h for c, h in hours.items())
            factor = expected / len(uids) if uids else float("nan")
            lo, hi = 0.5 * chi2.ppf(0.025, 2 * len(uids)) if uids else 0.0, 0.5 * chi2.ppf(0.975, 2 * len(uids) + 2)
            out[name]["scaled_to_val_test"] = {"expected": round(expected), "interval": [round(lo * factor), round(hi * factor)]} \
                if uids else None
    return out


# ---- logs ----------------------------------------------------------------------------------------
def logs_block(root: Path) -> tuple[dict, dict]:
    """(logs, cost) from the part logs of s60."""
    parts = [json.loads(p.read_text()) for p in sorted((root / "logs").glob("part-*.json"))]
    logs = pd.DataFrame([d for p in parts for d in p["logs"]])
    by_city = {c: {"logs": len(g), "hours": round(g["span_s"].sum() / 3600, 2), "segments": int(g["segments"].sum()),
                   "segments_per_log": quantiles(g["segments"], (0, 50, 100))} for c, g in logs.groupby("city")}
    step = np.array(logs["native_step_s"].tolist())
    hours, gb = logs["span_s"].sum() / 3600, logs["bytes"].sum() / 1e9
    seconds = float(logs["total_s"].sum())
    stored = sum(sum(p["bytes"].values()) for p in parts) / 1e9
    segments = int(logs["segments"].sum())
    head = {"total": {"logs": len(logs), "hours": round(hours, 2), "segments": segments}, "by_city": by_city,
            "native_step_s": {"min": step[:, 0].min(), "median": float(np.median(step[:, 1])), "max": step[:, 2].max()},
            "steps_missing": int(logs["steps_missing"].sum()), "gaps_over_max": int(logs["gaps_over_max"].sum()),
            "share_of_time_not_used": round(float(logs["unused_s"].sum() / logs["span_s"].sum()), 4)}
    cost = {"per_log": {"total_s": quantiles(logs["total_s"], (50, 95, 100)), "extract_s": quantiles(logs["extract_s"], (50, 95, 100)),
                        "read_s": quantiles(logs["read_s"], (50, 95, 100)), "peak_rss_mb": quantiles(logs["peak_rss_mb"], (50, 95, 100)),
                        "database_gb": quantiles(logs["bytes"] / 1e9, (50, 95, 100))},
            "ingest_s": round(sum(p["seconds"] for p in parts)), "stored_gb": round(stored, 3), "stored_mb_per_segment": round(1e3 * stored / segments, 3),
            "projection_val_test": {**VAL_TEST, "segments": round(segments / hours * VAL_TEST["hours"]),
                                    "stored_gb": round(stored / hours * VAL_TEST["hours"], 1),
                                    "ingest_h_by_database_size": round(seconds / gb * VAL_TEST["gb_databases"] / 3600, 1),
                                    "ingest_h_by_recorded_time": round(seconds / hours * VAL_TEST["hours"] / 3600, 1)}}
    return head, cost


def city_maps(root: Path) -> dict:
    """Per city: features and the length of their centrelines, and the share of it in connectors."""
    out = {}
    for path in sorted((root / "maps").glob("*.npz")):
        c = nuplan.load_city(path)
        seg = np.hypot(*np.diff(c.xy, axis=0).T)
        seg[c.pt_start[1:] - 1] = 0.0                                   # no segment between two features
        length = np.add.reduceat(np.append(seg, 0.0), c.pt_start)
        out[nuplan.CITIES[c.name]] = {
            "lanes": int((~c.connector).sum()), "connectors": int(c.connector.sum()), "bike_lanes": int(c.bike.sum()),
            "km": round(float(length.sum()) / 1e3, 1), "length_share_connector": round(float(length[c.connector].sum() / length.sum()), 4),
            "lane_neighbour_rows": int((~c.nb_connector).sum()), "connector_neighbour_rows": int(c.nb_connector.sum())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=paths.DATA / "external" / "nuplan")
    ap.add_argument("--derived", type=Path, default=paths.FAST / "external" / "nuplan" / "derived" / events.RUN_ID)
    ap.add_argument("--m5-derived", type=Path, default=None)
    ap.add_argument("--womd-sample", type=int, default=600)
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "external" / "nuplan_structure.json")
    a = ap.parse_args(argv)
    index = store.read_index(nuplan.SPLIT, a.root / "store").to_pandas()
    links = pq.read_table(a.root / "links" / f"{nuplan.SPLIT}.parquet").to_pandas()
    city = links.set_index("uid")["city"].loc[index["uid"]].to_numpy()
    womd = store.read_index(WOMD).to_pandas()
    womd = womd[[splits.is_dev(WOMD, split_uid(int(u))[1]) for u in womd["uid"]]]
    logs, cost = logs_block(a.root)
    where, hours = links.set_index("uid")["city"], {c: v["hours"] for c, v in logs["by_city"].items()}
    res = {
        "logs": logs,
        "segments": {"n_steps": {str(k): int(v) for k, v in sorted(Counter(index["n_steps"]).items())},
                     "flags": {str(k): int(v) for k, v in sorted(Counter(index["flags"]).items())},
                     "vehicles_per_segment": {"all": quantiles(index["n_vehicles"]),
                                              **{c: quantiles(index["n_vehicles"][city == c]) for c in sorted(set(city))},
                                              "womd_dev": quantiles(womd["n_vehicles"])}},
        "city_maps": city_maps(a.root),
        "lane_changes": {"nuplan": lane_changes(a.derived, nuplan.SPLIT), "womd_dev": lane_changes(events.default_root(), WOMD, dev=True)},
        "opportunities": {"nuplan": opportunities(a.derived / "opportunity", nuplan.SPLIT),
                          "womd_dev": opportunities(events.default_root() / "opportunity_dev", WOMD)},
        "ego_yield": ego_yield(a.derived, where, hours),
        "cost": cost}
    if a.m5_derived is not None:
        res["lane_changes"]["nuplan_m5"] = lane_changes(a.m5_derived, nuplan.SPLIT)
        res["opportunities"]["nuplan_m5"] = opportunities(a.m5_derived / "opportunity", nuplan.SPLIT)
        res["ego_yield_m5"] = ego_yield(a.m5_derived, where, hours)
    res["geometry"] = {"nuplan": summary(nuplan_probes(a.root, a.m5_derived)), "womd_dev_sample": summary(womd_probes(a.womd_sample))}
    own, womd_changes = (res["geometry"][k]["lane_changes"] for k in ("nuplan", "womd_dev_sample"))
    if own:
        own["per_km"] = at_rates_of(own, own)
        own["per_km_at_womd_rates"] = at_rates_of(womd_changes, own)
        womd_changes["per_km"] = at_rates_of(womd_changes, womd_changes)
    pose = res["geometry"]["nuplan"]["ego_reference"]
    pose["from_pose_m"] = round(pose["offset_of_no_slip_point_m"] + nuplan.REAR_AXLE_TO_CENTRE, 3)
    paths.assert_not_in_repo(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

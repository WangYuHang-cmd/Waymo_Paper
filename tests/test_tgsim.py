"""womdcut.tgsim on synthetic releases with known traffic (tests/_mini_tgsim.py): reading, flicker, interpolated and astray
positions, direction of travel and mirrored images, lane geometry, scenes that the unchanged pipeline reads, windows."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_tgsim as mini  # noqa: E402

from womdcut import events, gaps, store, tgsim  # noqa: E402
from womdcut import kinematics as km  # noqa: E402
from womdcut import laneassoc as la  # noqa: E402
from womdcut import lanechange as lc  # noqa: E402
from womdcut import lanegraph as lg  # noqa: E402
from womdcut import opportunity as op  # noqa: E402
from womdcut.scenario import FLAG_SDC_GAPS, LANE_FREEWAY, SIDE_LEFT, SIDE_RIGHT, TYPE_VEHICLE, wrap_angle  # noqa: E402

BEND = mini.Axis(heading=0.7, curvature=1 / 1500.0)
AXES = {"east": mini.Axis(), "bend": BEND, "back": mini.Axis(heading=np.pi - 0.2, curvature=-1 / 2500.0),
        "down": mini.Axis(heading=-1.7, curvature=1 / 4000.0)}
REF = mini.Car(77, 2, 100.0, 24.0)                                     # the reference car: lane 2, label 2
CUT_IN = mini.Car(88, 1, 118.0, 25.0, changes=((9.0, 4.0, +1),))       # from its right into the gap ahead of it
CUT_OUT = mini.Car(99, 3, 60.0, 25.0, changes=((14.0, 5.0, -1),), length=11.0)     # from the left lane, behind it


def quiet(seed: int = 3) -> list[mini.Car]:
    """Traffic that leaves room around the three scripted cars."""
    keep = []
    for c in mini.traffic(seed, n=75):
        if not (c.lane == 2 and 30.0 < c.s0 < 190.0) and not (c.lane in (1, 3) and 20.0 < c.s0 < 160.0):
            keep.append(c)
    return keep


def scripted(tmp_path: Path, extra: tuple[mini.Car, ...] = (), **kw) -> tuple[pd.DataFrame, tgsim.Road, tgsim.Run]:
    table, roads, _ = mini.site([*quiet(), *mini.merging(), REF, CUT_IN, CUT_OUT, *extra], tmp_path, **kw)
    return table, roads[0], tgsim.Run.from_frame(table, roads[0])


# ---- reading --------------------------------------------------------------------------------------

def test_reads_the_released_spelling(tmp_path: Path) -> None:
    head = '"id","time","xloc_kf","yloc_kf","lane_kf","speed_kf","acceleration_kf","length_smoothed","width_smoothed","type_most_common"'
    (tmp_path / "a.csv").write_text(head + ',"acc","run_index"\n'
                                    '"1,024","5","1,778.595","135.24","-5","23.15","0","20","2.67","large-vehicle","YES","42"\n'
                                    '"8","5.3","533.7118","576.51","4","26.7235","0.23","5.42","2.67","small-vehicle","no","1"\n')
    d = tgsim.read_csv(tmp_path / "a.csv", mini.SPEC)
    assert d["vehicle"].tolist() == [1024, 8] and d["x"].tolist() == [1778.595, 533.7118] and d["step"].tolist() == [50, 53]
    assert d["label"].tolist() == [-5, 4] and d["run"].tolist() == [42, 1]
    assert d["large"].tolist() == [True, False] and d["automated"].tolist() == [True, False]
    # I-395: no flag, no run, coded types
    (tmp_path / "b.csv").write_text(head + "\n" + "\n".join(
        f'"{i}","2.{i}","80","159.44","-5","9.6","1.2","5.8","2.2","{i}"' for i in (1, 2, 3, 4)) + "\n")
    d = tgsim.read_csv(tmp_path / "b.csv", mini.SPEC)
    assert d["automated"].tolist() == [False, False, False, True] and d["large"].tolist() == [False, True, True, False]
    assert (d["run"] == 1).all()


@pytest.mark.parametrize(("column", "value", "message"), [("time", 5.04, "grid"), ("type_most_common", "tram", "type")])
def test_refuses_what_it_does_not_know(tmp_path: Path, column: str, value, message: str) -> None:
    r = mini.release(mini.truth([REF])).astype({column: object})
    r.loc[3, column] = value
    with pytest.raises(ValueError, match=message):
        tgsim.read_csv(mini.write_release(r, tmp_path / "a.csv"), mini.SPEC)


def test_a_truncated_download_is_noticed(tmp_path: Path) -> None:
    path = mini.write_release(mini.release(mini.truth([REF])), tmp_path / "a.csv")
    n = len(mini.truth([REF]))
    assert len(tgsim.read_csv(path, replace(mini.SPEC, rows=n), chunk=100)) == n
    with pytest.raises(ValueError, match="rows"):
        tgsim.read_csv(path, replace(mini.SPEC, rows=n + 1))


def raw(cars: list[mini.Car], tmp_path: Path, change=None, **kw) -> pd.DataFrame:
    r = mini.release(mini.truth(cars), **kw)
    return tgsim.read_csv(mini.write_release(change(r) if change else r, tmp_path / "raw.csv"), mini.SPEC)


def test_missing_positions_and_doubled_rows(tmp_path: Path) -> None:
    d = raw([REF, CUT_IN], tmp_path)
    d.loc[d["vehicle"].eq(77) & d["step"].between(10, 19), "y"] = np.nan
    twice = d[d["vehicle"] == 88].assign(speed=0.0, length=15.0, large=True)
    both = pd.concat([twice, d], ignore_index=True)                    # the wrong half first
    rows, n = tgsim.clean(both, mini.SPEC)
    assert n["without_position"] == 10 and n["doubled"] == len(twice) and n["kept"] == len(rows) == len(d) - 10
    assert not rows.duplicated(["run", "vehicle", "step"]).any()
    mine = rows[rows["vehicle"] == 88]
    assert (mine["speed"] == 25.0).all() and (mine["length"] == 15.0).all() and mine["large"].all()
    assert (rows.loc[rows["vehicle"] == 77, "length"] == 5.0).all()
    with pytest.raises(ValueError, match="different positions"):
        tgsim.clean(pd.concat([d, twice.assign(x=twice["x"] + 1.0)]), mini.SPEC)
    with pytest.raises(ValueError, match="labels"):
        tgsim.clean(d.assign(label=-3), mini.SPEC)


def lanes_after(lane: list[int], step: list[int] | None = None, vehicle: list[int] | None = None) -> list[int]:
    a = np.array(lane, dtype=np.int8)
    st = np.arange(a.size) if step is None else np.array(step)
    first, _ = tgsim.starts(np.zeros(a.size, dtype=int) if vehicle is None else np.array(vehicle), st)
    return tgsim.remove_flicker(first, st, a).tolist()


def test_flicker_goes_and_lane_changes_stay() -> None:
    a, b = [1] * 30, [2] * 30
    assert lanes_after(a + [2] * 3 + a) == [1] * 63                     # 0.3 s in the next lane and back
    assert lanes_after(a + [2] * 20 + a) == [1] * 80                    # 2.0 s: still flicker
    assert lanes_after(a + [2] * 21 + a) == a + [2] * 21 + a            # longer: two lane changes
    assert lanes_after(a + [2] + [1] + b) == [1] * 32 + b               # a change that hesitates: one change
    assert lanes_after([2] + a) == [2] + a and lanes_after(a + [2]) == a + [2]      # the ends of a track stay
    assert lanes_after(a + [2] * 3 + [3] * 30) == a + [2] * 3 + [3] * 30            # on the way to a third lane
    two = lanes_after(a + [2] * 3 + a, vehicle=[1] * 33 + [2] * 30)     # the return belongs to another vehicle
    assert two == a + [2] * 3 + a
    steps = [*range(30), 30, 31, *range(400, 430)]                      # 0.2 s of rows, but the track is lost afterwards
    assert lanes_after(a + [2] * 2 + a, step=steps) == [1] * 62


def test_flicker_is_marked_and_the_released_label_kept(tmp_path: Path) -> None:
    d = raw([REF], tmp_path)
    d.loc[d["step"].between(100, 102), "label"] = 1
    rows, n = tgsim.clean(d, mini.SPEC)
    assert n["flicker"] == 3 and rows.loc[rows["flicker"], "step"].tolist() == [100, 101, 102]
    assert (rows["lane"] == 2).all() and rows.loc[rows["flicker"], "label"].tolist() == [1, 1, 1]


def test_interpolated_stretches(tmp_path: Path) -> None:
    def bridge(r: pd.DataFrame) -> pd.DataFrame:                       # what the release does under an overpass
        for v, a, b in ((77, 200, 230), (88, 200, 208)):
            m = (r["ID"] == v) & r["time"].between(a / 10, b / 10)
            for c in ("xloc_kf", "yloc_kf"):
                r.loc[m, c] = np.linspace(r.loc[m, c].iloc[0], r.loc[m, c].iloc[-1], int(m.sum()))
        r.loc[r["ID"] == 99, ["xloc_kf", "yloc_kf"]] = [1500.0, 2000.0]      # standing still: observed
        return r
    rows, n = tgsim.clean(raw([REF, CUT_IN, CUT_OUT], tmp_path, bridge), mini.SPEC)
    got = rows[rows["interp"]]
    assert set(got["vehicle"]) == {77}                                 # 0.8 s of car 88 are too short to tell
    assert got["step"].min() == 201 and got["step"].max() == 229 and len(got) == 29 == n["interp_linear"]


@pytest.mark.parametrize("mirrored", [False, True])
def test_published_ranges_are_released_coordinates_of_their_runs(tmp_path: Path, mirrored: bool) -> None:
    r = mini.release(mini.truth([REF]), BEND, mirrored)
    lo, hi = r["yloc_kf"].quantile([0.4, 0.6]).round(1)
    spec = replace(mini.SPEC, hidden_axis="y", hidden=(((1, 5), ((lo, hi),)), ((2,), ((0.0, 9999.0),))))
    d = tgsim.read_csv(mini.write_release(r, tmp_path / "a.csv"), spec)
    rows, n = tgsim.clean(pd.concat([d, d.assign(run=5), d.assign(run=3)]), spec)
    inside = r["yloc_kf"].between(lo, hi).to_numpy()
    assert 0.15 < inside.mean() < 0.25 and n["interp_published"] == 2 * inside.sum()
    for run, want in ((1, inside), (5, inside), (3, np.zeros(len(r), dtype=bool))):
        assert np.array_equal(rows.loc[rows["run"] == run, "interp"], want)


# ---- road -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("axis", list(AXES))
def test_travel_is_forward_and_left_is_left(tmp_path: Path, axis: str, mirrored: bool) -> None:
    table, road, _ = scripted(tmp_path, axis=AXES[axis], mirrored=mirrored)
    assert road.mirrored == mirrored
    t = table.merge(mini.truth([*quiet(), *mini.merging(), REF, CUT_IN, CUT_OUT]), on=["vehicle", "step"], suffixes=("", "_true"))
    assert len(t) == len(table)
    # along the road: grows with time at the true speed; across: the true offset up to the choice of the axis
    move = t.sort_values(["vehicle", "step"]).groupby("vehicle")[["s", "s_true"]].agg(lambda v: v.iloc[-1] - v.iloc[0])
    assert (move["s"] > 0).all() and np.allclose(move["s"], move["s_true"], rtol=0.005, atol=0.3)
    shift = (t["d"] - t["d_true"]).to_numpy()
    assert np.ptp(np.quantile(shift, [0.01, 0.99])) < 0.3
    assert np.array_equal(t["lane"], t["lane_true"])                   # 0 = rightmost
    # the ground frame is the true one, not its mirror image
    x, y, h = AXES[axis].point(t["s_true"].to_numpy(), t["d_true"].to_numpy())
    assert np.allclose(np.diff(t["x"].to_numpy()), np.diff(x), atol=0.2)
    assert np.allclose(np.diff(t["y"].to_numpy()), np.diff(y), atol=0.2)
    turn = np.abs(wrap_angle(road.heading_at(t["s"].to_numpy()) - h))
    assert turn.max() < 0.05 and turn[t["s_true"].between(30, 970)].max() < 0.01


def test_lanes_follow_the_data(tmp_path: Path) -> None:
    table, road, _ = scripted(tmp_path, axis=BEND)
    assert [q.lane for q in road.lanes] == [0, 1, 2, 3] and [q.label for q in road.lanes] == [4, 3, 2, 1]
    s = road.s
    zero = float(table["s"].iloc[0] - mini.truth([*quiet(), *mini.merging(), REF, CUT_IN, CUT_OUT]).merge(
        table.iloc[:1][["vehicle", "step"]], on=["vehicle", "step"])["s"].iloc[0])       # road.s - true s
    for q in road.lanes:
        a, b = q.seen
        p = road.points(q, a, b)
        d = BEND.offset_of(p[:, 0] - 1000.0, p[:, 1] + 3000.0)         # also at the ramp's end, where every car is leaving it
        assert np.abs(d - (q.lane - 1) * mini.WIDTH).max() < 0.3
        assert np.allclose(np.hypot(*np.diff(p, axis=0).T), 0.5, atol=0.01)
    ramp, *through = road.lanes
    assert ramp.end == "closed" and all(q.end == "open" for q in through)
    assert s[ramp.seen[0]] - zero == pytest.approx(mini.RAMP[0], abs=15.0)
    assert ramp.first == ramp.seen[0] and ramp.last == ramp.seen[1]    # neither end is continued
    last_exit = max(c.s0 + c.speed * c.crossing() for c in mini.merging())
    assert s[ramp.seen[1]] - zero == pytest.approx(last_exit, abs=20.0)
    for q in through:                                                  # the edge of the recording is not the end of a lane
        assert (q.last - q.seen[1]) * 0.5 == pytest.approx(tgsim.EXTEND_M) and q.first < q.seen[0]
    # neighbours: only consecutive lanes, only where both are observed (not on the continuations)
    for q, z in zip(through[:-1], through[1:], strict=True):
        assert road.shared(q, z) == [(max(q.seen[0], z.seen[0]), min(q.seen[1], z.seen[1]))]
    assert road.shared(through[0], through[2]) == [] and road.shared(through[1], through[0]) == []
    (a, b), = road.shared(ramp, through[0])
    assert a == ramp.seen[0] and b == ramp.seen[1]


def test_a_lane_of_few_vehicles_or_a_shoulder_is_no_lane(tmp_path: Path) -> None:
    cars = [*quiet(), *mini.merging(4)]
    _, roads, _ = mini.site(cars, tmp_path)
    assert [q.lane for q in roads[0].lanes] == [1, 2, 3]
    _, roads, _ = mini.site([*quiet(), *mini.merging(12)], tmp_path, replace(mini.SPEC, shoulders=(4,)))
    assert [q.lane for q in roads[0].lanes] == [1, 2, 3]


def test_a_gore_separates_neighbours(tmp_path: Path) -> None:
    """Lane 3 bends away from lane 2 after 500 m, as at a diverge: neighbours up to NB_MAX apart, not beyond."""
    rows = mini.truth(quiet())
    out = rows["lane"] == 3
    rows.loc[out, "d"] += np.clip(rows.loc[out, "s"] - 500.0, 0, None) * 0.03
    path = mini.write_release(mini.release(rows), tmp_path / "a.csv")
    _, (road,), _ = tgsim.site_tables(path, mini.SPEC)
    (a, b), = road.shared(road.lane(2), road.lane(3))
    assert road.s[b] == pytest.approx(500.0 + (tgsim.NB_MAX - mini.WIDTH) / 0.03, abs=12.0) and road.s[a] < 10.0
    m = road.map_arrays(0.0, 900.0, np.zeros(3))
    k = np.flatnonzero((m.nb_lane == 1) & (m.nb_side == SIDE_LEFT))
    assert k.size == 1 and m.nb_self_end[k[0]] < m.n_pts[1] - 400


def test_positions_off_their_lane_are_astray(tmp_path: Path) -> None:
    rows = mini.truth([*quiet(), REF])
    arc = (rows["vehicle"] == 77) & rows["step"].between(120, 179)
    rows.loc[arc, "d"] -= 25.0 * np.sin(np.pi * (rows.loc[arc, "step"] - 120) / 60.0)     # label and lane stay
    table, (road,), n = tgsim.site_tables(mini.write_release(mini.release(rows), tmp_path / "a.csv"), mini.SPEC)
    off = table[table["astray"]]
    assert set(off["vehicle"]) == {77} and 50 <= len(off) <= 60 and off["step"].between(120, 180).all() and n["astray"] == len(off)
    assert road.lane_offset(2, 400.0) - road.lane_offset(1, 400.0) == pytest.approx(mini.WIDTH, abs=0.15)     # not dragged along


def shift_of(s: list[float], e: list[float], step: list[int] | None = None) -> list[float]:
    n = len(s)
    return tgsim.common_shift(np.zeros(n, dtype=np.int32) if step is None else np.array(step), np.arange(n) + 7, np.array(s, float),
                              np.array(e, float)).round(3).tolist()


def test_common_shift_is_the_median_of_the_nearest_others() -> None:
    nan = np.nan
    assert shift_of([0, 10, 20, 30, 40], [-10, 1, 2, 5, 9])[0] == 3.5                    # median of 1, 2, 5, 9: not its own -10
    assert np.isnan(shift_of([0, 10, 20, 30], [1, 1, 1, 1])).all()                       # three others are too few
    assert np.isnan(shift_of([0, 10, 20, 30, 140], [1] * 5)).tolist() == [True] * 5      # the fourth is more than 100 m away
    assert np.isnan(shift_of([0, 10, 20, 30, 40], [1] * 5, [0, 5, 9, 9, 10])).all()      # another second
    assert shift_of([0, 10, 20, 30, 40], [nan, 1, 2, 5, 9])[0] == 3.5                    # judged although it cannot judge
    assert np.isnan(shift_of([0, 10, 20, 30, 40], [nan, 1, 2, 5, 9])[1:]).all()
    row = shift_of([10.0 * i for i in range(20)], [2.0] * 10 + [0.0] * 10)
    assert row[:9] == [2.0] * 9 and row[11:] == [0.0] * 9                                # local: the nearest eight


def test_lane_later_stays_within_the_track() -> None:
    lane = np.array([1, 1, 2, 2, 3, 0, 0, 1])
    first = np.array([True, False, False, False, False, True, False, False])
    assert tgsim._lane_later(first, lane, 2).tolist() == [2, 2, 3, 3, 3, 1, 1, 1]
    assert tgsim._lane_later(first, lane, -2).tolist() == [1, 1, 1, 1, 2, 0, 0, 0]


def test_a_late_label_does_not_make_a_lane_change_astray(tmp_path: Path) -> None:
    rows = mini.truth([*quiet(), REF, CUT_IN])
    mine = rows["vehicle"] == 88
    rows.loc[mine, "lane"] = rows.loc[mine, "lane"].shift(17, fill_value=1).astype(int)              # 1.7 s late
    late = mini.truth([mini.Car(99, 3, 60.0, 25.0, changes=((14.0, 4.0, -1),))]).assign(lane=3)      # never relabelled
    table, _, _ = tgsim.site_tables(mini.write_release(mini.release(pd.concat([rows, late])), tmp_path / "a.csv"), mini.SPEC)
    off = table[table["astray"]]
    assert set(off["vehicle"]) == {99} and off["step"].min() > 160 and off["step"].max() == table.loc[table["vehicle"] == 99, "step"].max()


def test_a_displaced_image_is_marked_and_a_single_car_is_not(tmp_path: Path) -> None:
    """For 6 s everything between 350 m and 550 m is released 2.6 m too far left; the labels stay, as in the release."""
    cars = [*quiet(), REF, CUT_IN, mini.Car(55, 3, 20.0, 25.0)]
    rows = mini.truth(cars)
    bad = rows["s"].between(350, 550) & rows["step"].between(150, 209)
    alone = (rows["vehicle"] == 55) & rows["step"].between(320, 339)           # 2 s of one car on the wrong side of the line
    rows.loc[bad, "d"] += 2.6 * np.clip(np.minimum(rows["step"] - 149, 210 - rows["step"]) / 5.0, 0, 1)[bad]
    rows.loc[alone, "d"] -= 2.6
    rows.loc[rows["step"].between(300, 340), "d"] += 0.6                       # a small displacement of everything: not marked
    table, (road,), n = tgsim.site_tables(mini.write_release(mini.release(rows), tmp_path / "a.csv"), mini.SPEC)
    t = table.merge(rows[["vehicle", "step", "s"]].assign(bad=bad), on=["vehicle", "step"], suffixes=("", "_true"))
    inside = t["bad"] & t["s_true"].between(400, 500) & t["step"].between(160, 199)
    far = tgsim.SHIFT_NEAR_M                                          # vehicles this far away have a say
    outside = ~t["s_true"].between(350 - far, 550 + far) | ~t["step"].between(140, 220)
    assert t.loc[inside, "shifted"].mean() > 0.95 and not t.loc[outside, "shifted"].any() and n["shifted"] == t["shifted"].sum()
    assert not table["astray"].any()
    # the unchanged pipeline sees lane changes in the displaced image: every one of them touches the mark, the true one does not
    r = tgsim.Run.from_frame(table, road)
    s = tgsim.scene(r, 77, 9.0)
    ev = [e for e in events.scenario_events(s)[0] if e["valid"] and np.isfinite(e["t_x"])]
    false = [e for e in ev if e["object_id"] != 88]
    assert len(false) >= 4 and [e["object_id"] for e in ev].count(88) >= 1
    for e in false:
        assert tgsim.touched(r, [e["object_id"]], 9.0 + e["t_x"] - 1.0, 9.0 + e["t_x"] + 1.0)["shifted"]
    assert not tgsim.touched(r, [88], CUT_IN.crossing() - 3.0, CUT_IN.crossing() + 1.0)["shifted"]
    # windows of the reference car avoid the displaced stretch
    mine = table[(table["vehicle"] == 77) & table["shifted"]]["step"]
    c = tgsim.candidate_windows(r)
    for q in c[c["vehicle"] == 77].itertuples():
        assert q.last_step + 199 < mine.min() or q.first_step > mine.max()


def test_map_arrays_meet_the_contract(tmp_path: Path) -> None:
    _, road, _ = scripted(tmp_path, axis=BEND, mirrored=True)
    origin = np.array([1500.0, 2100.0, 0.0])
    m = road.map_arrays(200.0, 600.0, origin)
    store.validate_map(m)
    assert (m.subtype == LANE_FREEWAY).all() and not m.interpolating.any() and np.isnan(m.speed_limit_mph).all()
    assert m.feat_id.tolist() == [100, 101, 102, 103] and len(m.nb_lane) == 6
    g = lg.build(m)
    for k in range(6):
        own, other = int(g.nb_lane[k]), int(g.nb_other[k])
        assert other - own == (1 if g.nb_side[k] == SIDE_LEFT else -1) and g.nb_side[k] in (SIDE_LEFT, SIDE_RIGHT)
        for i, j in ((g.nb_self_start[k], g.nb_other_start[k]), (g.nb_self_end[k], g.nb_other_end[k])):
            p, q = g.xy[g.pt_start[own] + i], g.xy[g.pt_start[other] + j]
            t = g.tangent[g.pt_start[own] + i]
            assert np.hypot(*(q - p)) == pytest.approx(mini.WIDTH, abs=0.35)          # the same place on both lanes
            left = t[0] * (q - p)[1] - t[1] * (q - p)[0]
            assert (left > 0) == (g.nb_side[k] == SIDE_LEFT)
    assert all(x.size == 0 for x in g.succ) and g.length[1] == pytest.approx(400.0, abs=8.0)


# ---- scenes ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("axis", ["bend", "back", "down"])
def test_the_pipeline_finds_the_scripted_lane_changes(tmp_path: Path, axis: str, mirrored: bool) -> None:
    table, road, r = scripted(tmp_path, axis=AXES[axis], mirrored=mirrored)
    t0 = 1.0
    s = tgsim.scene(r, 77, t0)
    store.validate_scenario(s)
    rows, scene = events.scenario_events(s)
    found = {q["object_id"]: q for q in rows if q["valid"]}
    assert scene["n_events"] == len(rows) and {88, 99} <= set(found)
    for car, side, lanes in ((CUT_IN, "left", (101, 102)), (CUT_OUT, "right", (103, 102))):
        q = found[car.vehicle]
        assert q["side"] == side and (q["lane_from"], q["lane_to"]) == lanes
        assert q["t_x"] + t0 == pytest.approx(car.crossing(), abs=0.15)
        start, duration, _ = car.changes[0]
        assert start - 0.3 < q["t_on"] + t0 < start + 0.6 and not q["junction"] and q["lane_end_ahead_m"] == np.inf
        assert q["shift_m"] == pytest.approx(mini.WIDTH, abs=0.5)
        # the lane label changes at the same time
        lane = table[(table["vehicle"] == car.vehicle)].sort_values("step")
        change = lane["step"].to_numpy()[1:][np.diff(lane["lane"]) != 0] / 10
        assert change.size == 1 and abs(change[0] - (q["t_x"] + t0)) < 0.25
    assert found[88]["lag_id"] == 77 and found[88]["lag_is_sdc"] and found[88]["lead_id"] != 77
    gap = (CUT_IN.s0 - REF.s0) + (CUT_IN.speed - REF.speed) * CUT_IN.crossing() - 5.0
    assert found[88]["lag_gap_path_x"] == pytest.approx(gap, abs=0.3)
    assert found[99]["lead_id"] == 77 and found[99]["lead_is_sdc"] and not found[99]["lag_is_sdc"]
    # merging cars leave the ramp to the left; no other vehicle changes lane
    ramp = [q for q in rows if q["object_id"] >= 5000]
    assert ramp and all(q["side"] == "left" and q["lane_from"] == 100 and q["lane_end_ahead_m"] < 200.0 for q in ramp)
    assert {q["object_id"] for q in rows} - {88, 99} == {q["object_id"] for q in ramp}


def test_opportunities_and_lane_ends(tmp_path: Path) -> None:
    _, road, r = scripted(tmp_path, axis=BEND)
    s = tgsim.scene(r, 77, 5.0)
    k, g = km.smooth(s), lg.build(s.map)
    a = la.associate(s, g, k)
    assert (a.lane[k.ok] >= 0).mean() > 0.99 and not k.reversing.any()
    want = s.extra["lane"]
    on = (a.lane >= 0) & ~k.edge
    assert ((g.lane_id[np.maximum(a.lane, 0)] - tgsim.FEATURE_BASE) == want)[on].mean() > 0.98
    changes = [e for e in lc.detect(s, g, k, a) if e["valid"]]
    for e in changes:
        e["lag_track"] = gaps.measure(s, g, k, a, e, anchors=("t_x",))["lag_track"]
    rows = pd.DataFrame(op.rows(s, g, k, a, changes, keep_other=1.0))
    hit = rows[(rows["cutter_id"] == 88) & rows["y_on"]]
    assert len(hit) == 1 and hit["follower_is_sdc"].item() and hit["side"].item() == "left"
    assert (rows.loc[rows["lane_a"] == 100, "lane_end_ahead"] < 300.0).all() and (rows["lane_a"] == 100).any()
    assert (rows.loc[rows["lane_a"] != 100, "lane_end_ahead"] > 300.0).all()      # also at the edge of the recording
    # nobody can change into the ramp's lane where there is no ramp
    into = rows[(rows["lane_b"] == 100)]
    where = {int(v): i for i, v in enumerate(s.object_id)}
    if len(into):
        pos = [k.pos[where[c], round(t * 10)] + s.origin[:2] for c, t in zip(into["cutter_id"], into["t"], strict=True)]
        along, _ = road.project(*np.array(pos).T)
        ramp = road.lane(0)
        assert (along > road.s[ramp.seen[0]] - 2).all() and (along < road.s[ramp.seen[1]] + 2).all()


def test_scene_contract(tmp_path: Path) -> None:
    late = mini.Car(333, 3, 90.0, 27.0, t_in=12.0, t_out=18.0, length=16.0, large=True, automated=True)
    table, road, r = scripted(tmp_path, axis=BEND, mirrored=True, extra=(late,))
    s = tgsim.scene(r, 77, 7.3, shard=3, rec=12)
    assert s.split == "tgsim" and s.uid == (6 << 24) | (3 << 14) | 12 and s.flags == 0 and s.current_time_index == -1
    assert tgsim.parse_scene_id(s.scenario_id) == ("mini", 1, 77, 73)
    assert s.objects_of_interest.size == s.ttp_index.size == 0 and s.valid.shape == (s.n_tracks, 200)
    assert np.allclose(s.timestamps, np.arange(200) / 10) and s.object_id[s.sdc_track_index] == 77 != s.sdc_track_index
    assert (np.diff(s.object_id) > 0).all() and (s.object_type == TYPE_VEHICLE).all()
    i = int(np.flatnonzero(s.object_id == 333)[0])
    assert np.flatnonzero(s.valid[i]).tolist() == list(range(120 - 73, 180 - 73))
    for arr in (s.xyz, s.size, s.vel):
        assert np.isnan(arr[~s.valid]).all() and np.isfinite(arr[s.valid]).all()
    # positions, sizes and flags are those of the table, at the right steps
    t = table[table["vehicle"].isin(s.object_id) & table["step"].between(73, 272)]
    assert int(s.valid.sum()) == len(t)
    row, col = np.searchsorted(s.object_id, t["vehicle"]), t["step"].to_numpy() - 73
    assert np.allclose(s.xyz[row, col, :2] + s.origin[:2], t[["x", "y"]], atol=2e-4)
    assert np.allclose(s.size[row, col, :2], t[["length", "width"]]) and s.extra["automated"].tolist() == (s.object_id == 333).tolist()
    assert np.allclose(s.xyz[..., 2][s.valid], 0.5 * s.size[..., 2][s.valid])                    # standing on the lanes
    # heading and velocity along the road
    v = np.gradient(s.xyz[s.sdc_track_index, :, :2].astype(float), 0.1, axis=0)
    assert np.abs(wrap_angle(np.arctan2(v[5:-5, 1], v[5:-5, 0]) - s.heading[s.sdc_track_index, 5:-5])).max() < 0.05
    assert np.allclose(np.hypot(*s.vel[s.sdc_track_index].T), 24.0, atol=1e-3) and (s.heading[s.valid] < np.pi).all()
    k = km.smooth(s)
    along_lane = 24.0 * (1.0 - BEND.curvature * mini.WIDTH)            # lane 2 lies on the inside of the bend
    assert np.nanmedian(k.speed[s.sdc_track_index]) == pytest.approx(along_lane, abs=0.03)
    with pytest.raises(KeyError):
        tgsim.scene(r, 333, 20.0)
    with pytest.raises(ValueError, match="grid"):
        tgsim.scene(r, 77, 7.34)


def test_reference_vehicle_with_gaps_is_flagged(tmp_path: Path) -> None:
    table, road, _ = scripted(tmp_path)
    r = tgsim.Run.from_frame(table[~((table["vehicle"] == 77) & table["step"].between(100, 110))], road)
    s = tgsim.scene(r, 77, 5.0)
    assert s.flags == FLAG_SDC_GAPS and (~s.valid[s.sdc_track_index]).sum() == 11 and (s.fp_sdc[50:61] == 0).all()


def test_radius_and_clip(tmp_path: Path) -> None:
    table, _, r = scripted(tmp_path, axis=BEND)
    t0, radius = 6.0, 60.0
    w = table[table["step"].between(60, 259)]
    p = w.pivot(index="step", columns="vehicle", values=["x", "y"])
    dist = np.hypot(p["x"].sub(p["x"][77], axis=0), p["y"].sub(p["y"][77], axis=0))
    near = set(dist.columns[dist.min() <= radius])
    whole, cut = tgsim.scene(r, 77, t0, radius=radius), tgsim.scene(r, 77, t0, radius=radius, clip=True)
    assert set(whole.object_id) == set(cut.object_id) == near and 5 < len(near) < dist.shape[1]
    assert np.array_equal(whole.valid, np.isfinite(dist[sorted(near)].to_numpy().T))
    assert np.array_equal(cut.valid, (dist[sorted(near)].to_numpy().T <= radius)) and cut.valid.sum() < whole.valid.sum()


def test_fingerprints_link_scenes_of_one_reference_vehicle(tmp_path: Path) -> None:
    _, _, r = scripted(tmp_path, axis=BEND)
    a, b, other = tgsim.scene(r, 99, 5.0), tgsim.scene(r, 99, 7.0), tgsim.scene(r, 77, 5.0)
    assert (a.fp_sdc != 0).all() and np.array_equal(a.fp_sdc[20:], b.fp_sdc[:-20]) and not (a.fp_sdc == other.fp_sdc).any()


def test_store_round_trip(tmp_path: Path) -> None:
    _, _, r = scripted(tmp_path, axis=BEND)
    scenes = [tgsim.scene(r, v, 3.0, shard=1, rec=i) for i, v in enumerate((77, 88))]
    store.write_part(scenes, "tgsim", 0, tmp_path / "store")
    store.write_index("tgsim", tmp_path / "store")
    back = store.load_scenario(scenes[1].uid, tmp_path / "store")
    assert back.scenario_id == scenes[1].scenario_id and np.array_equal(back.xyz, scenes[1].xyz, equal_nan=True)
    assert np.array_equal(back.map.points, scenes[1].map.points) and np.array_equal(back.map.nb_self_end, scenes[1].map.nb_self_end)
    out = events.build_part("tgsim", 0, root=tmp_path / "derived", store_root=tmp_path / "store")
    assert out["scenarios"] == 2 and out["valid"] >= 4


# ---- windows --------------------------------------------------------------------------------------

def test_windows_need_20_s_of_a_human_car(tmp_path: Path) -> None:
    table, road, _ = scripted(tmp_path, extra=(mini.Car(11, 1, 130.0, 25.0, automated=True), mini.Car(12, 3, 130.0, 25.0, t_out=19.9),
                                               mini.Car(13, 3, 160.0, 25.0, t_out=20.0), mini.Car(14, 3, 190.0, 25.0, large=True)))
    interp = (table["vehicle"] == 77) & table["step"].between(150, 155)
    astray = (table["vehicle"] == 88) & (table["step"] == 215)
    t = table.assign(interp=interp, astray=astray)
    c = tgsim.candidate_windows(tgsim.Run.from_frame(t, road)).set_index("vehicle")
    in_view = t[t["vehicle"] == 77]["step"]
    assert c.loc[77, "first_step"] == 156 and c.loc[77, "last_step"] == in_view.max() - 199      # only after the hidden stretch
    assert c.loc[88, "first_step"] == 0 and c.loc[88, "last_step"] == 215 - 200 and c.loc[88, "starts"] == 16
    assert not {11, 12, 14} & set(c.index) and c.loc[13, ["first_step", "last_step", "starts"]].tolist() == [0, 0, 1]
    everyone = tgsim.candidate_windows(tgsim.Run.from_frame(t, road), cars_only=False)
    assert 14 in set(everyone["vehicle"]) and 11 not in set(everyone["vehicle"])


def test_windows_leave_out_stretches_typed_as_large(tmp_path: Path) -> None:
    """A vehicle that the release types as a lorry in a few rows only is a car, but may not be the reference there."""
    table, road, _ = scripted(tmp_path)
    t = table.assign(typed_large=(table["vehicle"] == 88) & table["step"].between(30, 34))
    c = tgsim.candidate_windows(tgsim.Run.from_frame(t, road)).set_index("vehicle")
    before = tgsim.candidate_windows(tgsim.Run.from_frame(table, road)).set_index("vehicle")
    assert before.loc[88, "first_step"] == 0 and c.loc[88, "first_step"] == 35
    assert c.drop(index=88).equals(before.drop(index=88))


def test_cover_against_a_loop_over_the_steps(tmp_path: Path) -> None:
    _, _, r = scripted(tmp_path)
    s = {(v, k): x for v, k, x in zip(r.rows["vehicle"].tolist(), r.rows["step"].tolist(), r.rows["s"].tolist(), strict=True)}
    for vehicle, t0 in ((77, 0.0), (88, 3.0), (int(r.rows["vehicle"].max()), 9.5)):
        far = [[], []]
        for k in range(round(10 * t0), round(10 * t0) + tgsim.STEPS):
            here = s.get((vehicle, k))
            apart = [] if here is None else [x - here for (v, q), x in s.items() if q == k and v != vehicle]
            far[0].append(max([0.0, *apart]))
            far[1].append(max([0.0, *(-x for x in apart)]))
        assert tgsim.cover(r, vehicle, t0) == pytest.approx((min(far[0]), min(far[1])))
    assert tgsim.cover(r, 77, 0.0)[0] > 100


def test_windows_do_not_look_at_lanes_or_other_vehicles(tmp_path: Path) -> None:
    table, road, r = scripted(tmp_path)
    c = tgsim.candidate_windows(r)
    rng = np.random.default_rng(0)
    other = table.assign(lane=rng.integers(0, 4, len(table)), label=rng.integers(1, 5, len(table)), flicker=True)
    assert tgsim.candidate_windows(tgsim.Run.from_frame(other, road)).equals(c)
    only = table[table["vehicle"].isin([77, 88])]
    alone = tgsim.candidate_windows(tgsim.Run.from_frame(only, road))
    assert alone.equals(c[c["vehicle"].isin([77, 88])].reset_index(drop=True))


def test_draws_are_seeded_uniform_and_optionally_disjoint() -> None:
    c = pd.DataFrame([("a", 1, v, 10 * v, 10 * v + 400, 401) for v in range(40)] + [("b", 2, 7, 0, 0, 1), ("b", 2, 7, 500, 509, 10)],
                     columns=["site", "run", "vehicle", "first_step", "last_step", "starts"])
    w = tgsim.draw_windows(c, 20, seed=5)
    assert w.equals(tgsim.draw_windows(c, 20, seed=5)) and not w.equals(tgsim.draw_windows(c, 20, seed=6))
    assert w.equals(tgsim.draw_windows(c.sample(frac=1.0, random_state=1), 20, seed=5))          # the order of rows is irrelevant
    everyone = tgsim.draw_windows(c, 99, seed=5)
    assert len(everyone) == 41 and not everyone.duplicated(["site", "run", "vehicle"]).any() and everyone.head(20).equals(w)
    many = pd.concat([tgsim.draw_windows(c, 99, seed=i) for i in range(300)])
    step = np.rint(many["t0"] * 10).astype(int)
    b = step[many["site"] == "b"]
    assert set(b) <= {0, *range(500, 510)} and 0.03 < (b == 0).mean() < 0.17                      # 1 of 11 admissible starts
    a = step[many["site"] == "a"] - 10 * many.loc[many["site"] == "a", "vehicle"]
    assert a.min() >= 0 and a.max() <= 400 and abs(a.mean() - 200) < 5
    apart = tgsim.draw_windows(c, 99, seed=5, disjoint=True)
    for _, g in apart.groupby(["site", "run"]):
        assert (np.diff(np.sort(g["t0"])) >= 20.0 - 1e-9).all()
    assert 2 <= (apart["site"] == "a").sum() <= 4


def test_touched_looks_at_the_given_vehicles_and_times(tmp_path: Path) -> None:
    table, road, _ = scripted(tmp_path)
    t = table.assign(interp=(table["vehicle"] == 88) & (table["step"] == 120), astray=(table["vehicle"] == 99) & (table["step"] == 130))
    r = tgsim.Run.from_frame(t, road)
    none = dict.fromkeys(tgsim.MASKS, False)
    assert tgsim.touched(r, [77, 88], 11.0, 12.0) == {**none, "interp": True}
    assert tgsim.touched(r, [77, 88], 11.0, 11.9) == none == tgsim.touched(r, [77, 88], 12.05, 14.0) == tgsim.touched(r, [77, -1], 0, 40)
    assert tgsim.touched(r, [88, 99], 12.0, 13.0) == {**none, "interp": True, "astray": True}


# ---- files ----------------------------------------------------------------------------------------

def test_tables_round_trip(tmp_path: Path) -> None:
    table, roads, _ = mini.site([*quiet(), *mini.merging(), REF], tmp_path, axis=BEND, mirrored=True)
    tgsim.write_tables("mini", table, roads, tmp_path / "parquet")
    tgsim.load_run.cache_clear()
    r = tgsim.load_run("mini", 1, tmp_path / "parquet")
    want = tgsim.Run.from_frame(table, roads[0])
    stored = pd.read_parquet(tmp_path / "parquet" / "mini.parquet")
    assert list(stored.columns) == ["site", *tgsim.COLUMNS] and set(stored["site"]) == {"mini"}
    assert stored[["run", "step", "vehicle"]].equals(stored[["run", "step", "vehicle"]].sort_values(["run", "step", "vehicle"]))
    assert all(np.array_equal(r.rows[c], want.rows[c]) for c in want.rows) and np.array_equal(r.ptr, want.ptr)
    assert r.road.mirrored and np.array_equal(r.road.xy, roads[0].xy) and r.road.s0 == roads[0].s0
    for a, b in zip(r.road.lanes, roads[0].lanes, strict=True):
        assert (a.lane, a.label, a.first, a.seen, a.end) == (b.lane, b.label, b.first, b.seen, b.end) and np.array_equal(a.d, b.d)
    s = tgsim.build_scene("mini", 1, 77, 2.0, root=tmp_path / "parquet")
    assert np.array_equal(s.xyz, tgsim.scene(want, 77, 2.0).xyz, equal_nan=True)
    with pytest.raises(KeyError):
        tgsim.load_run("mini", 9, tmp_path / "parquet")


def test_every_run_has_its_own_road(tmp_path: Path) -> None:
    rows = mini.truth([*quiet(), REF])
    two = pd.concat([mini.release(rows, BEND, True, run=3), mini.release(rows, AXES["back"], False, run=8)])
    table, roads, _ = tgsim.site_tables(mini.write_release(two, tmp_path / "a.csv"), mini.SPEC)
    tgsim.write_tables("mini", table, roads, tmp_path / "parquet")
    assert [r.run for r in roads] == [3, 8] and [r.mirrored for r in roads] == [True, False]
    tgsim.load_run.cache_clear()
    for road in roads:
        r = tgsim.load_run("mini", road.run, tmp_path / "parquet")
        assert r.run == r.road.run == road.run and r.road.mirrored == road.mirrored and np.array_equal(r.road.xy, road.xy)
        s = tgsim.scene(r, 77, 2.0)
        k = km.smooth(s)
        a = la.associate(s, lg.build(s.map), k)
        assert (a.lane[k.ok] >= 0).mean() > 0.99 and np.nanmax(np.abs(a.d)) < 0.6


def test_compare_centreline_reads_released_coordinates(tmp_path: Path) -> None:
    _, (road,), _ = mini.site([*quiet(), *mini.merging()], tmp_path, axis=BEND, mirrored=True)
    s = np.arange(100.0, 800.0, 0.5)
    cols = {}
    for label, lane, off in ((3, 1, 0.4), (2, 2, 0.0)):
        x, y, _ = BEND.point(s, (lane - 1) * mini.WIDTH + off)
        cols |= {f"x_{label}": x + 1000.0, f"y_{label}": y + 1000.0, f"ramp_{label}": 0}
    pd.DataFrame(cols).to_csv(tmp_path / "c.csv", index=False)
    got = {q["label"]: q for q in tgsim.compare_centreline(road, tmp_path / "c.csv")}
    assert set(got) == {2, 3} and got[3]["covered_m"] == pytest.approx(700.0, abs=3)
    assert got[3]["median"] - got[2]["median"] == pytest.approx(0.4, abs=0.1) and abs(got[2]["median"]) < 0.15
    # and one lane too far to the left is noticed
    assert got[3]["q95"] > 0.3


def test_a_run_with_unsteady_positions_or_a_wrong_scale_is_not_used(tmp_path: Path) -> None:
    _, road, _ = scripted(tmp_path)
    assert road.spacing_m() == pytest.approx(mini.WIDTH, abs=0.05) and tgsim.usable(road)
    assert not tgsim.usable(replace(road, spread_m=tgsim.SPREAD_MAX + 0.01))
    for scale, good in ((0.92, True), (0.85, False), (1.15, False)):              # 3.7 m x scale against 3.66 m +- 10%
        lanes = tuple(replace(q, d=q.d * scale) for q in road.lanes)
        assert tgsim.usable(replace(road, lanes=lanes)) == good


def test_the_other_sites_are_closed_until_the_final_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_EXTERNAL", raising=False)
    others = [site for site in tgsim.SITES if site != tgsim.DEV_SITE]
    assert len(others) == 4
    for site in others:
        with pytest.raises(PermissionError, match="final run only"):
            tgsim.load_run(site, 1, tmp_path)
    monkeypatch.setenv("WOMD_EXTERNAL", "dev")
    with pytest.raises(PermissionError, match="final run only"):
        tgsim.load_run(others[0], 1, tmp_path)
    with pytest.raises(FileNotFoundError):                                          # past the guard: no table here
        tgsim.load_run(others[0], 1, tmp_path, structure=True)
    monkeypatch.setenv("WOMD_EXTERNAL", "final")
    with pytest.raises(FileNotFoundError):
        tgsim.load_run(others[0], 1, tmp_path)


def test_documented_sites() -> None:
    """Facts of the data dictionaries that decide left and right, and the published ranges by run."""
    s = tgsim.SITES
    assert tgsim.lane_order([2, 5], s["7zjf-a4zf"])[0] == 6 and tgsim.lane_order([-2, -5], s["tpsq-zrwa"])[0] == -6
    assert tgsim.lane_order([10, 15], s["9uas-hf8b"]) == (15, 14, 13, 12, 11, 10) and s["6a6e-vfvi"].orders == ((6, 5, 4, 3, 2, 1),)
    assert tgsim.lane_order([-3, -5, -2], s["97n2-kuqi"]).index(-5) < s["97n2-kuqi"].orders[0].index(-2)       # the ramp is on the left
    with pytest.raises(ValueError, match="labels"):
        tgsim.lane_order([-2, 2], s["7zjf-a4zf"])
    assert s["7zjf-a4zf"].hidden_ranges(1)[0] == (2130, 2170) and s["7zjf-a4zf"].hidden_ranges(19)[0] == (1530, 1570)
    assert s["7zjf-a4zf"].hidden_ranges(8) == ((1760, 1800), (2160, 2200), (3360, 3400)) and s["6a6e-vfvi"].hidden_ranges(1) == ()
    assert s["97n2-kuqi"].hidden_axis == "y" and s["97n2-kuqi"].hidden_ranges(1)[2] == (555, 585)
    assert sum(q.rows for q in s.values()) == 11_293_440

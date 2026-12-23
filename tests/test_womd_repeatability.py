"""qc/womd_repeatability.py: pairs of overlapping segments, matching, differences, presence, lane changes, statistics and
the error model, on synthetic segments whose differences are known."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import kinematics as km
from womdcut import segments, synth
from womdcut.proto_io import parse_scenario
from womdcut.scenario import TYPE_CYCLIST, TYPE_VEHICLE, ScenarioArrays, make_uid

_path = Path(__file__).resolve().parents[1] / "qc" / "womd_repeatability.py"
_spec = importlib.util.spec_from_file_location("womd_repeatability", _path)
wr = importlib.util.module_from_spec(_spec)
sys.modules["womd_repeatability"] = wr                     # dataclasses look their module up there
_spec.loader.exec_module(wr)

PSI = 0.5                                                  # rad, common heading of the synthetic traffic
E, N = np.array([np.cos(PSI), np.sin(PSI)]), np.array([-np.sin(PSI), np.cos(PSI)])
START = np.array([5000.3, -2100.7])                        # global position of the SDC at t = 0


def scenario(uid: int, t: np.ndarray, fp: np.ndarray, tracks: list[dict], origin: tuple[float, float],
             sdc: int = 0) -> ScenarioArrays:
    """A scenario from tracks given in global coordinates: dicts with xy [T, 2] (NaN where invalid) and optionally
    heading, length (scalar or [T]) and type. Object ids run backwards, so they never agree by accident."""
    n, m = len(tracks), t.size
    xyz, size, heading = (np.full((n, m, c), np.nan, dtype=np.float32) for c in (3, 3, 1))
    org = np.array([*origin, 0.0])
    for i, tr in enumerate(tracks):
        ok = np.isfinite(tr["xy"][:, 0])
        xyz[i, ok, :2], xyz[i, ok, 2] = (tr["xy"] - org[:2])[ok], 0.8
        size[i, ok] = np.array([0.0, 1.9, 1.6])
        size[i, ok, 0] = np.broadcast_to(tr.get("length", 4.5), m)[ok]
        heading[i, ok, 0] = np.broadcast_to(tr.get("heading", PSI), m)[ok]
    return ScenarioArrays(
        uid=uid, scenario_id=f"s{uid}", split="synthetic", shard=0, rec=0, timestamps=t - t[0], current_time_index=-1,
        sdc_track_index=sdc, objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32),
        ttp_difficulty=np.zeros(0, np.int32), origin=org,
        object_id=np.arange(900 + 7 * uid + n, 900 + 7 * uid, -1, dtype=np.int32),
        object_type=np.array([tr.get("type", TYPE_VEHICLE) for tr in tracks], dtype=np.uint8),
        valid=np.isfinite(xyz[..., 0]), xyz=xyz, size=size, heading=heading[..., 0], vel=np.zeros((n, m, 2), np.float32),
        fp_sdc=fp.astype(np.uint64), fp_dims=np.zeros(m, np.uint64))


def drive(steps: np.ndarray, ahead: float, left: float, sway: float = 0.0) -> np.ndarray:
    """Global positions at `steps` (0.1 s) of a vehicle at 10 m/s that starts `ahead` m before and `left` m beside the SDC;
    `sway` m is the amplitude of a slow oscillation along the road."""
    t = 0.1 * steps
    return START + (ahead + 10.0 * t + sway * np.sin(0.8 * t))[:, None] * E + left * N


def pair_of_segments(vehicles_a: list[dict], vehicles_b: list[dict], steps_a: np.ndarray, steps_b: np.ndarray):
    """Two segments of one drive (steps on the drive's clock), the SDC first in a and last in b; vehicles as in `scenario`."""
    a = scenario(1, 0.1 * steps_a, steps_a + 1000, [{"xy": drive(steps_a, 0, 0)}, *vehicles_a], (5000, -2100))
    b = scenario(2, 0.1 * steps_b, steps_b + 1000, [*vehicles_b, {"xy": drive(steps_b, 0, 0)}], (5140, -2033),
                 sdc=len(vehicles_b))
    return wr.segment(a), wr.segment(b)


# ---- pairs and shared steps ---------------------------------------------------------------------
def test_pairs_share_instants_whatever_the_offset() -> None:
    rng = np.random.default_rng(1)
    line = np.unique(rng.integers(1, 2**62, 600)).astype(np.uint64)
    rng.shuffle(line)
    a, b = line[:199].copy(), np.delete(line[150:350], 20)           # b lost the frame 170: two offsets in one overlap
    a[5], b[100] = 0, 0                                              # no fingerprint: not a common instant
    c = line[331:500]                                                # shares 19 instants with b: too few
    d = np.concatenate([line[500:560], np.full(60, line[150], dtype=np.uint64), np.zeros(30, dtype=np.uint64)])   # repeats
    e = np.concatenate([line[560:590], np.zeros(40, dtype=np.uint64)])
    assert wr.overlapping({40: a, 7: b, 3: c, 5: d, 6: e}) == [(7, 40)]
    assert wr.overlapping({40: a, 7: b, 3: c}, min_shared=19) == [(3, 7), (7, 40)] and wr.overlapping({}) == []
    sa, sb = wr.shared_steps(a, b)
    assert sa.size == 48 and (a[sa] == b[sb]).all() and 170 not in sa and (np.diff(sa) > 0).all()
    assert set(sa - sb) == {150, 151}                                # aligned step by step, not by one offset
    stop = np.r_[line[:20], np.full(30, line[20]), line[21:60]]      # the SDC stands still: one value for 30 steps
    sa, sb = wr.shared_steps(stop[:70], stop[35:])
    assert sa.tolist() == list(range(50, 70)) and (sa - sb == 35).all()


def test_overlap_puts_the_earlier_segment_first_and_measures_the_ends() -> None:
    x, y = pair_of_segments([], [], np.arange(0, 120), np.arange(50, 150))
    for o in (wr.overlap(x, y), wr.overlap(y, x)):
        assert o.a is x and o.b is y and o.offset == pytest.approx(5.0)
        assert o.step_a.tolist() == list(range(50, 120)) and o.step_b.tolist() == list(range(70))
        assert o.edge[0] == 0.0 and o.edge[-1] == 0.0 and o.edge.max() == pytest.approx(3.4)   # nearest end of either one
        same = wr.sdc_identity(o)
        assert same["xy_m"] < 1e-4 and same["heading_rad"] == 0.0 and same["clock_s"] < 1e-9


# ---- matching -----------------------------------------------------------------------------------
def test_matching_is_one_to_one_follows_id_changes_and_keeps_outliers() -> None:
    m = 60
    x = np.linspace(0, 30, m)
    va, vb, vc, vd = (np.stack([x, np.full(m, y)], -1) for y in (0.0, 3.0, 20.0, 40.0))
    ok_a = np.ones((5, m), dtype=bool)
    double = va - [0.0, 0.4]                                         # a second box of a on va: b has no partner left for it
    ghost = vb + [0.0, 0.6]
    far = vd + [0.0, 1.6]                                            # beyond the gate
    jump = vc.copy()
    jump[30] += [5.0, 0.0]                                           # one large difference inside a good track
    xy_b = np.stack([ghost, vb + 0.02, va + 0.05, va + 0.05, jump, far])
    ok_b = np.ones((6, m), dtype=bool)
    ok_b[1, 10] = False                                              # the true track misses a step, the ghost does not
    ok_b[2, 25:], ok_b[3, :25] = False, False                        # va changes its id at step 25
    mate = wr.match_tracks(np.stack([va, vb, vc, vd, double]), ok_a, xy_b, ok_b)
    assert (mate[0, :25] == 2).all() and (mate[0, 25:] == 3).all()
    assert mate[1, 10] == 0 and (np.delete(mate[1], 10) == 1).all()  # closest track first, although the ghost is longer
    assert (mate[2] == 4).all() and (mate[3:] == -1).all()
    for u in range(m):
        used = mate[:, u][mate[:, u] >= 0]
        assert used.size == np.unique(used).size
    i, u = np.nonzero(mate >= 0)
    label = wr.vehicle_ids(i, mate[i, u])
    assert np.unique(label).size == 3 and np.unique(label[i == 0]).size == 1       # two pieces, one vehicle


def test_the_sdc_and_other_road_users_are_not_matched() -> None:
    steps = np.arange(100)
    cyclist = {"xy": drive(steps, 8, 2), "type": TYPE_CYCLIST}
    x, y = pair_of_segments([cyclist, {"xy": drive(steps, 20, 3)}], [{"xy": drive(steps, 20, 3)}, cyclist], steps, steps)
    mate = wr.match(wr.overlap(x, y))
    assert (mate[:2] == -1).all() and (mate[2] == 0).all()


# ---- differences --------------------------------------------------------------------------------
def test_differences_have_the_known_size_sign_frame_and_band() -> None:
    sa, sb = np.arange(0, 130), np.arange(70, 200)
    tau = 0.1 * (sb - 70)                                            # b's error grows along the vehicle: 2nd-order polynomial
    along = 0.1 + 0.05 * tau + 0.02 * tau ** 2
    places = [(10.0, 3.5), (25.0, 0.0), (-50.0, -3.5), (70.0, 0.0)]
    before = [{"xy": drive(sa, *p, sway=1.0)} for p in places]
    after = [{"xy": drive(sb, *p, sway=1.0) + along[:, None] * E - 0.07 * N, "heading": PSI + 0.02, "length": 4.7}
             for p in places][::-1]
    x, y = pair_of_segments(before, after, sa, sb)
    o = wr.overlap(y, x)                                             # the order of the arguments does not matter
    d = wr.differences(o, wr.match(o))
    assert len(d) == 4 * 60 and d["track_length_m"].to_numpy() == pytest.approx(0.2, abs=1e-6)
    t = d["t"].to_numpy() - 7.0                                      # a's clock: the shared time starts at 7 s
    # the axis is the mean of the two headings, 0.01 rad to the left of the true direction
    want = 0.1 + 0.05 * t + 0.02 * t ** 2
    np.testing.assert_allclose(d["along_m"], want * np.cos(0.01) - 0.07 * np.sin(0.01), atol=2e-3)
    np.testing.assert_allclose(d["across_m"], -0.07 * np.cos(0.01) - want * np.sin(0.01), atol=2e-3)
    np.testing.assert_allclose(d["heading_rad"], 0.02, atol=1e-6)
    np.testing.assert_allclose(d["length_m"], 0.2, atol=1e-6)
    full = d["full"].to_numpy()                                      # near the ends the windows of a and b differ
    np.testing.assert_allclose(d["speed_mps"][full], 0.05 + 0.04 * t[full], atol=2e-3)
    np.testing.assert_allclose(d["acc_long_mps2"][full], 0.04, atol=5e-3)
    assert (d["speed"] > 9.0).all() and not d["flip"].any() and not d["equal"].any()
    first = d.groupby("i").first()
    assert wr.band_of(first["dist"].to_numpy()).tolist() == [0, 1, 3, 4]          # about 11, 24, 51 and 69 m
    assert np.sign(first["los"]).tolist() == [1.0, 1.0, -1.0, 1.0]
    assert not d.loc[d["t"] > 12.9 - 1.15, "full"].any() and d.loc[d["t"].between(8.25, 11.6), "full"].all()


def test_flipped_headings_are_counted_not_averaged() -> None:
    s = np.arange(100)
    turned = {"xy": drive(s, 20, 0) + 0.3 * E, "heading": PSI + np.pi - 0.1}
    x, y = pair_of_segments([{"xy": drive(s, 20, 0)}], [turned], s, s)
    o = wr.overlap(x, y)
    d = wr.differences(o, wr.match(o))
    assert d["flip"].all() and d["heading_rad"].isna().all()
    np.testing.assert_allclose(d["along_m"], 0.3, atol=1e-3)         # on a's axis, not on the mean of opposite headings


def test_box_ends_tell_which_end_is_repeatable() -> None:
    rng = np.random.default_rng(4)
    n = 4000
    wrong, los = rng.normal(0, 0.2, n), rng.choice([-1.0, 1.0], n)
    # the end that faces the SDC is right: a box that is too long has its centre too far away from the SDC
    d = pd.DataFrame({"los": los, "flip": False, "dist": 20.0, "along_m": los * wrong / 2, "length_m": wrong})
    ends = wr.box_ends(d)["15-30 m"]
    assert ends["near_end_m"] < 1e-9 and ends["centre_m"] == pytest.approx(0.1, rel=0.1)
    assert ends["far_end_m"] == pytest.approx(0.2, rel=0.1) and ends["corr_centre_shift_away_half_length"] == pytest.approx(1.0)


# ---- presence and kinds -------------------------------------------------------------------------
def test_presence_counts_one_sided_steps_by_band() -> None:
    s = np.arange(100)
    hidden = drive(s, 25, 0)
    hidden[40:50] = np.nan                                           # ten steps are missing in b only
    gap = drive(s, 10, 3)
    gap[60:63] = np.nan                                              # a gap of both
    lost = drive(s, 50, 0)                                           # b holds a cyclist there instead
    x, y = pair_of_segments([{"xy": drive(s, 25, 0)}, {"xy": gap}, {"xy": lost}],
                            [{"xy": gap}, {"xy": hidden}, {"xy": lost, "type": TYPE_CYCLIST}], s, s)
    o = wr.overlap(x, y)
    mate = wr.match(o)
    d, alone = wr.differences(o, mate).assign(pair=0), wr.one_sided(o, mate).assign(pair=0)
    t = wr.presence_table(d, alone, 1, 5)
    assert t["0-15 m"]["matched"] == 97 and t["0-15 m"]["p_absent"][0] == 0.0
    r = t["15-30 m"]
    assert (r["matched"], r["one_sided_earlier"], r["one_sided_later"], r["one_sided_track_never_matched"]) == (90, 10, 0, 0)
    assert r["share_one_sided"][0] == pytest.approx(10 / 100) and r["p_absent"][0] == pytest.approx(10 / 190)
    r = t["45-60 m"]
    assert (r["matched"], r["one_sided_earlier"], r["one_sided_track_never_matched"], r["one_sided_other_type_there"]) == (
        0, 100, 100, 100)
    assert "60-80 m" not in t
    p = wr.presence_patterns(o, mate)
    assert (p["track_pairs"], p["with_gap"], p["same_gaps"]) == (2, 2, 1)


def test_kinds_of_pairs_and_subset() -> None:
    equal = np.r_[np.ones(100), np.zeros(99), 1, np.ones(3), np.zeros(97)].astype(bool)
    d = pd.DataFrame({"pair": np.repeat([0, 1, 3], 100), "equal": equal})
    assert wr.kinds(d, 4).tolist() == ["same", "separate", "separate", "same"]
    sub = wr.subset(d, np.array([1, 3]))
    assert sub["pair"].tolist() == [0] * 100 + [1] * 100 and len(wr.subset(d, np.array([2]))) == 0


# ---- lane changes -------------------------------------------------------------------------------
def event(track: int, t_x: float, side: str = "left", valid: bool = True, t_on: float = float("nan"), sdc: bool = False,
          dist: float = 20.0) -> dict:
    return {"track_index": track, "t_x": t_x, "side": side, "valid": valid, "is_sdc": sdc, "t_on": t_on,
            "sdc_dist_cutter_x": dist}


def test_events_are_compared_on_one_clock() -> None:
    sa, sb = np.arange(0, 160), np.arange(60, 220)
    a_cars = [{"xy": drive(sa, 20, 0)}, {"xy": drive(sa, 40, 0)}, {"xy": drive(sa, -20, 0)}]     # tracks 1, 2, 3
    b_cars = [{"xy": drive(sb, *p)} for p in ((40, 0), (-20, 0), (20, 0))]                       # tracks 0, 1, 2
    o = wr.overlap(*pair_of_segments(a_cars, b_cars, sa, sb))                                    # shared time 6 .. 15.9 s
    ev_a = [event(1, 10.0, t_on=8.0), event(2, 12.0, "right"), event(3, 5.5), event(0, 10.0, sdc=True),
            event(3, 9.0, valid=False), event(3, 15.5)]
    ev_b = [event(2, 4.05, t_on=1.9), event(0, 6.0, "left"), event(0, 6.3, "right", valid=False), event(1, 9.3, valid=False)]
    e = wr.compare_events(o, wr.match(o), ev_a, ev_b)
    a = e[e["side"] == "a"].reset_index(drop=True)
    assert len(a) == 3 and a["found"].tolist() == [True, True, True]           # 5.5 s, the SDC and the invalid one are out
    assert a["found_valid"].tolist() == [True, False, False]
    assert a["dt_x"].tolist() == pytest.approx([0.05, 0.3, -0.2]) and a["dt_on"][0] == pytest.approx(-0.1)
    assert a["dt_on"].isna().tolist() == [False, True, True]
    assert a["margin"].tolist() == pytest.approx([4.0, 3.9, 0.4])
    b = e[e["side"] == "b"]
    assert b["found"].tolist() == [True, False] and b["dt_x"].iloc[0] == pytest.approx(-0.05)   # b's left change has no mate
    s = wr.event_summary(e.assign(pair=0))
    assert s["all"] == {"events": 5, "pairs": 1, "found": 4, "found_valid": 2} and s["distinct_events"] == 4
    assert s["by_margin"]["0-1 s"]["events"] == 1 and s["t_x"]["n"] == 1 and s["t_x"]["mean_s"] == pytest.approx(0.05)


# ---- statistics ---------------------------------------------------------------------------------
def ar1(rng: np.random.Generator, n: int, m: int, sd: float, t: float) -> np.ndarray:
    """n series of m steps (0.1 s) of a stationary first-order autoregressive process."""
    rho = np.exp(-0.1 / t)
    x = np.empty((n, m))
    x[:, 0] = rng.normal(0, 1, n)
    for k in range(1, m):
        x[:, k] = rho * x[:, k - 1] + np.sqrt(1 - rho * rho) * rng.normal(0, 1, n)
    return sd * x


def long_table(x: np.ndarray, col: str = "along_m", dist: float = 20.0) -> pd.DataFrame:
    n, m = x.shape
    return pd.DataFrame({col: x.ravel(), "track": np.repeat(np.arange(n), m), "t": np.tile(0.1 * np.arange(m), n),
                         "dist": dist, "pair": np.repeat(np.arange(n) % 5, m)})


def test_statistics_of_a_known_process() -> None:
    rng = np.random.default_rng(2)
    d = long_table(ar1(rng, 400, 150, 0.05, 2.0))
    clean = wr.table_cell(d, "along_m", wr.cluster_draws(5, 20))
    assert clean["n"] == 60_000 and clean["sd"][0] == pytest.approx(0.05, rel=0.05)
    assert clean["robust_sd"][0] == pytest.approx(0.05, rel=0.05) and clean["p95_abs"][0] == pytest.approx(0.098, rel=0.05)
    rho = np.exp(-0.5)
    est, lo, hi = clean["lag1s_autocorr"]
    assert est == pytest.approx(rho, abs=0.03) and lo < rho < hi
    hit = rng.random(len(d)) < 0.01                                  # single jumps
    d.loc[hit, "along_m"] += rng.choice([-1.0, 1.0], hit.sum())
    jumps = wr.table_cell(d, "along_m", wr.cluster_draws(5, 20))
    assert jumps["sd"][0] > 0.1 and jumps["robust_sd"][0] == pytest.approx(0.05, rel=0.06)
    assert jumps["lag1s_autocorr"][0] < 0.2 and jumps["lag1s_autocorr_clipped"][0] == pytest.approx(rho, abs=0.08)
    assert wr.table_cell(d.iloc[:2], "along_m", wr.cluster_draws(5, 5)) == {"n": 2}


def test_lagged_rows_stay_in_one_track_and_use_the_time() -> None:
    t = 0.1 * np.arange(30)
    t[15:] += 0.1                                                    # a dropped frame between the steps 14 and 15
    track, time = np.r_[np.full(30, 7), np.full(12, 3)], np.r_[t, 0.1 * np.arange(12) + 0.004]
    mix = np.random.default_rng(0).permutation(42)
    i, j = wr.lagged(track[mix], time[mix])
    got = sorted(zip(mix[i].tolist(), mix[j].tolist(), strict=True))
    want = [(k, k + 10) for k in range(5)] + [(k, k + 9) for k in range(6, 15)] + [(k, k + 10) for k in range(15, 20)]
    assert got == want + [(30, 40), (31, 41)]                        # step 5 has no partner: the frame at 1.5 s is lost


def test_intervals_draw_pairs_not_steps() -> None:
    rng = np.random.default_rng(8)
    level = rng.normal(0, 1, 40)
    x, pair = np.repeat(level, 300) + rng.normal(0, 0.1, 12_000), np.repeat(np.arange(40), 300)
    est, lo, hi = wr.with_intervals(lambda v: np.array([v.mean()]), [((x,), pair)], wr.cluster_draws(40, 400))[:, 0]
    assert est == pytest.approx(x.mean()) and hi - lo == pytest.approx(3.92 * level.std() / np.sqrt(40), rel=0.2)


def test_full_window_needs_every_neighbour() -> None:
    v = np.ones((2, 40), dtype=bool)
    v[1, 20] = False
    f = wr.full_window(v, 12)
    assert np.flatnonzero(f[0]).tolist() == list(range(12, 28)) and not f[1].any()
    assert np.flatnonzero(wr.full_window(v, 3)[1]).tolist() == [*range(3, 17), *range(24, 37)]
    assert not wr.full_window(np.ones((1, 10), dtype=bool), 12).any()


# ---- evidence within a segment ------------------------------------------------------------------
def test_length_drift_and_gaps() -> None:
    s = np.arange(100)
    dist = 5.0 + 0.5 * s                                             # drives away from the SDC: 5 m to 54.5 m
    far = START + (dist + s)[:, None] * E
    far[80:85] = np.nan
    length = np.where(dist <= 20.0, 4.5, 4.5 - 0.01 * (dist - 20.0))
    never_near = {"xy": drive(s, 40, 0), "length": 5.0}
    tracks = [{"xy": drive(s, 0, 0)}, {"xy": far, "length": length}, never_near]
    g = wr.segment(scenario(1, 0.1 * s, s + 1, tracks, (5000, -2100)))
    d = wr.length_drift(g)
    assert set(d["track"]) == {1} and len(d) == 95
    np.testing.assert_allclose(d["drift"], np.where(d["dist"] <= 20.0, 0.0, -0.01 * (d["dist"] - 20.0)), atol=1e-5)
    gaps = wr.gap_steps(g)
    assert len(gaps) == 200 and gaps["missing"].sum() == 5
    assert gaps.loc[gaps["missing"], "dist"].tolist() == pytest.approx(dist[80:85], abs=1e-3)      # interpolated


def test_fast_noise_scale_counts_noise_shared_by_both_versions() -> None:
    rng = np.random.default_rng(5)
    shared, own_a, own_b = rng.normal(0, 0.01, (3, 50_000))
    d = pd.DataFrame({"rough_a_along": shared + own_a, "rough_b_along": shared + own_b})
    assert wr.fast_noise_scale(d, "along") == pytest.approx(np.sqrt(2.0), rel=0.03)
    d = pd.DataFrame({"rough_a_along": own_a, "rough_b_along": own_b})
    assert wr.fast_noise_scale(d, "along") == pytest.approx(1.0, abs=0.02)


# ---- error model --------------------------------------------------------------------------------
def test_time_structure_is_recovered_from_differences() -> None:
    rng = np.random.default_rng(6)
    x = (np.sqrt(0.2) * rng.normal(0, 1, (900, 180)) + ar1(rng, 900, 180, np.sqrt(0.4), 0.4)
         + ar1(rng, 900, 180, np.sqrt(0.4), 8.0))
    far = long_table(0.09 * x[450:], dist=50.0).assign(track=lambda y: y["track"] + 450)
    d = pd.concat([long_table(0.03 * x[:450]), far])
    acf = wr.pooled_acf(d, "along_m")                                # bands with different noise are standardised first
    want = 0.4 * np.exp(-1.0 / 0.4) + 0.4 * np.exp(-1.0 / 8.0)
    assert acf[wr.ACF_LAGS.index(1.0)] == pytest.approx(want, abs=0.03)
    p = wr.fit_time_structure(wr.ACF_LAGS, acf)
    assert p["white"] == pytest.approx(0.2, abs=0.05) and p["fast"] == pytest.approx(0.4, abs=0.07)
    assert p["t_fast_s"] == pytest.approx(0.4, rel=0.3) and p["t_slow_s"] == pytest.approx(8.0, rel=0.35)


def test_pooled_autocorrelation_gives_every_band_the_same_weight() -> None:
    rng = np.random.default_rng(9)
    quiet = long_table(rng.normal(0, 0.01, (300, 60)), dist=5.0)                                       # white
    loud = long_table(np.repeat(rng.normal(0, 1.0, (300, 1)), 60, axis=1), dist=70.0).assign(          # constant in time
        track=lambda y: y["track"] + 300)
    assert wr.pooled_acf(pd.concat([quiet, loud]), "along_m", [1.0])[0] == pytest.approx(0.5, abs=0.06)


def test_propagated_errors_equal_the_errors_after_our_smoothing() -> None:
    rng = np.random.default_rng(7)
    structure = {"white": 0.2, "fast": 0.4, "t_fast_s": 0.4, "slow": 0.4, "t_slow_s": 8.0}
    parts = wr.error_parts(0.05, structure)
    n, m = 6000, 41
    err = rng.normal(0, parts["white"], (n, m)) + ar1(rng, n, m, parts["fast"], 0.4) + ar1(rng, n, m, parts["slow"], 8.0)
    t, ok = 0.1 * np.arange(m), np.ones((n, m), dtype=bool)
    pos, vel, _, _ = km.local_quadratic(t, err[..., None], ok, km.BANDWIDTH, km.WINDOW)
    _, wide, c2, _ = km.local_quadratic(t, err[..., None], ok, km.ACC_BANDWIDTH, km.ACC_WINDOW)
    acfs, f = wr.part_acfs(structure), wr.smoothing_filters()
    after = {"speed_mps": vel, "v_across_mps": wide, "acc_long_mps2": 2.0 * c2, "roughness_m": err[..., None] - pos}
    for name, got in after.items():
        assert wr.propagate(parts, acfs, f[name]) == pytest.approx(got[:, 20].std(), rel=0.04), name


def test_error_parts_reach_the_total() -> None:
    structure = {"white": 0.2, "fast": 0.4, "slow": 0.4}
    low = wr.error_parts(0.05, structure)
    assert low["drift"] == 0.0 and sum(v * v for v in low.values()) == pytest.approx(0.05 ** 2)
    high = wr.error_parts(0.05, structure, 1.5, 0.2)
    assert high["white"] == pytest.approx(1.5 * low["white"]) and high["slow"] == low["slow"]
    assert sum(v * v for v in high.values()) == pytest.approx(0.2 ** 2)
    assert wr.error_parts(0.05, structure, 1.0, 0.01)["drift"] == 0.0         # never below the repeatability
    x = np.random.default_rng(3).normal(size=(200_000, 2)) * [1.0, 0.3]
    assert wr.mean_length_of_error(0.3) == pytest.approx(np.hypot(*x.T).mean(), rel=0.01)


def test_published_accuracy_by_band() -> None:
    p = wr.published_by_band()
    error = [x["mean_error_m"] for x in p]
    assert error[0] == error[1] < error[2] < error[3] < error[4]              # 0-30, 30-50 and beyond 50 m
    by_class, n = np.array([error[0], error[2], error[4]]), np.array(wr.PUBLISHED["matched_boxes_auto"])
    assert (by_class * n).sum() / n.sum() == pytest.approx(0.1958, abs=1e-4)
    assert error[3] == pytest.approx(error[2] / 3 + 2 * error[4] / 3)          # 45-50 m and 50-60 m
    lo, hi = np.array([x["p_missed"] for x in p]).T
    assert lo[0] == pytest.approx(1 - 11360 / 11543) and lo[4] == pytest.approx(1 - 5338 / 6135)
    boxes = 25641 / 0.9929
    assert hi[2] == pytest.approx(1 - 7448 / (7963 + boxes - 25641)) and (lo < hi).all() and (np.diff(lo) >= 0).all()
    assert 24146 / boxes == pytest.approx(wr.PUBLISHED["offboard"]["recall"], abs=1e-4)      # both papers: the same boxes


def test_json_layout_keeps_the_values() -> None:
    x = {"a": [1.23456789, float("nan"), 3], "b": {"c": [[1, 2], [3.0, -4.5e-7]], "d": ["x, y", "[1,\n 2]"], "e": np.float64(2.5)},
         "f": [], "g": np.bool_(True), 5: None}
    text = wr.to_json(x)
    assert json.loads(text) == {"a": [1.235, None, 3], "b": {"c": [[1, 2], [3.0, -4.5e-7]], "d": ["x, y", "[1,\n 2]"], "e": 2.5},
                                "f": [], "g": True, "5": None}
    assert '"a": [1.235, null, 3]' in text


# ---- everything together ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tables() -> wr.Tables:
    """Two pairs of windows of synthetic drives with a lane change: a copy, and one whose later window carries white noise
    of 0.05 m along and 0.02 m across on every vehicle but the SDC, with one frame missing."""
    rng = np.random.default_rng(11)
    made = {}
    for n, scene in enumerate((synth.scene_cutin_hdv_target, synth.scene_cutin_straight)):
        proto, _ = scene(T=150)
        s = parse_scenario(proto.SerializeToString(), "synthetic", 0, n)
        for k, (start, length) in enumerate(((0, 120), (3, 140))):
            uid = make_uid("synthetic", 0, 2 * n + k)
            made[uid] = segments.window_from_segment(s, start, length, uid=uid, scenario_id=f"{n}{k}")
    uids = sorted(made)
    noisy = made[uids[3]]
    noisy.xyz, noisy.origin = noisy.xyz.copy(), noisy.origin.copy()
    others = np.arange(noisy.n_tracks) != noisy.sdc_track_index
    h = noisy.heading[others].astype(float)
    al, ac = rng.normal(0, 0.05, h.shape), rng.normal(0, 0.02, h.shape)
    noisy.xyz[others, :, 0] += (al * np.cos(h) - ac * np.sin(h)).astype(np.float32)
    noisy.xyz[others, :, 1] += (al * np.sin(h) + ac * np.cos(h)).astype(np.float32)
    noisy.xyz[..., 0] -= 64.0                                        # another origin, the same global positions
    noisy.origin[0] += 64.0
    noisy.object_id = noisy.object_id + 5000
    keep = np.arange(140) != 40
    for name in ("xyz", "size", "heading", "vel", "valid"):
        setattr(noisy, name, getattr(noisy, name)[:, keep])
    noisy.timestamps, noisy.fp_sdc, noisy.fp_dims = noisy.timestamps[keep], noisy.fp_sdc[keep], noisy.fp_dims[keep]
    return wr.collect([(uids[1], uids[0]), (uids[2], uids[3])], made.__getitem__)


def test_collect_on_synthetic_drives(tables: wr.Tables) -> None:
    assert [p["shared_steps"] for p in tables.pairs] == [117, 116] and tables.pairs[1]["clock_offset_s"] == pytest.approx(0.3)
    assert wr.kinds(tables.d, 2).tolist() == ["same", "separate"] and len(tables.alone) == 0
    copy, noisy = tables.d[tables.d["pair"] == 0], tables.d[tables.d["pair"] == 1]
    assert copy["equal"].all() and copy["along_m"].abs().max() < 1e-4
    assert noisy["along_m"].std() == pytest.approx(0.05, rel=0.1) and noisy["across_m"].std() == pytest.approx(0.02, rel=0.1)
    e = tables.events
    assert (e["pair"] == 0).sum() == 2 and (e["pair"] == 1).sum() == 2 and e["found_valid"].all()
    assert e.loc[e["pair"] == 0, ["dt_x", "dt_on"]].abs().to_numpy().max() < 5e-3
    assert 1e-4 < e.loc[e["pair"] == 1, "dt_x"].abs().max() < 0.1


def test_report_on_synthetic_drives(tables: wr.Tables) -> None:
    r = wr.report(tables, draws=10)
    assert r["pairs"]["kinds"] == {"separate": 1, "same": 1} and r["matching"]["gate_sensitivity"]["3 m"]["one_sided"] == 0
    cell = next(c["along_m"] for c in r["differences"]["separate_pairs"]["moving"].values() if c["steps"] > 50)
    assert cell["sd"][0] == pytest.approx(0.05, rel=0.2) and abs(cell["lag1s_autocorr"][0]) < 0.3
    model = r["error_model"]
    assert model["time_structure"]["along"]["white"] > 0.8 and model["bands"]
    full = r["differences"]["separate_pairs"]["moving_full_window"]
    for name, band in model["bands"].items():
        low, high, worst = (band[k] for k in ("repeatability", "published", "stress"))
        assert low["sd_along_m"] == pytest.approx(0.05 / np.sqrt(2), rel=0.25)
        assert low["sd_along_m"] < high["sd_along_m"] < worst["sd_along_m"]
        assert 0.0 < high["p_absent_bounds"][0] < high["p_absent_bounds"][1] < 0.2
        if full[name]["steps"] > 70:
            for q, c in band["check_full_window"].items():
                assert c["model"] == pytest.approx(c["observed"], rel=0.35), q
    assert json.loads(wr.to_json(r))["lane_changes"]["all_pairs"]["all"]["events"] == 4


def test_copies_only_give_no_error_model(tables: wr.Tables) -> None:
    first = {k: getattr(tables, k)[getattr(tables, k)["pair"] < 1] for k in ("d", "alone", "events")}
    one = wr.Tables(pairs=tables.pairs[:1], gates=[g for g in tables.gates if g["pair"] < 1], drift=tables.drift,
                    gaps=tables.gaps, **first)
    r = wr.report(one, draws=5)
    assert "error_model" not in r and "separate_pairs" not in r["differences"]

"""womdcut.seen_twice: the same car by its own track and as another car detected it, against known paths."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import seen_twice as st
from womdcut.scenario import TYPE_VEHICLE, ScenarioArrays

_spec = importlib.util.spec_from_file_location("s44", Path(__file__).resolve().parents[1] / "scripts" / "s44_dev_response_dynamics.py")
s44 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s44)


def path(t: np.ndarray, x0: float, y: float, v: float, dip: float = 0.0, at: float = 10.0, way: float = 1.0) -> np.ndarray:
    """[T, 3] x, y, heading: speed v along +x (way 1) or -x, braking by `dip` m/s2 at the time `at` for about 2 s."""
    fine = np.arange(-50, 300) / 10
    a = -dip * np.exp(-0.5 * ((fine - at) / 0.8) ** 2)
    s = np.cumsum(v + np.cumsum(a) / 10) / 10
    return np.column_stack([x0 + way * (np.interp(t, fine, s) - np.interp(0.0, fine, s)), np.full(len(t), y), np.full(len(t), 0.0 if way > 0 else np.pi)])


def segment(tracks: list[np.ndarray], origin: tuple[float, float] = (0.0, 0.0), valid: np.ndarray | None = None) -> ScenarioArrays:
    """The recording car is track 0; tracks: [T, 3] in the coordinates of the city."""
    p = np.stack(tracks)
    n, t = p.shape[:2]
    xyz = np.zeros((n, t, 3))
    xyz[..., :2] = p[..., :2] - np.array(origin)
    return ScenarioArrays(uid=1, scenario_id="a", split="nuplan_seg", shard=0, rec=0, timestamps=np.arange(t) / 10, current_time_index=0, sdc_track_index=0,
                          objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32), ttp_difficulty=np.zeros(0, np.int32), origin=np.array([*origin, 0.0]),
                          object_id=np.arange(n, dtype=np.int32), object_type=np.full(n, TYPE_VEHICLE, np.uint8), valid=np.ones((n, t), bool) if valid is None else valid, xyz=xyz,
                          size=np.ones((n, t, 3), np.float32), heading=p[..., 2].astype(np.float32), vel=np.zeros((n, t, 2), np.float32), fp_sdc=np.zeros(t, np.uint64), fp_dims=np.zeros(t, np.uint64))


T = np.arange(200) / 10
SHIFT = 4.0                                                                          # s, the second segment starts later


def meeting(noise: float = 0.0, seed: int = 1, dip: float = 0.0) -> tuple[ScenarioArrays, ScenarioArrays]:
    """The segment of a car at y = 0, and of one 20 m ahead of it at y = 4, which the first detects as its track 2; track 1 is a third car near it."""
    own = lambda t: path(t, 20.0, 4.0, 10.0, dip)                                    # noqa: E731
    seen = own(T)
    seen[:, :2] += np.random.default_rng(seed).normal(0, noise, (len(T), 2))
    first = segment([path(T, 0.0, 0.0, 10.0), path(T, 20.0, 7.0, 10.0), seen], origin=(5.0, -3.0))
    return first, segment([own(T + SHIFT), path(T + SHIFT, 60.0, 0.0, 9.0)], origin=(50.0, 9.0))


def test_the_other_car_is_found_among_the_tracks():
    a, b = meeting(noise=0.1)
    assert st.track_of(a, 0.0, b, SHIFT) == 2 and st.track_of(b, SHIFT, a, 0.0) is None                       # b has no track where a's car is
    assert st.track_of(a, 0.0, b, SHIFT + 0.5) is None                                                        # 5 m off: another clock
    assert st.track_of(a, 0.0, b, 17.0) is None                                                               # 3 s in common
    gone = a.valid.copy()
    gone[2, 45:] = False
    assert st.track_of(segment([np.column_stack([a.global_xy(k), a.heading[k]]) for k in range(3)], valid=gone), 0.0, b, SHIFT) is None


def test_a_window_holds_the_measure_of_h3_by_both_records():
    a, b = meeting(dip=2.0)
    w = st.windows(a, 0.0, 2, b, SHIFT)
    assert list(w.columns) == ["distance", "same_way", "rough", "speed", "own", "seen", "offset", "response"] and len(w) == 13       # from 4 or 5 s on, at whole seconds, to 17 s before the end
    assert np.allclose(w["distance"], np.hypot(np.diff([a.global_xy(0)[::10, 0], a.global_xy(2)[::10, 0]], axis=0)[0], 4.0)[17 - len(w):17], atol=1e-3)
    a.xyz[2, :, 0] -= 0.4                                                                                       # its box 0.4 m behind it changes that alone
    assert np.allclose(w["offset"], 0.0, atol=1e-3) and np.allclose(st.windows(a, 0.0, 2, b, SHIFT)["offset"], -0.4, atol=1e-3)
    assert np.nanmax(np.abs(w["response"])) < 2e-3 and w["response"].isna().sum() == 1                          # 4 s are not on record from the last one on
    assert np.allclose(w["seen"], w["own"], atol=2e-3) and w["own"].min() == pytest.approx(-2.0, abs=0.25) and w["same_way"].all()
    own = pd.DataFrame({"uid": [1], "object_id": [1], "lag_track": [0], "t_on": [3.0], "t_x": [5.0]})
    k = s44.km.smooth(b)
    m = (b.timestamps >= 5.0 - 1e-9) & (b.timestamps <= 8.0 + 1e-9)
    assert own.shape and w["own"].iloc[9 - (17 - len(w))] == pytest.approx(s44.long_acc(k, 0)[m].min(), abs=2e-3)       # 9 s on the first clock are 5 s on the second


def test_noise_lowers_what_is_seen_and_less_where_the_car_brakes():
    calm, hard = (pd.concat([st.windows(a, 0.0, 2, b, SHIFT) for a, b in (meeting(0.05, seed, dip) for seed in range(30))]) for dip in (0.0, 3.0))
    lost = (calm["seen"] - calm["own"]).mean()
    braking = hard["own"] < -2
    assert abs(calm["response"].mean()) < 0.01 < calm["response"].std()                                         # a difference of means: noise, no bias
    assert lost < -0.07 and braking.sum() > 60 and abs((hard["seen"] - hard["own"])[braking].mean()) < 0.3 * abs(lost)
    rough = [pd.concat([st.windows(a, 0.0, 2, b, SHIFT) for a, b in (meeting(n, seed) for seed in range(5))])["rough"].mean() for n in (0.0, 0.02, 0.05)]
    assert rough[0] < 0.01 and rough[2] == pytest.approx(2.5 * rough[1], rel=0.1)                               # it grows with the noise


def test_a_car_that_comes_the_other_way_is_told_apart():
    a = segment([path(T, 0.0, 0.0, 10.0), path(T, 200.0, 5.0, 8.0, way=-1.0)])
    b = segment([path(T, 200.0, 5.0, 8.0, way=-1.0)])
    w = st.windows(a, 0.0, st.track_of(a, 0.0, b, 0.0), b, 0.0)
    assert not w["same_way"].any() and np.allclose(w["speed"], 8.0, atol=1e-2) and len(w) >= 16
    shaky = path(T, 20.0, 4.0, 10.0)
    shaky[:, 0] += np.random.default_rng(3).normal(0, 0.15, len(T))
    c = segment([path(T, 0.0, 0.0, 10.0), shaky])
    ev = pd.DataFrame({"uid": [1, 3, 1, 3], "lag_track": [1, 1, 0, 0], "t_x": [3.02, 4.0, 12.95, 5.0]})
    track = st.as_detected(ev, {1: a, 3: c}.get)
    assert track["same_way"].tolist() == [False, True, True, True] and (track["rough"].to_numpy()[[0, 2, 3]] < 0.01).all()
    assert track["rough"][1] == pytest.approx(st.rough(st.acceleration(c, 1)[1][40:71])) and track["rough"][1] > 0.2
    assert st.kinds(track["rough"], track["same_way"]).tolist()[::2] == [0, 1]


def test_the_records_of_a_window_are_those_of_the_steps():
    a, b = meeting(noise=0.05, dip=2.0)
    d, w = st.both_records(a, 0.0, 2, b, SHIFT), st.windows(a, 0.0, 2, b, SHIFT)
    at = np.flatnonzero(d["start"])
    assert len(at) == len(w) and (np.diff(at) == 10).all()
    assert np.allclose(w["seen"], [d["seen"][i:i + st.STEPS].min() for i in at]) and np.allclose(w["rough"], [st.rough(d["seen_more"][i:i + 31]) for i in at])
    k = st.km.smooth(a, acc_bandwidth=st.km.BANDWIDTH, acc_window=st.km.WINDOW)
    assert np.allclose(d["seen"] + d["seen_more"], s44.long_acc(k, 2), equal_nan=True)                         # the acceleration by the kernel of the velocities


def test_the_followers_of_like_speed_give_the_shares():
    kind, speed = np.array([1, 1, 3, 5, 0]), np.array([0.1, 0.2, 7.0, 8.0, 9.0])
    got = st.shares(kind, speed, np.array([0.0, 3.0, 20.0]))
    assert got.shape == (3, st.KINDS) and np.allclose(got.sum(1), 1) and got[0, 1] == 1 and np.allclose(got[2, [0, 3, 5]], 1 / 3)
    assert np.allclose(got[1], np.bincount(kind, minlength=st.KINDS) / 5)                                       # nobody between 0.5 and 6 m/s: all of them
    assert np.allclose(st.shares(kind, speed, np.array([20.0]), np.array([1, 1, 2.0, 1, 1]))[0, [0, 3, 5]], [0.25, 0.5, 0.25])


def table(change) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    rows = [(r, w, o) for r in (0.05, *(np.array(st.ROUGH) + 0.01)) for w in (False, True) for o in rng.uniform(-2, 0.5, 300)]
    x = pd.DataFrame(rows, columns=["rough", "same_way", "own"])
    return x.assign(seen=x["own"] + change(x))


def test_the_change_is_that_of_cars_alike():
    of = st.Detection(table(lambda x: -0.4 * x["rough"] - 0.1 * ~x["same_way"] + 0.05 * x["own"]))
    share = np.zeros((2, st.KINDS))
    share[:, st.kinds(np.array([0.16]), np.array([True]))] = 3.0                       # weights, not shares: 3 against 1
    share[1, st.kinds(np.array([1.01]), np.array([False]))] = 1.0
    got = of.change(np.array([-1.0, -0.2]), share)
    assert np.allclose(got, [-0.064 - 0.05, 0.75 * -0.064 + 0.25 * (-0.404 - 0.1) - 0.01], atol=0.01)
    assert np.allclose(of.change(np.array([-9.0]), share[:1]), -0.064 + 0.05 * -1.95, atol=0.02)                # beyond the lowest: the lowest 25


def test_other_classes_than_those_of_the_track():
    d = table(lambda x: -0.1 * x["same_way"])
    of = st.Detection(d, around=10, classes=(d["same_way"].to_numpy(int), 2))
    assert np.allclose(of.change(np.zeros(2), np.array([[1.0, 0.0], [1.0, 3.0]])), [0.0, -0.075])


def test_classes_with_few_windows_are_refused():
    with pytest.raises(ValueError, match="has 0 windows"):
        st.Detection(table(lambda x: 0.0)[lambda x: x["rough"] < 0.9])
    assert st.kinds(np.array([0.0, 0.1, 1.2]), np.array([True, False, True])).tolist() == [1, 2, 17]

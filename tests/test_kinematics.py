"""womdcut.kinematics: exact on polynomial motion, consistent with the synthetic ground truth, robust to gaps."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import kinematics as km
from womdcut import synth
from womdcut.proto_io import parse_scenario
from womdcut.scenario import ScenarioArrays


def make(xy: np.ndarray, valid: np.ndarray, t: np.ndarray | None = None, heading: np.ndarray | None = None,
         size: np.ndarray | None = None) -> ScenarioArrays:
    """A minimal scenario holding the given tracks (positions relative to a zero origin)."""
    xy = np.asarray(xy, dtype=np.float64)
    n, n_steps = xy.shape[:2]
    t = 0.1 * np.arange(n_steps) if t is None else np.asarray(t, dtype=np.float64)
    xyz = np.zeros((n, n_steps, 3), dtype=np.float32)
    xyz[..., :2] = xy
    heading = np.zeros((n, n_steps)) if heading is None else heading
    size = np.tile(np.array([4.5, 1.9, 1.5]), (n, n_steps, 1)) if size is None else size
    nan = ~valid
    xyz[nan] = np.nan
    size = np.asarray(size, dtype=np.float32).copy()
    size[nan] = np.nan
    heading = np.asarray(heading, dtype=np.float32).copy()
    heading[nan] = np.nan
    return ScenarioArrays(
        uid=1, scenario_id="kin", split="synthetic", shard=0, rec=0, timestamps=t, current_time_index=-1,
        sdc_track_index=0, objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32),
        ttp_difficulty=np.zeros(0, np.int32), origin=np.zeros(3), object_id=np.arange(n, dtype=np.int32),
        object_type=np.ones(n, np.uint8), valid=valid, xyz=xyz, size=size, heading=heading,
        vel=np.zeros((n, n_steps, 2), np.float32), fp_sdc=np.zeros(n_steps, np.uint64),
        fp_dims=np.zeros(n_steps, np.uint64))


def test_quadratic_motion_is_recovered_exactly() -> None:
    n_steps = 120
    t = 0.1 * np.arange(n_steps)
    t[50:] += 0.1                                    # a dropped frame: the step 49 -> 50 lasts 0.2 s
    x, y = 3.0 + 12.0 * t + 0.8 * t ** 2, -2.0 + 1.5 * t - 0.3 * t ** 2
    valid = np.ones((1, n_steps), dtype=bool)
    valid[0, 70:73] = False                          # a validity gap of 3 states
    k = km.smooth(make(np.stack([x, y], -1)[None], valid, t))
    assert (k.ok == valid).all() and (k.acc_ok == valid).all()
    ok = k.ok[0]
    np.testing.assert_allclose(k.pos[0, ok], np.stack([x, y], -1)[ok], atol=1e-4)
    np.testing.assert_allclose(k.vel[0, ok], np.stack([12.0 + 1.6 * t, 1.5 - 0.6 * t], -1)[ok], atol=2e-3)
    np.testing.assert_allclose(k.acc[0, ok], np.tile([1.6, -0.6], (ok.sum(), 1)), atol=2e-2)
    assert np.isnan(k.pos[0, 70:73]).all() and np.isnan(k.speed[0, 70:73]).all() and np.isnan(k.acc[0, 70:73]).all()


def test_noise_is_reduced() -> None:
    rng = np.random.default_rng(3)
    n_steps, v, psi = 199, 15.0, 0.4
    t = 0.1 * np.arange(n_steps)
    truth = np.stack([v * t * np.cos(psi), v * t * np.sin(psi)], -1)
    xy = truth + rng.normal(0.0, 0.1, size=(n_steps, 2))
    k = km.smooth(make(xy[None], np.ones((1, n_steps), dtype=bool), heading=np.full((1, n_steps), psi)))
    inner = k.ok[0] & ~k.edge[0]
    err_v = k.vel[0, inner] - np.array([v * np.cos(psi), v * np.sin(psi)])
    assert np.sqrt((err_v ** 2).sum(-1).mean()) < 0.2           # about 0.15 m/s expected for 0.1 m noise
    assert np.sqrt((k.acc[0, 15:-15] ** 2).sum(-1).mean()) < 1.0
    assert np.abs(k.heading[0, inner] - psi).max() < 0.05
    assert np.abs(k.yaw_rate[0, 15:-15]).max() < 0.2


@pytest.mark.parametrize("turn", ["left", "right"])
def test_synthetic_lane_change_matches_the_exact_velocity(turn: str) -> None:
    proto, _truth = synth.scene_cutin_curve(T=91, turn=turn)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    k = km.smooth(s)
    inner = k.ok & ~k.edge & s.is_vehicle[:, None]
    exact = s.vel.astype(np.float64)
    assert np.abs(k.vel[inner] - exact[inner]).max() < 0.05
    moving = inner & (k.speed >= km.V_HEADING)
    dpsi = np.angle(np.exp(1j * (k.heading[moving] - s.heading.astype(np.float64)[moving])))
    assert np.abs(dpsi).max() < 0.01                             # the synthetic box points along the velocity
    assert not k.reversing.any()
    assert np.nanmax(np.abs(k.acc[k.acc_ok & ~k.edge])) < 3.0


def test_reversing_and_slow_vehicles() -> None:
    n_steps = 60
    t = 0.1 * np.arange(n_steps)
    back = np.stack([50.0 - 3.0 * t, np.zeros(n_steps)], -1)                   # box points +x, moves -x
    slow = np.stack([0.5 * t * np.cos(1.0), 0.5 * t * np.sin(1.0)], -1)       # 0.5 m/s, box heading 1.0
    fwd = np.stack([10.0 * t * np.cos(0.25), 10.0 * t * np.sin(0.25)], -1)    # moves along 0.25, box says 0.2
    heading = np.stack([np.zeros(n_steps), np.full(n_steps, 1.0), np.full(n_steps, 0.2)])
    k = km.smooth(make(np.stack([back, slow, fwd]), np.ones((3, n_steps), dtype=bool), heading=heading))
    assert k.reversing[0, k.ok[0]].all() and np.abs(k.heading[0, k.ok[0]]).max() < 1e-6
    assert not k.reversing[1:].any()
    assert np.abs(k.heading[1, k.ok[1]] - 1.0).max() < 1e-6 and np.isnan(k.yaw_rate[1]).all()
    assert np.abs(k.heading[2, k.ok[2]] - 0.25).max() < 1e-4


def test_box_size_summary_and_empty_tracks() -> None:
    n_steps = 30
    size = np.tile(np.array([4.5, 1.9, 1.5]), (2, n_steps, 1))
    size[0, :, 0] = 4.5 + 0.1 * np.sin(np.arange(n_steps))
    valid = np.ones((2, n_steps), dtype=bool)
    valid[1] = False
    size[0, 5, 0] = 40.0
    valid[0, 5] = False                                                         # an invalid state is ignored
    k = km.smooth(make(np.zeros((2, n_steps, 2)), valid, size=size))
    lengths = size[0, valid[0], 0].astype(np.float32).astype(np.float64)        # stored as float32
    assert k.length[0] == pytest.approx(np.median(lengths)) and k.width[0] == pytest.approx(1.9)
    assert k.length_iqr[0] == pytest.approx(np.percentile(lengths, 75) - np.percentile(lengths, 25))
    assert list(k.n_valid) == [n_steps - 1, 0]
    assert np.isnan([k.length[1], k.width[1], k.length_iqr[1]]).all() and not k.ok[1].any()
    assert np.isnan(k.pos[1]).all() and np.isnan(k.heading[1]).all()


def test_edges_and_minimum_support() -> None:
    n_steps = 91
    t = 0.1 * np.arange(n_steps)
    xy = np.stack([10.0 * t, np.zeros(n_steps)], -1)
    valid = np.zeros((3, n_steps), dtype=bool)
    valid[0, 10:31] = True                     # a short track
    valid[1] = True
    valid[1, 50:61] = False                    # a gap longer than the window
    valid[2, [3, 20, 40]] = True               # three isolated states: never enough support
    k = km.smooth(make(np.stack([xy, xy, xy]), valid))
    assert np.flatnonzero(k.edge[0]).tolist() == [10, 11, 12, 28, 29, 30]
    assert np.flatnonzero(k.edge[1]).tolist() == [0, 1, 2, 47, 48, 49, 61, 62, 63, 88, 89, 90]
    assert not k.ok[2].any()
    assert (k.edge <= k.ok).all()

"""womdcut.vantage: size, course in time and independence of the errors; range; losses with WOMD's rates; missed boxes;
occlusion with heights against brute-force rays, also through a whole scene; identity after gaps; the untouched
reference track; random parts that the settings share. References that do not come from the module: the totals, the
autocorrelation and the errors of the smoothed quantities that qc/womd_repeatability.py wrote, and first hits of
rays."""
from __future__ import annotations

import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_tgsim as mini  # noqa: E402

from womdcut import kinematics as km  # noqa: E402
from womdcut import store, tgsim, vantage  # noqa: E402
from womdcut.fphash import fp_dims_series, fp_sdc_series  # noqa: E402
from womdcut.scenario import TYPE_VEHICLE, ScenarioArrays, make_uid  # noqa: E402

T = tgsim.STEPS
INPUTS = vantage.read_inputs()
MODEL = INPUTS.model
BANDS = list(json.loads(vantage.MODEL.read_text())["error_model"]["bands"].values())
S = vantage.SETTINGS
QUIET = vantage.Losses(np.array([30.0]), np.array([15.0, 45.0]), {k: np.zeros(2) for k in ("gap", "back", "gone", "late")},
                       np.full((2, vantage.GAP_STEPS), 1 / vantage.GAP_STEPS), np.full((2, 4), 9))
FLAT = vantage.Heights(np.zeros(0), np.array([[1.5]]))            # every vehicle is 1.5 m high


def scene_of(away, heading=0.0, length=5.0, width=2.0, *, valid=None, large=False, name: str = "mini/1/7/0") -> ScenarioArrays:
    """Vehicles at `away` ([N, 2] or [N, T, 2], m from the reference, axes of the scene), numbers 100, 101, ...; the
    reference (number 7) drives with 20 m/s along x and is the LAST track, so that a mix-up of index and position
    shows."""
    away = np.asarray(away, dtype=float)
    if away.ndim == 2:
        away = np.repeat(away[:, None], T, axis=1)
    n = away.shape[0]
    ref = np.stack([20.0 * tgsim.STEP_S * np.arange(T) - 200.0, np.zeros(T)], axis=1)

    def grid(value, last) -> np.ndarray:
        v = np.asarray(value, dtype=float)
        v = np.broadcast_to(v[:, None] if v.ndim == 1 else v, (n, T))
        return np.concatenate([v, np.full((1, T), last)]).astype(np.float32)

    ok = np.ones((n + 1, T), dtype=bool)
    if valid is not None:
        ok[:-1] = valid
    size = np.stack([grid(length, 4.8), grid(width, 1.9), grid(1.6, 1.6)], axis=-1)
    xyz = np.concatenate([np.concatenate([away + ref, ref[None]]), np.full((n + 1, T, 1), 0.8)], axis=-1).astype(np.float32)
    vel = np.zeros((n + 1, T, 2), np.float32) + np.float32([20.0, 0.0])
    head = grid(heading, 0.0)
    for a in (size, xyz, vel, head):
        a[~ok] = np.nan
    tall = np.append(np.broadcast_to(large, n), False)
    return ScenarioArrays(
        uid=make_uid("tgsim", 0, 0), scenario_id=name, split="tgsim", shard=0, rec=0, timestamps=np.arange(T) * tgsim.STEP_S,
        current_time_index=-1, sdc_track_index=n, objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32),
        ttp_difficulty=np.zeros(0, np.int32), origin=np.zeros(3), object_id=np.append(100 + np.arange(n), 7).astype(np.int32),
        object_type=np.full(n + 1, TYPE_VEHICLE, np.uint8), valid=ok, xyz=xyz, size=size, heading=head, vel=vel,
        fp_sdc=fp_sdc_series(ref[:, 0], ref[:, 1], np.ones(T, bool)), fp_dims=fp_dims_series(size, ok, np.ones(n + 1, bool)),
        extra={**{c: np.zeros((n + 1, T), bool) for c in tgsim.MASKS}, "lane": np.where(ok, 1, -1).astype(np.int8), "large": tall,
               "automated": np.zeros(n + 1, bool)})


def ring(n: int, distance: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(positions [n, 2] at one distance in random directions, random headings [n])."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-np.pi, np.pi, n)
    return distance * np.stack([np.cos(a), np.sin(a)], axis=1), rng.uniform(-np.pi, np.pi, n)


def in_vehicle_axes(clean: ScenarioArrays, seen: ScenarioArrays) -> tuple[np.ndarray, np.ndarray]:
    """Errors (along, across) [N, T] of the vehicles of `scene_of`, whose order degrade() keeps."""
    d = (seen.xyz[:-1, :, :2].astype(float) - clean.xyz[:-1, :, :2].astype(float))
    c, s = np.cos(clean.heading[:-1].astype(float)), np.sin(clean.heading[:-1].astype(float))
    return d[..., 0] * c + d[..., 1] * s, d[..., 1] * c - d[..., 0] * s


def only(**what) -> vantage.Setting:
    """A setting with nothing but the range and the given parts."""
    return vantage.Setting("only", **what)


ERRORS = only(errors=True)


def with_losses(**what) -> vantage.Inputs:
    return replace(INPUTS, losses=replace(QUIET, **what))


# ---- errors -------------------------------------------------------------------------------------

@pytest.mark.parametrize("band", [0, 2, 4])
def test_errors_have_the_size_and_the_course_in_time_of_the_error_model(band) -> None:
    """Total SD and autocorrelation after 1 s as qc/womd_repeatability.py wrote them, along and across the vehicle's own
    axis."""
    want, n = BANDS[band]["published"], 2500
    away, heading = ring(n, BANDS[band]["mean_distance_m"])
    s = scene_of(away, heading)
    d = vantage.degrade(s, ERRORS, INPUTS)
    for axis, e in zip(("along", "across"), in_vehicle_axes(s, d), strict=True):
        sd = want[f"sd_{axis}_m"]
        assert e.std() == pytest.approx(sd, rel=0.04)
        assert e[:, 0].std() == pytest.approx(sd, rel=0.08) and e[:, -1].std() == pytest.approx(sd, rel=0.08)    # stationary
        assert abs(e.mean()) < 5 * sd / np.sqrt(n)
        assert (e[:, :-10] * e[:, 10:]).mean() / sd ** 2 == pytest.approx(want["lag1s_autocorr"][axis], abs=0.05)
        # independent between vehicles: the mean over the vehicles has SD sd / sqrt(n)
        assert np.sqrt((e.mean(axis=0) ** 2).mean()) < 3 * sd / np.sqrt(n)
        assert abs(np.corrcoef(e[::2, 50], e[1::2, 50])[0, 1]) < 0.1


@pytest.mark.parametrize("part", vantage.PARTS)
def test_the_parts_have_unit_variance_and_their_autocorrelation(part) -> None:
    tau = {"fast": 0.42, "slow": 10.3, "drift": 5.0}.get(part)
    z = vantage.unit_process(np.random.default_rng(1), 20_000, 60, part, tau)
    assert z.var(axis=0) == pytest.approx(np.ones(60), abs=0.06)
    for lag in (1, 5, 20, 50):
        x = 0.1 * lag / tau if tau else np.inf
        want = {"white": 0.0, "fast": np.exp(-x), "slow": np.exp(-x), "drift": (1 + x) * np.exp(-x) if tau else 0.0}[part]
        assert (z[:, 5] * z[:, 5 + lag]).mean() == pytest.approx(want, abs=0.03)


def test_each_axis_has_its_own_time_constants_and_sizes() -> None:
    ones, none = np.ones(1), np.zeros(1)
    m = vantage.ErrorModel(np.array([30.0]), {"along": {"white": none, "fast": 2 * ones, "slow": none, "drift": none},
                                              "across": {"white": none, "fast": ones, "slow": none, "drift": none}}, none, none,
                           {"along": {"fast": 0.2, "slow": 1.0, "drift": 1.0}, "across": {"fast": 3.0, "slow": 1.0, "drift": 1.0}})
    e, longer = vantage.errors(np.full((4000, 40), 30.0), np.full((4000, 40), np.pi / 2), m, np.random.default_rng(0))
    along, across = e[..., 1], -e[..., 0]                                                  # the vehicles head along y
    for x, sd, tau in ((along, 2.0, 0.2), (across, 1.0, 3.0)):
        assert x.std() == pytest.approx(sd, rel=0.03)
        assert (x[:, :-5] * x[:, 5:]).mean() / sd ** 2 == pytest.approx(np.exp(-0.5 / tau), abs=0.03)
    assert (longer == 0).all()


def test_smoothed_speeds_and_accelerations_get_the_errors_of_the_table() -> None:
    """Through womdcut.kinematics, as every measure of the analyses: smoothed_error_sd, computed there from the filters.
    The lateral velocity is the wide-kernel one, which sets the onset of a lane change."""
    band = BANDS[1]
    away, _ = ring(500, band["mean_distance_m"], seed=2)
    s = scene_of(away)
    clean, seen = km.smooth(s), km.smooth(vantage.degrade(s, ERRORS, INPUTS))
    inner = slice(20, T - 20)
    want = band["published"]["smoothed_error_sd"]
    for axis, name, a, b in ((0, "speed_mps", clean.vel, seen.vel), (1, "v_across_mps", clean.vel_wide, seen.vel_wide),
                             (0, "acc_long_mps2", clean.acc, seen.acc)):
        assert (b - a)[:-1, inner, axis].std() == pytest.approx(want[name], rel=0.06), name


def test_sizes_follow_the_distance_of_the_step() -> None:
    m, n = MODEL, 3000
    away = np.stack([np.linspace(m.distance[0], m.distance[-1], T), np.zeros(T)], axis=1)
    s = scene_of(np.repeat(away[None], n, axis=0))
    along, _ = in_vehicle_axes(s, vantage.degrade(s, ERRORS, INPUTS))
    assert along[:, 0].std() == pytest.approx(BANDS[0]["published"]["sd_along_m"], rel=0.08)
    assert along[:, -1].std() == pytest.approx(BANDS[-1]["published"]["sd_along_m"], rel=0.08)
    between, d0, d1 = m.sd["along"]["drift"], *m.distance[1:3]
    got = vantage._between(np.array([0.0, d0 + 0.25 * (d1 - d0), 78.0]), m.distance, between)
    assert got.tolist() == pytest.approx([between[0], 0.75 * between[1] + 0.25 * between[2], between[-1]])
    assert m.p_absent.tolist() == [max(b["published"]["p_absent_bounds"]) for b in BANDS]       # the upper bound


def test_a_wrong_length_is_one_error_per_vehicle_and_does_not_move_the_centre() -> None:
    n = 4000
    exact = replace(MODEL, sd={ax: {p: np.zeros(5) for p in vantage.PARTS} for ax in vantage.AXES})
    s = scene_of(np.repeat([[37.48, 0.0]], n, axis=0))
    d = vantage.degrade(s, ERRORS, replace(INPUTS, model=exact))
    longer = d.size[:-1, :, 0].astype(float) - 5.0
    assert longer.std() == pytest.approx(BANDS[2]["published"]["sd_length_m"], rel=0.05) and np.ptp(longer, axis=1).max() < 1e-5
    assert np.array_equal(d.xyz, s.xyz) and np.array_equal(d.size[..., 1:], s.size[..., 1:])


# ---- range --------------------------------------------------------------------------------------

def test_states_beyond_the_range_are_missing_and_complete_has_no_range() -> None:
    drive = np.linspace(60.0, 90.0, T)
    s = scene_of(np.stack([np.stack([drive, np.zeros(T)], 1), np.stack([np.full(T, -90.0), np.zeros(T)], 1)]))
    d = vantage.degrade(s, S["range"], INPUTS)
    assert d.object_id.tolist() == [100, 7]                                                # the second one is never seen
    assert np.array_equal(d.valid[0], drive <= tgsim.RECORD_M) and 0 < d.valid[0].sum() < T
    assert np.array_equal(d.xyz[0][d.valid[0]], s.xyz[0][d.valid[0]]) and np.isnan(d.xyz[0][~d.valid[0]]).all()
    assert d.extra["vantage"]["in_range"].sum() == d.valid[0].sum()
    store.validate_scenario(d)
    # an error does not carry a vehicle over the edge: the true distance decides
    assert np.array_equal(vantage.degrade(s, ERRORS, INPUTS).valid[0], d.valid[0])
    whole = vantage.degrade(s, S["complete"], INPUTS)
    assert whole.xyz is s.xyz and whole.valid is s.valid and whole.object_id is s.object_id


# ---- losses of WOMD's tracks -----------------------------------------------------------------------

def lost(rates: dict[str, float], n: int = 20_000, distance: float = 45.0, seed: int = 3, **what) -> np.ndarray:
    q = replace(QUIET, per_second={k: np.array([0.0, rates.get(k, 0.0)]) for k in QUIET.per_second}, **what)
    d = np.full((n, T), distance)
    return vantage.track_losses(d, d <= tgsim.RECORD_M, q, np.random.default_rng(seed))


@pytest.mark.parametrize(("kind", "what", "lengths"), [
    ("gap", {"gap_share": np.array([[1, 0, 0, 0], [0.5, 0.2, 0.2, 0.1]])}, [1] * 5 + [2] * 2 + [3] * 2 + [4]),
    ("back", {"back_steps": np.array([[5, 5, 5, 5], [6, 10, 20, 40]])}, [6, 10, 20, 40])])
def test_gaps_and_breaks_begin_at_their_rate_and_have_their_lengths(kind, what, lengths) -> None:
    rate = 0.05                                                                            # per second on record
    out = lost({kind: rate}, **what)
    assert out.mean() == pytest.approx(1 - np.exp(-rate * 0.1 * np.mean(lengths)), rel=0.05)      # they may overlap
    assert out[:, 0].mean() == pytest.approx(out[:, -1].mean(), rel=0.25)                  # some began before the scene
    begins = out[:, 1:] & ~out[:, :-1]
    assert begins.sum() / (0.1 * (~out[:, :-1]).sum()) == pytest.approx(rate, rel=0.05)
    i, k = np.nonzero(begins[:, :-45])
    n = np.argmin(np.pad(np.stack([out[i, k + 1 + j] for j in range(44)], axis=1), ((0, 0), (0, 1))), axis=1)
    for length in set(lengths):
        assert (n == length).mean() == pytest.approx(lengths.count(length) / len(lengths), abs=0.03)
    assert not lost({kind: rate}, distance=10.0, n=500).any()                              # the rate of the distance
    out = lost({kind: rate}, distance=22.5, **what)                                        # a quarter of the way to 45 m
    assert (out[:, 1:] & ~out[:, :-1]).sum() / (0.1 * (~out[:, :-1]).sum()) == pytest.approx(rate / 4, rel=0.08)


def test_a_vehicle_that_is_gone_stays_away_and_a_late_one_was_not_there_before() -> None:
    gone, late = lost({"gone": 0.05}), lost({"late": 0.05})
    assert not (gone[:, :-1] & ~gone[:, 1:]).any() and not (late[:, 1:] & ~late[:, :-1]).any()
    t = 0.1 * (np.arange(T) + 1)
    assert np.abs((~gone).mean(axis=0) - np.exp(-0.05 * t)).max() < 0.015
    assert np.abs((~late).mean(axis=0) - np.exp(-0.05 * (0.1 * T - t))).max() < 0.015
    both = (~lost({"gone": 0.05, "late": 0.05})).mean(axis=0)
    assert np.ptp(both) < 0.025 and both.mean() == pytest.approx(np.exp(-1.0), abs=0.02)   # as many on record at any time
    # an event at every fifth step: gone from its step on, late up to the step before it
    assert (~lost({"gone": 2.0}))[:, :3].mean(axis=0) == pytest.approx([0.8, 0.8 ** 2, 0.8 ** 3], abs=0.015)
    assert (~lost({"late": 2.0}))[:, -3:].mean(axis=0) == pytest.approx([0.8 ** 2, 0.8, 1.0], abs=0.015)
    # out of the range nothing of the two happens: also not to vehicles that a view shows after 10 s, from 10 m away
    d = np.full((2000, T), 90.0)
    q = replace(QUIET, per_second={**QUIET.per_second, "gone": np.ones(2), "late": np.ones(2)})
    assert not vantage.track_losses(d, d <= tgsim.RECORD_M, q, np.random.default_rng(0)).any()
    x = np.where(np.arange(T) < 100, 90.0, 10.0)
    s = scene_of(np.repeat(np.stack([x, np.zeros(T)], axis=1)[None], 50, axis=0))
    q = with_losses(per_second={**QUIET.per_second, "gone": np.array([0.0, 1.0])})
    seen = vantage.degrade(s, only(losses=True), q).valid[:-1]
    assert np.array_equal(seen, np.broadcast_to(x == 10.0, (50, T)))


def test_the_distance_of_a_vehicle_without_a_state_is_that_of_its_nearest_states() -> None:
    """The rate of a loss that began before the film shows a vehicle, or between two of its states, goes by it."""
    valid, along = np.ones((2, T), bool), np.linspace(20.0, 60.0, T)
    valid[0, :100] = valid[1, 50:60] = False
    path = np.stack([np.stack([x, np.zeros(T)], axis=1) for x in (np.full(T, 45.0), along)])
    filled = vantage.Viewpoint(scene_of(path, valid=valid), INPUTS).filled
    assert np.abs(filled[0] - 45.0).max() < 1e-3 and np.abs(filled[1] - along).max() < 1e-3


def test_a_break_is_longer_than_a_gap_and_gives_a_new_number() -> None:
    q = with_losses(per_second={**QUIET.per_second, "back": np.array([0.02, 0.02])}, back_steps=np.full((2, 4), 1))
    s = scene_of(np.repeat([[40.0, 0.0]], 400, axis=0))
    d = vantage.degrade(s, only(losses=True), q)
    away = d.extra["vantage"]["absent"][:-1]
    runs = np.diff(np.flatnonzero(np.diff(np.pad(away.ravel(), 1).astype(int)))[:2])[0]
    assert runs == vantage.GAP_STEPS + 1 and (d.object_id >= vantage.ID_STEP).sum() > 50
    short = with_losses(per_second={**QUIET.per_second, "gap": np.array([0.1, 0.1])})
    d = vantage.degrade(s, only(losses=True), short)
    assert (~d.valid[:-1]).sum() > 500 and (d.object_id >= vantage.ID_STEP).sum() < 25     # only where two gaps meet


# ---- missed boxes ---------------------------------------------------------------------------------

def test_absences_have_the_share_of_the_distance_and_the_mean_length() -> None:
    m, n, mean = MODEL, 30_000, vantage.ABSENT_MEAN_S
    distance = np.repeat(np.array([[10.0], [45.0], [78.0]]), n // 3, axis=0) * np.ones((1, T))
    a = vantage.absences(distance, m, np.random.default_rng(5))
    for k, p in enumerate(vantage._between(np.array([10.0, 45.0, 78.0]), m.distance, m.p_absent)):
        block = a[k * n // 3:(k + 1) * n // 3]
        assert block.mean() == pytest.approx(p, rel=0.05)
        assert block[:, 0].mean() == pytest.approx(p, rel=0.15) and block[:, -1].mean() == pytest.approx(p, rel=0.15)
    begin = a[:, 1:-60] & ~a[:, :-61]                                       # episodes seen from their beginning, 6 s long at least
    i, t = np.nonzero(begin)
    length = np.argmin(np.pad(np.stack([a[i, t + 1 + k] for k in range(60)], axis=1), ((0, 0), (0, 1))), axis=1) * 0.1
    assert length.mean() == pytest.approx(mean, rel=0.05)
    assert (length <= 0.1001).mean() == pytest.approx(0.1 / mean, rel=0.1)                 # geometric, not a fixed length


# ---- occlusion ----------------------------------------------------------------------------------

def crossings(away, heading, length, width, angles) -> tuple[np.ndarray, np.ndarray]:
    """[N, rays] distances at which each ray from the origin enters and leaves each box (inf and -inf: never), edge by
    edge."""
    near, far = np.full((len(away), angles.size), np.inf), np.full((len(away), angles.size), -np.inf)
    ray = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for i, ((x, y), h, le, w) in enumerate(zip(away, heading, length, width, strict=True)):
        u, v = np.array([np.cos(h), np.sin(h)]) * le / 2, np.array([-np.sin(h), np.cos(h)]) * w / 2
        corner = np.array([u + v, u - v, -u - v, -u + v]) + [x, y]
        for p, q in zip(corner, np.roll(corner, -1, axis=0), strict=True):
            e = q - p
            det = ray[:, 0] * -e[1] + ray[:, 1] * e[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (p[0] * -e[1] + p[1] * e[0]) / det
                m = (ray[:, 0] * p[1] - ray[:, 1] * p[0]) / det
            hit = (np.abs(det) > 1e-12) & (r > 0) & (m >= 0) & (m <= 1)
            near[i, hit], far[i, hit] = np.minimum(near[i, hit], r[hit]), np.maximum(far[i, hit], r[hit])
    return near, far


def ray_share(away, heading, length, width, height=None, rays: int = 20_000) -> np.ndarray:
    """[N] visible share of every box: over the rays of a fan that meet it and, on each, 50 heights of its nearer side.
    Such a point is hidden if at one of 30 places along the ray inside a nearer box the line from the sensor to it is
    not above the top of that box (height None: if there is a nearer box)."""
    near, far = crossings(away, heading, length, width, np.linspace(-np.pi, np.pi, rays, endpoint=False) + 1e-5)
    out = []
    for i in range(len(away)):
        k = np.flatnonzero(np.isfinite(near[i]))
        at = near[i, k]
        hidden = np.zeros((k.size, 50), bool)
        for j in range(len(away)):
            if j == i:
                continue
            q = np.flatnonzero(near[j, k] < at)
            if height is None:
                hidden[q] = True
            elif q.size:
                r = np.linspace(near[j, k[q]], np.minimum(far[j, k[q]], at[q]), 30)                    # [places, rays]
                z = height[i] * (np.arange(50) + 0.5) / 50
                line = vantage.SENSOR_M + (z[:, None, None] - vantage.SENSOR_M) * r / at[q]
                hidden[q] |= (line <= height[j]).any(axis=1).T
        out.append(1.0 - hidden.mean())
    return np.array(out)


def layout(rng: np.random.Generator, lanes: bool, room: float = 0.0) -> tuple[np.ndarray, ...]:
    """Boxes that neither overlap nor contain the origin, also if each moves by up to `room` (m, free positions only):
    free positions and headings, or lanes beside the sensor's lane."""
    keep: list[tuple] = []
    for _ in range(300):
        le = rng.choice([4.5, 5.0, 12.0, 20.0])
        w = 2.5 if le > 10 else 1.9
        if lanes:
            k = rng.integers(-3, 4)
            x, y, h = rng.uniform(-70, 70), 3.7 * k + rng.uniform(-0.3, 0.3), rng.uniform(-0.01, 0.01) + np.pi * (k > 1)
            free = all(abs(y - q[1]) > 3 or abs(x - q[0]) > 0.5 * (le + q[3]) + 1 for q in keep) and (k or abs(x) > le / 2 + 3)
        else:
            x, y, h = *rng.uniform(-60, 60, 2), rng.uniform(-np.pi, np.pi)
            free = np.hypot(x, y) > 0.5 * le + 2 + room and all(np.hypot(x - q[0], y - q[1]) > 0.5 * (le + q[3]) + 2.7 + 2 * room for q in keep)
        if free:
            keep.append((x, y, h, le, w))
    a = np.array(keep[:30])
    return a[:, :2], a[:, 2], a[:, 3], a[:, 4]


def share_of(away, heading, length, width, height=None) -> np.ndarray:
    """Visible shares by vantage.Sight; height None: all boxes are 10 m high, so that each hides everything behind
    it."""
    every = np.ones((len(away), 1), bool)
    sight = vantage.Sight(*(np.asarray(v, dtype=float)[:, None] for v in (away, heading, length, width)), every, every)
    return sight.visible(np.full(len(away), 10.0) if height is None else np.asarray(height, dtype=float))[:, 0]


@pytest.mark.parametrize(("lanes", "by_height"), [(False, True), (True, True), (True, False)])
def test_visible_share_equals_brute_force_rays(lanes, by_height) -> None:
    rng = np.random.default_rng(11 + 2 * lanes + by_height)
    seen = []
    for _ in range(8):
        away, heading, length, width = layout(rng, lanes)
        height = np.where(length > 10, rng.uniform(2.0, 4.2, len(away)), rng.uniform(1.4, 2.4, len(away))) if by_height else None
        got, want = share_of(away, heading, length, width, height), ray_share(away, heading, length, width, height)
        assert np.abs(got - want).max() < 0.06                                             # vantage looks along RAYS rays per box
        seen.append(want)
    seen = np.concatenate(seen)
    assert (seen < vantage.VISIBLE_MIN).sum() > 5 and ((seen > 0.05) & (seen < 0.95)).sum() > 10 and (seen == 1.0).sum() > 5


@pytest.mark.parametrize(("other", "length", "want"), [
    ((20.0, 6.0), 5.0, 1.0),        # beside the target, as far away
    ((35.0, 0.0), 12.0, 1.0),       # behind it
    ((10.0, 0.0), 12.0, 0.0),       # in front of it
    ((10.0, 1.4), 5.0, None),       # in front of a part of it
])
def test_who_hides_whom(other, length, want) -> None:
    away, heading, size, wide = np.array([[20.0, 0.0], other]), np.zeros(2), np.array([5.0, length]), np.array([2.0, 2.0])
    got = share_of(away, heading, size, wide)
    assert got[0] == want if want is not None else got[0] == pytest.approx(ray_share(away, heading, size, wide)[0], abs=0.05) and 0.1 < got[0] < 0.9


def test_a_car_hides_a_car_behind_it_up_to_one_and_a_half_times_its_own_distance(monkeypatch) -> None:
    """Sensor at 2.1 m, all cars 1.5 m high: less than 20% of a car is seen until it is 1.5 times as far as the far end
    of the car in front of it (the checker's value of version 1, by hand: 2.1 - 0.6 x 1.5 = 1.2 = 80% of 1.5)."""
    monkeypatch.setattr(vantage, "SENSOR_M", 2.1)
    for x, hidden in ((26.5, True), (28.7, True), (29.7, False), (40.0, False)):           # rear end; the far end in front is at 19.2 m
        away = np.array([[x + 2.4, 0.0], [16.8, 0.0]])
        got = share_of(away, [0, 0], [4.8, 4.8], [1.9, 1.9], [1.5, 1.5])
        assert got[1] == 1.0 and (got[0] < 0.2) == hidden
        assert got[0] == pytest.approx(1 - (2.1 - 0.6 * x / 19.2) / 1.5, abs=0.02)
    # a van as high as the sensor hides all of a car at any distance, and a lorry behind a car is seen above it
    assert share_of(np.array([[60.0, 0.0], [16.8, 0.0]]), [0, 0], [4.8, 4.8], [1.9, 2.0], [1.5, 2.1])[0] == 0.0
    assert share_of(np.array([[30.0, 0.0], [16.8, 0.0]]), [0, 0], [15.0, 4.8], [2.5, 1.9], [3.8, 1.5])[0] > 0.6


def test_a_long_lorry_hides_a_car_whose_centre_is_nearer_than_its_own() -> None:
    away = np.array([[13.0, 7.4], [16.0, 3.7]])
    assert np.hypot(*away[0]) < np.hypot(*away[1])
    assert share_of(away, [0, 0], [4.5, 20.0], [1.9, 2.5], [1.5, 3.8])[0] == 0.0


def test_directions_wrap_behind_the_sensor_and_two_boxes_are_not_counted_twice() -> None:
    away, zero = np.array([[-40.0, 0.0], [-20.0, 0.5], [-10.0, 0.45]]), np.zeros(3)
    got = share_of(away, zero, np.full(3, 5.0), np.full(3, 2.0))
    assert got == pytest.approx(ray_share(away, zero, np.full(3, 5.0), np.full(3, 2.0)), abs=0.05)
    away = np.array([[40.0, 0.0], [20.0, 1.0], [10.0, 1.0]])                                # both cover the same half of the target
    assert 0.4 < share_of(away, zero, np.array([5.0, 0.1, 0.1]), np.full(3, 2.0))[0] < 0.6


def test_a_box_around_the_sensor_neither_hides_nor_is_hidden() -> None:
    away = np.array([[1.0, 0.0], [20.0, 0.0]])
    assert share_of(away, [0, 0], [5, 5], [2, 2]).tolist() == [1.0, 1.0]


def test_a_scene_loses_the_states_that_rays_do_not_reach() -> None:
    """Through view(), at several steps of moving vehicles with their own headings and sizes, some of them missing for
    another reason and some beyond the range: these hide what is behind them all the same. A state beyond the range is
    missing, not hidden."""
    rng = np.random.default_rng(5)
    away, heading, length, width = layout(rng, lanes=False, room=4.0)
    n, turn = len(away), rng.uniform(-np.pi, np.pi, len(away))
    path = away[:, None] + np.linspace(-4.0, 4.0, T)[None, :, None] * np.stack([np.cos(turn), np.sin(turn)], axis=1)[:, None]
    s = scene_of(path, heading, length, width)
    inputs = replace(with_losses(per_second={**QUIET.per_second, "gap": np.full(2, 1.0)}), heights=vantage.Heights(np.array([10.0]), np.array([[1.5], [3.5]])))
    d = vantage.degrade(s, only(losses=True, hidden=True), inputs)
    seen, near = d.extra["vantage"], np.hypot(path[..., 0], path[..., 1]) <= tgsim.RECORD_M
    part = beyond = 0
    for k in range(5, T, 32):
        want, inside = ray_share(path[:, k], heading, length, width, np.where(length > 10, 3.5, 1.5)), near[:, k]
        clear = np.abs(want - vantage.VISIBLE_MIN) > 0.06                                  # not on the edge
        assert np.array_equal(seen["occluded"][:-1, k][clear & inside], (want < vantage.VISIBLE_MIN)[clear & inside])
        part += ((want > 0.05) & (want < 0.95) & clear & inside).sum()
        beyond += ((want < vantage.VISIBLE_MIN) & ~inside).sum()
    assert n > 15 and part > 5 and beyond > 3 and seen["absent"][:-1].mean() > 0.1 and seen["occluded"].sum() > 100
    v = vantage.source_id(d.object_id)
    back = np.array([d.valid[v == q].any(axis=0) for q in s.object_id[:-1]])
    assert np.array_equal(back, near & ~seen["absent"][:-1] & ~seen["occluded"][:-1])


def test_heights_come_from_the_class_of_the_length_and_are_the_same_in_all_settings() -> None:
    h = vantage.Heights(np.array([6.0]), np.array([[1.4, 1.5, 1.6, 2.0], [2.5, 3.0, 3.5, 4.0]]))
    assert h.of(np.array([4.5, 4.5, 6.5, 6.5]), np.array([0.0, 0.76, 0.3, 0.99])).tolist() == [1.4, 2.0, 3.0, 4.0]
    n = 4000
    length = np.repeat([[4.5], [12.0]], n // 2, axis=0) * np.ones(T)
    length[:n // 2, :5] = 9.0                                              # the middle length of a vehicle counts
    p = vantage.Viewpoint(scene_of(np.repeat([[40.0, 0.0]], n, axis=0), length=length), replace(INPUTS, heights=h))
    a = p.heights(0)
    assert [np.mean(a[:n // 2] == v) for v in h.height[0]] == pytest.approx([0.25] * 4, abs=0.04) and (a[n // 2:-1] >= 2.5).all()
    assert np.array_equal(a, p.heights(0)) and not np.array_equal(a, p.heights(1))


# ---- identity -----------------------------------------------------------------------------------

def test_a_vehicle_missing_for_too_long_comes_back_as_a_new_track() -> None:
    n_max = vantage.GAP_STEPS
    valid = np.ones((3, T), bool)
    valid[0, 50:50 + n_max] = False                                        # exactly the longest gap: the track goes on
    valid[1, 50:50 + n_max + 1] = False                                    # one step more: a new track
    valid[2, 20:20 + n_max + 5] = valid[2, 100:100 + n_max + 9] = valid[2, :3] = False
    s = scene_of([[20.0, 0.0], [30.0, 0.0], [40.0, 0.0]], valid=valid)
    s.extra["interp"][1, 120] = True
    d = vantage.degrade(s, S["range"], INPUTS)
    step = vantage.ID_STEP
    assert d.object_id.tolist() == [100, 101, 102, 7, 101 + step, 102 + step, 102 + 2 * step]
    assert d.sdc_track_index == 3 and vantage.source_id(d.object_id).tolist() == [100, 101, 102, 7, 101, 102, 102]
    assert np.array_equal(d.valid[1] | d.valid[4], valid[1]) and not (d.valid[1] & d.valid[4]).any()
    assert np.flatnonzero(d.valid[4])[0] == 50 + n_max + 1 and np.array_equal(d.valid[0], valid[0])
    assert np.array_equal(d.valid[[2, 5, 6]].sum(axis=0) == 1, valid[2])
    assert d.extra["interp"][4, 120] and d.extra["interp"].sum() == 1 and d.extra["large"].size == d.n_tracks
    assert (d.extra["lane"][~d.valid] == -1).all()
    store.validate_scenario(d)


# ---- the scene as a whole -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def filmed(tmp_path_factory) -> tuple[tgsim.Run, ScenarioArrays]:
    cars = [*mini.traffic(3, n=75), mini.Car(77, 2, 103.0, 24.0), mini.Car(88, 1, 122.0, 25.0, changes=((9.0, 4.0, +1),))]
    table, roads, _ = mini.site(cars, tmp_path_factory.mktemp("site"))
    run = tgsim.Run.from_frame(table, roads[0])
    return run, tgsim.scene(run, 77, 2.0)


def arrays(s: ScenarioArrays) -> dict[str, np.ndarray]:
    out = {f.name: getattr(s, f.name) for f in fields(s) if isinstance(getattr(s, f.name), np.ndarray)}
    return {**out, **{f"extra.{k}": v for k, v in s.extra.items() if isinstance(v, np.ndarray)}}


def same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a)


@pytest.mark.parametrize("setting", [*S.values()], ids=lambda q: q.name)
def test_the_reference_is_untouched_and_so_is_the_input(filmed, setting) -> None:
    _, s = filmed
    before = {k: v.copy() for k, v in arrays(s).items()}
    d = vantage.degrade(s, setting, INPUTS)
    a, b = s.sdc_track_index, d.sdc_track_index
    assert d.object_id[b] == 77 and d.valid[b].all()
    for name in ("xyz", "size", "heading", "vel"):
        x, y = getattr(s, name)[a], getattr(d, name)[b]
        assert x.tobytes() == y.tobytes() and x.dtype == y.dtype
    assert np.array_equal(d.fp_sdc, s.fp_sdc) and d.map is s.map
    assert same(arrays(s), before)
    store.validate_scenario(d)
    others = np.flatnonzero(d.object_id != 77)
    moved = np.abs(np.nan_to_num(d.xyz[others] - s.xyz[np.searchsorted(s.object_id, vantage.source_id(d.object_id[others]))]))
    assert (moved.max() > 0.05) == setting.errors


def test_without_a_limit_on_gaps_range_is_the_scene_clipped_to_the_range(filmed, monkeypatch) -> None:
    run, s = filmed
    monkeypatch.setattr(vantage, "ID_GAP_S", np.inf)
    got = arrays(vantage.degrade(s, S["range"], INPUTS))
    want = arrays(tgsim.scene(run, 77, 2.0, clip=True))
    assert (~want["valid"]).any() and same(got, want)


def test_draws_depend_on_scene_and_number_and_on_nothing_else(filmed) -> None:
    _, s = filmed
    p = vantage.Viewpoint(s, INPUTS)
    a = arrays(p.view(S["published"], 1))
    p.view(S["womd"], 3), np.random.default_rng(0).random(5)
    assert same(a, arrays(p.view(S["published"], 1))) and same(a, arrays(vantage.degrade(s, S["published"], INPUTS, 1)))
    for other in (p.view(S["published"], 2), vantage.degrade(replace(s, scenario_id="mini/1/77/21"), S["published"], INPUTS, 1)):
        assert not np.array_equal(a["valid"], other.valid) and not np.array_equal(a["xyz"], other.xyz, equal_nan=True)


def test_every_random_part_of_every_draw_has_numbers_of_its_own(filmed, monkeypatch) -> None:
    asked, make = [], vantage.generator
    monkeypatch.setattr(vantage, "generator", lambda scene, draw, part: asked.append((draw, part)) or make(scene, draw, part))
    p = vantage.Viewpoint(filmed[1], INPUTS)
    for name, n in (("womd", 2), ("published", 3)):                                # errors and losses; errors, absences, heights
        asked.clear()
        p.view(S[name], 4)
        assert {draw for draw, _ in asked} == {4} and len({part for _, part in asked}) == len(asked) == n, (name, asked)


def test_settings_share_the_random_parts_they_have_in_common(filmed) -> None:
    _, s = filmed
    p = vantage.Viewpoint(s, INPUTS)
    views = {"errors": p.view(ERRORS, 2), "hidden": p.view(only(hidden=True), 2), **{name: p.view(S[name], 2) for name in ("range", "womd", "published")}}

    def at(v: ScenarioArrays) -> dict[tuple[int, int], tuple]:
        who = vantage.source_id(v.object_id)
        i, k = np.nonzero(v.valid)
        return {(int(who[a]), int(b)): (*v.xyz[a, b].tolist(), float(v.size[a, b, 0])) for a, b in zip(i, k, strict=True)}

    places = {name: at(v) for name, v in views.items()}
    assert places["range"].keys() == places["errors"].keys()
    for name in ("womd", "published"):                                                     # the same errors wherever both have a state
        assert len(places[name]) < len(places["errors"]) and all(places["errors"][q] == x for q, x in places[name].items())
    a, b = (views[name].extra["vantage"]["occluded"] for name in ("published", "hidden"))
    assert np.array_equal(a, b) and a.any()                                                # the same heights


def test_the_settings_of_the_plan() -> None:
    rules = json.loads(vantage.CALIBRATION.read_text())["constants"]["by_the_rules"]      # from the gaps in WOMD's tracks
    assert (vantage.ID_GAP_S, vantage.ABSENT_MEAN_S) == (rules["ID_GAP_S"], round(rules["ABSENT_MEAN_S"], 1)) == (0.4, 0.4)
    assert (vantage.SENSOR_M, vantage.VISIBLE_MIN, tgsim.RECORD_M) == (2.18, 0.2, 78.0)
    parts = {name: tuple(f.name for f in fields(q) if f.name != "name" and getattr(q, f.name)) for name, q in S.items()}
    assert parts == {"complete": (), "range": ("limited",), "womd": ("limited", "errors", "losses"), "published": ("limited", "errors", "missed", "hidden")}
    assert [q.random for q in S.values()] == [False, False, True, True]


def test_refuses_a_reference_with_missing_states() -> None:
    s = scene_of([[20.0, 0.0]])
    s.valid[-1, 40] = False
    with pytest.raises(ValueError, match="every step"):
        vantage.degrade(s, S["range"], INPUTS)

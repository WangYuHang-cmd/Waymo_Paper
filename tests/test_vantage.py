"""womdcut.vantage: size, course in time and independence of the errors, range, occlusion against brute-force rays, absences,
identity after gaps, the untouched reference track, seeds. References that do not come from the module: the totals, the
autocorrelation and the errors of the smoothed quantities that qc/womd_repeatability.py wrote, and first hits of rays."""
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
MODELS = vantage.read_models()
BANDS = list(json.loads(vantage.MODEL.read_text())["error_model"]["bands"].values())
B0, B1, B2, B3 = (vantage.SETTINGS[f"B{k}"] for k in range(4))


def scene_of(away, heading=0.0, length=5.0, width=2.0, *, valid=None, large=False, name: str = "mini/1/7/0") -> ScenarioArrays:
    """Vehicles at `away` ([N, 2] or [N, T, 2], m from the reference, axes of the scene), numbers 100, 101, ...; the reference
    (number 7) drives with 20 m/s along x and is the LAST track, so that a mix-up of index and position shows."""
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


def without_length_error(level: str) -> dict:
    m = MODELS[level]
    return {**MODELS, level: replace(m, sd_length=np.zeros_like(m.sd_length))}


# ---- errors -------------------------------------------------------------------------------------

@pytest.mark.parametrize(("setting", "level"), [(B1, "published"), (B3, "stress")])
@pytest.mark.parametrize("band", [0, 2, 4])
def test_errors_have_the_size_and_the_course_in_time_of_the_error_model(setting, level, band) -> None:
    """Total SD and autocorrelation after 1 s as qc/womd_repeatability.py wrote them, along and across the vehicle's own axis."""
    want, n = BANDS[band][level], 2500
    away, heading = ring(n, BANDS[band]["mean_distance_m"])
    s = scene_of(away, heading)
    d = vantage.degrade(s, vantage.errors_only(setting), without_length_error(level))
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


def test_smoothed_speeds_and_accelerations_get_the_errors_of_the_table() -> None:
    """Through womdcut.kinematics, as every measure of the analyses: smoothed_error_sd, computed there from the filters. The
    lateral velocity is the wide-kernel one, which sets the onset of a lane change."""
    band = BANDS[1]
    away, _ = ring(500, band["mean_distance_m"], seed=2)
    s = scene_of(away)
    clean, seen = km.smooth(s), km.smooth(vantage.degrade(s, B1, MODELS))
    inner = slice(20, T - 20)
    want = band["published"]["smoothed_error_sd"]
    for axis, name, a, b in ((0, "speed_mps", clean.vel, seen.vel), (1, "v_across_mps", clean.vel_wide, seen.vel_wide),
                             (0, "acc_long_mps2", clean.acc, seen.acc)):
        assert (b - a)[:-1, inner, axis].std() == pytest.approx(want[name], rel=0.06), name


def test_sizes_are_interpolated_in_the_distance_between_the_bands() -> None:
    m = MODELS["published"]
    d0, d1 = m.distance[1:3]
    near, far = m.sd["along"]["drift"][1:3]
    at = np.array([[0.0], [m.distance[0]], [d0 + 0.25 * (d1 - d0)], [m.distance[-1]], [78.0]])
    got = m.at(m.sd["along"]["drift"], at)[:, 0]
    assert got[2] == pytest.approx(near + 0.25 * (far - near)) and near < got[2] < far
    assert got[0] == got[1] == m.sd["along"]["drift"][0] and got[3] == got[4] == m.sd["along"]["drift"][-1]
    # in a scene the size follows the distance of the step, not one value per vehicle
    n = 3000
    away = np.stack([np.linspace(m.distance[0], m.distance[-1], T), np.zeros(T)], axis=1)
    s = scene_of(np.repeat(away[None], n, axis=0))
    along, _ = in_vehicle_axes(s, vantage.degrade(s, B1, without_length_error("published")))
    assert along[:, 0].std() == pytest.approx(BANDS[0]["published"]["sd_along_m"], rel=0.08)
    assert along[:, -1].std() == pytest.approx(BANDS[-1]["published"]["sd_along_m"], rel=0.08)
    assert m.p_absent.tolist() == [max(b["published"]["p_absent_bounds"]) for b in BANDS]       # the upper bound


def test_the_end_that_faces_the_reference_keeps_its_place_when_the_length_is_wrong() -> None:
    n = 4000
    only_length = replace(MODELS["published"], sd={ax: {p: np.zeros(5) for p in vantage.PARTS} for ax in vantage.AXES})
    x = np.repeat([[37.48, 0.0], [-37.48, 0.0], [0.0, 37.48]], n // 4, axis=0)           # ahead, behind, beside; heading 0
    s = scene_of(x)
    d = vantage.degrade(s, B1, {"published": only_length})
    longer = d.size[:-1, :, 0].astype(float) - 5.0
    along, across = in_vehicle_axes(s, d)
    k = n // 4
    assert longer.std() == pytest.approx(BANDS[2]["published"]["sd_length_m"], rel=0.05)
    assert np.ptp(longer, axis=1).max() < 1e-5                                             # one error per vehicle
    assert np.abs(along[:k] - 0.5 * longer[:k]).max() < 1e-4                               # ahead: the rear end stays
    assert np.abs(along[k:2 * k] + 0.5 * longer[k:2 * k]).max() < 1e-4                     # behind: the front end stays
    assert np.abs(along[2 * k:]).max() < 1e-4 and np.abs(across).max() < 1e-4
    assert np.array_equal(d.size[:-1, :, 1:], s.size[:-1, :, 1:])


# ---- range --------------------------------------------------------------------------------------

def test_states_beyond_the_range_are_missing_in_every_setting() -> None:
    drive = np.linspace(60.0, 90.0, T)
    s = scene_of(np.stack([np.stack([drive, np.zeros(T)], 1), np.stack([np.full(T, -90.0), np.zeros(T)], 1)]))
    d = vantage.degrade(s, B0, MODELS)
    assert d.object_id.tolist() == [100, 7]                                                # the second one is never seen
    assert np.array_equal(d.valid[0], drive <= tgsim.RECORD_M) and 0 < d.valid[0].sum() < T
    assert np.array_equal(d.xyz[0][d.valid[0]], s.xyz[0][d.valid[0]]) and np.isnan(d.xyz[0][~d.valid[0]]).all()
    assert d.extra["vantage"]["in_range"].sum() == d.valid[0].sum()
    store.validate_scenario(d)
    # an error does not carry a vehicle over the edge: the true distance decides
    assert np.array_equal(vantage.degrade(s, B1, MODELS).valid[0], d.valid[0])


# ---- occlusion ----------------------------------------------------------------------------------

def first_hits(away, heading, length, width, angles) -> np.ndarray:
    """[N, rays] distance at which each ray from the origin first meets each box (inf: never), edge by edge."""
    out = np.full((len(away), angles.size), np.inf)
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
            out[i, hit] = np.minimum(out[i, hit], r[hit])
    return out


def ray_share(away, heading, length, width, blocks, rays: int = 60_000) -> np.ndarray:
    hit = first_hits(away, heading, length, width, np.linspace(-np.pi, np.pi, rays, endpoint=False) + 1e-5)
    out = []
    for i in range(len(away)):
        mine = np.isfinite(hit[i])
        others = np.array([j != i and blocks[j] for j in range(len(away))])
        nearest = hit[others][:, mine].min(axis=0) if others.any() else np.inf
        out.append((hit[i, mine] <= nearest).mean())
    return np.array(out)


def layout(rng: np.random.Generator, lanes: bool) -> tuple[np.ndarray, ...]:
    """Boxes that neither overlap nor contain the origin: free positions and headings, or lanes beside the sensor's lane."""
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
            free = np.hypot(x, y) > 0.5 * le + 2 and all(np.hypot(x - q[0], y - q[1]) > 0.5 * (le + q[3]) + 2.7 for q in keep)
        if free:
            keep.append((x, y, h, le, w))
    a = np.array(keep[:30])
    return a[:, :2], a[:, 2], a[:, 3], a[:, 4]


def share_of(away, heading, length, width, blocks) -> np.ndarray:
    n = len(away)
    return vantage.visible_share(*(np.asarray(v, dtype=float)[:, None] for v in (away, heading, length, width)),
                                 np.ones((n, 1), bool), np.asarray(blocks, dtype=bool))[:, 0]


@pytest.mark.parametrize("lanes", [False, True])
@pytest.mark.parametrize("everyone", [False, True])
def test_visible_share_equals_brute_force_rays(lanes, everyone) -> None:
    rng = np.random.default_rng(11 + 2 * lanes + everyone)
    seen = []
    for _ in range(12):
        away, heading, length, width = layout(rng, lanes)
        blocks = np.ones(len(away), bool) if everyone else length > 10
        got, want = share_of(away, heading, length, width, blocks), ray_share(away, heading, length, width, blocks)
        assert np.abs(got - want).max() < 0.02
        seen.append(want)
    seen = np.concatenate(seen)
    assert (seen < vantage.VISIBLE_MIN).sum() > 5 and ((seen > 0.02) & (seen < 0.98)).sum() > 5 and (seen == 1.0).sum() > 5


@pytest.mark.parametrize(("blocker", "length", "want"), [
    ((20.0, 6.0), 5.0, 1.0),        # beside the target, as far away
    ((35.0, 0.0), 12.0, 1.0),       # behind it
    ((10.0, 0.0), 12.0, 0.0),       # in front of it
    ((10.0, 1.4), 5.0, None),       # in front of a part of it
])
def test_who_hides_whom(blocker, length, want) -> None:
    away, heading, size = np.array([[20.0, 0.0], blocker]), np.zeros(2), np.array([5.0, length])
    got = share_of(away, heading, size, np.array([2.0, 2.0]), [False, True])
    rays = ray_share(away, heading, size, np.array([2.0, 2.0]), [False, True])
    assert got[0] == pytest.approx(rays[0], abs=0.02) and got[1] == 1.0
    assert got[0] == want if want is not None else 0.1 < got[0] < 0.9


def test_a_long_lorry_hides_a_car_whose_centre_is_nearer_than_its_own() -> None:
    away = np.array([[13.0, 7.4], [16.0, 3.7]])
    assert np.hypot(*away[0]) < np.hypot(*away[1])
    assert share_of(away, [0, 0], [4.5, 20.0], [1.9, 2.5], [False, True])[0] == 0.0


def test_directions_wrap_behind_the_sensor_and_two_blockers_are_not_counted_twice() -> None:
    away = np.array([[-40.0, 0.0], [-20.0, 0.5], [-10.0, 0.45]])
    got = share_of(away, np.zeros(3), np.full(3, 5.0), np.full(3, 2.0), [True] * 3)
    assert got == pytest.approx(ray_share(away, np.zeros(3), np.full(3, 5.0), np.full(3, 2.0), [True] * 3), abs=0.02)
    # two blockers cover the same left half of the target: half of it stays visible, not nothing
    away = np.array([[40.0, 0.0], [20.0, 1.0], [10.0, 1.0]])
    got = share_of(away, np.zeros(3), np.array([5.0, 0.1, 0.1]), np.full(3, 2.0), [False, True, True])
    assert 0.4 < got[0] < 0.6


def test_only_lorries_block_in_b2_and_everyone_in_b3() -> None:
    quiet = {k: replace(m, p_absent=np.zeros(5)) for k, m in MODELS.items()}
    away = [[12.0, 0.0], [30.0, 0.0], [-20.0, 0.0], [-40.0, 0.0]]          # a car hides a car ahead, a lorry a car behind
    s = scene_of(away, length=[5.0, 5.0, 15.0, 5.0], width=[2.0, 2.0, 2.6, 2.0], large=[False, False, True, False])
    assert vantage.degrade(s, B1, quiet).object_id.tolist() == [100, 101, 102, 103, 7]
    assert vantage.degrade(s, B2, quiet).object_id.tolist() == [100, 101, 102, 7]
    d = vantage.degrade(s, B3, quiet)
    assert d.object_id.tolist() == [100, 102, 7]
    assert d.extra["vantage"]["occluded"].sum(axis=1).tolist() == [0, T, 0, T, 0]


# ---- absences and identity ----------------------------------------------------------------------

@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_absences_have_the_share_of_the_distance_and_the_mean_length(factor) -> None:
    m, n, mean = MODELS["published"], 30_000, 0.8
    distance = np.repeat(np.array([[10.0], [45.0], [78.0]]), n // 3, axis=0) * np.ones((1, T))
    a = vantage.absences(distance, m, factor, mean, np.random.default_rng(5))
    for k, p in enumerate(factor * m.at(m.p_absent, np.array([10.0, 45.0, 78.0]))):
        block = a[k * n // 3:(k + 1) * n // 3]
        assert block.mean() == pytest.approx(p, rel=0.05)
        assert block[:, 0].mean() == pytest.approx(p, rel=0.15) and block[:, -1].mean() == pytest.approx(p, rel=0.15)
    begin = a[:, 1:-60] & ~a[:, :-61]                                       # episodes seen from their beginning, 6 s long at least
    i, t = np.nonzero(begin)
    length = np.argmin(np.pad(np.stack([a[i, t + 1 + k] for k in range(60)], axis=1), ((0, 0), (0, 1))), axis=1) * 0.1
    assert length.mean() == pytest.approx(mean, rel=0.05)
    assert (length <= 0.1001).mean() == pytest.approx(0.1 / mean, rel=0.1)                 # geometric, not a fixed length


def test_absences_are_independent_between_vehicles_and_go_on_while_a_vehicle_is_out_of_the_scene() -> None:
    d = np.full((4000, T), 60.0)
    a = vantage.absences(d, MODELS["published"], 1.0, 2.0, np.random.default_rng(1))
    assert a.mean(axis=0).std() < 0.02
    d[:, 50:150] = np.nan
    b = vantage.absences(d, MODELS["published"], 1.0, 2.0, np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_a_vehicle_missing_for_too_long_comes_back_as_a_new_track() -> None:
    n_max = round(vantage.ID_GAP_S / 0.1)
    valid = np.ones((3, T), bool)
    valid[0, 50:50 + n_max] = False                                        # exactly the longest gap: the track goes on
    valid[1, 50:50 + n_max + 1] = False                                    # one step more: a new track
    valid[2, 20:20 + n_max + 5] = valid[2, 100:100 + n_max + 9] = valid[2, :3] = False
    s = scene_of([[20.0, 0.0], [30.0, 0.0], [40.0, 0.0]], valid=valid)
    s.extra["interp"][1, 120] = True
    d = vantage.degrade(s, B0, MODELS)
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


@pytest.mark.parametrize("setting", vantage.SETTINGS.values(), ids=lambda q: q.name)
def test_the_reference_is_untouched_and_so_is_the_input(filmed, setting) -> None:
    _, s = filmed
    before = {k: v.copy() for k, v in arrays(s).items()}
    d = vantage.degrade(s, setting, MODELS)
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
    assert (moved.max() > 0.05) == (setting.errors is not None)


def test_without_a_limit_on_gaps_b0_is_the_scene_clipped_to_the_range(filmed) -> None:
    run, s = filmed
    got, want = arrays(vantage.degrade(s, replace(B0, id_gap_s=np.inf), MODELS)), arrays(tgsim.scene(run, 77, 2.0, clip=True))
    assert (~want["valid"]).any() and same(got, want)


def test_draws_depend_on_scene_setting_and_replicate_and_on_nothing_else(filmed) -> None:
    _, s = filmed
    a = arrays(vantage.degrade(s, B2, MODELS, 1))
    np.random.default_rng(0).random(5)
    assert same(a, arrays(vantage.degrade(s, B2, MODELS, 1)))
    for other in (vantage.degrade(s, B2, MODELS, 2), vantage.degrade(replace(s, scenario_id="mini/1/77/21"), B2, MODELS, 1),
                  vantage.degrade(s, replace(B2, name="B9"), MODELS, 1)):
        assert not np.array_equal(a["valid"], other.valid) or not np.array_equal(a["xyz"], other.xyz, equal_nan=True)


def test_errors_only_keeps_the_errors_of_the_setting(filmed) -> None:
    _, s = filmed
    full, only = vantage.degrade(s, B3, MODELS), vantage.degrade(s, vantage.errors_only(B3), MODELS)
    assert np.array_equal(only.valid.sum(), vantage.degrade(s, B0, MODELS).valid.sum()) and full.valid.sum() < only.valid.sum()
    row = {int(v): k for k, v in reversed(list(enumerate(vantage.source_id(only.object_id))))}
    for k, v in enumerate(vantage.source_id(full.object_id)):
        ok = full.valid[k] & only.valid[row[int(v)]]
        assert np.array_equal(full.xyz[k, ok], only.xyz[row[int(v)], ok])


def test_refuses_a_reference_with_missing_states() -> None:
    s = scene_of([[20.0, 0.0]])
    s.valid[-1, 40] = False
    with pytest.raises(ValueError, match="every step"):
        vantage.degrade(s, B0, MODELS)

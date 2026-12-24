"""scripts/s63_tgsim_bench.py: the rows, lane changes and measures are those of the WOMD scripts (s20, s22, s25, s45,
s46; s43, s44), run on the same scene; events are looked up in the clean scene; what must not count leaves all settings
alike; the run resumes, stops in time, never mixes versions, and reads the other sites in the final mode only."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import _mini_tgsim as mini  # noqa: E402

from womdcut import events, external, paths, sample, store, tgsim, vantage  # noqa: E402
from womdcut import lanegraph as lg  # noqa: E402
from womdcut import like_for_like as lfl  # noqa: E402


def load(name: str) -> ModuleType:
    path = _here.parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = sys.modules[path.stem] = importlib.util.module_from_spec(spec)            # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


s63, s22, s25 = load("s63_tgsim_bench.py"), load("s22_opportunity.py"), load("s25_attempts.py")
s43, s44, s45, s46 = s63.s44.s43, s63.s44, s63.s46.s45, s63.s46
INPUTS = vantage.read_inputs()
S = vantage.SETTINGS
T0 = 2.0
REF = mini.Car(77, 2, 100.0, 24.0)
CUT_IN = mini.Car(88, 1, 122.0, 25.0, changes=((9.0, 4.0, +1),))                    # ahead of the reference
FOLLOWER = mini.Car(66, 2, 20.0, 24.5)                                             # a human behind the reference ...
AHEAD_OF_IT = mini.Car(55, 3, 42.0, 25.0, changes=((12.0, 4.0, -1),))               # ... and a cut-in ahead of it
BETWEEN = mini.Car(44, 2, 114.0, 24.0)                                             # between the reference and CUT_IN
NEVER = SimpleNamespace(hit=lambda vehicles, a, b: np.zeros(len(vehicles), bool))


def cars(*more: mini.Car, seed: int = 3) -> list[mini.Car]:
    """Traffic, dense around the reference, with room for the scripted cars."""
    keep = [c for c in mini.traffic(seed, n=75) if not -120.0 < c.s0 < 330.0]
    dense = [mini.Car(2000 + 100 * lane + i, lane, s0, 24.2) for lane, places in (
        (1, (-60, -35, -10, 15, 40, 65, 90, 150, 175, 200, 225)), (2, (-65, -40, -12, 165, 190, 215, 240)),
        (3, (-60, -35, -10, 15, 70, 95, 120, 145, 170, 195, 220))) for i, s0 in enumerate(places)]
    return [*keep, *dense, *mini.merging(), REF, CUT_IN, FOLLOWER, AHEAD_OF_IT, *more]


def run_of(tmp_path: Path, *more: mini.Car) -> tgsim.Run:
    table, roads, _ = mini.site(cars(*more), tmp_path)
    return tgsim.Run.from_frame(table, roads[0])


def rows_of(views: list, marks=NEVER) -> pd.DataFrame:
    """bench_rows() of the views, numbered in their order."""
    tables = (s63.joined([v.tables[what].assign(uid=n) for n, v in enumerate(views)]) for what in s63.COLUMNS)
    return s63.bench_rows(*tables, marks)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return tgsim.scene(run_of(tmp_path_factory.mktemp("site")), 77, T0, radius=s63.SCENE_M, shard=1, rec=5)


@pytest.fixture(scope="module")
def graph(scene):
    return lg.build(scene.map)


@pytest.fixture(scope="module")
def clean(scene, graph) -> s63.View:
    return s63.see(scene, graph)


@pytest.fixture(scope="module")
def womd(scene, graph) -> s63.View:
    return s63.see(vantage.degrade(scene, S["womd"], INPUTS), graph)


@pytest.fixture
def anything_goes(monkeypatch) -> None:
    """The WOMD scripts accept the synthetic rows."""
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    monkeypatch.setattr(sample, "check_split", lambda uids: None)
    monkeypatch.setattr(sample, "keep", lambda dev: np.ones(len(dev), bool))


# ---- the same rows, lane changes and measures as the WOMD scripts ------------------------------------

def by_the_scripts(s, folder: Path) -> pd.DataFrame:
    """The rows of deviation D4 of one scene, from the tables that s20, s22 and s25 write, as s46 reads them."""
    found = {"opportunity_dev": s22.scenario_rows(s, 1.0), "events": events.scenario_events(s)[0],
             **{f"{name}_dev": rows for name, rows in s25.scenario_rows(s).items()}}
    for name, rows in found.items():
        file = folder / name / "training_20s" / "part-000.parquet"
        file.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=s25.SCHEMAS.get(name.removesuffix("_dev"))), file)
    path = str(folder / "opportunity_dev" / "training_20s" / "part-000.parquet")
    d = s45._derive(s45._part(path, s45.FULL, None).copy(), lean=False)
    h1 = d[(d["sdc_dist"] <= 60) & (d["mining"] == "neither")]                       # the rows of H1, as in s46.main
    return s46.alike(h1, *s46.companions(path, None), s46.lane_changes(path)).reset_index(drop=True)


@pytest.mark.parametrize("which", ["clean", "womd"])
def test_the_rows_are_those_of_the_womd_scripts(which, request, tmp_path, anything_goes) -> None:
    view = request.getfixturevalue(which)
    want = by_the_scripts(view.s, tmp_path)
    got = rows_of([view])
    assert len(want) > 300 and want["y"].sum() >= 1 and np.isfinite(want["touch"]).sum() >= 1
    pd.testing.assert_frame_equal(got[want.columns].drop(columns="uid"), want.drop(columns="uid"), check_dtype=False)
    assert set(got["group"]) == {0, 1, 2}                                            # one direction of travel
    c = s63.compact(got)
    assert (c["setting"] == "complete").all() and (c["draw"] == 0).all() and (want["junction"] == 0).all()
    assert (c["step"] == np.rint(want["t"] * 10)).all() and set(lfl.COVARIATES) < set(c)
    for name in set(s63.STORED) - {"step", "cut_in_ahead", "attempt_ahead"}:
        assert np.allclose(c[name].astype(float), want[name].astype(float), equal_nan=True), name


def test_views_together_give_the_rows_of_each_alone(clean, womd) -> None:
    x = rows_of([clean, womd])
    for n, view in enumerate((clean, womd)):
        alone = rows_of([view]).drop(columns=["uid", "cut_in_ahead", "attempt_ahead"])
        pd.testing.assert_frame_equal(x[x["uid"] == n].reset_index(drop=True)[alone.columns], alone)


def test_beside_is_within_15_m_in_another_lane(tmp_path) -> None:
    """The kind of follower against the lanes and places of the scene, whose road is straight along x."""
    s = tgsim.scene(run_of(tmp_path, replace(BETWEEN, s0=88.0)), 77, T0, radius=s63.SCENE_M)     # 12 m behind the reference
    x = s63.compact(rows_of([s63.see(s, lg.build(s.map))]).assign(cutter_id=lambda q: q["follower"]))
    track, ref = np.searchsorted(s.object_id, x["cutter_id"]), s.sdc_track_index       # the follower in the cutter's place
    lane, place = (v[track, x["step"]] - v[ref, x["step"]] for v in (s.extra["lane"].astype(int), s.xyz[..., 0]))
    close, own = np.abs(place) <= 15.0, lane == 0
    assert (x["group"] == np.select([track == ref, close & ~own], [0, 1], 2)).all()
    assert (close & own & (track != ref)).sum() > 10 and set(x["group"]) == {0, 1, 2}
    assert np.allclose(x["lon"], place, atol=0.3)                                    # to the left; a label is the nearest lane
    assert (np.abs(x["lat"] - lane * mini.WIDTH) < 0.5 * mini.WIDTH + 0.3).all() and {-1, 1} <= set(np.sign(x["lat"]))


def test_the_scripted_cut_ins_are_found_ahead_of_the_right_followers(clean) -> None:
    x = rows_of([clean])
    done, tried = (x[m].set_index("cutter") for m in (x["y"] == 1, np.isfinite(x["touch"])))
    assert done.loc[88, "follower"] == 77 and done.loc[55, "follower"] == 66
    for car in (CUT_IN, AHEAD_OF_IT):
        crossing = done.loc[car.vehicle, "t_x"]
        assert crossing == pytest.approx(car.crossing() - T0, abs=0.3) and tried.loc[car.vehicle, "t_touch"] < crossing
    for of, flag in ((done, "cut_in_ahead"), (tried, "attempt_ahead")):
        assert (of[flag] == (of["sdc"] == 1)).all()                                  # `complete` agrees with itself


def test_the_events_and_measures_of_the_responses_are_those_of_s43_and_s44(
        clean, tmp_path, monkeypatch, anything_goes) -> None:
    rows, _ = events.scenario_events(clean.s)
    (tmp_path / "events" / "training_20s").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "events" / "training_20s" / "part-000.parquet")
    monkeypatch.setattr(events, "default_root", lambda: tmp_path)
    ev = s43.load()
    ev = ev[~ev["is_sdc"]].sort_values("t_x")
    mine = s63.response_events(clean).sort_values("t_x")
    assert len(ev) >= 2 and mine["cutter"].tolist() == ev["object_id"].tolist()
    assert mine["t_on"].tolist() == ev["t_on"].tolist() and mine["t_x"].tolist() == ev["t_x"].tolist()
    monkeypatch.setattr(store, "read_index", lambda split: None)
    monkeypatch.setattr(store, "load_scenario", lambda uid, index, with_map: clean.s)
    want = s44.measure(ev).set_index("object_id")
    got = s63.responses(clean, mine, clean).set_index("cutter")
    distance = {r["object_id"]: r["sdc_dist_lag_x"] for r in rows}
    assert got["found"].all() and got["sdc"].sum() >= 1 and got.loc[88, "distance"] == 0
    assert set(got.index) == {v for v in want.index if distance[v] <= tgsim.RECORD_M} and len(got) >= 2
    for v in got.index:
        for m in s63.MEASURES:
            for of in ("clean", "seen", "own"):                                      # the same track, the same times
                assert got.loc[v, f"{of}_{m}"] == pytest.approx(want.loc[v, m], nan_ok=True, abs=1e-12)
        assert got.loc[v, "distance"] == pytest.approx(distance[v], abs=1e-9)
    assert np.isfinite(got["clean_response"]).any() and np.isfinite(got["clean_f_min_after"]).any()


def test_which_lane_changes_count_for_the_responses() -> None:
    ev = {"junction": False, "t_on_censored": False, "lag_track": 3, "lag_id_on": 9, "lag_id": 9, "lag_gap_path_on": 40.0,
          "track_index": 1, "object_id": 5, "side": "left", "t_on": 4.0, "t_x": 6.0, "lag_v_rear_on": 20.0,
          "lag_v_rear_x": 20.0, "lag_closing_on": 0.0}

    def n(marks=None, **what) -> int:
        view = SimpleNamespace(changes=[{**ev, **what}], s=SimpleNamespace(sdc_track_index=2))
        return len(s63.response_events(view, marks))

    assert n() == 1
    for what in ({"lag_gap_path_on": 40.1}, {"lag_gap_path_on": 0.0}, {"track_index": 2}, {"junction": True},
                 {"t_on_censored": True}, {"lag_id_on": 8}, {"lag_track": -1}, {"lag_closing_on": np.nan}):
        assert n(**what) == 0, what
    asked = []
    marks = SimpleNamespace(hit=lambda who, a, b: asked.append((*who, *a, *b)) or np.zeros(len(who), bool))
    assert n(marks) == 1 and asked == [(5, 2.0, 9.0), (9, 2.0, 9.0)]       # from t_on - (t_x - t_on) to 3 s after t_x


def test_a_lane_change_with_a_marked_row_has_no_response(scene, clean, monkeypatch) -> None:
    monkeypatch.setattr(s63, "VIEWS", (("complete", 0), ("womd", 0)))
    monkeypatch.setattr(s63, "MEASURED", 1)
    ev = s63.response_events(clean)
    interp = scene.extra["interp"].copy()
    interp[scene.object_id == 88, int(10 * ev.set_index("cutter").loc[88, "t_x"])] = True
    got = s63.scene_work(replace(scene, extra={**scene.extra, "interp": interp}), INPUTS)["responses"]
    assert set(s63.responses(clean, ev, clean)["cutter"]) - set(got["cutter"]) == {88} and len(got)


def test_a_follower_with_a_new_number_is_measured_after_the_crossing_and_another_one_is_not_found(clean, graph) -> None:
    ev = s63.response_events(clean)
    ev = ev[ev["cutter"] == 55].reset_index(drop=True)
    s, f, u = clean.s, int(ev["follower_track"].iloc[0]), int(round(5 * (ev["t_on"].iloc[0] + ev["t_x"].iloc[0])))
    valid = s.valid.copy()
    valid[f, u - 4:u + 4] = False                                                    # between the onset and the crossing
    seen = s63.see(vantage.degrade(replace(s, valid=valid), S["range"], INPUTS), graph)
    r = s63.responses(clean, ev, seen).iloc[0]
    assert np.isnan(r["seen_response"]) and r["seen_f_min_after"] == pytest.approx(r["clean_f_min_after"], abs=0.02)
    r = s63.responses(clean, ev.assign(follower=2000), clean).iloc[0]                # the view has 66 behind the cutter
    assert not r["found"] and np.isnan(r["own_response"])


def test_a_planted_acceleration_of_the_follower_is_the_error_of_its_response(clean, graph) -> None:
    ev = s63.response_events(clean)
    ev = ev[ev["cutter"] == 55].reset_index(drop=True)
    assert ev["follower"].tolist() == [66]
    s, f = clean.s, int(ev["follower_track"].iloc[0])
    ahead = 0.5 * 0.3 * np.clip(s.timestamps - ev["t_on"].iloc[0], 0, None) ** 2
    xyz = s.xyz.copy()
    xyz[f, :, 0] += ahead * np.cos(s.heading[f])
    xyz[f, :, 1] += ahead * np.sin(s.heading[f])
    r = s63.responses(clean, ev, s63.see(replace(s, xyz=xyz), graph)).iloc[0]
    for of in ("seen", "own"):
        assert r[f"{of}_response"] - r["clean_response"] == pytest.approx(0.3, abs=0.04)
        assert r[f"{of}_f_min_after"] - r["clean_f_min_after"] == pytest.approx(0.3, abs=0.05)
    lost = s63.responses(clean, ev, s63.see(without(s, 66), graph)).iloc[0]
    assert not lost["found"] and np.isfinite(lost["clean_response"])
    assert np.isnan(lost["seen_response"]) and np.isnan(lost["own_response"])


def test_a_follower_is_found_under_its_later_number() -> None:
    step = vantage.ID_STEP
    s = SimpleNamespace(timestamps=np.arange(5) * 0.1, object_id=np.array([7, 9, 7 + step]),
                        valid=np.array([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 1, 1]], bool))
    assert [s63.track_at(s, 7, t) for t in (0.0, 0.12, 0.2, 0.31, 0.4)] == [0, 0, -1, 2, 2]
    assert s63.track_at(s, 8, 0.0) == -1


# ---- the truth ------------------------------------------------------------------------------------

def test_events_are_looked_up_by_vehicle_side_and_time() -> None:
    rng = np.random.default_rng(0)
    d, among = (pd.DataFrame({"cutter": rng.integers(0, 6, n), "side": rng.choice(["left", "right"], n),
                              "t_x": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 20, n))}) for n in (60, 40))
    d = d.dropna()
    got = s63.same_change(d, among, "t_x")
    for i, r in zip(got, d.itertuples(), strict=True):
        apart = [(abs(q.t_x - r.t_x), q.Index) for q in among.dropna().itertuples()
                 if (q.cutter, q.side) == (r.cutter, r.side) and abs(q.t_x - r.t_x) <= s63.MATCH_S]
        assert i == (min(apart)[1] if apart else -1)
    assert 10 < (got >= 0).sum() < len(got) - 10 and set(s63.same_change(d, among[:0], "t_x")) == {-1}


def without(s, vehicle: int):
    return replace(s, valid=np.where((s.object_id == vehicle)[:, None], False, s.valid))


def test_a_hidden_follower_hands_its_cut_in_to_the_reference_and_the_truth_knows(tmp_path) -> None:
    s = tgsim.scene(run_of(tmp_path, BETWEEN), 77, T0, radius=s63.SCENE_M)
    g = lg.build(s.map)
    whole, hidden, no_cutter = (s63.see(q, g) for q in (s, without(s, 44), without(s, 88)))
    for views, sdc, truth in (((whole, hidden), [0, 1], [False, False]),
                              ((no_cutter, hidden), [1], [True])):                   # `complete` lacks it: as its row
        x = rows_of(list(views))
        for event, flag in ((x["y"] == 1, "cut_in_ahead"), (np.isfinite(x["touch"]), "attempt_ahead")):
            q = x[event & (x["cutter"] == 88)].sort_values("uid")
            assert q["sdc"].tolist() == sdc and q[flag].tolist() == truth


def test_a_scene_in_all_settings(scene, monkeypatch) -> None:
    views = (("complete", 0), ("range", 0), ("womd", 0), ("womd", 1), ("published", 0))
    monkeypatch.setattr(s63, "VIEWS", views)
    r = s63.scene_work(scene, INPUTS)
    x, e = r["rows"], r["responses"]
    n = x.groupby(["setting", "draw"]).size()
    assert set(n.index) == set(views) and n["complete", 0] >= n["range", 0] > n["womd", 0] > 200
    assert n["womd", 0] != n["womd", 1]
    assert set(x.columns) == {*s63.STORED, "setting", "draw"} and x.loc[x["setting"] == "complete", "y"].sum() >= 2
    assert len(e) >= 2 and np.isfinite(e["clean_response"]).any()
    assert (e.loc[e["sdc"], "seen_response"] == e.loc[e["sdc"], "clean_response"]).all()     # its own track is exact


@pytest.mark.filterwarnings("ignore:All-NaN slice")
def test_scenes_without_a_lane_change_or_without_a_row(tmp_path) -> None:
    steady = [mini.Car(c.vehicle, c.lane, c.s0, 24.2) for c in cars() if not c.changes]
    table, roads, _ = mini.site(steady, tmp_path)
    s = tgsim.scene(tgsim.Run.from_frame(table, roads[0]), 77, T0, radius=s63.SCENE_M)
    r = s63.scene_work(s, INPUTS)
    x = r["rows"]
    assert len(x) > 1000 and x.loc[x["setting"] == "complete", "y"].sum() == 0 and r["responses"].empty
    r = s63.scene_work(replace(s, valid=s.valid & (s.object_id == 77)[:, None]), INPUTS)
    assert r["rows"].empty and r["responses"].empty and s63.joined([r["rows"].assign(uid=k) for k in (3, 4)]).empty


# ---- what must not count --------------------------------------------------------------------------

def test_marks_are_those_of_touched(tmp_path) -> None:
    r = run_of(tmp_path)
    rng = np.random.default_rng(0)
    for c in tgsim.MASKS:
        r.rows[c][:] = rng.random(r.rows[c].size) < 0.004
    r.rows["automated"][r.rows["vehicle"] == 55] = True
    s = tgsim.scene(r, 77, T0)
    marks = s63.Marks(s)
    ids = s.object_id[rng.integers(0, s.n_tracks, 300)]
    a = np.round(rng.uniform(0, 17, 300), 2)
    b = a + rng.uniform(0, 2.5, 300)
    want = [bool(v == 55 or any(tgsim.touched(r, [v], T0 + x, T0 + y).values()))
            for v, x, y in zip(ids, a, b, strict=True)]
    assert marks.hit(ids, a, b).tolist() == want and 30 < sum(want) < 270
    assert not marks.hit(s.object_id[s.object_id != 55], -5.0, -3.0).any()           # nothing outside the scene


def test_marked_and_automated_vehicles_leave_the_rows_with_and_without_a_cut_in_alike(tmp_path) -> None:
    def rows(r: tgsim.Run) -> pd.DataFrame:
        s = tgsim.scene(r, 77, T0, radius=s63.SCENE_M)
        return rows_of([s63.see(s, lg.build(s.map))], s63.Marks(s))

    def of(x: pd.DataFrame, vehicle: int) -> pd.Series:
        return (x["cutter"] == vehicle) | (x["follower"] == vehicle)

    before, key = rows(run_of(tmp_path)), ["t", "cutter", "follower", "side"]
    there = before.loc[of(before, 88), "t"]
    for step, first, last, cut_ins in ((100, 2.0, 9.0, 1), (60, 0.0, 5.0, 0)):       # 8 s and 4 s into the scene
        r = run_of(tmp_path)
        r.rows["interp"][(r.rows["vehicle"] == 88) & (r.rows["step"] == step)] = True
        gone = before.merge(rows(r)[key], on=key, how="left", indicator=True).query("_merge == 'left_only'")
        assert set(gone["t"]) == set(there[there.between(first, last)]) and of(gone, 88).all()
        assert gone["y"].sum() == cut_ins and (gone["y"] == 0).any()
    assert {4.5, 5.0, 5.5} <= set(there)
    human, automated = (rows(run_of(tmp_path, replace(BETWEEN, lane=1, s0=110.0, automated=a))) for a in (False, True))
    assert of(human, 44).sum() > 20 and len(automated) == len(human) - of(human, 44).sum()
    assert not of(automated, 44).any()


def test_hiding_a_follower_that_must_not_count_does_not_hand_its_rows_on(tmp_path) -> None:
    s = tgsim.scene(run_of(tmp_path, replace(BETWEEN, automated=True)), 77, T0, radius=s63.SCENE_M)
    g, marks, key = lg.build(s.map), s63.Marks(s), ["cutter", "side", "t"]
    views = [s63.see(s, g), s63.see(without(s, 44), g)]
    everything = rows_of(views)
    left_out = everything.loc[(everything["uid"] == 0) & (everything["follower"] == 44), key]
    assert len(left_out) > 10 and 88 in set(left_out["cutter"])
    kept, handed_on = (x[x["uid"] == 1].merge(left_out, on=key) for x in (rows_of(views, marks), everything))
    assert kept.empty and (handed_on["sdc"] == 1).any() and handed_on["y"].sum() == 1


# ---- the run ---------------------------------------------------------------------------------------

@pytest.fixture
def world(tmp_path, monkeypatch) -> Path:
    """Two synthetic sites, the first as the development site, with results and tables in a temporary place, workers in
    this process and one draw."""
    sites = {}
    for name, seed in (("mini", 3), ("other", 4)):
        sites[name] = replace(mini.SPEC, site=name)
        table, roads, _ = mini.site(cars(seed=seed), tmp_path, sites[name])
        tgsim.write_tables(name, table, roads, tmp_path / "parquet")
    results = tmp_path / "results"
    for name in ("confirm/confirmatory.json", "confirm/cutin_checks.D4.json", "dev/cutin_checks.json"):
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(paths.RESULTS / name, results / name)
    monkeypatch.setattr(tgsim, "TABLES", tmp_path / "parquet")
    monkeypatch.setattr(tgsim, "SITES", sites)
    monkeypatch.setattr(tgsim, "DEV_SITE", "mini")
    monkeypatch.setattr(paths, "FAST", tmp_path / "fast")
    monkeypatch.setattr(paths, "RESULTS", results)
    monkeypatch.setattr(external, "require", lambda files: None)
    monkeypatch.delenv("WOMD_EXTERNAL", raising=False)

    class Pool:
        def __init__(self, workers: int) -> None:
            self.imap_unordered = lambda f, tasks, chunksize: (f(t) for t in reversed(tasks))

        def __enter__(self):
            return self

        def __exit__(self, *error) -> None:
            pass

    monkeypatch.setattr(s63.mp, "get_context", lambda kind: SimpleNamespace(Pool=Pool))
    monkeypatch.setattr(s63.ingest, "lower_priority", lambda: None)
    monkeypatch.setattr(s63, "CHUNK", 2)
    monkeypatch.setattr(s63, "MAX_CARS", 3)
    monkeypatch.setattr(s63, "DRAWS", dict.fromkeys(S, 1))
    monkeypatch.setattr(s63, "VIEWS", tuple((name, 0) for name in S))

    tgsim.load_run.cache_clear()
    yield tmp_path
    tgsim.load_run.cache_clear()


@pytest.fixture
def no_work(monkeypatch) -> None:
    """The scenes are built but not analysed."""
    monkeypatch.setattr(s63, "scene_work", lambda s, inputs: {q: pd.DataFrame({"setting": ["x"]}) for q in ("rows", "responses")})


def test_the_table_of_scenes_holds_the_windows_as_drawn(world, no_work) -> None:
    w = s63.draw_windows(["mini"])[1]
    w = w.assign(weight=np.linspace(0.2, 0.9, len(w)), random=np.arange(len(w)) % 2 == 0)
    assert s63.work((world, "a", w, math.inf))["status"] == "done"
    t, r = pd.read_parquet(world / "scenes-a.parquet"), tgsim.load_run("mini", 1)
    assert all(t[c].tolist() == w[c].tolist() for c in ("site", "run", "vehicle", "weight", "random")) and len(t) >= 3
    for q in t.itertuples():
        near, wide = (tgsim.scene(r, q.vehicle, q.t0, **what).n_tracks for what in ({}, {"radius": s63.SCENE_M}))
        assert q.vehicles == wide > near and q.cover_ahead != q.cover_behind
        assert (q.cover_ahead, q.cover_behind) == tgsim.cover(r, q.vehicle, q.t0)


def test_the_run_hands_the_right_estimates_and_draws_to_the_statements(world, no_work, monkeypatch) -> None:
    got = []
    monkeypatch.setattr(s63.bench_results, "read_out", lambda *a: got.extend(a) or {})
    monkeypatch.setattr(s63.bench_results, "headlines", lambda result: {})
    monkeypatch.setattr(s63, "DRAWS", {**s63.DRAWS, "womd": 3})
    assert s63.main([]) == 0
    confirmed, share, womd, draws, site = got[3:]
    results, dev = paths.RESULTS, json.loads((paths.RESULTS / "dev/cutin_checks.json").read_text())["post_hoc_h1_like_for_like"]
    assert confirmed == s63.confirmed(*(results / "confirm" / q for q in ("confirmatory.json", "cutin_checks.D4.json")))
    assert womd == {what: dev[what]["outside_junctions"] for what in ("records", "by_place")} and site == "mini"
    human = json.loads(vantage.CALIBRATION.read_text())["human_followers_in_womd"]
    assert share == human["share_by_distance"] and draws == s63.DRAWS and draws["womd"] == 3


def test_the_run_stops_in_time_resumes_and_writes_its_result(world, monkeypatch, capsys) -> None:
    out_file = world / "results" / "external" / "dev" / "tgsim_bench.json"
    monkeypatch.setattr(s63, "JOB_S", -1.0)
    assert s63.main([]) == 1 and not out_file.exists() and "chunks left: start again" in capsys.readouterr().out
    monkeypatch.setattr(s63, "JOB_S", 600.0)
    assert s63.main([]) == 0
    first = json.loads(out_file.read_text())
    main = first["main"]
    assert main["sites"] == ["mini"] and main["cars"] == 3 and main["windows"] >= 3 and "other_sets" not in first
    assert [(r["site"], r["used"]) for r in first["runs"]] == [("mini", True)] and set(main["odds_ratios"]) == set(S)
    assert set(main["records"]) == set(main["by_place"]) == {"womd_development", *S}
    assert main["records"]["womd_development"]["rows"]["sdc"]["near"] > 0 and main["counts"]["complete"]["rows"]["sdc"] > 0
    n = {name: sum(q["rows"].values()) for name, q in main["counts"].items()}
    assert n["complete"] >= n["range"] > n["womd"] > 0 and not any(q["rows"]["human_other_direction"] for q in main["counts"].values())
    n = -(-main["windows"] // 2)
    assert first["provenance"]["external"] == "dev"
    assert len(first["provenance"]["sha256_of_the_tables_by_chunk"]) == n
    folder = world / "fast" / first["run"]["tables"]
    assert str(world) not in json.dumps(first) and len(list(folder.glob("*.parquet"))) == 3 * n
    assert not list(folder.glob("*.tmp"))
    # one table damaged: only its chunk is computed again, with the same result
    capsys.readouterr()
    damaged = folder / "rows-mini-1-001.parquet"
    damaged.write_bytes(damaged.read_bytes()[:-1])
    assert s63.stored(folder, "mini-1-001") is None and s63.stored(folder, "mini-1-000")["scenes"] == 2
    assert s63.main([]) == 0
    out = capsys.readouterr().out
    assert "mini-1-001: " in out and "mini-1-000: " not in out
    assert json.dumps(json.loads(out_file.read_text())["main"]) == json.dumps(main)


def test_the_final_run_reads_all_sites_and_writes_once(world, monkeypatch) -> None:
    with pytest.raises(PermissionError, match="final run only"):
        s63.draw_windows(["mini", "other"])
    monkeypatch.setenv("WOMD_EXTERNAL", "final")
    monkeypatch.setattr(external, "check_frozen", lambda: None)
    assert s63.main([]) == 0
    r = json.loads((world / "results" / "external" / "tgsim_bench.json").read_text())
    assert r["main"]["sites"] == ["other"] and r["provenance"]["external"] == "final"
    n = {name: q["windows"] for name, q in r["other_sets"].items()}
    assert list(n) == ["all_sites", "mini", "other"] and n["all_sites"] == n["mini"] + n["other"]
    assert n["other"] == r["main"]["windows"] and not (world / "results" / "external" / "dev").exists()
    with pytest.raises(FileExistsError, match="written once"):
        s63.main([])


def test_the_estimates_of_womd_that_the_statements_are_about() -> None:
    q = s63.confirmed(*(paths.RESULTS / "confirm" / name for name in ("confirmatory.json", "cutin_checks.D4.json")))
    assert {name: round(math.exp(q[name]["estimate"]), 3) for name in ("registered", "main")} == {"registered": 1.755, "main": 1.325}
    assert {name: round(q[name]["se"], 3) for name in ("registered", "main")} == {"registered": 0.071, "main": 0.124}
    assert {name: round(q[name]["estimate"], 3) for name in ("H2", "H3")} == {"H2": -0.106, "H3": -0.090} and set(q) == {"registered", "main", "H2", "H3"}


def test_the_numbers_of_the_plan() -> None:
    assert (s63.SEED, s63.MAX_CARS, s63.SCENE_M, s63.MATCH_S) == (20261221, 2500, 150.0, 2.0)
    assert s63.DRAWS == {"complete": 1, "range": 1, "womd": 5, "published": 5}


def test_windows_chunks_and_key(world, monkeypatch) -> None:
    monkeypatch.setattr(s63, "MAX_CARS", 25)
    runs, w = s63.draw_windows(["mini"])
    assert runs[0]["used"] and runs[0]["spread_m"] < 0.1 and w["vehicle"].nunique() == 25 == w["random"].sum()
    assert w["number"].tolist() == list(range(len(w))) and tgsim.load_run.cache_info().currsize == 0
    names, parts = zip(*s63.chunks(w), strict=True)
    assert {len(p) for p in parts[:-1]} == {2} and pd.concat(parts)["step0"].is_monotonic_increasing
    assert len(set(names)) == len(parts) == -(-len(w) // 2)
    files = [tgsim.table_path("mini")]
    key = s63.run_key(files, w)
    assert key == s63.run_key(files, w) and key != s63.run_key(files, w[:-1])
    for block, name in (("heights", "heights_m"), ("womd_losses", "mean_distance_m")):
        c = json.loads(vantage.CALIBRATION.read_text())
        c[block][name][0] = 1.0
        (world / "c.json").write_text(json.dumps(c))
        with monkeypatch.context() as m:
            m.setattr(vantage, "CALIBRATION", world / "c.json")
            assert s63.run_key(files, w) != key, block
    files[0].write_bytes(files[0].read_bytes() + b" ")
    assert key != s63.run_key(files, w)
    monkeypatch.setattr(tgsim, "SPREAD_MAX", 0.0)
    with pytest.raises(ValueError, match="No objects"):                              # no run is used, no window drawn
        s63.draw_windows(["mini"])


def test_the_code_in_the_key(tmp_path) -> None:
    def key(text: str, *names: str) -> str:
        (tmp_path / "m.py").write_text(text)
        return s63.code_of(tmp_path / "m.py", names)

    text = '"""A."""\nA, B = 1, 2\nC: int = A\n\ndef f(x):\n    """B."""\n    return g(x)\n\ndef g(x):\n    return x + C\n\ndef h():\n    return B\n'
    for names in ((), ("f",)):
        one = key(text, *names)
        assert one == key(text.replace('"""B."""', "# words").replace('"""A."""', '"""C."""'), *names)
        assert one != key(text.replace("x + C", "x - C"), *names) and one != key(text.replace("1, 2", "3, 2"), *names)
        assert (one == key(text.replace("return B", "return 0"), *names)) == bool(names)     # h is not used by f
    with pytest.raises(KeyError):
        key(text, "unknown")


def test_the_key_covers_everything_the_scenes_use() -> None:
    """Every module that the work on a scene imports or loads as a script, directly or not, is hashed, apart from those
    without influence on it; where only some definitions of a module are, they are all that is used of it."""
    root = _here.parent

    def used(path: Path) -> set[str]:
        text, names = path.read_text(), set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module == "womdcut":
                names |= {f"womdcut/{a.name}.py" for a in node.names}
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("womdcut."):
                names.add(node.module.replace(".", "/") + ".py")
        return names | {f"scripts/{q}.py" for q in re.findall(r'"(s\d\d_\w+?)(?:\.py)?"', text)}

    seen: set[str] = set()
    todo = {"scripts/s63_tgsim_bench.py"}
    while todo:
        path = todo.pop()
        seen.add(path)
        todo |= {q for q in used(root / path) if (root / q).exists()} - seen
    harmless = {f"womdcut/{q}.py" for q in (
        "paths", "ingest", "download", "tfrecord", "events", "store", "splits", "proto_io", "sample", "manifest",
        "external", "bench_results", "like_for_like", "clogit", "window_design")} | {
        "scripts/s43_dev_interactions.py", "scripts/s53_attempt_tables.py"}
    harmless |= {"scripts/s54_lane_match.py", *(f"womdcut/{q}.py" for q in ("beside", "drives", "kerb", "lane_match", "segments"))}    # s46 runs s54 for deviation D5 alone
    assert seen - harmless == set(s63.CODE), sorted((seen - harmless) ^ set(s63.CODE))

    q = [q for q in ast.walk(ast.parse((root / "scripts/s63_tgsim_bench.py").read_text())) if isinstance(q, ast.Attribute)]
    for name, file in (("rl", "womdcut/record_loss.py"), ("s44", "scripts/s44_dev_response_dynamics.py"),
                       ("s46", "scripts/s46_dev_cutin_checks.py"), ("s46.s45", "scripts/s45_dev_cutin_hazard.py")):
        assert {a.attr for a in q if ast.unparse(a.value) == name} - {"s45"} <= set(s63.CODE[file])

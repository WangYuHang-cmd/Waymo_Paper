"""scripts/s63_tgsim_bench.py: the rows, sums, events and measures are those of the WOMD scripts it stands for (s22, s45, s46, s43,
s44, compared directly); planted effects come back; blocks are drawn as a whole; the run resumes and never mixes versions."""
from __future__ import annotations

import importlib.util
import json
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
from womdcut import kinematics as km  # noqa: E402
from womdcut import lanegraph as lg  # noqa: E402


def load(name: str) -> ModuleType:
    path = _here.parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = sys.modules[path.stem] = importlib.util.module_from_spec(spec)            # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


s63, s22 = load("s63_tgsim_bench.py"), load("s22_opportunity.py")
s43, s44, s45, s46 = s63.s44.s43, s63.s44, s63.s45, s63.s46
MODELS = vantage.read_models()
T0 = 2.0
REF = mini.Car(77, 2, 100.0, 24.0)
CUT_IN = mini.Car(88, 1, 122.0, 25.0, changes=((9.0, 4.0, +1),))                    # ahead of the reference
FOLLOWER = mini.Car(66, 2, 20.0, 24.5)                                             # a human follower behind the reference ...
AHEAD_OF_IT = mini.Car(55, 3, 42.0, 25.0, changes=((12.0, 4.0, -1),))               # ... and a cut-in ahead of it


def cars(*more: mini.Car) -> list[mini.Car]:
    """Traffic, dense around the reference, with room for the scripted cars."""
    keep = [c for c in mini.traffic(3, n=75) if not -120.0 < c.s0 < 330.0]
    dense = [mini.Car(2000 + 100 * lane + i, lane, s0, 24.2) for lane, places in (
        (1, (-60, -35, -10, 15, 40, 65, 90, 150, 175, 200, 225)), (2, (-65, -40, -12, 165, 190, 215, 240)),
        (3, (-60, -35, -10, 15, 70, 95, 120, 145, 170, 195, 220))) for i, s0 in enumerate(places)]
    return [*keep, *dense, *mini.merging(), REF, CUT_IN, FOLLOWER, AHEAD_OF_IT, *more]


def run_of(tmp_path: Path, *more: mini.Car) -> tgsim.Run:
    table, roads, _ = mini.site(cars(*more), tmp_path)
    return tgsim.Run.from_frame(table, roads[0])


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tgsim.Run:
    return run_of(tmp_path_factory.mktemp("site"))


@pytest.fixture(scope="module")
def scene(run):
    return tgsim.scene(run, 77, T0, shard=1, rec=5)


@pytest.fixture(scope="module")
def clean(scene) -> s63.View:
    return s63.see(vantage.degrade(scene, vantage.SETTINGS["B0"], MODELS), lg.build(scene.map))


@pytest.fixture
def anything_goes(monkeypatch) -> None:
    """The WOMD scripts accept the synthetic rows."""
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    monkeypatch.setattr(sample, "check_split", lambda uids: None)
    monkeypatch.setattr(sample, "keep", lambda dev: np.ones(len(dev), bool))


# ---- the same rows, sums, events and measures as the WOMD scripts ---------------------------------

@pytest.mark.parametrize("setting", ["B0", "B2"])
def test_rows_are_those_of_s22_and_h1_rows_those_of_s45(scene, setting, tmp_path, anything_goes) -> None:
    d = vantage.degrade(scene, vantage.SETTINGS[setting], MODELS)
    view = s63.see(d, lg.build(scene.map))
    want = s22.scenario_rows(d, 1.0)
    got = [r | {"uid": int(d.uid), "shard": 1, "dev": False} for r in view.rows]
    assert len(want) > 500 and pd.DataFrame(got)[list(want[0])].equals(pd.DataFrame(want))
    pq.write_table(pa.Table.from_pylist(want), tmp_path / "part-000.parquet")
    h1 = s45._derive(s45._part(str(tmp_path / "part-000.parquet"), s45.LEAN, None).copy(), lean=True)
    h1 = h1[(h1["sdc_dist"] <= 60) & (h1["mining"] == "neither")].reset_index(drop=True)
    never = SimpleNamespace(hit=lambda vehicles, a, b: np.zeros(len(vehicles), bool))
    mine = s63.h1_rows(view, never)
    assert len(h1) > 300 and h1["y"].sum() >= 1 and h1["sdc"].sum() > 10
    columns = [c for c in h1.columns if c != "dev"]
    pd.testing.assert_frame_equal(mine[columns], h1[columns], check_dtype=False)
    assert set(mine["db"]) == {0, 1, 2, 3} and (mine["cutter"] < vantage.ID_STEP).all()


def test_the_scripted_cut_ins_are_found_ahead_of_the_right_followers(scene, clean) -> None:
    rows = s63.h1_rows(clean, s63.Marks(scene))
    c = s63.cut_ins(clean, rows).set_index("cutter")
    assert c.loc[88, "sdc"] == 1 and c.loc[55, "sdc"] == 0
    assert c.loc[88, "t_x"] == pytest.approx(CUT_IN.crossing() - T0, abs=0.3)
    assert rows.loc[(rows["cutter"] == 55) & (rows["y"] == 1), "follower"].tolist() == [66]


def rows_of(n_scenes: int, rng: np.random.Generator, rate: float = 0.04, ref_factor: float = 1.0) -> pd.DataFrame:
    """Opportunity rows of many scenes with the same odds of a cut-in everywhere in a stratum (ref_factor 1)."""
    n = 330
    d = pd.DataFrame({"uid": np.repeat(np.arange(n_scenes), n), "sdc": np.tile(np.arange(n) < 60, n_scenes).astype(int),
                      "lag_gap": rng.uniform(0.1, 55, n * n_scenes), "v_c": rng.uniform(5, 30, n * n_scenes),
                      "sdc_dist": rng.uniform(0, 60, n * n_scenes), "weight": 1.0})
    p = rate * np.repeat(rng.uniform(0.5, 1.5, n_scenes), n) * np.where(d["sdc"] == 1, ref_factor, 1.0)
    return d.assign(y=(rng.random(len(d)) < p).astype(int), db=np.digitize(d["sdc_dist"], s46.DIST_BANDS))


def table_of(views: dict[str, pd.DataFrame], per_block: int = 5, replicate: int = 0) -> pd.DataFrame:
    """The `sums` table of settings whose rows are given."""
    out = []
    for setting, d in views.items():
        for uid, g in d.groupby("uid"):
            out.append({"setting": setting, "replicate": replicate, **s63.sums(g), "uid": uid, "site": "a", "run": 1,
                        "t0": 60.0 * (uid // per_block) + uid % per_block, "seconds": 0.0})
    return pd.DataFrame(out)


def test_a_scene_in_every_setting_and_with_further_draws(scene, monkeypatch) -> None:
    monkeypatch.setattr(s63, "PROFILE", ((30.0, 0.25), (60.0, 0.6), (np.inf, 1.0)))
    t = pd.DataFrame(s63.scene_work(scene, MODELS, 2)["sums"]).set_index(["setting", "replicate"])
    assert set(t.index) == {("B0", 0), ("B4", 0), *((name, r) for name in s63.SEEN for r in range(3))}
    cuts, rows = ([f"{what}_{kind}_{b}" for kind in s63.KINDS for b in range(4)] for what in ("cuts", "rows"))
    assert t.loc[("B0", 0), cuts].sum() >= 2
    assert np.allclose(t.loc[("B4", 0), cuts].astype(float), t.loc[("B0", 0), cuts].astype(float) * np.tile([0.75, 0.75, 0.4, 0.4], 2))
    assert (t.loc[("B4", 0), rows] == t.loc[("B0", 0), rows]).all()
    for name in ("B2", "B3"):                                                              # every replicate is another draw ...
        assert t.loc[name, [f"steps_absent_{b}" for b in range(5)]].duplicated().sum() == 0
    alone = pd.DataFrame(s63.scene_work(scene, MODELS, 0)["sums"]).set_index(["setting", "replicate"])
    assert t.loc[alone.index].drop(columns="seconds").equals(alone.drop(columns="seconds"))      # ... and the first one stays the same


def test_scene_sums_give_the_odds_ratio_of_s46_and_counts() -> None:
    d = rows_of(40, np.random.default_rng(1))
    t = table_of({"B0": d})
    assert t["num"].sum() / t["den"].sum() == pytest.approx(np.exp(s46.mantel_haenszel(d, 20)["log_odds_ratio"]), rel=1e-12)
    want = s46.mantel_haenszel(d, 20, keys=("db",))["log_odds_ratio"]
    assert t["num_d"].sum() / t["den_d"].sum() == pytest.approx(np.exp(want), rel=1e-12)
    for k, kind in enumerate(s63.KINDS):
        for b in range(4):
            x = d[(d["sdc"] == k) & (d["db"] == b)]
            assert t[f"rows_{kind}_{b}"].sum() == len(x) and t[f"cuts_{kind}_{b}"].sum() == x["y"].sum()
    empty = s63.sums(d.iloc[:0])
    assert empty["num"] == empty["den"] == 0.0 and empty.keys() == s63.sums(d).keys()


def test_events_and_measures_of_the_responses_are_those_of_s43_and_s44(scene, clean, tmp_path, monkeypatch, anything_goes) -> None:
    rows, _ = events.scenario_events(clean.s)
    (tmp_path / "events" / "training_20s").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "events" / "training_20s" / "part-000.parquet")
    monkeypatch.setattr(events, "default_root", lambda: tmp_path)
    ev = s43.load()
    ev = ev[~ev["is_sdc"] & ~ev["lag_is_sdc"]]
    never = SimpleNamespace(hit=lambda vehicles, a, b: np.zeros(len(vehicles), bool))
    mine = s63.response_events(clean, never)
    assert len(ev) >= 1 and {(e["object_id"], round(e["t_x"], 6)) for e in mine} == set(zip(ev["object_id"], ev["t_x"].round(6), strict=True))
    monkeypatch.setattr(store, "read_index", lambda split: None)
    monkeypatch.setattr(store, "load_scenario", lambda uid, index, with_map: clean.s)
    want = s44.measure(ev).set_index("object_id")
    got = pd.DataFrame(s63.responses(clean, mine, "B1", clean.s, clean.k)).assign(object_id=[e["object_id"] for e in mine]).set_index("object_id")
    distance = {r["object_id"]: r["sdc_dist_lag_x"] for r in rows}
    for v in want.index:
        for m in s63.MEASURES:
            assert got.loc[v, f"clean_{m}"] == pytest.approx(want.loc[v, m], nan_ok=True, abs=1e-12)
            assert got.loc[v, f"seen_{m}"] == pytest.approx(got.loc[v, f"clean_{m}"], nan_ok=True, abs=0)     # the same track: no error
        assert got.loc[v, "distance"] == pytest.approx(distance[v], abs=1e-9)
    assert np.isfinite(want["response"]).any() and np.isfinite(want["f_min_after"]).any()


def test_a_planted_acceleration_of_the_follower_is_the_error_of_its_response(scene, clean) -> None:
    ev = [e for e in s63.response_events(clean, s63.Marks(scene)) if e["object_id"] == 55]
    assert len(ev) == 1 and ev[0]["lag_id"] == 66
    s = clean.s
    f, t = ev[0]["lag_track"], s.timestamps
    u = np.array([np.cos(s.heading[f]), np.sin(s.heading[f])]).T
    xyz = s.xyz.copy()
    xyz[f, :, :2] += (0.5 * 0.3 * np.clip(t - ev[0]["t_on"], 0, None) ** 2)[:, None] * u
    seen = replace(s, xyz=xyz)
    r, = s63.responses(clean, ev, "B1", seen, km.smooth(seen))
    assert r["seen_response"] - r["clean_response"] == pytest.approx(0.3, abs=0.03)
    assert r["seen_a_before"] - r["clean_a_before"] == pytest.approx(0.0, abs=0.03)
    assert r["seen_f_min_after"] - r["clean_f_min_after"] == pytest.approx(0.3, abs=0.05)
    gone = replace(s, valid=np.where(np.arange(s.n_tracks)[:, None] == f, False, s.valid))
    lost, = s63.responses(clean, ev, "B1", gone, clean.k)
    assert np.isnan(lost["seen_response"]) and np.isfinite(lost["clean_response"])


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
    want = [bool(v == 55 or any(tgsim.touched(r, [v], T0 + x, T0 + y).values())) for v, x, y in zip(ids, a, b, strict=True)]
    assert marks.hit(ids, a, b).tolist() == want and 30 < sum(want) < 270
    assert not marks.hit(s.object_id[s.object_id != 55], -5.0, -3.0).any()                       # nothing outside the scene


def test_marked_and_automated_vehicles_leave_the_rows_with_and_without_a_cut_in_alike(tmp_path) -> None:
    def rows(r: tgsim.Run) -> pd.DataFrame:
        s = tgsim.scene(r, 77, T0)
        return s63.h1_rows(s63.see(vantage.degrade(s, vantage.SETTINGS["B0"], MODELS), lg.build(s.map)), s63.Marks(s))

    before = rows(run_of(tmp_path))
    r = run_of(tmp_path)
    r.rows["interp"][(r.rows["vehicle"] == 88) & (r.rows["step"] == 100)] = True             # 8 s into the scene
    after = rows(r)
    key = ["t", "cutter_id", "follower_id", "side"]
    gone = before.merge(after[key], on=key, how="left", indicator=True).query("_merge == 'left_only'")
    assert set(gone["t"]) == set(np.arange(2.0, 9.01, 0.5)) & set(before.loc[(before["cutter"] == 88) | (before["follower"] == 88), "t"])
    assert ((gone["cutter"] == 88) | (gone["follower"] == 88)).all() and gone["y"].sum() == 1 and (gone["y"] == 0).any()
    human, automated = (rows(run_of(tmp_path, mini.Car(44, 1, 122.0 - 12.0, 24.5, automated=a))) for a in (False, True))
    with_it = (human["cutter"] == 44) | (human["follower"] == 44)
    assert with_it.sum() > 20 and len(automated) == len(human) - with_it.sum()
    assert not ((automated["cutter"] == 44) | (automated["follower"] == 44)).any()


def test_profile_of_b4() -> None:
    assert s63.missed(np.array([0.0, 30.0, 30.01, 60.0, 60.01, 200.0])).tolist() == [0.0, 0.0, 0.45, 0.45, 0.83, 0.83]


# ---- cut-ins of one view in the other --------------------------------------------------------------

def stub(changes: list[tuple]) -> SimpleNamespace:
    """A view with the lane changes (track, vehicle, onset, crossing, side)."""
    return SimpleNamespace(changes=[{"track_index": i, "object_id": v, "t_on": on, "t_x": x, "side": side} for i, v, on, x, side in changes])


def cuts(rows: list[tuple]) -> pd.DataFrame:
    """Rows of H1 (track, vehicle, t, follower is the reference, band, y)."""
    return pd.DataFrame(rows, columns=["cutter_track", "cutter", "t", "sdc", "db", "y"])


def test_what_becomes_of_the_cut_ins() -> None:
    step = vantage.ID_STEP
    clean = stub([(1, 1, 3.2, 5, 1), (2, 2, 4.1, 6, 1), (3, 3, 7.0, 9, -1), (4, 4, 2.2, 4, 1), (5, 5, 8, 10, 1), (6, 6, 1, 3, 1)])
    clean_rows = cuts([(1, 1, 3.0, 1, 0, 1), (2, 2, 4.0, 0, 1, 1), (3, 3, 7.0, 0, 2, 1), (4, 4, 2.0, 0, 3, 1), (5, 5, 1.0, 0, 3, 0)])
    # 1 kept (as a later piece of its track, 1.5 s later), 2 now ahead of the reference, 3 changes lane without a row, 4 not found
    # (only a change to the other side); 5, no cut-in of H1 in the clean view, has a row now; 7 has never changed lane
    seen = stub([(8, 1 + step, 4.6, 6.5, 1), (2, 2, 4.0, 6, 1), (3, 3, 7.0, 9, -1), (4, 4, 2.2, 4, -1), (5, 5, 8.1, 10.1, 1), (7, 7, 11, 13, 1)])
    seen_rows = cuts([(8, 1, 4.5, 1, 1, 1), (2, 2, 4.0, 1, 1, 1), (5, 5, 8.0, 1, 2, 1), (7, 7, 11.0, 0, 0, 1)])
    c = s63.compare(clean, clean_rows, seen, seen_rows)
    assert list(c.itertuples(index=False, name=None)) == [("kept", 1, 0), ("other_follower_kind", 0, 1), ("not_a_row", 0, 2),
                                                          ("not_found", 0, 3), ("gained_real", 1, 2), ("gained_spurious", 0, 0)]
    c = s63.compare(clean, clean_rows, clean, clean_rows)
    assert c["state"].tolist() == ["kept"] * 4
    late = stub([(1, 1, 5.3, 7.01, 1)])                                                  # more than MATCH_S apart: another lane change
    assert s63.compare(clean, clean_rows[:1], late, cuts([(1, 1, 5.0, 1, 0, 1)]))["state"].tolist() == ["not_found", "gained_spurious"]
    assert len(s63.compare(clean, clean_rows[:0], seen, seen_rows[:0])) == 0


def test_a_hidden_follower_hands_its_cut_in_to_the_reference(tmp_path) -> None:
    """F between the reference and the cutter: when F is not seen, the reference becomes the follower."""
    r = run_of(tmp_path, mini.Car(44, 2, 114.0, 24.0))
    s = tgsim.scene(r, 77, T0)
    g, marks = lg.build(s.map), s63.Marks(s)
    clean = s63.see(vantage.degrade(s, vantage.SETTINGS["B0"], MODELS), g)
    gone = replace(s, valid=np.where((s.object_id == 44)[:, None], False, s.valid))
    seen = s63.see(vantage.degrade(gone, vantage.SETTINGS["B0"], MODELS), g)
    c = s63.compare(clean, s63.h1_rows(clean, marks), seen, s63.h1_rows(seen, marks))
    assert (c["state"] == "other_follower_kind").sum() == 1 and c.loc[c["state"] == "other_follower_kind", "sdc"].tolist() == [0]


# ---- read-outs -------------------------------------------------------------------------------------

def test_a_planted_loss_ahead_of_the_others_comes_back_as_inflation_and_no_change_as_one() -> None:
    rng = np.random.default_rng(4)
    d = rows_of(150, rng)
    lost = (d["sdc"] == 0) & (d["y"] == 1) & (rng.random(len(d)) < 0.2)
    t = table_of({"B0": d, "B1": d, "B2": d.assign(y=d["y"].where(~lost, 0)), "B3": d.assign(y=d["y"] * np.where(d["sdc"] == 1, 0.5, 1.0)),
                  "B4": d.assign(y=d["y"] * np.where(d["sdc"] == 0, 0.8, 1.0))})
    r, _ = s63.inflation(t, 500)
    assert r["B1"]["inflation"]["value"] == 1.0 and r["B1"]["inflation"]["ci95"] == [1.0, 1.0] and r["B1"]["inflation"]["se_log"] == 0.0
    for name, tolerance in (("B2", 0.04), ("B4", 0.02)):                                  # rows deleted; expected value of the deletion
        b = r[name]["inflation"]
        assert b["value"] == pytest.approx(1.25, rel=tolerance) and b["ci95"][0] < b["value"] < b["ci95"][1]
        assert b["se_log"] < 0.35 * r[name]["odds_ratio"]["se_log"]                        # paired: far more precise than the odds ratio
    assert r["B3"]["inflation"]["value"] == pytest.approx(0.5, rel=0.05)
    assert r["B0"]["odds_ratio"]["value"] == pytest.approx(1.0, abs=0.12) and "inflation" not in r["B0"]
    with pytest.raises(ValueError, match="scenes of B0"):
        s63.inflation(t[(t["setting"] != "B2") | (t["uid"] != 7)], 10)


def test_blocks_are_drawn_as_a_whole() -> None:
    rng = np.random.default_rng(0)
    per = rng.normal(5, 1, (12, 2))                                                        # the sums of 12 blocks ...
    split = rng.dirichlet(np.ones(4), 12)                                                  # ... spread over four scenes each
    values = (split[..., None] * per[:, None]).reshape(48, 2)
    d = pd.DataFrame({"site": "a", "run": np.repeat([1, 2], 24), "t0": np.tile(np.repeat(np.arange(6), 4) * 60.0, 2) + np.tile([0, 20, 40, 59.9], 12)})
    block = s63.block_of(d)
    assert block.tolist() == np.repeat(np.arange(12), 4).tolist()
    got = s63.draw_sums(values, block, 12, 4000)
    brute = np.array([per[rng.integers(0, 12, 12)].sum(axis=0) for _ in range(4000)])
    assert got.mean(axis=0) == pytest.approx(per.sum(axis=0), rel=0.01) and got.std(axis=0) == pytest.approx(brute.std(axis=0), rel=0.06)
    order = rng.permutation(48)
    assert np.allclose(s63.draw_sums(values[order], block[order], 12, 50), got[:50])        # the draws do not depend on the order


def test_an_effect_of_the_size_of_h1_and_what_is_left_of_it() -> None:
    d = rows_of(150, np.random.default_rng(8), rate=0.01)
    half = d.assign(y=np.where((d["sdc"] == 1) & (d["y"] == 1) & (d["uid"] % 2 == 0), 0, d["y"]))
    t = table_of({"B0": d, "B1": d, "B2": half, "B3": d, "B4": d})
    clean = t[t["setting"] == "B0"].sort_values("uid")
    w = s63.effect_weights(clean)
    assert (w > 0).all() and (w * clean["num"]).sum() / (w * clean["den"]).sum() == pytest.approx(1.67, rel=1e-9)
    k = clean[[f"cuts_ref_{b}" for b in range(4)]].sum(axis=1).to_numpy()
    assert np.ptp((w - 1)[k > 0] / k[k > 0]) < 1e-9 and np.allclose(w[k == 0], 1.0)
    r = s63.sensitivity(t, 200)["settings"]
    assert r["B1"]["share_of_log_kept"] == pytest.approx(1.0) and r["B1"]["share_ci95"] == [1.0, 1.0]
    assert r["B2"]["share_of_log_kept"] < 0.6 and r["B2"]["odds_ratio"]["value"] < 1.4
    none = clean.assign(**{f"cuts_ref_{b}": 0.0 for b in range(4)})
    assert s63.effect_weights(none) is None
    assert "error" in s63.sensitivity(t.assign(**{f"cuts_ref_{b}": 0.0 for b in range(4)}), 10)


def test_h1_divided_by_b_and_the_statements() -> None:
    over = s63.h1_over({"log": np.log(1.1), "se_log": 0.03}, np.log(1.667), 0.04)
    assert over["value"] == pytest.approx(1.667 / 1.1, abs=1e-4) and over["se_log"] == pytest.approx(0.05)
    assert over["ci95"] == pytest.approx([1.667 / 1.1 * np.exp(-0.098), 1.667 / 1.1 * np.exp(0.098)], abs=1e-3)

    def held(upper2: float, upper3: float, lower: float, kept: float | None) -> list:
        ratios = {"B2": {"inflation": {"ci95": [0.9, upper2]}}, "B3": {"inflation": {"ci95": [0.9, upper3]}}}
        effect = {} if kept is None else {"settings": {"B2": {"share_of_log_kept": kept}}}
        return [v["holds"] for v in s63.statements(ratios, {"B2": {"ci95": [lower, 2.0]}}, effect).values()]

    assert held(1.51, 1.51, 1.26, 0.9) == [True, True, True]
    assert held(1.51, 1.52, 1.25, 0.89) == [False, False, False]                          # both B2 and B3; strictly above 1.25
    assert held(1.53, 1.0, 1.26, None) == [False, True, None] and held(float("nan"), 1.0, float("nan"), 1.0)[:2] == [False, False]


def test_errors_of_the_responses_are_weighted_with_the_distances_of_womd() -> None:
    rng = np.random.default_rng(2)
    n = 2000
    scenes = pd.DataFrame({"uid": np.arange(40), "site": "a", "run": 1, "t0": 60.0 * (np.arange(40) // 2)})
    distance = rng.uniform(0, 75, n)
    error = np.array([0.1, 0.0, -0.2, 0.4, 1.0])[np.digitize(distance, s63.STEP_BANDS)]
    base = {f"clean_{m}": rng.normal(size=n) for m in s63.MEASURES}
    e = pd.DataFrame({"setting": np.repeat(["B1", "B3"], n // 2), "uid": rng.integers(0, 40, n), "distance": distance, **base,
                      **{f"seen_{m}": base[f"clean_{m}"] + error for m in s63.MEASURES}})
    e.loc[:9, "seen_response"] = np.nan
    r = s63.response_errors(e, scenes, np.array([0.5, 0.2, 0.2, 0.1, 0.0]), 200)
    for name in ("B1", "B3"):
        q = r[name]["response"]
        assert q["mean_error"] == pytest.approx([0.1, 0.0, -0.2, 0.4, 1.0]) and max(q["sd_error"]) < 1e-9
        assert q["bias_of_human_followers"]["value"] == pytest.approx(0.05 - 0.04 + 0.04)
        assert q["difference_sdc_minus_human_created"]["value"] == pytest.approx(-0.05)
        assert q["difference_sdc_minus_human_created"]["ci95"] == pytest.approx([-0.05, -0.05])
    assert r["B1"]["response"]["lost"] == 10 and sum(r["B1"]["response"]["n"]) == n // 2 - 10 and r["B3"]["response"]["lost"] == 0


def test_lost_and_gained_shares() -> None:
    scenes = pd.DataFrame({"uid": np.arange(30), "site": "a", "run": 1, "t0": 60.0 * np.arange(30)})
    state = np.repeat(["kept", "other_follower_kind", "not_a_row", "not_found", "gained_real", "gained_spurious"], [60, 10, 10, 20, 5, 10])
    c = pd.concat([pd.DataFrame({"setting": name, "state": state, "sdc": 0, "db": np.arange(state.size) % 4, "uid": np.arange(state.size) % 30})
                   for name in s63.SEEN], ignore_index=True)
    r = s63.lost_and_gained(c, scenes, 200)["B2"]
    assert r["other"]["clean"] == 100 and r["other"]["share_of_clean"]["lost"]["value"] == 0.3
    assert r["other"]["share_of_clean"]["lost_or_other_kind"]["value"] == 0.4 and r["other"]["share_of_clean"]["gained"]["value"] == 0.15
    assert r["ref"]["clean"] == 0 and r["ref"]["share_of_clean"]["lost"]["value"] is None
    assert sum(r["other"]["by_band"]["not_found"]) == 20


def test_monte_carlo_error_of_b() -> None:
    d = rows_of(60, np.random.default_rng(3))
    rng = np.random.default_rng(9)
    parts = [table_of({"B0": d})]
    for r in range(3):
        noisy = d.assign(y=d["y"] * (rng.random(len(d)) > 0.1))
        parts.append(table_of({"B1": d, "B2": noisy, "B3": noisy}, replicate=r))
    t = pd.concat(parts)
    main = {name: {"inflation": {"se_log": 0.1}} for name in s63.SEEN}
    m = s63.monte_carlo(t, main, 240, 200)
    assert m["scenes"] == 60 and m["replicates"] == 3 and m["B1"]["sd_log_B"] == 0.0 and m["B1"]["B"] == [1.0] * 3
    assert m["B2"]["sd_log_B"] > 0 and m["B2"]["sd_log_B_scaled_to_all_scenes"] == pytest.approx(m["B2"]["sd_log_B"] / 2, abs=1e-5)
    assert m["B1"]["se_log_B_in_these_scenes"] == {"one_draw": 0.0, "draws_averaged": 0.0}
    assert 0 < m["B2"]["se_log_B_in_these_scenes"]["draws_averaged"] < 0.8 * m["B2"]["se_log_B_in_these_scenes"]["one_draw"]     # 3 draws: 0.58
    assert s63.monte_carlo(t[t["replicate"] == 0], main, 240, 10) == {}


def test_scenes_without_a_cut_in_or_an_event_leave_empty_parts() -> None:
    d = rows_of(20, np.random.default_rng(5))
    lost = {f"steps_{q}_{b}": 1.0 for q in ("in_range", "absent", "occluded", "lost") for b in range(5)}
    t = table_of({name: d for name in s63.SETTINGS}).assign(seconds=0.1, **lost)
    r = s63.read_out({"sums": t, "cut_ins": pd.DataFrame(), "responses": pd.DataFrame()}, {"estimate": 0.5, "se": 0.05}, np.full(5, 0.2), 20)
    assert r["cut_ins"] == {} and r["responses"] == {} and r["scenes"] == 20 and r["odds_ratios"]["B2"]["inflation"]["value"] == 1.0


# ---- the run ---------------------------------------------------------------------------------------

@pytest.fixture
def world(tmp_path, monkeypatch) -> Path:
    """The synthetic site as the development site, with results and tables in a temporary place and workers in this process."""
    table, roads, _ = mini.site(cars(), tmp_path)
    tgsim.write_tables("mini", table, roads, tmp_path / "tgsim" / "parquet")
    results = tmp_path / "results"
    (results / "confirm").mkdir(parents=True)
    (results / "external" / "dev").mkdir(parents=True)
    shutil.copy(paths.RESULTS / "confirm" / "confirmatory.json", results / "confirm")
    (results / "external" / "dev" / s63.CALIBRATION).write_text(json.dumps({"human_followers_in_womd": {"share_by_distance": [0.2] * 5}}))
    monkeypatch.setattr(tgsim, "ROOT", tmp_path / "tgsim")
    monkeypatch.setattr(tgsim, "SITES", {"mini": tgsim.SiteSpec("mini", "synthetic", (mini.LABELS,))})
    monkeypatch.setattr(tgsim, "DEV_SITE", "mini")
    monkeypatch.setattr(paths, "FAST", tmp_path / "fast")
    monkeypatch.setattr(paths, "RESULTS", results)
    monkeypatch.setattr(external, "require", lambda files: None)
    monkeypatch.delenv("WOMD_EXTERNAL", raising=False)

    class Pool:
        def __init__(self, workers: int) -> None:
            self.map = lambda f, tasks, chunksize: [f(t) for t in tasks]
            self.imap_unordered = lambda f, tasks, chunksize: (f(t) for t in reversed(tasks))

        def __enter__(self):
            return self

        def __exit__(self, *error) -> None:
            pass

    monkeypatch.setattr(s63.mp, "get_context", lambda kind: SimpleNamespace(Pool=Pool))
    monkeypatch.setattr(s63.ingest, "lower_priority", lambda: None)
    monkeypatch.setattr(s63, "CHUNK", 2)
    monkeypatch.setattr(s63, "BOOT", 50)
    tgsim.load_run.cache_clear()
    yield tmp_path
    tgsim.load_run.cache_clear()


def test_the_run_writes_its_result_and_resumes(world, capsys) -> None:
    args = ["--max-windows", "3", "--replicate-scenes", "1"]
    assert s63.main(args) == 0
    first = json.loads((world / "results" / "external" / "dev" / "tgsim_bench.json").read_text())
    assert first["scenes"] == 3 and first["windows"] == {"mini": 3} and first["runs"][0]["kept"] and first["runs"][0]["spread_m"] < 0.1
    assert set(first["odds_ratios"]) == set(s63.SETTINGS) and first["monte_carlo"]["replicates"] == 5 and first["monte_carlo"]["scenes"] == 1
    assert first["provenance"]["external"] == "dev" and first["provenance"]["argv"] is not None
    assert "2 scenes" in capsys.readouterr().out
    folder = world / "fast" / first["run"]["tables"]
    assert str(world) not in json.dumps(first) and len(list(folder.glob("sums-*.parquet"))) == 2 and not list(folder.glob("*.tmp"))
    sums = pd.concat(pq.read_table(p).to_pandas() for p in folder.glob("sums-*.parquet"))
    assert len(sums) == 3 * 5 + 4 * 3 and sums.groupby(["uid", "setting", "replicate"]).size().max() == 1
    # one chunk lost: only that one is computed again, with the same result
    next(folder.glob("sums-*-001.parquet")).unlink()
    assert s63.main(args) == 0
    out = capsys.readouterr().out
    assert out.count("found") == 1 and out.count("done") == 1
    second = json.loads((world / "results" / "external" / "dev" / "tgsim_bench.json").read_text())
    for part in ("odds_ratios", "statements", "counts", "cut_ins", "responses", "sensitivity", "monte_carlo"):
        assert json.dumps(second[part]) == json.dumps(first[part])


def test_windows_chunks_and_key(world) -> None:
    info, c = s63.survey(("mini", 1, None))
    assert info["kept"] and info["cars"] == c["vehicle"].nunique() > 40
    w = s63.plan(["mini"], c, 25, 4, 4)
    assert len(w) == 25 and w["vehicle"].is_unique and w["replicates"].tolist() == [4] * 4 + [0] * 21 and w["number"].tolist() == list(range(25))
    assert w.drop(columns="replicates").equals(s63.plan(["mini"], c, 25, 0, 4).drop(columns="replicates"))
    parts = s63.chunks(w)
    assert [len(p) for _, p in parts] == [2] * 12 + [1] and pd.concat([p for _, p in parts])["t0"].is_monotonic_increasing
    assert len({name for name, _ in parts}) == 13
    files = [tgsim.table_path("mini")]
    key = s63.run_key(files, w)
    assert key == s63.run_key(files, w) and key != s63.run_key(files, w[:-1])
    files[0].write_bytes(files[0].read_bytes() + b" ")
    assert key != s63.run_key(files, w)


def test_a_run_is_worked_on_by_one_process_at_a_time(world, monkeypatch) -> None:
    w = pd.DataFrame({"site": np.repeat(["a", "a", "b"], [3, 5, 2]), "run": np.repeat([1, 2, 1], [3, 5, 2])})
    tasks = [("folder", f"{site}-{run}-{k}", g.iloc[k:k + 2], None) for (site, run), g in w.groupby(["site", "run"]) for k in range(0, len(g), 2)]
    groups = s63.by_run(tasks[::-1])
    assert [sum(len(t[2]) for t in g) for g in groups] == [5, 3, 2] and sum(len(g) for g in groups) == len(tasks)
    assert all(len({(s, r) for t in g for s, r in zip(t[2]["site"], t[2]["run"], strict=True)}) == 1 for g in groups)
    s63.survey_run(("mini", 1, None))
    assert tgsim.load_run.cache_info().currsize == 0                                        # not kept after either step
    monkeypatch.setattr(s63, "work", lambda task: (tgsim.load_run("mini", 1), {"chunk": task[1], "status": "done", "scenes": 2, "seconds": 0.0})[1])
    assert s63.work_run([("f", "mini-1-000", None, None), ("f", "mini-1-001", None, None)])["scenes"] == 4
    assert tgsim.load_run.cache_info().currsize == 0


def test_a_run_whose_positions_spread_too_much_is_left_out(world, monkeypatch) -> None:
    monkeypatch.setattr(s63, "SPREAD_MAX", 0.001)
    info, c = s63.survey(("mini", 1, None))
    assert not info["kept"] and info["cars"] == 0 and c.empty


def test_the_key_covers_every_module_the_scenes_use() -> None:
    """Every module of the package that the scene work imports, directly or not, is hashed, apart from those without influence."""
    import ast
    root = _here.parent

    def imports(path: Path) -> set[str]:
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "womdcut":
                names |= {f"womdcut/{a.name}.py" for a in node.names}
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("womdcut."):
                names.add(node.module.replace(".", "/") + ".py")
        return names

    seen: set[str] = set()
    todo = {c for c in s63.CODE if c.startswith("womdcut/")} | {"womdcut/tgsim.py"}
    while todo:
        path = todo.pop()
        seen.add(path)
        todo |= imports(root / path) - seen
    harmless = {"womdcut/paths.py", "womdcut/ingest.py", "womdcut/events.py", "womdcut/store.py", "womdcut/splits.py", "womdcut/proto_io.py"}
    assert seen - harmless <= set(s63.CODE), sorted(seen - harmless - set(s63.CODE))

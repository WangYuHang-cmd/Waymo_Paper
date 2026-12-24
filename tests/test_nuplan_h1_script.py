"""scripts/s62_nuplan_h1.py: the planned output from synthetic rows, the WOMD reference values and the list of inputs."""
from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import beside, paths, sample
from womdcut.scenario import make_uid

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s62", REPO / "scripts" / "s62_nuplan_h1.py")
s62 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s62)


def rows(n_seg: int, seed: int, junction_odds: float = 1.0) -> pd.DataFrame:
    """Rows of H1 with every column the secondary analyses use; the reference's odds are 2 outside junctions, 2 * junction_odds inside."""
    rng = np.random.default_rng(seed)
    n = n_seg * 60
    uid, follower = np.repeat(np.arange(n_seg), 60), np.tile(np.repeat(np.arange(5), 12), n_seg)
    sdc, junction = (follower == 0).astype(int), np.repeat(rng.integers(0, 2, n_seg), 60)
    odds = np.where(sdc == 1, np.where(junction == 1, 2 * junction_odds, 2.0), 1.0)
    p = 0.06 * odds / (0.94 + 0.06 * odds)
    has_lead, has_own = rng.integers(0, 2, n), rng.integers(0, 2, n)
    return pd.DataFrame({"uid": uid, "follower_id": follower, "sdc": sdc, "y": (rng.random(n) < p).astype(int), "weight": 1.0,
                         "lag_gap": rng.uniform(0.5, 50, n), "v_c": rng.uniform(3, 25, n), "v_f": rng.uniform(3, 25, n),
                         "sdc_dist": rng.uniform(0, 60, n), "mining": "neither", "cutter_is_sdc": False, "has_lead": has_lead, "has_own": has_own,
                         "lead_gap": np.where(has_lead == 1, rng.uniform(0, 80, n), np.nan), "own_thw_f": np.where(has_own == 1, rng.uniform(0, 9, n), 10.0),
                         "closing_lag": rng.normal(0, 2, n), "junction": junction, "left": rng.integers(0, 2, n), "freeway": 0,
                         "lane_end_100": rng.integers(0, 2, n)}).assign(lead_gap_f=lambda z: z["lead_gap"].fillna(100.0))


GRID = np.arange(0.0, 20.0, 0.5)
PLACE = np.array([0.0, -8.0, 8.0, -25.0, 5.0])          # m along the road from the ego: follower 0 (the ego) to 4, the last on another road
SIDE = np.array([0.0, 3.5, -3.5, 3.5, 9.0])             # m to its left
REFERENCE = s62.womd_reference(REPO / "results" / "dev")
ROAD = pd.Series(np.arange(2400) % 60, index=range(2400))           # the stretch of road of a segment
DAYS = pd.DataFrame({"city": np.where(np.arange(2400) % 3 == 0, "boston", "las_vegas"), "date": np.arange(2400) // 200}, index=range(2400))


def part(d: pd.DataFrame, lost: bool = False) -> s62.nh.Part:
    """The rows `d` with the tables that go with them: every row has a cutter of its own at t = 2 s, whose attempt starts 0.1 s
    later, touches the line at 3 s and ends in a lane change where y = 1; one attempt in five more turns back. lost: the records of
    half of the cutters ahead of human followers end 0.5 s after their row, and take cut-ins and attempts with them."""
    d = d.reset_index(drop=True)
    d = d.assign(cutter_id=100 + np.arange(len(d)), t=2.0, side="left", lane_b=10 * (d["uid"] % 5) + (d["uid"] + d["follower_id"]) % 4, lag_dist=d["lag_gap"] + 5.0)
    gone = lost & (d["sdc"] == 0) & (np.arange(len(d)) % 2 == 0)
    d["y"] = np.where(gone, 0, d["y"])
    tries = d[(d["y"] == 1) | ((d["cutter_id"] % 25 == 0) & ~gone)]
    done = (tries["y"] == 1).to_numpy()
    att = pd.DataFrame({"uid": tries["uid"], "cutter_id": tries["cutter_id"], "side": "left", "t_on": 2.1, "t_reach": 3.0, "t_end": 5.0,
                        "corridor_b": [[b] for b in tries["lane_b"]], "reach_max": np.where(done, 2.0, 0.1), "outcome": np.where(done, "completed", "returned")})
    ids = pd.concat([d[["uid", "cutter_id"]].set_axis(["uid", "object_id"], axis=1).assign(end=np.where(gone, 2.5, 19.9), place=0.0, along=1),
                     d[["uid", "follower_id"]].drop_duplicates().set_axis(["uid", "object_id"], axis=1).assign(
                         end=19.9, place=lambda z: PLACE[z["object_id"]], side=lambda z: SIDE[z["object_id"]],
                         along=lambda z: (z["object_id"] < 4).astype(int))], ignore_index=True).fillna({"side": 0.0})
    n = len(ids)
    rec = pd.DataFrame({"uid": ids["uid"], "object_id": ids["object_id"], "is_sdc": ids["object_id"] == 0, "length": 4.5, "t_last": 19.9, "run_start": [[0.0]] * n,
                        "run_end": [[v] for v in ids["end"]], "grid_t": [GRID] * n, "with_sdc": [np.full(40, v) for v in ids["along"]],
                        "place_lon": [np.full(40, v) for v in ids["place"]], "place_lat": [np.full(40, v) for v in ids["side"]],
                        "expected_dist": [np.full(40, 20.0 if i % 10 else 70.0) for i in range(n)]})
    ev = pd.DataFrame({"uid": tries["uid"], "object_id": tries["cutter_id"], "t_on": 2.1, "t_touch": 3.0, "t_x": 4.0, "valid": done})
    b = s62.s46.bands(d)
    return s62.nh.Part(d, s62.s46.alike(b, d, att, rec, ev), d, att, rec)


def lanes(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
    """In the place of womdcut.lane_match.tell_by_map: follower 3, 25 m behind the ego, is in the lane of follower 1 beside it."""
    assert set(rows["follower_id"]) == {3} and set(beside["object_id"]) == {1, 2}
    return np.ones(len(rows), dtype=int)


def kerb_lanes(rows: pd.DataFrame) -> np.ndarray:
    """In the place of womdcut.kerb: every vehicle is in every lane in turn."""
    return (rows["uid"].to_numpy() + rows["follower_id"].to_numpy()) % 4


def analysed(lost: bool) -> dict:
    d = rows(2400, 1, junction_odds=0.5)
    uid = pd.Index(range(2400))
    resp = {h: {"estimate": 0.3, "se": 0.12, "n_sdc": 5, "n_hdv": 9} for h in ("H2", "H3", "H4", "H5")}
    near = {limit: {h: {"n_sdc": 1, "n_hdv": 9} if h == "H4" else dict(r) for h, r in resp.items()} for limit in REFERENCE["near"]}
    alike = {"estimate": 0.1, "se": 0.12, "detection": {"ego": 5}}
    reference = {**REFERENCE, "H": {h: {"estimate": 0.5 if h == "H1" else 0.1, "se": 0.05} for h in ("H1", "H2", "H3", "H4", "H5")}}
    met = s62.Met(pd.Series(uid // 16, index=uid), set(range(0, 2400, 7)))
    return s62.analyse((part(d[(d["uid"] >= a) & (d["uid"] < a + 600)], lost) for a in range(0, 2400, 600)), (resp, near, alike),
                       pd.Series(uid // 8, index=uid), reference, s62.Sums(lanes, kerb_lanes), met, s62.Where(ROAD, DAYS))


@pytest.fixture(scope="module", autouse=True)
def few_draws():
    before, s62.nh.BOOT = s62.nh.BOOT, 200
    yield
    s62.nh.BOOT = before


@pytest.fixture(scope="module")
def result(few_draws) -> dict:
    return analysed(lost=False)


@pytest.fixture(scope="module")
def comparison() -> beside.Comparison:
    """The rows of analysed(lost=False), one drive to eight segments."""
    d, near = rows(2400, 1, junction_odds=0.5), {}
    for a in range(0, 2400, 600):
        p = part(d[(d["uid"] >= a) & (d["uid"] < a + 600)])
        beside.collect(near, p.h1, p.alike, p.records, kerb_lanes)
    return beside.Comparison(near, pd.Series([f"d{u // 8}" for u in range(2400)], index=range(2400)), ROAD, DAYS)


def same(a: dict, b: dict) -> bool:
    return a["log_odds_ratio"] == pytest.approx(b["log_odds_ratio"], abs=1e-9) and a["se"] == pytest.approx(b["se"], rel=1e-7)


def test_the_first_question_holds_the_lane_and_the_place(comparison, result):
    q = result["first_question"]
    assert q["estimate"] == s62.nh.PRIMARY == "along_the_road, lanes by place and other days" and same(q["N1"], comparison.odds(s62.nh.PRIMARY))
    without = result["estimators"]["completed"][s62.nh.WITHOUT_DAYS]
    assert without["log_odds_ratio"] != q["N1"]["log_odds_ratio"] and q["N1"]["other_days"]["power"] != 0 and "other_days" not in without
    assert same(result["attempts_by_the_same_rule"]["N1"], comparison.odds(s62.nh.PRIMARY, "attempts")) and set(q["N1"]["lanes_to_the_kerb"]) == {"beside", "elsewhere"}
    womd = REFERENCE["like_for_like"]["by_place"]["outside_junctions"]["completed"]["sdc"]
    assert q["over_womd"]["womd"]["log_odds_ratio"] == womd["log_odds_ratio"] and q["over_womd"]["log_ratio"] == pytest.approx(q["N1"]["log_odds_ratio"] - womd["log_odds_ratio"])


def test_without_the_lane_the_estimators_are_those_of_deviation_d4(result):
    ours, d4 = result["estimators"]["completed"], result["like_for_like"]
    main, place = d4["designs"]["outside_junctions"]["beside_sdc"]["completed"]["conditional_logit"], d4["by_place"]["outside_junctions"]["completed"]["sdc"]
    for name, theirs in (("beside", main), ("along_the_road", place)):                          # theirs: standard errors over drives alone
        assert ours[name]["log_odds_ratio"] == pytest.approx(theirs["log_odds_ratio"], abs=1e-9) and ours[name]["se"] >= theirs["se"] - 1e-12
    assert list(ours) == list(s62.ESTIMATORS)
    assert ours["beside"]["over_womd"]["log_ratio"] == pytest.approx(main["over_womd"]["log_ratio"]) and ours["along_the_road"]["over_womd"]["log_ratio"] == pytest.approx(place["over_womd"]["log_ratio"])


def test_the_versions_of_the_first_question(comparison, result):
    whole, out, x, how = comparison.odds(s62.nh.PRIMARY), result["taken_apart"], comparison.rows, s62.nh.PRIMARY
    assert out["units_with_a_cut_in"] == whole["units_with_one"] and same(out["followers_of_a_cars_length"], whole)                  # every box is 4.5 m long here
    assert same(out["without_segments_where_cars_met"], comparison.odds(how, among=(x["uid"] % 7 != 0).to_numpy()))
    one = out["drives_that_met_as_one"]
    assert one["log_odds_ratio"] == pytest.approx(whole["log_odds_ratio"], abs=1e-9) and one["se"] != whole["se"]
    assert one["by_city"] == {c: {"clusters": 150, "share_of_the_largest": pytest.approx(6 / 800 if c == "boston" else 11 / 1600, abs=1e-3)} for c in ("boston", "las_vegas")}
    # 0.045 s at the cutter's speed more room behind it moves a few of the ego's rows to the next band
    late = out["boxes_late"]
    assert late["log_odds_ratio"] != whole["log_odds_ratio"] and abs(late["log_odds_ratio"] - whole["log_odds_ratio"]) < 0.3 * whole["se"]
    assert late["events_in_those_strata"] == whole["events_in_those_strata"]
    for o in s62.ANSWERS:                                                       # the ego is no slower than the others here
        for block, held in (("at_equal_speeds", "speeds"), ("at_equal_speeds_and_room", "speeds_and_room")):
            for name, r in out[block][o].items():
                by = r["above_the_one_without"]
                assert by["log"] == pytest.approx(r["log_odds_ratio"] - comparison.odds(name, o)["log_odds_ratio"]) and set(by["se_over"]) == {"cluster", "stretches"} and by["se"] > 0
                assert list(r["held"]) == list(beside.HELD[held])
            assert list(out[block][o]) == [how, s62.nh.WITHOUT_DAYS, "beside"]
    assert set(out["by_band"]) == {"cutter_speed", "lag_gap"} and out["without_one_day_of_a_vehicle"]["units"] == whole["units_with_one"] and out["without_one_stretch"]["units"] == 60 and set(out["lanes"]) == {"rows", "sdc", "hdv"}


def test_the_check_reads_and_shows_nothing_else(monkeypatch, capsys):
    d, seen, asked = rows(200, 5), [], []

    def parts(s46, drop, blind):
        assert drop == {7} and blind is not None                                # without the logs of mini, with scrambled labels
        for a in (0, 100):
            seen.append(a)
            yield part(d[(d["uid"] >= a) & (d["uid"] < a + 100)])

    link = pd.DataFrame({"uid": range(200), "city": "boston", "vehicle": "x", "start_us": 1_622_540_000_000_000})
    monkeypatch.delenv("WOMD_EXTERNAL", raising=False)
    monkeypatch.setattr(s62, "segments", lambda root: (link[link["uid"] != 7], link[link["uid"] == 7]))
    monkeypatch.setattr(s62, "in_place_of_womd", lambda root: contextlib.nullcontext())
    monkeypatch.setattr(s62.nh, "read_parts", parts)
    monkeypatch.setattr(s62, "cars_seen_twice", lambda: "detection")
    monkeypatch.setattr(s62, "measured", lambda drop, scramble, detection: asked.append((drop, scramble is not None, detection)))
    monkeypatch.setattr(s62.store, "read_index", lambda split: None)
    monkeypatch.setattr(s62.lane_match, "from_store", lambda index: lanes)
    monkeypatch.setattr(s62.kerb, "from_store", lambda index, left: kerb_lanes)
    monkeypatch.setattr(s62.external, "output_file", lambda name: pytest.fail("it writes nothing"))
    with pytest.raises(ValueError, match="no unit"):                             # segment 7 has rows here, though read_parts would have left it out
        s62.main(["--check"])
    d = d[d["uid"] != 7]
    assert s62.main(["--check"]) == 0 and seen[-2:] == [0, 100] and capsys.readouterr().out == "2 parts read\n"
    assert asked[-1] == ({7}, True, "detection")                                    # the events of H2 to H5 as well, without the ego's


def test_a_scrambled_run_measures_no_event_of_the_ego(monkeypatch):
    ev = pd.DataFrame({"uid": np.arange(400) % 40, "is_sdc": np.arange(400) % 10 == 0, "lag_is_sdc": np.arange(400) % 10 == 1, "row": np.arange(400)})
    seen = []
    monkeypatch.setattr(s62.s43, "load", lambda: ev)
    monkeypatch.setattr(s62.s44, "measure", lambda d: seen.append(d) or d.assign(a_before=0.0, a_during=0.0, response=0.0))
    monkeypatch.setattr(s62.s48, "measure", lambda d: d)
    monkeypatch.setattr(s62, "detected_like_the_others", lambda d, detection: (d["row"], {"detection": detection}))
    m = s62.measured({3, 4}, np.random.default_rng(1), "detection")
    assert not (seen[0]["is_sdc"] | seen[0]["lag_is_sdc"]).any() and not seen[0]["uid"].isin([3, 4]).any() and m.counts == {"detection": "detection"}
    assert 0.05 < m.events["is_sdc"].mean() < 0.15 and 0.05 < m.events["lag_is_sdc"].mean() < 0.15 and "response" not in m.headways
    assert len(m.headways) == (~m.events["is_sdc"]).sum()                              # the headways are those of the lane changes with human labels
    plain = s62.measured(set())
    assert plain.events[["is_sdc", "lag_is_sdc"]].equals(ev[["is_sdc", "lag_is_sdc"]]) and plain.alike is None and plain.counts is None


def test_segments_of_the_logs_of_mini_are_told_apart(tmp_path):
    logs = json.loads(s62.IN_MINI.read_text())
    (tmp_path / "links").mkdir()
    pd.DataFrame({"uid": range(4), "archive": "a", "log": ["x", logs["val"][0], logs["test"][3], "y"], "drive": "d", "vehicle": "v", "city": "boston", "start_us": 0,
                  "duration_s": 20.0}).to_parquet(
        tmp_path / "links" / "nuplan_seg.parquet")
    use, left_out = s62.segments(tmp_path)
    assert use["uid"].tolist() == [0, 3] and left_out["uid"].tolist() == [1, 2]


def test_only_the_egos_values_after_human_cut_ins_change_as_if_detected(monkeypatch):
    rng = np.random.default_rng(4)
    table = pd.DataFrame([(r, w, o, o - 0.1 * (1 + (r > 0.25)) - 0.05 * (not w)) for r in (0.05, 0.12, 0.17, 0.22, 0.27, 0.35, 0.5, 0.8, 2.0) for w in (True, False)
                          for o in rng.normal(-0.5, 0.3, 60)], columns=["rough", "same_way", "own", "seen"])
    ev = pd.DataFrame({"uid": 5, "lag_track": [0, 0, 1, 2, 3, 4, 6], "t_x": 5.0, "is_sdc": [False] * 5 + [True, False], "lag_is_sdc": [True, True] + [False] * 5,
                       "f_min_after": [-0.5, np.nan, -0.6, -0.7, np.nan, -0.8, -0.9], "lag_v_rear_x": [9.0, 9.0, 7.0, 8.0, 7.0, 7.0, 3.0]})
    asked = []
    monkeypatch.setattr(s62.store, "read_index", lambda split: split)
    monkeypatch.setattr(s62.seen_twice, "as_detected", lambda x, load: asked.append(x["lag_track"].tolist()) or pd.DataFrame({"rough": [0.22, 0.5, 2.0], "same_way": [True, False, True]}))
    out, counts = s62.detected_like_the_others(ev, s62.seen_twice.Detection(table))
    assert asked == [[1, 2, 6]] and counts == {"ego": 1, "others": 3, "mean_change": pytest.approx(-0.175, abs=1e-6), "others_drive_the_same_way": 0.667,
                                                       "roughness_of_the_others": [0.36, 0.5, 1.25]}      # the slow one does not count
    assert out[0] == pytest.approx(-0.5 + np.mean([-0.1, -0.25])) and np.isnan(out[1]) and out[2:].equals(ev["f_min_after"][2:])
    assert s62.detected_like_the_others(ev[ev["lag_is_sdc"]], s62.seen_twice.Detection(table))[1] == {"ego": 1, "others": 0}


def test_estimates_from_few_cut_ins_are_marked():
    res = {"a": {"log_odds_ratio": 0.1, "events_in_those_strata": {"sdc": 14, "hdv": 90}}, "b": [1], "c": {"d": {"log_odds_ratio": 0.1, "events_in_those_strata": {"sdc": 15, "hdv": 15, "elsewhere": 0}}},
           "e": {"events_in_those_strata": {"sdc": 20, "own": 20, "neighbour": 3, "other": 0}, "lane": {"log_odds_ratio": 0.2}}, "f": {"rows": 90, "events": 3, "log_odds_ratio": 0.1}}
    s62.mark_few(res)
    assert res["a"]["few"] and "few" not in res["c"]["d"] and res["e"]["few"] and res["f"]["few"]


def test_only_singapore_keeps_left():
    assert s62.keeps_left(pd.Series(["boston", "singapore", "las_vegas", "singapore"], index=[1, 2, 3, 4])) == {2, 4}


def test_drives_of_cars_that_met_become_one_cluster():
    drive = pd.Series(["a", "b", "c", "d", "e"], index=range(5))
    one = s62.joined(drive, [["a", "b"], ["b", "c"], ["c", "a"], ["x", "y"]])
    assert one[0] == one[1] == one[2] and one.nunique() == 3 and s62.joined(drive, []).equals(drive)


def test_every_planned_block_is_there(result):
    assert list(result) == ["first_question", "second_question", "attempts_by_the_same_rule", "estimators", "taken_apart", "by_city", "lane", "registered", "like_for_like",
                            "attempts", "rows", "responses", "responses_near_the_ego"]
    assert list(result["first_question"]) == ["estimate", "N1", "over_womd", "over_both_womd_samples", "reading"]
    assert set(result["by_city"]) == {"boston", "las_vegas"} and set(result["responses"]) == {"H2", "H3", "H4", "H5"} and set(result["second_question"]) == {"H2", "H3", "H4"}
    json.dumps(result)


def test_the_registered_estimate_is_set_beside_womds(result):
    assert result["registered"]["over_womd"]["log_ratio"] == pytest.approx(result["registered"]["log_odds_ratio"] - 0.5)


@pytest.mark.parametrize("thw", [None, "thw_0"])
def test_the_errors_of_the_responses_are_by_the_jackknife_on_nuplan(thw):
    rng = np.random.default_rng(4)
    n = 900
    d = pd.DataFrame({"uid": rng.integers(0, 40, n), "mining": np.where(rng.random(n) < 0.9, "neither", "pair"), "lag_gap_path_on": rng.uniform(2, 40, n), "lag_v_rear_on": rng.uniform(0, 20, n),
                      "lag_closing_on": rng.normal(size=n), "duration": rng.uniform(1, 6, n), "ego": rng.random(n) < 0.2, "thw_0": rng.uniform(0.3, 5, n)})
    d = d.assign(what=0.1 * d["ego"] + 0.02 * d["lag_v_rear_on"] + rng.normal(0, 0.2, 40)[d["uid"]] + rng.normal(size=n)).assign(what=lambda x: x["what"].where(rng.random(n) > 0.05))
    frozen, ours = s62.s50.ols(d, "ego", "what", thw), s62.ols(d, "ego", "what", thw, jackknife=True)
    assert ours["estimate"] == pytest.approx(frozen["estimate"], abs=1e-8) and ours["units"] == 40 and (ours["n_sdc"], ours["n_hdv"]) == (frozen["n_sdc"], frozen["n_hdv"])
    assert ours["se"] == pytest.approx(frozen["se"], rel=0.15) and ours["se"] != frozen["se"]
    assert s62.ols(d, "ego", "what", thw) == frozen                                                        # WOMD's keep the errors of the frozen runs


def test_the_second_question_reads_the_responses(result):
    q = result["second_question"]
    assert {h: q[h]["estimate"] for h in ("H2", "H4")} == {h: result["responses"][h]["estimate"] for h in ("H2", "H4")} and q["H3"]["estimate"] == 0.1
    assert q["H3"]["by_its_own_track"]["estimate"] == result["responses"]["H3"]["estimate"] and q["H3"]["by_its_own_track"]["row"] == "other_sign"
    assert q["H3"]["row"] == "undecided" and q["H3"]["adds"] == s62.nh.OWN_TRACK and q["H3"]["detection"] == {"ego": 5} and "by_its_own_track" not in q["H2"]
    assert q["H3"]["minus_womd"]["estimate"] == pytest.approx(0.0) and q["H2"]["minus_womd"]["estimate"] == pytest.approx(0.2)
    assert q["H3"]["by_its_own_track"]["minus_womd"] == result["responses"]["H3"]["minus_womd"]                 # as the SDC's on WOMD


def test_every_odds_ratio_is_set_beside_womds(result):
    ours = s62.every_odds_ratio(result["like_for_like"])
    assert len(ours) == 2 * 2 * 3 + 2 * 8 * 5 * 3 + 2 * 5 * 3 + 2 * 2 * 8 and ours.keys() == s62.every_odds_ratio(REFERENCE["like_for_like"]).keys()
    assert all("over_womd" in r for r in ours.values()) and sum(r["over_womd"] is not None for r in ours.values()) > 100


def test_the_lane_model_holds_the_main_estimate_and_womds_ratios(result):
    main, ours, theirs = result["lane"]["main"]["completed"], s62.lane_ratios(result["lane"]), s62.lane_ratios(REFERENCE["lane"])
    d4 = result["estimators"]["completed"]["beside"]
    assert main["log_odds_ratio"] == pytest.approx(d4["log_odds_ratio"], abs=1e-7) and main["se"] <= d4["se"] == pytest.approx(main["se"], rel=0.1)      # d4: over stretches as well
    assert ours.keys() == theirs.keys() and len(ours) == 2 * 2 * 3 * 3 + 3 * 2 * 2 * 3
    assert all("over_womd" in r for r in ours.values()) and all(r["log_odds_ratio"] is None for r in ours.values())       # nobody in the ego's lane here
    assert result["lane"]["lane"]["behind_15_45_m"]["map"]["rows_at_instants_with_an_event"]["neighbour"] > 100


def test_the_planted_odds_ratios_come_out_where_they_were_planted(result):
    main, steps = result["first_question"]["N1"], result["like_for_like"]["steps"]["registered"]
    assert all(r["ci95"][0] < 2.0 < r["ci95"][1] for r in result["estimators"]["completed"].values()) and main["ci95"][0] < 2.0 < main["ci95"][1]
    assert result["registered"]["odds_ratio"] < steps["outside_junctions"]["all_followers"]["odds_ratio"]
    assert steps["outside_junctions"]["all_followers"]["events_in_those_strata"]["hdv"] > main["events_in_those_strata"]["human_beside_sdc"]      # two of four followers


def test_lost_records_raise_the_registered_estimate_and_are_made_up_for(result):
    bad = analysed(lost=True)
    design, how = "beside_sdc", "conditional_logit"
    truth, seen = (r["like_for_like"]["designs"]["all_rows"][design] for r in (result, bad))
    assert truth["completed"][how]["log_odds_ratio"] == truth["completed_unweighted"][how]["log_odds_ratio"]       # nothing lost, nothing to make up for
    assert seen["completed_unweighted"][how]["log_odds_ratio"] > truth["completed"][how]["log_odds_ratio"] + 0.5
    assert abs(seen["completed"][how]["log_odds_ratio"] - truth["completed"][how]["log_odds_ratio"]) < 0.15
    assert bad["registered"]["log_odds_ratio"] > result["registered"]["log_odds_ratio"] + 0.5


def test_cities_add_up_and_use_the_records_of_all(result):
    whole, cities = result["first_question"]["N1"], list(result["by_city"].values())
    assert {k: sum(c["events_in_those_strata"][k] for c in cities) for k in ("sdc", "human_beside_sdc", "human_elsewhere")} == whole["events_in_those_strata"]
    logs = [c["log_odds_ratio"] for c in cities]
    assert min(logs) < whole["log_odds_ratio"] < max(logs) and not any("few" in c for c in cities)
    assert sum(c["units_with_one"] for c in cities) >= result["taken_apart"]["units_with_a_cut_in"]


def test_a_city_with_few_cut_ins_is_marked(comparison):
    r = s62.by_city(comparison, pd.Series(np.where(np.arange(2400) < 16, "small", "large"), index=range(2400)))
    s62.mark_few(r)
    assert min(list(r["small"]["events_in_those_strata"].values())[:2]) < s62.LEAST and r["small"]["few"] and "few" not in r["large"]
    assert r["large"]["log_odds_ratio"] == comparison.odds(s62.nh.PRIMARY, among=(comparison.rows["uid"] >= 16).to_numpy())["log_odds_ratio"]


def test_difference_from_womd(result):
    r = result["responses"]["H2"]["minus_womd"]
    assert r["estimate"] == pytest.approx(0.2) and r["se"] == pytest.approx(0.13)
    assert r["ci95"] == [round(0.2 - 1.96 * 0.13, 4), round(0.2 + 1.96 * 0.13, 4)]
    near = result["responses_near_the_ego"]["within_15_m"]
    assert near["H4"]["minus_womd"] is None
    assert near["H2"]["minus_womd"]["estimate"] == pytest.approx(0.3 - REFERENCE["near"]["within_15_m"]["H2"]["estimate"])


def test_womd_reference_reads_the_results_as_they_are_stored():
    d = json.loads((REPO / "results" / "dev" / "cutin_checks.json").read_text())
    registered = REFERENCE["like_for_like"]["steps"]["registered"]["all_rows"]["all_followers"]
    assert REFERENCE["H"]["H1"]["estimate"] == pytest.approx(registered["log_odds_ratio"], abs=1e-9)
    assert REFERENCE["like_for_like"] == d["post_hoc_h1_like_for_like"] and set(REFERENCE["H"]) == {"H1", "H2", "H3", "H4", "H5"}
    assert list(REFERENCE["near"]) == ["all", "within_15_m", "within_30_m", "within_45_m"]


def test_womd_results_under_a_deviation_come_first(tmp_path):
    for name in ("confirmatory.json", "cutin_checks.D3.json", "headway_recovery.json", "headway_recovery.D4.json", "lane_match.D5.json"):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match="cutin_checks.D4.json"):
        s62.womd_files(tmp_path)
    (tmp_path / "cutin_checks.D4.json").touch()
    assert "lane" in s62.womd_files(tmp_path)
    assert [p.name for p in s62.womd_files(tmp_path).values()] == ["confirmatory.json", "cutin_checks.D4.json", "headway_recovery.D4.json",
                                                                 "lane_match.D5.json"]


def test_without_deviation_d5_the_lane_has_no_counterpart(tmp_path):
    for f in s62.womd_files(REPO / "results" / "dev").values():
        if f.name != "lane_match.json":
            (tmp_path / f.name).write_text(f.read_text())
    assert s62.womd_reference(tmp_path) == {**REFERENCE, "lane": None}


def test_the_mean_of_womds_two_samples():
    assert REFERENCE["both"] is None
    r = s62.womd_reference(s62.WOMD, s62.WOMD_ALSO)
    assert s62.counterpart(r["like_for_like"], "completed")["ci95"] == pytest.approx([1.125, 1.582], abs=0.001)
    assert r["both"]["completed"]["odds_ratio"] == pytest.approx(1.353, abs=0.001) and r["both"]["completed"]["ci95"] == pytest.approx([1.161, 1.577], abs=0.002)


def test_logs_shared_with_mini_are_pinned_by_name():
    m = json.loads(s62.IN_MINI.read_text())
    assert (len(m["val"]), len(m["test"])) == (10, 10) and len(set(m["val"] + m["test"])) == 20
    assert s62.IN_MINI.is_relative_to(paths.CODE)


def test_inputs_lists_every_table(tmp_path):
    for f in ("store/index/nuplan_seg.parquet", "links/nuplan_seg.parquet", "store/nuplan_seg/tracks/part-100.parquet",
              "store/nuplan_seg/maps/part-100.parquet",
              *(f"derived/v1/{table}/nuplan_seg/part-100.parquet" for table in ("events", "opportunity", "attempts", "records"))):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).touch()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in s62.inputs(tmp_path)) == sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))


def test_the_hashes_of_womds_tables_do_not_bind_nuplans(tmp_path, monkeypatch):
    nup = [tmp_path / f"derived/v1/{table}/nuplan_seg/part-000.parquet" for table in ("opportunity", "attempts", "records")]
    d = pd.DataFrame({"uid": np.array([make_uid("nuplan_seg", 0, 0)] * 2), "dev": [False, False]})
    for p in nup:
        p.parent.mkdir(parents=True)
        (d.assign(**dict.fromkeys(set(s62.s46.RAW) - set(d), 0)) if p.parents[1].name == "opportunity" else d).to_parquet(p)
    before = s62.s46.as_pinned
    with s62.in_place_of_womd(tmp_path):
        assert [len(x) for x in s62.s46.companions(str(nup[0]), None)] == [2, 2, 2]
    assert s62.s46.as_pinned is before
    monkeypatch.setattr(sample, "name", lambda: "confirm")
    with pytest.raises(ValueError, match="attempt_tables.json"):
        s62.s46.as_pinned(nup[1])

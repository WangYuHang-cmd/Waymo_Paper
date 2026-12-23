"""scripts/s62_nuplan_h1.py: the planned output from synthetic rows, the WOMD reference values and the list of inputs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import paths, sample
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


def part(d: pd.DataFrame, lost: bool = False) -> s62.nh.Part:
    """The rows `d` with the tables that go with them: every row has a cutter of its own at t = 2 s, whose attempt starts 0.1 s
    later, touches the line at 3 s and ends in a lane change where y = 1; one attempt in five more turns back. lost: the records of
    half of the cutters ahead of human followers end 0.5 s after their row, and take cut-ins and attempts with them."""
    d = d.reset_index(drop=True)
    d = d.assign(cutter_id=100 + np.arange(len(d)), t=2.0, side="left", lane_b=1, lag_dist=d["lag_gap"] + 5.0)
    gone = lost & (d["sdc"] == 0) & (np.arange(len(d)) % 2 == 0)
    d["y"] = np.where(gone, 0, d["y"])
    tries = d[(d["y"] == 1) | ((d["cutter_id"] % 25 == 0) & ~gone)]
    done = (tries["y"] == 1).to_numpy()
    att = pd.DataFrame({"uid": tries["uid"], "cutter_id": tries["cutter_id"], "side": "left", "t_on": 2.1, "t_reach": 3.0, "t_end": 5.0,
                        "corridor_b": [[1]] * len(tries), "reach_max": np.where(done, 2.0, 0.1), "outcome": np.where(done, "completed", "returned")})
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


def analysed(lost: bool) -> dict:
    d = rows(2400, 1, junction_odds=0.5)
    uid = pd.Index(range(2400))
    resp = {h: {"estimate": 0.3, "se": 0.12, "n_sdc": 5, "n_hdv": 9} for h in ("H2", "H3", "H4", "H5")}
    near = {limit: {h: {"n_sdc": 1, "n_hdv": 9} if h == "H4" else dict(r) for h, r in resp.items()} for limit in REFERENCE["near"]}
    reference = {**REFERENCE, "H": {h: {"estimate": 0.5 if h == "H1" else 0.1, "se": 0.05} for h in ("H1", "H2", "H3", "H4", "H5")}}
    return s62.analyse((part(d[(d["uid"] >= a) & (d["uid"] < a + 600)], lost) for a in range(0, 2400, 600)), (resp, near),
                       pd.Series(uid // 8, index=uid), pd.Series(np.where(uid % 3 == 0, "boston", "las_vegas"), index=uid), reference, lanes)


@pytest.fixture(scope="module", autouse=True)
def few_draws():
    before, s62.nh.BOOT = s62.nh.BOOT, 200
    yield
    s62.nh.BOOT = before


@pytest.fixture(scope="module")
def result(few_draws) -> dict:
    return analysed(lost=False)


def test_every_planned_block_is_there(result):
    assert list(result) == ["family", "registered", "like_for_like", "beyond_the_lane", "lane", "by_city", "attempts", "rows", "responses", "responses_near_the_ego"]
    assert list(result["family"]["tests"]) == ["N1", "N2", "reading"]
    assert set(result["by_city"]) == {"boston", "las_vegas"} and set(result["responses"]) == {"H2", "H3", "H4", "H5"}
    json.dumps(result)


def test_the_family_is_the_main_comparison_of_deviation_d4(result):
    assert result["family"]["estimate"] == "outside_junctions / beside_sdc / completed / conditional_logit"
    tests = result["family"]["tests"]
    r, womd = (x["designs"]["outside_junctions"]["beside_sdc"]["completed"]["conditional_logit"] for x in (result["like_for_like"], REFERENCE["like_for_like"]))
    assert (tests["N1"]["log_odds_ratio"], tests["N1"]["se"]) == (r["log_odds_ratio"], r["se"])
    assert tests["N2"]["log_ratio"] == r["over_womd"]["log_ratio"] == pytest.approx(r["log_odds_ratio"] - womd["log_odds_ratio"])
    assert tests["N2"]["womd"]["log_odds_ratio"] == womd["log_odds_ratio"]
    assert result["registered"]["over_womd"]["log_ratio"] == pytest.approx(result["registered"]["log_odds_ratio"] - 0.5)


def test_every_odds_ratio_is_set_beside_womds(result):
    ours = s62.every_odds_ratio(result["like_for_like"])
    assert len(ours) == 2 * 2 * 3 + 2 * 8 * 5 * 3 + 2 * 5 * 3 and ours.keys() == s62.every_odds_ratio(REFERENCE["like_for_like"]).keys()
    assert all("over_womd" in r for r in ours.values()) and sum(r["over_womd"] is not None for r in ours.values()) > 100


def test_the_main_estimate_over_the_control_of_the_lane():
    def like(main, lane):
        def cells(b):
            return {"outside_junctions": {"completed": {"conditional_logit": {"log_odds_ratio": b, "se": 0.3}}}}
        return {"designs": {"outside_junctions": {"beside_sdc": cells(main)["outside_junctions"]}}, "lane_control": cells(lane)}
    r = s62.beyond_the_lane(like(0.9, 0.2), like(0.4, 0.5))
    assert [r["log_ratio"], r["womd"]["log_ratio"], r["over_womd"]["log_ratio"]] == pytest.approx([0.7, -0.1, 0.8])
    assert [r["se"], r["over_womd"]["se"]] == pytest.approx([0.3 * 2 ** 0.5, 0.6])
    assert s62.beyond_the_lane(like(0.9, None), like(0.4, 0.5)) is None


def test_the_lane_model_holds_the_main_estimate_and_womds_ratios(result):
    main, ours, theirs = result["lane"]["main"]["completed"], s62.lane_ratios(result["lane"]), s62.lane_ratios(REFERENCE["lane"])
    n1 = result["family"]["tests"]["N1"]
    assert (main["log_odds_ratio"], main["se"]) == (pytest.approx(n1["log_odds_ratio"], abs=1e-7), pytest.approx(n1["se"], rel=1e-6))
    assert ours.keys() == theirs.keys() and len(ours) == 2 * 2 * 3 * 3 + 3 * 2 * 2 * 3
    assert all("over_womd" in r for r in ours.values()) and all(r["log_odds_ratio"] is None for r in ours.values())       # nobody in the ego's lane here
    assert result["lane"]["lane"]["behind_15_45_m"]["map"]["rows_at_instants_with_an_event"]["neighbour"] > 100


def test_the_planted_odds_ratios_come_out_where_they_were_planted(result):
    main, steps = result["family"]["tests"]["N1"], result["like_for_like"]["steps"]["registered"]
    assert main["ci95"][0] < 2.0 < main["ci95"][1]
    assert result["registered"]["odds_ratio"] < steps["outside_junctions"]["all_followers"]["odds_ratio"]
    assert steps["outside_junctions"]["all_followers"]["events_in_those_strata"]["hdv"] > main["events_in_those_strata"]["hdv"]      # two of four followers


def test_lost_records_raise_the_registered_estimate_and_are_made_up_for(result):
    bad = analysed(lost=True)
    _, design, _, how = s62.nh.PRIMARY
    truth, seen = (r["like_for_like"]["designs"]["all_rows"][design] for r in (result, bad))
    assert truth["completed"][how]["log_odds_ratio"] == truth["completed_unweighted"][how]["log_odds_ratio"]       # nothing lost, nothing to make up for
    assert seen["completed_unweighted"][how]["log_odds_ratio"] > truth["completed"][how]["log_odds_ratio"] + 0.5
    assert abs(seen["completed"][how]["log_odds_ratio"] - truth["completed"][how]["log_odds_ratio"]) < 0.15
    assert bad["registered"]["log_odds_ratio"] > result["registered"]["log_odds_ratio"] + 0.5


def test_cities_add_up_and_use_the_records_of_all(result):
    whole, cities = result["family"]["tests"]["N1"], list(result["by_city"].values())
    assert {k: sum(c["events_in_those_strata"][k] for c in cities) for k in ("sdc", "hdv")} == whole["events_in_those_strata"]
    logs = [c["log_odds_ratio"] for c in cities]
    assert min(logs) < whole["log_odds_ratio"] < max(logs)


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

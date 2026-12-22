"""womdcut/nuplan_h1.py: the analysis of nuPlan by the frozen WOMD code (rows are synthetic)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import events, paths, sample, store
from womdcut import nuplan_h1 as nh
from womdcut.scenario import make_uid

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parents[1] / "scripts" / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s46 = s50.s46


def rows(n_seg: int = 400, odds: float = 2.0, seed: int = 1, per_drive: int = 8) -> tuple[pd.DataFrame, pd.Series]:
    """Opportunity rows of n_seg segments: per segment follower 0 (the ego) and four others, 12 rows each, base rate 6% with a segment
    effect; the ego's odds are `odds` times the others'. Returns the rows and uid -> drive."""
    rng = np.random.default_rng(seed)
    uid = np.repeat(np.arange(1000, 1000 + n_seg), 60)
    follower = np.tile(np.repeat(np.arange(5), 12), n_seg)
    base = np.repeat(rng.normal(math.log(0.06 / 0.94), 0.5, n_seg), 60)
    gap, v = rng.uniform(0.5, 50, uid.size), rng.uniform(3, 25, uid.size)
    p = 1 / (1 + np.exp(-(base + math.log(odds) * (follower == 0) - 0.01 * gap)))
    d = pd.DataFrame({"uid": uid, "follower_id": follower, "sdc": (follower == 0).astype(int), "y": (rng.random(uid.size) < p).astype(int),
                      "lag_gap": gap, "v_c": v, "weight": 1.0, "sdc_dist": rng.uniform(0, 80, uid.size),
                      "mining": np.where(rng.random(uid.size) < 0.1, "one", "neither"), "cutter_is_sdc": False})
    drive = pd.Series([f"d{(u - 1000) // per_drive}" for u in range(1000, 1000 + n_seg)], index=range(1000, 1000 + n_seg))
    return d, drive


def split_parts(d: pd.DataFrame, size: int = 90) -> list[pd.DataFrame]:
    u = pd.unique(d["uid"])
    return [d[d["uid"].isin(u[i:i + size])] for i in range(0, u.size, size)]


def test_one_cluster_per_segment_is_h1_of_s50_draw_for_draw():
    d, _ = rows()
    ours = nh.odds_ratio(s46, [nh.segment_sums(s46, p) for p in split_parts(d)], pd.Series(d["uid"].unique(), index=d["uid"].unique()))
    theirs = s50._mh(d)
    assert ours["log_odds_ratio"] == pytest.approx(theirs["estimate"], abs=1e-12)
    assert ours["se"] == pytest.approx(theirs["se"], abs=1e-12)
    assert (ours["n_ref"], ours["n_human"], ours["segments"]) == (theirs["n_sdc"], theirs["n_hdv"], theirs["segments"])


def test_drive_clusters_equal_s50_and_widen_the_interval_when_drives_differ():
    d, drive = rows()
    ours = nh.odds_ratio(s46, [nh.segment_sums(s46, p) for p in split_parts(d)], drive)
    theirs = s50.mh_clustered(d, (), drive)
    assert (ours["log_odds_ratio"], ours["se"]) == (pytest.approx(theirs["estimate"], abs=1e-12), pytest.approx(theirs["se"], abs=1e-12))
    assert ours["clusters"] == drive.nunique()
    # the odds ratio differs between drives (1 or 4): only the drive bootstrap shows it
    a, da = rows(200, 1.0, 2)
    b, _ = rows(200, 4.0, 3)
    b["uid"] += 1000
    mix = pd.concat([a, b], ignore_index=True)
    two = pd.Series(np.repeat(["low", "high"], 200), index=[*range(1000, 1200), *range(2000, 2200)])
    sums = [nh.segment_sums(s46, mix)]
    alone = pd.Series(two.index, index=two.index)
    assert nh.odds_ratio(s46, sums, two)["se"] > 2 * nh.odds_ratio(s46, sums, alone)["se"]
    assert da.nunique() == 25


@pytest.mark.parametrize("odds", [1.0, 2.0])
def test_a_planted_odds_ratio_is_recovered(odds):
    d, drive = rows(3000, odds, 5)
    r = nh.odds_ratio(s46, [nh.segment_sums(s46, p) for p in split_parts(d, 500)], drive)
    assert r["ci95"][0] < odds < r["ci95"][1] and r["se"] < 0.08


def test_segments_must_not_cross_parts_and_need_a_cluster():
    d, drive = rows(20)
    halves = [nh.segment_sums(s46, d.iloc[:90]), nh.segment_sums(s46, d.iloc[90:])]
    with pytest.raises(ValueError, match="two parts"):
        nh.odds_ratio(s46, halves, drive)
    with pytest.raises(ValueError, match="no cluster"):
        nh.odds_ratio(s46, [nh.segment_sums(s46, d)], drive.iloc[1:])


def test_no_cut_in_ahead_of_the_reference_gives_no_estimate():
    d, drive = rows(20)
    r = nh.odds_ratio(s46, [nh.segment_sums(s46, d.assign(y=d["y"] * (1 - d["sdc"])))], drive)
    assert r["log_odds_ratio"] is None and r["n_ref"] == 0


def est(odds: float, se: float) -> dict:
    return {"log_odds_ratio": math.log(odds), "se": se}


WOMD = est(1.667, 0.0476)


@pytest.mark.parametrize(("nuplan", "n1", "n2", "row"), [
    (est(1.00, 0.06), "equivalent", "difference", "not_with_look_or_viewpoint"),
    (est(1.65, 0.06), "difference", "no difference shown", "not_specific_to_the_sdc"),
    (est(1.30, 0.06), "difference", "difference", "part_with_look_or_viewpoint"),
    (est(1.10, 0.20), "inconclusive", "no difference shown", "inconclusive_or_opposite"),
    (est(0.70, 0.06), "difference", "difference", "inconclusive_or_opposite"),
    (est(1.15, 0.04), "difference", "difference", "part_with_look_or_viewpoint"),      # different and inside the bounds: a difference
    (est(1.00, 0.16), "inconclusive", "difference", "inconclusive_or_opposite")])       # not different, 90% interval too wide
def test_decisions_and_reading(nuplan, n1, n2, row):
    f = nh.family(nuplan, WOMD)
    assert (f["N1"]["decision"], f["N2"]["decision"], f["reading"]["row"]) == (n1, n2, row)


def test_holm_over_the_two_tests():
    f = nh.family(est(1.16, 0.07), WOMD)                       # p1 = 0.034, p2 = 2e-5
    assert f["N1"]["p"] < 0.05 and f["N1"]["p_holm"] == pytest.approx(f["N1"]["p"])       # the larger p is not multiplied
    g = nh.family(est(1.16, 0.07), est(1.30, 0.10))            # both near: the smaller one doubles, the other follows
    p = sorted([g["N1"]["p"], g["N2"]["p"]])
    assert sorted([g["N1"]["p_holm"], g["N2"]["p_holm"]])[0] == pytest.approx(min(1.0, 2 * p[0]))
    assert nh.holm([0.04, 0.03]) == [0.06, 0.06] and nh.holm([0.01, 0.04]) == [0.02, 0.04]


def test_ratio_of_two_independent_odds_ratios():
    r = nh.ratio(est(1.0, 0.03), est(2.0, 0.04))
    assert r["ratio"] == 0.5 and r["se"] == pytest.approx(0.05)
    assert r["ci95"] == [round(0.5 * math.exp(-1.96 * 0.05), 4), round(0.5 * math.exp(1.96 * 0.05), 4)]


def test_standardised_ratio_uses_womd_weights_and_names_missing_bands():
    womd = {"a": {**est(2.0, 0.1), "n_ref": 300}, "b": {**est(1.0, 0.1), "n_ref": 100}, "c": {**est(1.0, 0.1), "n_ref": 50}}
    nup = {"a": {**est(1.0, 0.2), "n_ref": 5}, "b": {**est(1.0, 0.2), "n_ref": 500}, "c": {"log_odds_ratio": None, "se": None, "n_ref": 0}}
    r = nh.standardised_ratio(nup, womd)
    assert r["bands"] == ["a", "b"] and r["left_out"] == ["c"] and r["weights"] == [0.75, 0.25]
    assert r["log_ratio"] == pytest.approx(-0.75 * math.log(2)) and r["se"] == pytest.approx(math.sqrt(0.05 * (0.75 ** 2 + 0.25 ** 2)))


def test_h1_rows_keep_the_sample_of_h1():
    d, _ = rows(30)
    x = nh.h1_rows(d, {1003, 1004})
    assert (x["mining"] == "neither").all() and x["sdc_dist"].max() <= 60 and not x["uid"].isin([1003, 1004]).any()
    assert len(x) == ((d["mining"] == "neither") & (d["sdc_dist"] <= 60) & ~d["uid"].isin([1003, 1004])).sum()


def test_scrambled_labels_show_nothing_about_the_ego():
    d, drive = rows(3000, 6.0, 7)
    x = nh.scramble(d, np.random.default_rng(0))
    assert not (x["follower_id"] == 0).any() and len(x) == (d["sdc"] == 0).sum()            # the ego's rows are gone
    marked = x[x["sdc"] == 1].groupby("uid")["follower_id"].nunique()
    assert (marked == 1).all() and len(marked) == 3000
    assert set(x.loc[x["sdc"] == 1, "follower_id"]) == {1, 2, 3, 4}
    r = nh.odds_ratio(s46, [nh.segment_sums(s46, x)], drive)
    assert r["ci95"][0] < 1.0 < r["ci95"][1]
    y = nh.scramble(d.assign(y=np.where(d["sdc"] == 1, 1 - d["y"], d["y"])), np.random.default_rng(0))
    pd.testing.assert_frame_equal(x, y)                                                     # the ego's outcomes do not matter


def test_the_stand_in_of_a_dry_run_is_eligible_in_all_its_rows():
    d, _ = rows(400, 2.0, 8)
    ok = d["follower_id"].isin([2, 3]).to_numpy() | (d["follower_id"].eq(4) & (np.arange(len(d)) % 12 > 0)).to_numpy()
    x = nh.scramble(d, np.random.default_rng(1), ok)
    assert set(x.loc[x["sdc"] == 1, "follower_id"]) == {2, 3} and (x["follower_id"] != 0).all() and "ok" not in x
    none = nh.scramble(d, np.random.default_rng(1), np.zeros(len(d), dtype=bool))
    assert len(none) == len(x) and not none["sdc"].any()


def test_blocks_of_s46_get_intervals_over_drives():
    d, drive = rows(400, 2.0, 9)
    d, per_segment = d.assign(has_lead=0, has_own=0, lead_gap=np.nan, own_thw_f=10.0), pd.Series(drive.index, index=drive.index)
    plain = s46.odds([s46.mh_segments(p) for p in split_parts(d)])
    before = (s46.mh_segments, s46.mh_combine)
    for cluster in (per_segment, drive):
        with nh.clustered(s46, cluster):
            got = s46.odds([s46.mh_segments(p) for p in split_parts(d)])
        want = nh.odds_ratio(s46, [nh.segment_sums(s46, p) for p in split_parts(d)], cluster)
        assert (got["log_odds_ratio"], got["se"]) == (plain["log_odds_ratio"], pytest.approx(want["se"], abs=1e-12))
        assert got["strata_with_both"] == plain["strata_with_both"] and (got == plain) == (cluster is per_segment)
    assert (s46.mh_segments, s46.mh_combine) == before


def test_dataset_switches_the_sample_and_restores_it(tmp_path):
    before = (sample.name, sample.keep, paths.STORE, paths.FAST_DERIVED)
    nup, womd = make_uid("nuplan_seg", 100, 3), make_uid("training_20s", 1, 3)
    with pytest.raises(RuntimeError, match="inside"), nh.dataset("nuplan_seg", tmp_path / "store", tmp_path / "derived"):
        assert sample.name() == sample.split() == "nuplan_seg" and sample.keep(np.array([False, True])).all()
        assert events.default_root().parent == tmp_path / "derived" and store.part_path("nuplan_seg", 1, "tracks").is_relative_to(tmp_path / "store")
        sample.check_split(np.array([nup]))
        with pytest.raises(ValueError, match="training_20s"):
            sample.check_split(np.array([nup, womd]))
        raise RuntimeError("inside")
    assert (sample.name, sample.keep, paths.STORE, paths.FAST_DERIVED) == before

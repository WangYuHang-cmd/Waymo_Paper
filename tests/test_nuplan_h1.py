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
from womdcut import record_loss as rl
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


def est(odds: float, se: float) -> dict:
    return {"log_odds_ratio": math.log(odds), "se": se}


WOMD = est(1.667, 0.0476)


def one(nuplan: dict, womd: dict = WOMD) -> dict:
    return nh.family({"all_rows": nuplan}, {"all_rows": womd})["all_rows"]


@pytest.mark.parametrize(("nuplan", "womd", "n1", "n2", "row"), [
    (est(1.00, 0.06), WOMD, "equivalent", "difference", "none_unlike_womd"),
    (est(1.00, 0.06), est(1.10, 0.09), "equivalent", "no difference shown", "none_womd_no_different"),
    (est(1.65, 0.06), WOMD, "difference", "no difference shown", "not_specific_to_the_sdc"),
    (est(1.30, 0.06), WOMD, "difference", "difference", "part_with_look_or_viewpoint"),
    (est(1.65, 0.06), est(1.00, 0.09), "difference", "difference", "larger_than_womd"),
    (est(1.10, 0.20), WOMD, "inconclusive", "no difference shown", "undecided"),
    (est(0.70, 0.06), WOMD, "difference", "difference", "below_one"),
    (est(1.15, 0.04), WOMD, "difference", "difference", "part_with_look_or_viewpoint"),      # different and inside the bounds: a difference
    (est(1.00, 0.16), WOMD, "inconclusive", "difference", "undecided")])                       # not different, 90% interval too wide
def test_decisions_and_reading(nuplan, womd, n1, n2, row):
    f = one(nuplan, womd)
    assert (f["N1"]["decision"], f["N2"]["decision"], f["reading"]["row"]) == (n1, n2, row)
    assert set(nh.READINGS) >= {row}


def test_holm_over_the_tests_of_both_sets_of_rows():
    f = one(est(1.16, 0.07))                                   # p1 = 0.034, p2 = 2e-5
    assert f["N1"]["p"] < 0.05 and f["N1"]["p_holm"] == pytest.approx(f["N1"]["p"])       # the larger p is not multiplied
    assert nh.holm([0.04, 0.03]) == [0.06, 0.06] and nh.holm([0.01, 0.04]) == [0.02, 0.04]
    both = nh.family({"all_rows": est(1.16, 0.07), "outside_junctions": est(1.5, 0.15)}, {"all_rows": WOMD, "outside_junctions": est(1.5, 0.1)})
    p = [both[rows][n]["p"] for rows in ("all_rows", "outside_junctions") for n in ("N1", "N2")]
    assert [both[rows][n]["p_holm"] for rows in ("all_rows", "outside_junctions") for n in ("N1", "N2")] == pytest.approx(nh.holm(p))
    assert both["all_rows"]["N1"]["p_holm"] == pytest.approx(2 * p[0]) and both["all_rows"]["N1"]["decision"] == "inconclusive"      # third of four


def test_ratio_of_two_independent_odds_ratios():
    r = nh.ratio(est(1.0, 0.03), est(2.0, 0.04))
    assert r["ratio"] == 0.5 and r["se"] == pytest.approx(0.05)
    assert r["ci95"] == [round(0.5 * math.exp(-1.96 * 0.05), 4), round(0.5 * math.exp(1.96 * 0.05), 4)]


def test_h1_rows_keep_the_sample_of_h1():
    d, _ = rows(30)
    x = nh.h1_rows(d, {1003, 1004})
    assert (x["mining"] == "neither").all() and x["sdc_dist"].max() <= 60 and not x["uid"].isin([1003, 1004]).any()
    assert len(x) == ((d["mining"] == "neither") & (d["sdc_dist"] <= 60) & ~d["uid"].isin([1003, 1004])).sum()


def test_scrambled_labels_show_nothing_about_the_ego():
    d, _ = rows(3000, 6.0, 7)
    x = nh.scramble(d, np.random.default_rng(0))
    assert not (x["follower_id"] == 0).any() and len(x) == (d["sdc"] == 0).sum()            # the ego's rows are gone
    marked = x[x["sdc"] == 1].groupby("uid")["follower_id"].nunique()
    assert (marked == 1).all() and len(marked) == 3000
    assert set(x.loc[x["sdc"] == 1, "follower_id"]) == {1, 2, 3, 4}
    assert s46.mantel_haenszel(d, 200)["ci"][0] > 3 and s46.mantel_haenszel(x, 200)["ci"][0] < 1.0 < s46.mantel_haenszel(x, 200)["ci"][1]
    y = nh.scramble(d.assign(y=np.where(d["sdc"] == 1, 1 - d["y"], d["y"])), np.random.default_rng(0))
    pd.testing.assert_frame_equal(x, y)                                                     # the ego's outcomes do not matter


def test_the_stand_in_of_a_dry_run_has_only_its_eligible_rows():
    d, _ = rows(400, 2.0, 8)
    ok = pd.Series(d["follower_id"].isin([2, 3]).to_numpy() | (d["follower_id"].eq(4) & (np.arange(len(d)) % 12 > 0)).to_numpy(), index=d.index)
    x = nh.scramble(d, np.random.default_rng(1), ok.to_numpy())
    stand_in = x["sdc"] == 1
    assert set(x.loc[stand_in, "follower_id"]) == {2, 3, 4} and ok[x.index[stand_in]].all() and (x["follower_id"] != 0).all()
    chosen = pd.MultiIndex.from_frame(x.loc[stand_in, ["uid", "follower_id"]])
    was = pd.MultiIndex.from_frame(d[["uid", "follower_id"]]).isin(chosen)
    assert sorted(x.index) == sorted(d.index[(d["sdc"] == 0) & (~was | ok)])                 # all others keep all their rows
    none = nh.scramble(d, np.random.default_rng(1), np.zeros(len(d), dtype=bool))
    assert len(none) == (d["sdc"] == 0).sum() and not none["sdc"].any()


def test_the_stand_in_of_a_dry_run_is_not_drawn_by_its_cut_ins():
    """A cut-in ends the rows of its follower here, and only the first ten of up to twenty steps are eligible."""
    rng, n = np.random.default_rng(5), 4000 * 3
    end = np.minimum(rng.geometric(0.05, n), 20)                                            # number of rows of each follower
    who = np.repeat(np.arange(n), end)
    step = np.arange(len(who)) - np.repeat(np.cumsum(end) - end, end)
    d = pd.DataFrame({"uid": who // 3, "follower_id": who % 3 + 1, "sdc": 0, "cutter_is_sdc": False,
                      "y": ((step == end[who] - 1) & (end[who] < 20)).astype(int), "step": step})
    x = nh.scramble(d, np.random.default_rng(6), (d["step"] < 10).to_numpy())
    x = x[x["step"] < 10]
    rate = x.groupby("sdc")["y"].mean()
    assert x.groupby("sdc")["y"].sum().min() > 1500 and abs(math.log(rate[1] / rate[0])) < 0.1


def test_a_dry_run_puts_a_follower_beside_the_reference_in_its_place():
    d, _ = rows(400, 2.0, 9)
    group = np.array([0, 1, 1, 2, 3])[d["follower_id"]]                     # followers 1 and 2 are beside the ego
    x = d.assign(group=group, cell=group * len(rl.DISTANCES) + np.arange(len(d)) % len(rl.DISTANCES), lon=0.0)
    e, z = nh.relabelled(d, x, np.random.default_rng(2))
    assert (e.index == z.index).all() and (e["sdc"] == z["sdc"]).all() and not (e["follower_id"] == 0).any()
    assert set(e.loc[e["sdc"] == 1, "follower_id"]) == {1, 2} and e.loc[e["sdc"] == 1, "uid"].nunique() == 400
    assert (z.loc[z["sdc"] == 1, "group"] == 0).all() and (z.loc[z["sdc"] == 0, "group"] == group[z.index[z["sdc"] == 0]]).all()
    assert (z["cell"] // len(rl.DISTANCES) == z["group"]).all() and (z["cell"] % len(rl.DISTANCES) == z.index % len(rl.DISTANCES)).all()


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

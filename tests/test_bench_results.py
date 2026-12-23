"""womdcut.bench_results: the estimates equal those of womdcut.like_for_like for one draw and equal weights, and plain
loops for several draws and unequal ones; in scenes with a planted loss of records and a planted effect of the
followers' place, each design shows what it should; blocks are drawn as a whole; statements, responses and coverage by
hand."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_like_for_like as d4  # noqa: E402

from womdcut import bench_results as br  # noqa: E402
from womdcut import like_for_like as lfl  # noqa: E402
from womdcut import record_loss as rl  # noqa: E402

ONE = dict.fromkeys(("complete", "range", "womd", "published"), 1)
H1 = {"estimate": 0.5, "se": 0.05}


def stored(x: pd.DataFrame, setting: str, draw: int = 0) -> pd.DataFrame:
    """Rows of record_loss.columns() as the table `rows` of the bench, every event with the follower that its row
    names."""
    ahead = x["sdc"].to_numpy() == 1
    flags = {c: x[c].to_numpy(bool) for c in ("sdc", "y", "near", "inside", "lost")}
    return x.assign(**flags, band=x["gb"] * lfl.SPEEDS + x["vb"], cut_in_ahead=ahead, attempt_ahead=ahead, setting=setting, draw=draw)


def scenes_of(rows: pd.DataFrame, per_run: int = 60) -> pd.DataFrame:
    """One window for each uid, 10 s apart, `per_run` in a run."""
    uid = np.unique(rows["uid"])
    k = np.arange(len(uid))
    return pd.DataFrame({"uid": uid, "site": "a", "run": k // per_run, "vehicle": k, "t0": 10.0 * (k % per_run), "weight": 1.0, "random": True,
                         "cover_ahead": 120.0, "cover_behind": 120.0})


def in_parts(rows: pd.DataFrame, n: int = 3):
    """What read_out takes: the rows in `n` parts, scenes whole."""
    part = rows["uid"].to_numpy() % n
    return lambda: (rows[part == k] for k in range(n))


# ---- the same as D4's module, and as plain loops --------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_one_draw_with_equal_weights_gives_the_numbers_of_like_for_like(seed: int) -> None:
    x = d4.some(seed).assign(junction=0)
    rows = pd.concat([stored(x, "womd"), stored(d4.some(seed + 10), "complete")], ignore_index=True)
    scenes = scenes_of(rows)
    acc: dict = {}
    for q in in_parts(x)():
        lfl.collect(acc, q)
    want = lfl.result(acc, 20)
    got, o, records = br.analyse(in_parts(rows), scenes, np.ones(len(scenes)), H1, ONE, br.resampling(scenes))
    assert rl.summary(records["womd"]) == want["records"]
    ors = got["odds_ratios"]["womd"]
    for name, design in br.LIKE_FOR_LIKE.items():
        for outcome in ("completed", "completed_unweighted", "attempts"):
            w = want["designs"]["all_rows"][design][outcome]["mantel_haenszel"]
            assert ors[name][outcome]["odds_ratio"]["log"] == pytest.approx(w["log_odds_ratio"], abs=1e-5), (name, outcome)
            assert ors[name][outcome]["events"] == list(w["events_in_those_strata"].values())
    w = want["steps"]["registered"]["all_rows"]["all_followers"]
    assert ors["registered"]["completed_unweighted"]["odds_ratio"]["log"] == pytest.approx(w["log_odds_ratio"], abs=1e-5)
    n = got["counts"]["womd"]
    assert sum(n["rows"].values()) == len(x) and n["cut_ins"]["sdc"] == x.loc[x["group"] == 0, "y"].sum()
    assert sum(n["near_rows"].values()) == x["near"].sum() and sum(n["attempts"].values()) == np.isfinite(x["touch"]).sum()
    # the conditional logits: like_for_like's own ones, the scenes as clusters
    places, fits = br.logits(in_parts(rows), scenes, np.ones(len(scenes)), records, np.arange(len(scenes)))
    for outcome in ("completed", "attempts"):
        for place, w in want["by_place"]["all_rows"][outcome].items():
            assert places["womd"][outcome][place]["events"] == w["events"]
            if w.get("log_odds_ratio") is not None:
                assert places["womd"][outcome][place]["log_odds_ratio"] == pytest.approx(w["log_odds_ratio"], abs=1e-5)
                assert places["womd"][outcome][place]["se"] == pytest.approx(w["se"], abs=1e-5)
        w = want["designs"]["all_rows"]["beside_sdc"][outcome]["conditional_logit"]
        assert fits["womd"][outcome]["log_odds_ratio"] == pytest.approx(w["log_odds_ratio"], abs=1e-5)


def slow_curve(left: np.ndarray, lost: np.ndarray, w: np.ndarray) -> list[float]:
    """S(k / 10 s), k = 0, 1, ...: the product over the intervals before of 1 - lost / at risk."""
    k = [int((v + rl.TOL) / rl.STEP) for v in left]
    s = [1.0]
    for i in range(rl.N):
        at_risk = sum(q for q, e in zip(w, k, strict=True) if e >= i)
        gone = sum(q for q, e, m in zip(w, k, lost, strict=True) if e == i and m)
        s.append(s[-1] * (1 - gone / at_risk if at_risk else 1.0))
    return s


def test_draws_and_scene_weights_against_plain_loops() -> None:
    rng = np.random.default_rng(5)
    rows = pd.concat([*(stored(d4.some(s, n=800, n_seg=12), "womd", draw=k) for k, s in enumerate((3, 4, 5))),
                      stored(d4.some(6, n=800, n_seg=12), "complete")], ignore_index=True)
    rows["cut_in_ahead"] ^= rng.random(len(rows)) < 0.3                     # some have another follower in `complete`
    scenes = scenes_of(rows)
    weight = rng.uniform(0.1, 2.0, len(scenes))
    records, _ = br.collect(in_parts(rows), scenes, weight)
    sums, events = br.scene_sums(in_parts(rows), scenes, weight, records)
    of = dict(zip(scenes["uid"], weight, strict=True))
    x = rows[rows["setting"] == "womd"]
    x = x.assign(w=x["uid"].map(of))
    curve = {("cell", c): slow_curve(g["left"], g["lost"], g["w"]) for c, g in x.groupby("cell")}
    line = x[x["near"] & (x["touch"] <= x["left"])]
    curve |= {("after", c): slow_curve(g["left"] - g["touch"], g["lost"], g["w"]) for c, g in line.groupby("group")}

    def stays(key: tuple, tau: float) -> float:
        i = int(tau / rl.STEP + 1e-9)
        s = curve[key]
        return s[i] + (s[i + 1] - s[i]) * (tau / rl.STEP - i)

    def total(design: pd.DataFrame, keys: list[str], first: str, stands_for, planted: bool) -> list[float]:
        num, den = 0.0, 0.0
        for _, g in design.groupby(keys):
            a, b = (g[g[first] == v] for v in (True, False))
            if len(a) and len(b):
                ea, eb = (sum(stands_for(r) / (br.PLANTED if planted and not r.cut_in_ahead else 1.0) for r in q.itertuples() if r.y) for q in (a, b))
                num += g["w"].iloc[0] * ea * (len(b) - eb) / len(g)
                den += g["w"].iloc[0] * eb * (len(a) - ea) / len(g)
        return [num, den]

    def weighted(r) -> float:
        until = r.line if np.isfinite(r.line) else r.need
        return 1 / (stays(("cell", r.cell), until) * stays(("after", r.group), r.need - until))

    def once(r) -> float:
        return 1.0

    near = x[x["near"]]
    beside = near[near["sdc"] | ((near["group"] != 3) & (near["lon"].abs() <= 15))]
    behind = near[~near["sdc"] & (near["group"] != 3) & (near["lon"] <= 15)].assign(far=lambda q: q["lon"] < -15)
    band = ["uid", "draw", "gb", "vb"]
    for planted in (False, True):
        for key, design, keys, first, stands_for in (
                (("registered", "completed_unweighted"), x, band, "sdc", once), (("beside_sdc", "completed"), beside, band, "sdc", weighted),
                (("all_followers", "completed"), near[near["group"] != 3], band, "sdc", weighted),
                (("same_cutter", "completed"), near, ["uid", "draw", "cutter_id"], "sdc", weighted),
                *([] if planted else [(("behind", "completed"), behind, band, "far", weighted)])):
            want = total(design, keys, first, stands_for, planted)
            assert min(want) > 0 and sums[("womd", *key, planted)].sum(axis=0) == pytest.approx(want, rel=1e-9), (key, planted)
    strata = beside.groupby(band)["sdc"].transform("nunique") == 2
    assert events[("womd", "beside_sdc", "completed")].tolist() == [int((beside["y"] & strata & (beside["sdc"] == v)).sum()) for v in (True, False)]


# ---- a planted loss and a planted effect of the place ----------------------------------------------------

BEHIND_SEEN = 0.6                       # share of the lane changes that `womd` finds ahead of a follower behind the reference


def paired(n_scenes: int, seed: int, true_or: float = 1.0) -> pd.DataFrame:
    """Scenes as `complete` shows them (every lane change to its end; equal odds ahead of all human followers, times
    `true_or` ahead of the reference) and as `womd` does: records end at rates that depend on the kind of follower
    (d4.LOSS up to the line, d4.AFTER from there on), and ahead of the followers behind the reference part of the lane
    changes is not found."""
    rng = np.random.default_rng(seed)
    n = 40 * n_scenes
    group = np.tile([0, 1, 2, 2], 10 * n_scenes)                       # the reference; beside; behind; ahead of it
    lon = np.where(group == 2, np.tile([0, 0, -1, 1], 10 * n_scenes) * rng.uniform(16, 60, n), np.where(group == 1, rng.uniform(-15, 15, n), 0.0))
    odds = np.repeat(rng.uniform(0.02, 0.06, n_scenes), 40) * np.where(group == 0, true_or, 1.0)
    move = rng.random(n) < odds / (1 + odds)
    line, need, end = rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    lost_at = rng.exponential(1 / np.array(d4.LOSS)[group])
    lost_at = np.where(move & (lost_at > line), line + rng.exponential(1 / np.array(d4.AFTER)[group]), lost_at)
    x = pd.DataFrame({"uid": np.repeat(np.arange(n_scenes), 40), "cutter_id": np.arange(n) % 40, "gb": rng.integers(0, 2, n), "vb": 0, "sdc": group == 0,
                      "group": group, "lon": lon, "near": True, "cell": d4.cells(group, rng.uniform(0, 60, n)), "inside": False})
    out = []
    for setting, left, found in (("complete", end, move), ("womd", np.minimum(lost_at, end), move & ((lon >= -15) | (rng.random(n) < BEHIND_SEEN)))):
        y, tried = found & (left >= need), found & (left >= line)
        out.append(stored(x.assign(y=y, left=left, lost=end - left >= rl.GOES_ON_S, need=np.where(y, need, np.nan), line=np.where(y, line, np.nan),
                                   touch=np.where(tried, line, np.nan)), setting))
    return pd.concat(out, ignore_index=True)


def test_each_design_shows_the_planted_loss_and_the_planted_effect_of_the_place() -> None:
    rows = paired(6000, seed=1)
    scenes = scenes_of(rows)
    scenes["weight"] = np.random.default_rng(2).uniform(0.2, 1.0, len(scenes))
    r, _, _ = br.analyse(in_parts(rows), scenes, scenes["weight"].to_numpy(), H1, ONE, br.resampling(scenes))
    womd, complete = r["odds_ratios"]["womd"], r["odds_ratios"]["complete"]

    def near(q: dict, value: float, width: float) -> None:
        assert abs(q["log"] - math.log(value)) < 3 * q["se_log"] and q["se_log"] < width, (q, value)

    near(complete["registered"]["completed_unweighted"]["odds_ratio"], 1.0, 0.06)
    for outcome in ("completed", "attempts"):
        near(womd["beside_sdc"][outcome]["B"], 1.0, 0.04)                                      # losses repaired, place alike
        near(womd["behind"][outcome]["B"], BEHIND_SEEN, 0.04)                                  # the place of the followers, by itself
        near(womd["ahead"][outcome]["B"], 1.0, 0.04)
        assert womd["all_followers"][outcome]["B"]["log"] > 0.10                               # the weights do not repair the place
        assert womd["beside_sdc"][outcome + "_unweighted"]["B"]["log"] > (0.12 if outcome == "completed" else 0.01)
    assert womd["registered"]["completed_unweighted"]["B"]["log"] > 0.25
    assert complete["beside_sdc"]["completed"]["B"]["ci95"] == [1.0, 1.0]                        # nothing is lost there
    for design, outcome in (br.REGISTERED, *br.REPAIRED):
        kept = womd[design][outcome]["planted_kept"]
        assert abs(kept["value"] - 1) < 3 * kept["se"] + 0.01 and kept["se"] < 0.05, (design, outcome)
    s = r["statements"]
    assert s["published"] is None and s["womd"]["size"]["share_of_ln_H1"] == pytest.approx(womd["registered"]["completed_unweighted"]["B"]["log"] / 0.5, abs=1e-3)
    assert s["womd"]["repair"]["all_followers/completed"]["verdict"] == "the viewpoint's inflation is not removed"
    assert s["womd"]["repair"]["beside_sdc/completed"]["verdict"] in ("the viewpoint's inflation is removed", "not decided")


def test_without_a_record_as_long_as_an_event_needs_there_are_no_weighted_results() -> None:
    rows = pd.concat([stored(d4.some(0), s) for s in ("complete", "womd")], ignore_index=True)
    rows.loc[(rows["setting"] == "womd") & ~rows["y"], ["left", "lost"]] = [0.5, True]           # all others are lost at once ...
    rows.loc[(rows["setting"] == "womd") & rows["y"], ["left", "lost"]] = [1.0, True]            # ... and these before they are done
    scenes = scenes_of(rows)
    r, _, _ = br.analyse(in_parts(rows), scenes, np.ones(len(scenes)), H1, ONE, br.resampling(scenes))
    q = r["odds_ratios"]["womd"]["beside_sdc"]
    assert q["completed"]["odds_ratio"] == {"value": None} and q["completed"]["B"] == {"value": None}
    assert q["completed_unweighted"]["odds_ratio"]["value"] > 0 and r["statements"]["womd"] is None
    json.dumps(r, allow_nan=False)


# ---- uncertainty ----------------------------------------------------------------------------------------

def test_blocks_are_drawn_as_a_whole() -> None:
    rng = np.random.default_rng(0)
    k = np.arange(48)
    scenes = pd.DataFrame({"site": "a", "run": k // 24, "t0": 15.0 * (k % 24)})               # 12, 6 and 4 blocks of 4, 8 and 12 scenes
    draws = br.resampling(scenes)
    assert [m.shape for _, m in draws] == [(1 + br.N_BOOT, 12), (1 + br.N_BOOT, 6), (1 + br.N_BOOT, 4)]
    assert [b.tolist() for b, _ in draws] == [(k // 4).tolist(), (k // 8).tolist(), (k // 12).tolist()]
    values = rng.normal(5, 1, (48, 2))
    got = br.resampled(values, draws)
    for q, (block, m) in zip(got, draws, strict=True):
        assert q[0] == pytest.approx(values.sum(axis=0))
        for i in (1, 17):
            assert q[i] == pytest.approx(sum(m[i, b] * values[block == b].sum(axis=0) for b in range(m.shape[1])))
        n = m.shape[1]
        drawn = np.array([sum(values[block == b].sum(axis=0) for b in rng.integers(0, n, n)) for _ in range(2000)])
        assert q[1:].mean(axis=0) == pytest.approx(values.sum(axis=0), rel=0.02) and q[1:].std(axis=0) == pytest.approx(drawn.std(axis=0), rel=0.1)


def test_a_quantity_takes_the_block_length_with_the_largest_error_and_leaves_out_unusable_draws() -> None:
    rng = np.random.default_rng(1)
    v = np.stack([np.append(0.2, rng.normal(0.2, s, br.N_BOOT)) for s in (0.1, 0.3, 0.2)])
    v[1, 5:15] = np.nan
    q = br.quantity(v)
    good = v[1, 1:][np.isfinite(v[1, 1:])]
    assert q["block_s"] == 120 and q["unusable_draws"] == 10 and q["se_log"] == pytest.approx(good.std(ddof=1), abs=1e-5)
    assert q["value"] == pytest.approx(math.exp(0.2), abs=1e-4)
    assert q["ci95"] == pytest.approx([math.exp(0.2 - 1.96 * good.std(ddof=1)), math.exp(0.2 + 1.96 * good.std(ddof=1))], abs=1e-3)
    assert q["percentile"] == pytest.approx(np.exp(np.percentile(good, [2.5, 97.5])), abs=1e-3)
    assert br.quantity(np.full((3, 11), np.nan)) == {"value": None} and br.quantity(v, log=False)["value"] == 0.2


# ---- statements, random windows, coverage, responses ------------------------------------------------------

def test_the_statements_by_hand() -> None:
    def ors(b_registered: float, se: float, repair: list[float], kept: float) -> dict:
        def of(ci: list[float]) -> dict:
            return {"B": {"value": 1.0, "log": 0.0, "se_log": 0.01, "ci95": ci}, "planted_kept": {"value": kept, "ci95": [kept, kept]}}
        q = {"registered": {"completed_unweighted": {**of([1, 1]), "B": {"value": 1.0, "log": math.log(b_registered), "se_log": se, "ci95": [1, 1]}}}}
        for d, k in br.REPAIRED:
            q.setdefault(d, {})[k] = of(repair)
        return {"womd": q, "published": {}}

    s = br.statements(ors(1.1, 0.03, [0.95, 1.05], 0.95), {"estimate": math.log(1.667), "se": 0.04})
    assert s["published"] is None
    size = s["womd"]["size"]
    assert size["H1_over_B"] == pytest.approx(1.667 / 1.1, abs=1e-4) and size["share_of_ln_H1"] == pytest.approx(math.log(1.1) / math.log(1.667), abs=1e-4)
    assert size["H1_over_B_ci95"] == pytest.approx([1.667 / 1.1 * math.exp(-0.098), 1.667 / 1.1 * math.exp(0.098)], abs=1e-3)
    assert size["lower_limit_above_1"] and size["lower_limit_above_1.25"] and all(q["inside"] for q in s["womd"]["power"].values())
    for limits, verdict in (([0.95, 1.05], "the viewpoint's inflation is removed"), ([0.80, 1.05], "not decided"),
                            ([1.02, 1.09], "the viewpoint's inflation is removed"), ([1.02, 1.2], "the viewpoint's inflation is not removed")):
        q = br.statements(ors(1.1, 0.03, limits, 0.85), H1)["womd"]
        assert {v["verdict"] for v in q["repair"].values()} == {verdict} and len(q["repair"]) == 3
        assert not any(v["inside"] for v in q["power"].values()) and len(q["power"]) == 4
    assert not br.statements(ors(1.5, 0.03, [1, 1], 1.0), H1)["womd"]["size"]["lower_limit_above_1.25"]


def test_random_windows_beside_the_weighted_design_and_the_covered_ones() -> None:
    rows = paired(1500, seed=4)
    scenes = scenes_of(rows).assign(random=np.arange(1500) % 3 == 0, weight=np.where(np.arange(1500) % 3 == 0, 0.6, 0.2),
                                    cover_ahead=np.linspace(60, 160, 1500), cover_behind=200.0)
    r = br.read_out(in_parts(rows), scenes, pd.DataFrame(), {"H1": H1}, {"still_on_record_in_womd": {}}, ONE, "a")["main"]
    alone, _, _ = br.analyse(in_parts(rows), scenes, scenes["random"].to_numpy(float), H1, ONE, br.resampling(scenes))
    q = r["random_windows"]["womd"]["registered/completed_unweighted"]
    b = [of["odds_ratios"]["womd"]["registered"]["completed_unweighted"]["B"] for of in (alone, r)]
    assert q["B"] == [v["value"] for v in b] and q["se_ln_B"] == [v["se_log"] for v in b]
    assert q["se_ln_B_falls_by_factor"] == pytest.approx(b[0]["se_log"] / b[1]["se_log"], abs=0.01) and 1.0 < q["se_ln_B_falls_by_factor"] < 2.0
    assert r["coverage"]["limit_m"] == 100.0 and r["well_covered_windows"]["windows"] == (scenes["cover_ahead"] >= 100).sum()
    assert r["windows"] == 1500 and r["sum_of_weights"] == pytest.approx(500 * 0.6 + 1000 * 0.2, abs=0.1) and "responses" not in r
    limit, well = br.coverage(scenes.assign(cover_behind=80.0))                                # most reach less than 100 m: half of them
    assert limit["limit_m"] == 80.0 and well.mean() >= 0.5 and limit["share_covered_to_100_m"] == 0.0


def test_errors_of_the_responses_are_weighted_with_the_distances_of_womd() -> None:
    rng = np.random.default_rng(2)
    n = 2000
    scenes = pd.DataFrame({"uid": np.arange(40), "site": "a", "run": 1, "t0": 60.0 * (np.arange(40) // 2)})
    distance, sdc = rng.uniform(0, 75, n), np.arange(n) < 200
    error = np.array([0.1, 0.0, -0.2, 0.4, 1.0])[np.digitize(distance, br.DISTANCES)]
    clean = {f"clean_{m}": rng.normal(size=n) for m in br.HYPOTHESES}
    e = pd.DataFrame({"uid": rng.integers(0, 40, n), "distance": distance, "sdc": sdc, "found": np.arange(n) % 4 != 0, **clean,
                      **{f"seen_{m}": clean[f"clean_{m}"] + np.where(sdc, 0.0, error) for m in br.HYPOTHESES},
                      **{f"own_{m}": np.where(np.arange(n) % 4 != 0, clean[f"clean_{m}"] + np.where(sdc, 0.3, 2 * error), np.nan) for m in br.HYPOTHESES}})
    e.loc[200:209, "seen_response"] = np.nan
    e = pd.concat([e, e.assign(uid=99)])                                                       # scenes that are not asked for
    share, hyp = np.array([0.5, 0.2, 0.2, 0.1, 0.0]), {"H2": {"estimate": -0.1058}, "H3": {"estimate": -0.0903}}
    r = br.responses(e, scenes, np.full(40, 0.5), br.resampling(scenes), share, hyp)
    assert r["human"] == {"events": 1800, "share_not_found": 0.25} and r["reference"]["events"] == 200
    for m, h in br.HYPOTHESES.items():
        seen, own = r["seen"][m], r["own"][m]
        assert seen["mean_human_by_distance"] == pytest.approx([0.1, 0.0, -0.2, 0.4, 1.0], abs=1e-4) and seen["human"]["value"] == pytest.approx(0.05, abs=1e-4)
        assert seen["difference"]["value"] == pytest.approx(-0.05, abs=1e-4) and seen["difference"]["ci95"] == pytest.approx([-0.05, -0.05], abs=1e-3)
        assert own["reference"]["value"] == pytest.approx(0.3, abs=1e-4) and own["difference"]["value"] == pytest.approx(0.2, abs=1e-4)
        assert own["n_reference"] == 150 and seen[h] == hyp[h]["estimate"]
    assert sum(r["seen"]["response"]["n_human_by_distance"]) == 1790


def test_the_main_result_is_that_of_the_unseen_sites() -> None:
    rows = paired(600, seed=6)
    scenes = scenes_of(rows).assign(site=np.repeat(["a", "b", "c"], 200))
    calibration = {"still_on_record_in_womd": {"rows": 1}, "human_followers_in_womd": {"share_by_distance": [0.2] * 5}}
    e = pd.DataFrame({"uid": [1, 250], "distance": 20.0, "sdc": [False, True], "found": True, **{f"{of}_{m}": 0.1 for of in ("clean", "seen", "own") for m in br.HYPOTHESES}})
    hyp = {"H1": H1, "H2": {"estimate": -0.1}, "H3": {"estimate": -0.1}}
    r = br.read_out(in_parts(rows), scenes, e, hyp, calibration, ONE, "a")
    assert r["main"]["sites"] == ["b", "c"] and r["main"]["windows"] == 400 and list(r["other_sets"]) == ["all_sites", "a", "b", "c"]
    assert r["other_sets"]["all_sites"]["windows"] == 600 and r["other_sets"]["b"]["windows"] == 200
    assert r["main"]["records"]["womd_development"] == {"rows": 1} and r["main"]["responses"]["reference"]["events"] == 1
    only = scenes["site"] != "a"
    want, _, _ = br.analyse(in_parts(rows), scenes[only].reset_index(drop=True), np.ones(400), H1, ONE, br.resampling(scenes[only]))
    assert r["main"]["odds_ratios"] == want["odds_ratios"]
    alone = br.read_out(in_parts(rows), scenes[scenes["site"] == "a"], e, hyp, calibration, ONE, "a")
    assert alone["main"]["sites"] == ["a"] and "other_sets" not in alone
    assert set(br.headlines(r)) == {"windows", "statements", "B"}
    json.dumps(r, allow_nan=False)

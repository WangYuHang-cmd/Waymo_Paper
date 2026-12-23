"""womdcut.bench_results: with one draw and equal weights the estimates are those of womdcut.like_for_like; with several
draws and unequal weights they maximise the likelihood written out, or are the sums of plain loops; standard errors are
those of refits without a block; in scenes with a planted loss of records and a planted effect of the followers' place each
design shows what it should; statements, responses and coverage by hand."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_like_for_like as d4  # noqa: E402

from womdcut import bench_results as br  # noqa: E402
from womdcut import like_for_like as lfl  # noqa: E402
from womdcut import record_loss as rl  # noqa: E402
from womdcut import vantage  # noqa: E402

ONE = dict.fromkeys(vantage.SETTINGS, 1)
CONFIRMED = {"registered": {"estimate": 0.5, "se": 0.05}, "main": {"estimate": 0.28, "se": 0.12}, "H2": {"estimate": -0.1058}, "H3": {"estimate": -0.0903}}
SHARE = [0.5, 0.2, 0.2, 0.1, 0.0]
WOMD = {"records": {"rows": 1}, "by_place": {"sdc": 2}}


def stored(x: pd.DataFrame, setting: str, draw: int = 0) -> pd.DataFrame:
    """Rows of record_loss.columns() with COVARIATES as the table `rows` of the bench, every event with the follower that its
    row names."""
    ahead = x["sdc"].to_numpy() == 1
    flags = {c: x[c].to_numpy(bool) for c in ("sdc", "y", "near", "inside", "lost")}
    return x.assign(**flags, step=np.rint(x["t"] * 10).astype(int), cut_in_ahead=ahead, attempt_ahead=ahead, setting=setting, draw=draw)


def losing(seed: int, n: int, n_seg: int = 12) -> pd.DataFrame:
    """d4.some() with records that end at any time, those of an event not before it needs them."""
    x = d4.some(seed, n=n, n_seg=n_seg)
    event = (x["y"] == 1) | x["touch"].notna()
    return x.assign(left=np.where(event, x["left"], np.random.default_rng(seed + 1000).uniform(0.0, 12.0, n)))


def scenes_of(rows: pd.DataFrame, apart: float = 10.0, per_run: int = 60) -> pd.DataFrame:
    """One window for each uid, `apart` seconds after the one before, `per_run` in a run."""
    uid = np.unique(rows["uid"])
    k = np.arange(len(uid))
    return pd.DataFrame({"uid": uid, "site": "a", "run": k // per_run, "vehicle": k, "t0": apart * (k % per_run), "weight": 1.0, "random": True,
                         "cover_ahead": 120.0, "cover_behind": 120.0})


def of(rows: pd.DataFrame, n: int = 3):
    """What read_out takes: setting -> its rows in `n` parts, scenes whole; a setting without rows gets those of `complete`."""
    part, there = rows["uid"].to_numpy() % n, set(rows["setting"])

    def parts(setting: str):
        m = (rows["setting"] == (setting if setting in there else "complete")).to_numpy()
        return (rows[m & (part == k)] for k in range(n))
    return parts


@pytest.fixture
def first_order(monkeypatch) -> None:
    """No refits, of which hundreds of blocks need thousands: every standard error comes from the influences."""
    monkeypatch.setattr(br, "REFITTED", ())


def fitted(rows: pd.DataFrame, scenes: pd.DataFrame, weight: np.ndarray, setting: str = "womd") -> tuple[dict, dict]:
    """(gather(), estimates()) of one setting."""
    g = br.gather(of(rows)(setting), scenes, {"main": weight})
    return g, br.estimates(g, "main", weight, br.blocks(scenes)[0])


def test_the_numbers_of_the_plan() -> None:
    assert (br.PLANTED, br.BLOCKS_S, br.COVERED_M, br.STATED) == (1.67, (60, 120, 180), 100.0, ("womd", "published"))
    q = json.loads(vantage.CALIBRATION.read_text())["human_followers_in_womd"]                      # the distances behind `share`
    limits = [0, *(int(d) for d in br.DISTANCES)]
    assert q["bands"] == [*(f"{a}-{b} m" for a, b in zip(limits, limits[1:], strict=False)), f"over {limits[-1]} m"]
    assert len(q["share_by_distance"]) == len(limits)


# ---- the same as D4's module ----------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_one_draw_with_equal_weights_gives_the_numbers_of_like_for_like(seed: int, first_order) -> None:
    x = d4.some(seed, n=5000).assign(junction=0)
    rows = pd.concat([stored(x, "womd"), stored(d4.some(seed + 10).assign(junction=0), "complete")], ignore_index=True)
    scenes = scenes_of(rows, apart=200.0)                                                  # every scene a block of its own
    acc: dict = {}
    for q in of(stored(x, "womd"))("womd"):
        lfl.collect(acc, q)
    want = lfl.result(acc, 20)
    got = br.read_out(of(rows), scenes, pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]
    ors, compared = got["odds_ratios"]["womd"], 0
    assert got["records"]["womd"] == want["records"]["all_rows"] and got["records"]["womd_development"] == {"rows": 1}
    names = {"beside_sdc_mantel_haenszel": ("beside_sdc", "mantel_haenszel"), **{d: (d, "conditional_logit") for d in (
        "beside_sdc", "all_followers", "same_cutter", "beside_not_from_the_sdcs_lane", "lane_control")}}
    for name, (design, how) in names.items():
        for outcome in ("completed", "completed_unweighted", "attempts"):
            block = want["lane_control"]["all_rows"] if design == "lane_control" else want["designs"]["all_rows"][design]
            w, q = block[outcome][how], ors[name][outcome]
            assert q["events"] == list(w["events_in_those_strata"].values()), (name, outcome)
            if w["log_odds_ratio"] is None:
                assert q["odds_ratio"] == {"value": None}
                continue
            assert q["odds_ratio"]["log"] == pytest.approx(w["log_odds_ratio"], abs=1e-5), (name, outcome)
            assert how == "mantel_haenszel" or q["odds_ratio"]["se_log"] == pytest.approx(w["se"], abs=1e-5), (name, outcome)
            compared += 1
    assert compared >= 16
    w = want["steps"]["registered"]["all_rows"]["all_followers"]
    assert ors["registered"]["completed_unweighted"]["odds_ratio"]["log"] == pytest.approx(w["log_odds_ratio"], abs=1e-5)
    assert ors["registered"]["completed_unweighted"]["events"] == list(w["events_in_those_strata"].values())
    n = got["counts"]["womd"]
    assert sum(n["rows"].values()) == len(x) and n["cut_ins"]["sdc"] == x.loc[x["group"] == 0, "y"].sum()
    assert sum(n["near_rows"].values()) == x["near"].sum() and sum(n["attempts"].values()) == np.isfinite(x["touch"]).sum()
    for outcome in ("completed", "attempts"):
        for place, w in want["by_place"]["all_rows"][outcome].items():
            q = got["by_place"]["womd"][outcome][place]
            assert q["events"] == w["events"] and q["rows"] == w["rows"]
            if w.get("log_odds_ratio") is not None:
                assert q["log_odds_ratio"] == pytest.approx(w["log_odds_ratio"], abs=1e-5) and q["se"] == pytest.approx(w["se"], abs=1e-5)


# ---- several draws and unequal weights against plain loops ----------------------------------------------

def slow_curve(left: np.ndarray, lost: np.ndarray, w: np.ndarray) -> list[float]:
    """S(k / 10 s), k = 0, 1, ...: the product over the intervals before of 1 - lost / at risk."""
    k = [int((v + rl.TOL) / rl.STEP) for v in left]
    s = [1.0]
    for i in range(rl.N):
        at_risk = sum(q for q, e in zip(w, k, strict=True) if e >= i)
        gone = sum(q for q, e, m in zip(w, k, lost, strict=True) if e == i and m)
        s.append(s[-1] * (1 - gone / at_risk if at_risk else 1.0))
    return s


def slow_weights(x: pd.DataFrame) -> pd.DataFrame:
    """x (with w, the weight of the scene) with `cut_in` and `attempt`: how many a recorded one stands for."""
    curve = {("cell", c): slow_curve(g["left"], g["lost"], g["w"]) for c, g in x.groupby("cell")}
    line = x[x["near"] & (x["touch"] <= x["left"])]
    curve |= {("after", c): slow_curve(g["left"] - g["touch"], g["lost"], g["w"]) for c, g in line.groupby("group")}

    def stays(key: tuple, tau: float) -> float:
        i = int(tau / rl.STEP + 1e-9)
        s = curve[key]
        return s[i] + (s[i + 1] - s[i]) * (tau / rl.STEP - i)

    cut_in, attempt = [], []
    for r in x.itertuples():
        until = r.line if np.isfinite(r.line) else r.need
        cut_in.append(1 / (stays(("cell", r.cell), until) * stays(("after", r.group), r.need - until)) if r.y else 1.0)
        attempt.append(1 / stays(("cell", r.cell), r.touch) if np.isfinite(r.touch) else 1.0)
    return x.assign(cut_in=cut_in, attempt=attempt, one=1.0, done=x["y"], tried=np.isfinite(x["touch"]))


def slow_logit(q: pd.DataFrame, keys: list[str], first: str, event: str, each: str, draws: int) -> float:
    """ln OR of the rows with `first`: the log likelihood of every event against the rows of its stratum, times the weight of its
    scene, 1 / draws and what it stands for, maximised over the strata with rows of both kinds."""
    q = q.assign(**{f"gb{i}": q["gb"] == i for i in range(1, 5)}, **{f"vb{i}": q["vb"] == i for i in (1, 2)})
    columns, terms = [first, "gb1", "gb2", "gb3", "gb4", "vb1", "vb2"], []
    for _, g in q.groupby(keys):
        z = g[columns].to_numpy(float)
        if g[first].nunique() == 2:
            terms += [(w * stands_for / draws, z[k], z) for k, (w, stands_for, e) in enumerate(zip(g["w"], g[each], g[event], strict=True)) if e]

    def minus(b: np.ndarray) -> float:
        return -sum(c * (own @ b - np.log(np.exp(z @ b).sum())) for c, own, z in terms)
    return float(minimize(minus, np.zeros(7), method="BFGS", options={"gtol": 1e-8}).x[0])


def slow_mh(q: pd.DataFrame, keys: list[str], event: str, each: str) -> float:
    num, den = 0.0, 0.0
    for _, g in q.groupby(keys):
        a, b = (g[g["sdc"] == v] for v in (True, False))
        if len(a) and len(b):
            ea, eb = (p.loc[p[event], each].sum() for p in (a, b))
            num += g["w"].iloc[0] * ea * (len(b) - eb) / len(g)
            den += g["w"].iloc[0] * eb * (len(a) - ea) / len(g)
    return math.log(num / den)


def test_draws_and_scene_weights_against_the_likelihood_and_the_sums_written_out() -> None:
    rng = np.random.default_rng(5)
    rows = pd.concat([stored(losing(s, n=4000), "womd", draw=k) for k, s in enumerate((3, 4, 5))], ignore_index=True)
    for flag in ("cut_in_ahead", "attempt_ahead"):                          # some have another follower in `complete`
        rows[flag] ^= rng.random(len(rows)) < 0.3
    scenes = scenes_of(rows)
    weight = np.where(np.arange(len(scenes)) == 4, 0.0, rng.uniform(0.1, 2.0, len(scenes)))
    e = fitted(rows, scenes, weight)[1]
    x = rows.assign(w=rows["uid"].map(dict(zip(scenes["uid"], weight, strict=True))))
    x = x[x["w"] > 0]
    near = slow_weights(x)
    near = near[near["near"]].assign(first=lambda q: q["sdc"], planted=lambda q: q["cut_in"] / np.where(q["cut_in_ahead"], 1.0, br.PLANTED),
                                     tried_planted=lambda q: q["attempt"] / np.where(q["attempt_ahead"], 1.0, br.PLANTED))
    now, bands = ["uid", "draw", "step"], ["uid", "draw", "gb", "vb"]
    beside, human = d4.slow_design("beside_sdc", near), near[~near["sdc"] & (near["group"] != 3)]
    far = {name: human[(human["group"] == 1) | far].assign(first=far) for name, far in (("behind", human["lon"] < -15), ("ahead", human["lon"] > 15))}
    lane = x[~x["sdc"] & (x["group"] != 3) & (x["lon"] > 15) & (x["lon"] <= 40)].assign(first=lambda q: q["lat"].abs() < 1.5)
    lane = slow_weights(lane.assign(group=np.where(lane["first"], 0, 1), cell=np.where(lane["first"], 0, 5) + lane["cell"] % 5))
    for design, q, keys in (("beside_sdc", beside, now), ("all_followers", near, now), ("same_cutter", near, [*now, "cutter_id"]),
                            ("beside_not_from_the_sdcs_lane", d4.slow_design("beside_not_from_the_sdcs_lane", near), now),
                            ("behind", far["behind"], now), ("ahead", far["ahead"], now), ("lane_control", lane[lane["near"]], now)):
        for outcome, event, each in (("completed", "done", "cut_in"), ("completed_unweighted", "done", "one"), ("attempts", "tried", "attempt")):
            at_risk = q if event == "done" else q[~q["inside"]]
            assert e[(design, outcome, False)][0][0] == pytest.approx(slow_logit(at_risk, keys, "first", event, each, 3), abs=1e-3), (design, outcome)
    assert e[("beside_sdc", "completed", True)][0][0] == pytest.approx(slow_logit(beside, now, "first", "done", "planted", 3), abs=1e-3)
    free = beside[~beside["inside"]]
    assert e[("beside_sdc", "attempts", True)][0][0] == pytest.approx(slow_logit(free, now, "first", "tried", "tried_planted", 3), abs=1e-3)
    for outcome, event, each in (("completed", "done", "cut_in"), ("completed_unweighted", "done", "one"), ("attempts", "tried", "attempt")):
        want = slow_mh(beside if event == "done" else free, bands, event, each)
        assert e[("beside_sdc_mantel_haenszel", outcome, False)][0][0] == pytest.approx(want, abs=1e-9)
    every = x.assign(done=x["y"], one=1.0, planted=np.where(x["cut_in_ahead"], 1.0, 1.0 / br.PLANTED))
    for planted, each in ((False, "one"), (True, "planted")):
        assert e[(*br.REGISTERED, planted)][0][0] == pytest.approx(slow_mh(every, bands, "done", each), abs=1e-9)
    assert near.loc[near["done"], "cut_in"].quantile(0.1) > 1.05 and near.loc[near["done"], "cut_in"].max() > 1.4 and near.loc[near["tried"], "attempt"].min() > 1.05
    strata = beside.groupby(now)
    used = beside[(strata["sdc"].transform("nunique") == 2) & beside["done"]]
    assert e[("beside_sdc", "completed", False)][1] == [int(used["sdc"].sum()), int((~used["sdc"]).sum())]


def test_a_scene_of_weight_two_counts_like_two_scenes() -> None:
    """Everywhere: likelihoods, sums, curves, places, responses and standard errors."""
    rng = np.random.default_rng(6)
    rows = pd.concat([*(stored(losing(s, n=1500), "womd", draw=k) for k, s in enumerate((6, 7))), stored(losing(8, n=1500), "complete")], ignore_index=True)
    rows["cut_in_ahead"] ^= rng.random(len(rows)) < 0.3
    scenes, n = scenes_of(rows, apart=100.0), 300
    e = pd.DataFrame({"uid": rng.choice(scenes["uid"], n), "distance": rng.uniform(0, 75, n), "sdc": rng.random(n) < 0.2, "found": rng.random(n) < 0.8,
                      **{f"{q}_{m}": rng.normal(size=n) for q in ("clean", "seen", "own") for m in br.HYPOTHESES}})
    times = rng.integers(1, 4, len(scenes))
    more = pd.Series(times, index=scenes["uid"])
    copies = [pd.concat([d[d["uid"].map(more) > k].assign(uid=lambda q, k=k: q["uid"] + 3000 * k) for k in range(3)], ignore_index=True) for d in (rows, scenes, e)]
    draws = {**ONE, "womd": 2}
    one = br.read_out(of(rows), scenes.assign(weight=times.astype(float)), e, CONFIRMED, SHARE, WOMD, draws, "a")["main"]
    many = br.read_out(of(copies[0]), copies[1], copies[2], CONFIRMED, SHARE, WOMD, draws, "a")["main"]
    assert many["windows"] == times.sum() == one["sum_of_weights"] and one["windows"] == 12

    def numbers(q, path: tuple = ()) -> dict:
        if isinstance(q, dict):
            return {p: v for k, d in q.items() if k not in ("events", "rows", "attempts", "n_reference", "n_human_by_distance", "sd_human") for p, v in numbers(d, (*path, k)).items()}
        return {(*path, i): v for i, v in enumerate(q if isinstance(q, list) else [q]) if isinstance(v, float)}

    for m, h in br.HYPOTHESES.items():
        made, said = one["responses"]["own"][m]["difference"], one["statements"][h]
        assert (said["made_by_measurement"], said["ci95"]) == (made["value"], made["ci95"]) and said["womd"] == CONFIRMED[h]["estimate"]
    for what in ("odds_ratios", "by_place", "records", "responses"):
        a, b = numbers(one[what]), numbers(many[what])
        assert a.keys() == b.keys() and len(a) > (20 if what == "responses" else 100)
        assert all(a[k] == pytest.approx(b[k], abs=2e-4, rel=2e-4) for k in a), [(k, a[k], b[k]) for k in a if a[k] != pytest.approx(b[k], abs=2e-4, rel=2e-4)][:5]


def test_two_equal_draws_give_the_numbers_of_one(first_order) -> None:
    rows = pd.concat([stored(losing(6, n=1500), "womd"), stored(losing(8, n=1500), "complete")], ignore_index=True)
    twice = pd.concat([rows, rows[rows["setting"] == "womd"].assign(draw=1)], ignore_index=True)
    one, two = (br.read_out(of(x), scenes_of(rows, apart=100.0), pd.DataFrame(), CONFIRMED, SHARE, WOMD, {**ONE, "womd": n}, "a")["main"]
                for x, n in ((rows, 1), (twice, 2)))
    assert two["counts"] == one["counts"] and one["counts"]["womd"]["attempts"]["sdc"] > 0
    for design, by in one["odds_ratios"]["womd"].items():
        for outcome, q in by.items():
            p = two["odds_ratios"]["womd"][design][outcome]
            assert p["events"] == q["events"] and p["odds_ratio"]["value"] == pytest.approx(q["odds_ratio"]["value"], abs=2e-4), (design, outcome)


def test_the_places_have_the_blocks_of_the_longest_length(first_order) -> None:
    """Whether three scenes of one block of 180 s lie in one block of 60 s or in three does not matter."""
    rows = paired(240, seed=3)
    scenes = scenes_of(rows, apart=60.0)
    a, b = (br.read_out(of(rows), q, pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]["by_place"]["womd"]
            for q in (scenes, scenes.assign(t0=180.0 * (scenes["t0"] // 180))))
    assert a == b and a["completed"]["behind_15_30_m"]["se"] > 0


# ---- a planted loss and a planted effect of the place ----------------------------------------------------

BEHIND_SEEN = 0.6                       # share of the lane changes that `womd` finds ahead of a follower behind the reference
IN_LANE = 1.5                           # odds of a lane change ahead of a follower in the lane of the reference, ahead of it


def paired(n_scenes: int, seed: int) -> pd.DataFrame:
    """Scenes as `complete` shows them (every lane change to its end) and as `womd` does: records end at rates that depend on the
    kind of follower (d4.LOSS up to the line, d4.AFTER from there on), and ahead of the followers behind the reference part of the
    lane changes is not found. At each of 10 instants the reference, a human beside it with the same cutter on its other side, one
    behind it, and two ahead of it, in its lane and in another one. Equal odds ahead of all, but for IN_LANE."""
    rng = np.random.default_rng(seed)
    n = 50 * n_scenes
    group, lane = np.tile([0, 1, 2, 2, 2], 10 * n_scenes), np.tile([True, False, False, True, False], 10 * n_scenes)
    lon = np.tile([0, 0, -1, 1, 1], 10 * n_scenes) * rng.uniform(16, 39, n) + (group == 1) * rng.uniform(-15, 15, n)
    odds = np.repeat(rng.uniform(0.02, 0.06, n_scenes), 50) * np.where(lane & (group == 2), IN_LANE, 1.0)
    move = rng.random(n) < odds / (1 + odds)
    line, need, end = rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    lost_at = rng.exponential(1 / np.array(d4.LOSS)[group])
    lost_at = np.where(move & (lost_at > line), line + rng.exponential(1 / np.array(d4.AFTER)[group]), lost_at)
    x = pd.DataFrame({"uid": np.repeat(np.arange(n_scenes), 50), "t": np.tile(np.repeat(np.arange(10) * 0.5, 5), n_scenes),
                      "cutter_id": np.tile([0, 0, 1, 2, 3], 10 * n_scenes), "gb": rng.integers(0, 2, n), "vb": 0, "sdc": group == 0, "group": group, "lon": lon,
                      "lat": np.where(lane, 0.0, rng.choice([-7.0, -3.6, 3.6, 7.0], n)), "to_left": rng.integers(0, 2, n), "near": True,
                      "cell": d4.cells(group, rng.uniform(0, 60, n)), "inside": False, "reach": 0.5})
    out = []
    for setting, left, found in (("complete", end, move), ("womd", np.minimum(lost_at, end), move & ((lon >= -15) | (rng.random(n) < BEHIND_SEEN)))):
        y, tried = found & (left >= need), found & (left >= line)
        out.append(stored(x.assign(y=y, left=left, lost=end - left >= rl.GOES_ON_S, need=np.where(y, need, np.nan), line=np.where(y, line, np.nan),
                                   touch=np.where(tried, line, np.nan)), setting).astype({"lon": np.float32, "lat": np.float32, "left": np.float32}))
    return pd.concat(out, ignore_index=True)


def test_each_design_shows_the_planted_loss_and_the_planted_effect_of_the_place(first_order) -> None:
    rows = paired(6000, seed=1)
    scenes = scenes_of(rows)
    scenes["weight"] = np.random.default_rng(2).uniform(0.2, 1.0, len(scenes))
    r = br.read_out(of(rows), scenes, pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]
    womd, complete = r["odds_ratios"]["womd"], r["odds_ratios"]["complete"]

    def near(q: dict, value: float, width: float) -> None:
        assert abs(q["log"] - math.log(value)) < 3 * q["se_log"] and q["se_log"] < width, (q, value)

    near(complete["beside_sdc"]["completed_unweighted"]["odds_ratio"], 1.0, 0.06)
    near(complete["lane_control"]["completed_unweighted"]["odds_ratio"], IN_LANE, 0.06)
    for outcome in ("completed", "attempts"):
        for design in ("beside_sdc", "beside_sdc_mantel_haenszel", "same_cutter", "beside_not_from_the_sdcs_lane", "ahead", "lane_control"):
            near(womd[design][outcome]["B"], 1.0, 0.05)                                        # losses repaired, place alike
        near(womd["behind"][outcome]["B"], BEHIND_SEEN, 0.05)                                  # the place of the followers, by itself
        assert womd["all_followers"][outcome]["B"]["log"] > 0.05                               # the weights do not repair the place
        assert womd["beside_sdc"][outcome + "_unweighted"]["B"]["log"] > (0.15 if outcome == "completed" else 0.01)
        q = r["by_place"]["womd"][outcome]
        assert q["behind_15_30_m"]["log_odds_ratio"] < -0.3 and abs(q["sdc"]["log_odds_ratio"]) < 0.12 and not {"ahead_30_45_m"} - set(q)
    assert womd["registered"]["completed_unweighted"]["B"]["log"] > 0.2
    assert complete["beside_sdc"]["completed"]["B"]["ci95"] == [1.0, 1.0]                        # nothing is lost there
    for design, outcome in (br.REGISTERED, br.MAIN, ("beside_sdc", "attempts")):
        kept = womd[design][outcome]["planted_kept"]
        assert abs(kept["value"] - 1) < 3 * kept["se"] + 0.01 and kept["se"] < 0.05, (design, outcome)
    assert "planted_kept" not in womd["behind"]["completed"] and r["records"]["womd"]["still_on_record"]["sdc"]["near"][5] > 0.9
    s = r["statements"]
    assert set(s) == {"womd", "published"} and set(s["womd"]) == {"registered", "main"}                # no responses, no H2 and H3
    left = 0.5 - womd["registered"]["completed_unweighted"]["B"]["log"]
    assert s["womd"]["registered"]["womd_over_B"]["value"] == pytest.approx(math.exp(left), abs=1e-3)
    assert s["womd"]["main"]["B"] == womd["beside_sdc"]["completed"]["B"]["value"] and s["womd"]["main"]["not_by_the_viewpoint_alone"]
    assert s["published"]["registered"]["B_ci95"] == [1.0, 1.0] and s["published"]["registered"]["womd_over_B"]["value"] == pytest.approx(math.exp(0.5), abs=1e-3)  # `complete` again
    json.dumps(r, allow_nan=False)


def test_without_a_record_as_long_as_an_event_needs_there_are_no_weighted_results() -> None:
    rows = pd.concat([stored(d4.some(0), s) for s in ("complete", "womd")], ignore_index=True)
    rows.loc[(rows["setting"] == "womd") & ~rows["y"], ["left", "lost"]] = [0.5, True]           # all others are lost at once ...
    rows.loc[(rows["setting"] == "womd") & rows["y"], ["left", "lost"]] = [1.0, True]            # ... and these before they are done
    r = br.read_out(of(rows), scenes_of(rows), pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]
    q = r["odds_ratios"]["womd"]
    for design in ("beside_sdc", "beside_sdc_mantel_haenszel"):
        assert q[design]["completed"]["odds_ratio"] == {"value": None} and q[design]["completed"]["B"] == {"value": None}
        assert q[design]["completed_unweighted"]["odds_ratio"]["value"] > 0
    assert r["statements"]["womd"]["main"] is None and r["statements"]["womd"]["registered"]["B"] > 0
    json.dumps(r, allow_nan=False)


# ---- uncertainty ----------------------------------------------------------------------------------------

def test_standard_errors_are_those_of_refits_without_a_block(monkeypatch) -> None:
    """ln OR, ln B (a difference of two fits), ln B of the Mantel-Haenszel sums and planted_kept against the jackknife over blocks."""
    designs = br.designs
    monkeypatch.setattr(br, "designs", lambda x: {k: v for k, v in designs(x).items() if k.startswith("beside_sdc")})
    rows = paired(960, seed=3)
    rows["cut_in_ahead"] ^= (rows["setting"] == "womd") & (np.random.default_rng(5).random(len(rows)) < 0.3)      # planted_kept is not 1
    scenes = scenes_of(rows, apart=15.0, per_run=48)                                             # 20 runs of 12, 6 or 4 blocks
    weight = np.random.default_rng(4).uniform(0.2, 1.0, len(scenes))
    block, longer = br.blocks(scenes)
    of_setting = {s: br.gather(of(rows)(s), scenes, {"main": weight}) for s in ("complete", "womd")}

    def quantities(w: np.ndarray) -> list[np.ndarray]:                                        # the curves of all scenes, as given
        e = {(s, *k): v for s, g in of_setting.items() for k, v in br.estimates(g, "main", w, block).items()}
        main, mh = ("womd", *br.MAIN), ("womd", "beside_sdc_mantel_haenszel", "completed")
        planted = [e[(*k, True)][0] - e[(*k, False)][0] for k in (main, br.truth(main))]
        return [e[(*main, False)][0], br.inflation(e, main), br.inflation(e, mh), br.inflation(e, ("womd", *br.REGISTERED)), br.ratio(*planted)]

    got = quantities(weight)
    for length, code in longer.items():
        of_scene = code[block]
        m = of_scene.max() + 1
        assert m == {60: 240, 120: 120, 180: 80}[length]
        without = np.array([[q[0] for q in quantities(np.where(of_scene == b, 0.0, weight))] for b in range(m)])
        for j, q in enumerate(got):
            jackknife = math.sqrt((m - 1) / m * ((without[:, j] - without[:, j].mean()) ** 2).sum())
            assert br.quantity(q, {length: code}, log=False)["se"] == pytest.approx(jackknife, rel=0.05), (length, j)
            assert np.corrcoef(np.bincount(code, q[1:]), q[0] - without[:, j])[0, 1] > 0.99


def test_the_errors_behind_the_statements_come_from_refits(monkeypatch) -> None:
    """A whole read-out with 12, 8 or 4 blocks: the odds ratios and B of both statements against the jackknife by hand, in which the
    scenes of a block get no weight. One block has rows in `complete` only."""
    rows = paired(120, seed=3)
    rows = rows[(rows["setting"] == "complete") | ~rows["uid"].between(20, 29)]
    scenes = scenes_of(rows, apart=6.0, per_run=30)
    scenes["weight"] = weight = np.random.default_rng(4).uniform(0.2, 1.0, 120)
    block, longer = br.blocks(scenes)
    ors = br.read_out(of(rows), scenes, pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]["odds_ratios"]["womd"]
    of_setting = {s: br.gather(of(rows)(s), scenes, {"main": weight}) for s in ("complete", "womd")}
    designs, asked = br.designs, [(k, what) for k in (br.REGISTERED, br.MAIN) for what in ("odds_ratio", "B")]
    monkeypatch.setattr(br, "designs", lambda x: {"beside_sdc": designs(x)["beside_sdc"]})

    def quantities(w: np.ndarray) -> list[np.ndarray]:
        e = {(s, *k): v for s, g in of_setting.items() for k, v in br.estimates(g, "main", w, block).items()}
        return [br.inflation(e, ("womd", *k)) if what == "B" else e[("womd", *k, False)][0] for k, what in asked]

    se, half, plain = {}, {}, quantities(weight)
    for length, code in longer.items():
        m = {60: 12, 120: 8, 180: 4}[length]
        without = np.array([[q[0] for q in quantities(np.where(code[block] == b, 0.0, weight))] for b in range(m)])
        used = np.abs(without - [q[0] for q in plain]) > 1e-9                                       # B: all; womd's odds ratios: not that block
        n = used.sum(axis=0)
        mean = (without * used).sum(axis=0) / n
        se[length] = np.sqrt((n - 1) / n * ((without - mean) ** 2 * used).sum(axis=0))
        half[length] = se[length] * student.ppf(0.975, n - 1)
    for j, ((design, outcome), what) in enumerate(asked):
        q, length = ors[design][outcome][what], max(half, key=lambda k, j=j: half[k][j])
        assert q["block_s"] == length and q["se_log"] == pytest.approx(se[length][j], abs=2e-5), (design, what)
        first = br.quantity(plain[j], {length: longer[length]})["se_log"]
        assert abs(first / q["se_log"] - 1) > 0.005, (design, what)                                    # another number to first order


def test_an_estimate_that_does_not_exist_without_a_block_has_no_interval() -> None:
    rows, lost = paired(120, seed=3), ["need", "line", "touch"]
    few = (rows["setting"] == "womd") & rows["sdc"] & (rows["uid"] >= 10)                              # all events of the reference in one block
    rows["y"], rows[lost] = rows["y"] & ~few, rows[lost].mask(few)
    scenes = scenes_of(rows, apart=6.0, per_run=30)
    block, longer = br.blocks(scenes)
    e = {(s, *k): v for s in ("complete", "womd")
         for k, v in br.estimates(br.gather(of(rows)(s), scenes, {"main": np.ones(120)}), "main", np.ones(120), block, longer).items()}
    q = br.odds_ratios(e, ONE, longer)["womd"]
    for design, outcome in (br.REGISTERED, br.MAIN):
        assert set(q[design][outcome]["B"]) == set(q[design][outcome]["odds_ratio"]) == {"value"} and q[design][outcome]["B"]["value"] < 1
    assert br.statements({"womd": q}, CONFIRMED)["womd"] == {"registered": None, "main": None}


def test_blocks_lie_in_each_other_and_the_length_with_the_largest_error_is_taken() -> None:
    k = np.arange(48)
    scenes = pd.DataFrame({"site": "a", "run": k // 24, "t0": 15.0 * (k % 24)})               # 12, 6 and 4 blocks of 4, 8 and 12 scenes
    block, longer = br.blocks(scenes)
    assert block.tolist() == (k // 4).tolist() and [q[block].tolist() for q in longer.values()] == [(k // n).tolist() for n in (4, 8, 12)]
    infl = np.tile([0.1, 0.1, 0.1, -0.1, -0.1, -0.1], 2)                                          # neighbours alike, threes most
    q = br.quantity(np.append(0.2, infl), longer)
    assert q["block_s"] == 180 and q["se_log"] == pytest.approx(math.sqrt(4 * 0.09 * 4 / 3), abs=1e-5)
    assert q["value"] == pytest.approx(math.exp(0.2), abs=1e-4)
    assert q["blocks"] == 4 and q["ci95"] == pytest.approx([math.exp(0.2 + z * student.ppf(0.975, 3) * q["se_log"]) for z in (-1, 1)], abs=1e-3)
    q = br.quantity(np.append(0.2, np.tile([0.1, 0.1, -0.07], 4)), longer, log=False)         # SE 0.330 at 60 s, but the widest at 180 s
    assert q["block_s"] == 180 and q["se"] == pytest.approx(math.sqrt(4 * 0.13 ** 2 * 4 / 3), abs=1e-5)
    x = np.array([0.1, 0.2, 0.2, 0.3])                                                        # without each block; two leave the estimate as it is
    q = br.quantity(np.append(0.2, infl), {180: longer[180]}, log=False, again={180: x})
    assert q["blocks"] == 2 and q["se"] == pytest.approx(math.sqrt(1 / 2 * (0.1 ** 2 + 0.1 ** 2)), abs=1e-5)
    some = np.where(np.arange(12) < 4, infl, 0.0)                                             # m: the blocks that hold any
    assert br.quantity(np.append(0.2, some), {60: longer[60]}, log=False)["se"] == pytest.approx(math.sqrt(4 * 0.01 * 4 / 3), abs=1e-5)
    assert br.quantity(np.zeros(13), longer) == {"value": 1.0, "log": 0.0, "se_log": 0.0, "ci95": [1.0, 1.0], "block_s": 60, "blocks": 0}
    assert br.quantity(np.full(13, np.nan), longer) == {"value": None}
    assert br.quantity(np.append(0.0, np.arange(12) == 3), longer) == {"value": 1.0}                    # one block tells nothing
    assert br.ratio(np.array([2.0, 0.1, 0.0]), np.array([4.0, 0.0, 0.2])).tolist() == pytest.approx([0.5, 0.1 / 4, -2 * 0.2 / 4 ** 2])


# ---- statements, random windows, coverage, responses ------------------------------------------------------

def test_the_statements_by_hand() -> None:
    def b(value: float, se: float, ci: tuple[float, float], blocks: int = 31) -> dict:
        return {"B": {"value": value, "log": math.log(value), "se_log": se, "ci95": list(ci), "block_s": 60, "blocks": blocks}}

    def ors(registered: dict, main: dict) -> dict:
        return {"registered": {"completed_unweighted": registered}, "beside_sdc": {"completed": main}}

    h1, d4_main = {"estimate": math.log(1.755), "se": 0.0712}, {"estimate": math.log(1.325), "se": 0.1236}
    womd = {"registered": h1, "main": d4_main, "H2": {"estimate": -0.106}, "H3": {"estimate": -0.090}}
    s = br.statements({"womd": ors(b(1.1, 0.03, (1.03, 1.17)), b(0.93, 0.08, (0.79, 1.09))), "published": ors(b(1.6, 0.1, (1.3, 1.96)), {"B": {"value": 1.0}})}, womd)
    for name, value, se, made, its in (("registered", 1.755, 0.0712, 1.1, 0.03), ("main", 1.325, 0.1236, 0.93, 0.08)):
        q, half = s["womd"][name], student.ppf(0.975, 30) * math.hypot(se, its)
        assert q["womd"] == pytest.approx(value) and q["B"] == made and q["womd_over_B"]["value"] == pytest.approx(value / made, abs=1e-4)
        assert q["womd_over_B"]["ci95"] == pytest.approx([value / made * math.exp(-half), value / made * math.exp(half)], abs=1e-4)
        assert q["not_by_the_viewpoint_alone"]
    assert not s["published"]["registered"]["not_by_the_viewpoint_alone"]                              # 1.10 [0.86, 1.41]
    assert s["published"]["main"] is None and set(s) == {"womd", "published"}                           # no interval, no statement

    for upper, shown in ((1.32, True), (1.325, False), (1.5, False)):                                   # the limit, not the estimate
        main = br.statements({"womd": ors(b(1.1, 0.03, (1.03, 1.17)), b(1.0, 0.1, (0.7, upper)))}, womd)["womd"]["main"]
        assert main["not_by_the_viewpoint_alone"] is shown

    def made(h2: tuple[float, float], h3: dict) -> dict:
        return {"own": {"response": {"difference": {"value": sum(h2) / 2, "se": 0.01, "ci95": list(h2)}}, "f_min_after": {"difference": h3}}}

    for limits, shown in (((-0.02, 0.01), True), ((-0.105, 0.01), True), ((-0.107, 0.01), False), ((-0.3, -0.2), False), ((0.2, 0.3), True)):
        s = br.statements({}, womd, made(limits, {"value": 0.0}))
        assert s["H2"]["not_by_the_viewpoint_alone"] is shown and s["H3"] is None and s["H2"]["womd"] == -0.106
    turned = br.statements({}, {**womd, "H2": {"estimate": 0.106}}, made((-0.3, 0.105), {"value": 0.0}))["H2"]
    assert turned["not_by_the_viewpoint_alone"] and s["womd"] == {"registered": None, "main": None}


def test_random_windows_beside_the_weighted_design_and_the_covered_ones(first_order) -> None:
    rows = paired(1500, seed=4)
    alone = np.arange(1500) % 3 == 0
    scenes = scenes_of(rows).assign(random=alone, weight=np.where(alone, np.linspace(0.3, 0.9, 1500), 0.2), cover_ahead=np.linspace(60, 160, 1500), cover_behind=200.0)
    r = br.read_out(of(rows), scenes, pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]
    by_hand = br.read_out(of(rows[rows["uid"] % 3 == 0]), scenes[alone].assign(weight=1.0), pd.DataFrame(), CONFIRMED, SHARE, WOMD, ONE, "a")["main"]
    assert "registered/completed_unweighted" not in r["random_windows"]["complete"]
    q = r["random_windows"]["womd"]["registered/completed_unweighted"]
    b = [x["odds_ratios"]["womd"]["registered"]["completed_unweighted"]["B"] for x in (by_hand, r)]
    assert q["B"] == [v["value"] for v in b] and q["se_ln_B"] == pytest.approx([v["se_log"] for v in b], abs=2e-5)
    assert q["se_ln_B_falls_by_factor"] == pytest.approx(b[0]["se_log"] / b[1]["se_log"], abs=0.01) and 1.0 < q["se_ln_B_falls_by_factor"] < 2.0
    assert r["coverage"]["limit_m"] == 100.0 and r["well_covered_windows"]["windows"] == (scenes["cover_ahead"] >= 100).sum()
    assert r["windows"] == 1500 and r["sum_of_weights"] == pytest.approx(500 * 0.6 + 1000 * 0.2, abs=0.3) and "responses" not in r
    limit, well = br.coverage(scenes.assign(cover_behind=91.7), np.ones(1500, dtype=bool))     # none reaches 100 m: the median, in whole metres
    assert limit["limit_m"] == 91.0 and limit["share_covered_to_100_m"] == 0.0
    assert well.tolist() == (scenes["cover_ahead"] >= 91.0).tolist() and ((scenes["cover_ahead"] >= 91.0) & (scenes["cover_ahead"] < 91.7)).any()


def test_errors_of_the_responses_are_weighted_with_the_distances_of_womd() -> None:
    rng = np.random.default_rng(2)
    n = 2000
    scenes = pd.DataFrame({"uid": np.arange(41), "site": "a", "run": 1, "t0": 60.0 * (np.arange(41) // 2)})
    distance, sdc = rng.uniform(0, 75, n), np.arange(n) < 200
    error = np.array([0.1, 0.0, -0.2, 0.4, 1.0])[np.digitize(distance, br.DISTANCES)]
    clean = {f"clean_{m}": rng.normal(size=n) for m in br.HYPOTHESES}
    e = pd.DataFrame({"uid": rng.integers(0, 40, n), "distance": distance, "sdc": sdc, "found": np.arange(n) % 4 != 0, **clean,
                      **{f"seen_{m}": clean[f"clean_{m}"] + np.where(sdc, 0.0, error) for m in br.HYPOTHESES},
                      **{f"own_{m}": np.where(np.arange(n) % 4 != 0, clean[f"clean_{m}"] + np.where(sdc, 0.3, 2 * error), np.nan) for m in br.HYPOTHESES}})
    e.loc[200:209, "seen_response"] = np.nan
    e = pd.concat([e, e.assign(uid=40)])                                                       # a scene without weight
    weight = np.where(np.arange(41) < 40, 0.5, 0.0)
    r = br.responses(e, scenes, weight, *br.blocks(scenes), SHARE, CONFIRMED)
    assert r["human"] == {"events": 1800, "share_not_found": 0.25} and r["reference"]["events"] == 200
    for m, h in br.HYPOTHESES.items():
        seen, own = r["seen"][m], r["own"][m]
        assert seen["mean_human_by_distance"] == pytest.approx([0.1, 0.0, -0.2, 0.4, 1.0], abs=1e-4) and seen["human"]["value"] == pytest.approx(0.05, abs=1e-4)
        assert seen["difference"]["value"] == pytest.approx(-0.05, abs=1e-4) and seen["difference"]["ci95"] == pytest.approx([-0.05, -0.05], abs=1e-3)
        assert own["reference"]["value"] == pytest.approx(0.3, abs=1e-4) and own["difference"]["value"] == pytest.approx(0.2, abs=1e-4)
        assert own["n_reference"] == 150 and seen[h] == CONFIRMED[h]["estimate"]
    assert sum(r["seen"]["response"]["n_human_by_distance"]) == 1790


def test_the_errors_of_the_responses_are_those_of_refits() -> None:
    """The mean of the reference minus that of the human followers. The second band of distance has events in one block only: without
    it its share goes to the first."""
    rng, n = np.random.default_rng(3), 300
    scenes = pd.DataFrame({"uid": np.arange(20), "site": "a", "run": 1, "t0": 200.0 * np.arange(20)})
    e = pd.DataFrame({"uid": rng.integers(0, 20, n), "found": True, **{f"{of}_{m}": 0.0 for of in ("clean", "seen", "own") for m in br.HYPOTHESES}})
    far = e["uid"] == 7
    e["distance"], e["sdc"] = np.where(far, 20.0, 5.0), ~far & (rng.random(n) < 0.3)
    e["own_response"] = rng.normal(size=n) + rng.normal(size=20)[e["uid"]]
    weight = rng.uniform(0.2, 1.0, 20)

    def means(use: np.ndarray) -> np.ndarray:
        near, other, ref = (np.average(e["own_response"][m], weights=weight[e["uid"]][m]) if m.any() else None
                            for m in (use & ~far & ~e["sdc"], use & far, use & e["sdc"]))
        human = near if other is None else 0.6 * near + 0.4 * other
        return np.array([human, ref, ref - human])

    r = br.responses(e, scenes, weight, *br.blocks(scenes), [0.6, 0.4, 0, 0, 0], CONFIRMED)["own"]["response"]
    value, without = means(e["uid"] >= 0), np.array([means(e["uid"] != u) for u in range(20)])
    for j, name in enumerate(("human", "reference", "difference")):
        x = without[np.abs(without[:, j] - value[j]) > 1e-12, j]                               # of the blocks that change it
        assert r[name]["value"] == pytest.approx(value[j], abs=1e-4) and r[name]["blocks"] == x.size
        assert r[name]["se"] == pytest.approx(math.sqrt((x.size - 1) / x.size * ((x - x.mean()) ** 2).sum()), abs=2e-5), name
    assert r["human"]["blocks"] == 20 > r["reference"]["blocks"]                               # block 7 has none of the reference's events


def test_the_main_result_is_that_of_the_unseen_sites(first_order) -> None:
    rows = paired(600, seed=6)
    scenes = scenes_of(rows).assign(site=np.repeat(["a", "b", "c"], 200))
    e = pd.DataFrame({"uid": [1, 250], "distance": 20.0, "sdc": [False, True], "found": True, **{f"{q}_{m}": 0.1 for q in ("clean", "seen", "own") for m in br.HYPOTHESES}})
    r = br.read_out(of(rows), scenes, e, CONFIRMED, SHARE, WOMD, ONE, "a")
    assert r["main"]["sites"] == ["b", "c"] and r["main"]["windows"] == 400 and list(r["other_sets"]) == ["all_sites", "a", "b", "c"]
    assert r["other_sets"]["all_sites"]["windows"] == 600 and r["other_sets"]["b"]["windows"] == 200
    assert r["main"]["responses"]["reference"]["events"] == 1 and r["main"]["responses"]["human"]["events"] == 0
    only = (scenes["site"] != "a").to_numpy()
    want = br.read_out(of(rows[rows["uid"] >= 200]), scenes[only], e.iloc[1:], CONFIRMED, SHARE, WOMD, ONE, "z")["main"]
    assert {k: v for k, v in r["main"].items() if k != "responses"} == {k: v for k, v in want.items() if k != "responses"}
    alone = br.read_out(of(rows[rows["uid"] < 200]), scenes[~only], e.iloc[:1], CONFIRMED, SHARE, WOMD, ONE, "a")
    assert alone["main"]["sites"] == ["a"] and "other_sets" not in alone and alone["main"]["odds_ratios"] == r["other_sets"]["a"]["odds_ratios"]
    assert set(br.headlines(r)) == {"windows", "statements", "B"}
    json.dumps(r, allow_nan=False)

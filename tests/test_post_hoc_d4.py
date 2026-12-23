"""Post hoc blocks of s46 (lane strata, follower size, records, attempts) and s48 (complete records): deviations D4 and V2.
The vectorised sums are held against plain loops, the regression against s50.ols, the form of the older blocks against
the code that wrote them."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.contingency_tables import StratifiedTable

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import events, sample
from womdcut.scenario import make_uid

_scripts = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _scripts / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s50 = _load("s50", "s50_confirmatory.py")
s46, s48 = s50.s46, s50.s48

T = np.arange(0.0, 20.0, 0.5)
LAST = 19.8
FORM = ["extra_keys", "log_odds_ratio", "se", "odds_ratio", "ci95", "percentile_ci", "strata_with_both",
        "segments_with_both"]


def world(seed: int = 0, n_seg: int = 50) -> dict[str, pd.DataFrame]:
    """Opportunity rows as stored (two target lanes per cutter and side, a follower on each), their H1 rows, attempts and
    vehicle records of `n_seg` segments with three cutters each; follower 1 of every segment is the SDC."""
    rng = np.random.default_rng(seed)
    raw, att, rec = [], [], []
    for uid in range(1, n_seg + 1):
        for f in range(1, 7):
            rec.append({"uid": uid, "object_id": f, "is_sdc": f == 1,
                        "length": 5.3 if f == 1 else float(rng.choice([3.5, 4.8, 9.0])),
                        "t_last": LAST, "run_start": [0.0], "run_end": [LAST if f == 1 or rng.random() < 0.5 else 11.7]})
        for c in (101, 102, 103):
            cut = float(rng.choice([LAST, 8.2, 14.9]))
            rec.append({"uid": uid, "object_id": c, "is_sdc": False, "length": 4.5, "t_last": LAST,
                        "run_start": [0.0, cut + 1.5],
                        "run_end": [cut, LAST]} if cut < LAST else
                       {"uid": uid, "object_id": c, "is_sdc": False, "length": 4.5, "t_last": LAST, "run_start": [0.0],
                        "run_end": [LAST]})
            for side in ("left", "right"):
                followers = rng.choice(np.arange(1, 7), 2, replace=False)
                dist = rng.uniform(4.0, 55.0, 2)
                for u, t in enumerate(T[T <= cut]):
                    if u % 14 == 13:
                        followers = rng.choice(np.arange(1, 7), 2, replace=False)
                    raw += [{"uid": uid, "t": t, "cutter_id": c, "side": side, "follower_id": int(followers[j]),
                             "lane_b": 10 * c + 2 * (side == "left") + j, "lag_dist": dist[j]} for j in (0, 1)]
            for _ in range(int(rng.integers(0, 4))):
                side = str(rng.choice(["left", "right"]))
                on = float(rng.uniform(0.0, 18.0))
                lane = 10 * c + 2 * (side == "left") + int(rng.integers(0, 2))
                att.append({"uid": uid, "cutter_id": c, "side": side, "t_on": on, "t_end": on + float(rng.uniform(0.5, 4.0)),
                            "corridor_b": [lane] if rng.random() < 0.5 else [lane - lane % 2, lane - lane % 2 + 1],
                            "reach_max": float(rng.uniform(0.0, 0.8)), "outcome": str(rng.choice(at.OUTCOMES))})
    raw = pd.DataFrame(raw)
    h1 = raw[raw["lag_dist"] > 8.0].reset_index(drop=True)            # some nearest followers are no H1 rows (lag gap <= 0)
    n = len(h1)
    h1 = h1.assign(sdc=(h1["follower_id"] == 1).astype(int), weight=1.0, lag_gap=h1["lag_dist"] - 5.0,
                   v_c=rng.uniform(3, 25, n),
                   sdc_dist=rng.uniform(0, 60, n), y=(rng.random(n) < 0.02).astype(int), has_lead=0, lead_gap=np.nan,
                   has_own=0, own_thw_f=10.0)
    return {"raw": raw, "h1": s46.bands(h1), "att": pd.DataFrame(att), "rec": pd.DataFrame(rec)}


def loops(w: dict[str, pd.DataFrame]) -> tuple[np.ndarray, list[int | None]]:
    """(inside, credit) by plain loops: for each H1 row whether its cutter is inside an attempt, and for each attempt the
    index of the H1 row it is credited to (None: no candidate, or the nearest follower's row is not in H1)."""
    inside = np.zeros(len(w["h1"]), dtype=bool)
    att = w["att"].to_dict("records")
    rows = {(r.uid, r.cutter_id, r.side, r.t, r.follower_id): i for i, r in enumerate(w["h1"].itertuples())}
    for i, r in enumerate(w["h1"].itertuples()):
        inside[i] = any(a["uid"] == r.uid and a["cutter_id"] == r.cutter_id and a["t_on"] < r.t <= a["t_end"] for a in att)
    raw = {}
    for r in w["raw"].itertuples():
        raw.setdefault((r.uid, r.cutter_id, r.side), []).append(r)
    credit = []
    for a in att:
        near = [r for r in raw.get((a["uid"], a["cutter_id"], a["side"]), [])
                if r.t <= a["t_on"] < r.t + 0.5 and r.lane_b in a["corridor_b"]]
        r = min(near, key=lambda r: r.lag_dist) if near else None
        credit.append(None if r is None else rows.get((r.uid, r.cutter_id, r.side, r.t, r.follower_id)))
    return inside, credit


# ---- attempts --------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_attempt_sums_equal_plain_loops(seed: int) -> None:
    w = world(seed)
    h1, att = w["h1"], w["att"]
    acc: dict = {}
    s46.attempt_sums(acc, h1, w["raw"], att)
    inside, credit = loops(w)
    assert (ar.inside(h1, att) == inside).all() and 0.03 < inside.mean() < 0.5
    risk = h1[~inside]
    assert acc["rows"].tolist() == [int((risk["sdc"] == 1).sum()), int((risk["sdc"] == 0).sum())]
    assert acc["inside"].tolist() == [int((h1["sdc"] == 1)[inside].sum()), int((h1["sdc"] == 0)[inside].sum())]
    for name, chosen in (("attempts", att["reach_max"] >= 0), ("attempts_reach_0.3_m", att["reach_max"] >= 0.3),
                         ("completed", att["outcome"] == "completed")):
        hit = np.zeros(len(h1), dtype=int)
        hit[[r for r, c in zip(credit, chosen, strict=True) if c and r is not None]] = 1
        x = h1.assign(y=hit)[~inside]
        assert acc[f"y_{name}"].tolist() == [int(x.loc[x["sdc"] == s, "y"].sum()) for s in (1, 0)] and x["y"].sum() > 20
        want = s46.mh_segments(x)
        assert (np.array_equal(acc[f"mh_{name}"][0]["num"], want["num"])
                and np.array_equal(acc[f"mh_{name}"][0]["den"], want["den"]))
    got = acc["credited"][0]
    kept = [n for n, r in enumerate(credit) if r is not None and not inside[r]]
    assert (len(got) == len(kept)
            and got["outcome"].value_counts().to_dict() == att["outcome"].iloc[kept].value_counts().to_dict())


def test_attempts_block_counts_and_rates() -> None:
    w = world(5)
    acc: dict = {}
    s46.attempt_sums(acc, w["h1"], w["raw"], w["att"])
    out = s46.attempts_from(acc)
    assert (list(out["attempts"]) == [*FORM, "attempts_in_those_strata"]
            and out["attempts_and_sdc_distance"]["extra_keys"] == ["db"])
    inside, credit = loops(w)
    rows = [r for r in credit if r is not None and not inside[r]]
    n = {s: int((w["h1"]["sdc"].to_numpy()[~inside] == s).sum()) for s in (1, 0)}
    hits = {s: len({r for r in rows if w["h1"]["sdc"].iloc[r] == s}) for s in (1, 0)}      # rows with an attempt, once each
    assert out["per_1000_s"]["attempts"] == {"sdc": round(1000 * hits[1] / (0.5 * n[1]), 3),
                                             "hdv": round(1000 * hits[0] / (0.5 * n[0]), 3)}
    assert (sum(v["sdc"] + v["hdv"] for v in out["outcomes"].values()) == len(rows)
            and list(out["outcomes"]) == list(at.OUTCOMES))
    done = [w["att"]["outcome"].iloc[a] for a, r in enumerate(credit)
            if r is not None and not inside[r] and w["h1"]["sdc"].iloc[r] == 1]
    solved = [o for o in done if o in s46.RESOLVED]
    assert out["share_completed_of_resolved"]["sdc"] == round(solved.count("completed") / len(solved), 4)


def test_parts_add_up_to_the_whole() -> None:
    w = world(6)
    whole, parts = {}, {}
    s46.attempt_sums(whole, w["h1"], w["raw"], w["att"])
    s46.records_sums(whole, w["h1"], w["raw"], w["att"], w["rec"])
    for m in (lambda d: d["uid"] <= 20, lambda d: d["uid"] > 20):
        p = {k: d[m(d)].reset_index(drop=True) for k, d in w.items()}
        s46.attempt_sums(parts, p["h1"], p["raw"], p["att"])
        s46.records_sums(parts, p["h1"], p["raw"], p["att"], p["rec"])
    assert s46.attempts_from(whole) == s46.attempts_from(parts) and s46.records_from(whole) == s46.records_from(parts)


def test_pooled_odds_ratio_is_mantel_haenszel_over_the_bands() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    d = pd.DataFrame({"uid": rng.integers(0, 300, n), "sdc": rng.integers(0, 2, n), "lag_gap": rng.uniform(0, 60, n),
                      "v_c": rng.uniform(3, 25, n)})
    d["done"] = rng.random(n) < 0.3 + 0.2 * d["sdc"] + 0.2 * (d["lag_gap"] > 20)
    out = s46.pooled_odds(d)
    band = np.digitize(d["lag_gap"], s46.GAP_CUTS) * 3 + np.digitize(d["v_c"], s46.SPEED_CUTS)
    tables = [np.array([[((x["sdc"] == 1) & x["done"]).sum(), ((x["sdc"] == 1) & ~x["done"]).sum()],
                        [((x["sdc"] == 0) & x["done"]).sum(), ((x["sdc"] == 0) & ~x["done"]).sum()]])
              for _, x in d.groupby(band)]
    ref = StratifiedTable(tables)
    assert out["log_odds_ratio"] == pytest.approx(math.log(ref.oddsratio_pooled)) and out["strata_with_both"] == 15
    assert out["se"] == pytest.approx(ref.logodds_pooled_se, rel=0.15) and out["segments"] == 300   # no effect of segments here
    lo, hi = out["ci95"]
    assert lo < out["odds_ratio"] < hi and lo < math.exp(0.8) and list(out)[:4] == FORM[:4]


# ---- records ---------------------------------------------------------------------------------------

def test_lost_in_the_middle_of_the_segment_not_at_its_end() -> None:
    t = np.array([0.0, 3.0, 3.1, 8.0, 14.0, 15.0, 17.5])
    end = np.array([8.0, 8.0, 8.02, 8.0, 19.8, 19.0, 18.8])
    assert s46.lost(t, end, np.full(7, 19.8)).tolist() == [False, True, True, True, False, False, True]
    #                            8 s later, 5 s, 4.92 s, at t itself; at the segment's end; 0.8 s before it; 1.0 s before it


def test_lost_from_a_scenario_whose_record_ends_in_the_middle() -> None:
    from test_attempts import CAR, scripted, tables  # the scripted scenes of the attempts
    for last, want in ((None, 0), (69, 1)):                        # to the end of the 15 s; to 6.9 s
        rows, _, rec = tables(scripted(lambda t: 0.0 * t, last=last))
        rows = rows[rows["cutter_track"] == CAR]
        c = ar.tracked(rows, rec, "cutter")
        flag = s46.lost(rows["t"].to_numpy(), c["end"].to_numpy(), c["t_last"].to_numpy())
        assert np.isfinite(c["end"]).all() and flag.any() == bool(want)
        if want:
            assert set(rows.loc[flag, "t"].round(1)) == set(np.arange(2.0, 7.0, 0.5))      # 2.0 ... 6.5 s: within 5 s of 6.9


def test_records_sums_equal_plain_loops() -> None:
    w = world(3)
    h1, rec = w["h1"], w["rec"]
    acc: dict = {}
    s46.records_sums(acc, h1, w["raw"], w["att"], rec)
    runs = {(r["uid"], r["object_id"]): r for r in rec.to_dict("records")}

    def is_lost(uid: int, who: int, t: float) -> bool:
        end = [e for b, e in zip(runs[(uid, who)]["run_start"], runs[(uid, who)]["run_end"], strict=True) if b <= t <= e]
        return bool(end) and end[0] <= t + 5.0 and LAST - end[0] >= 1.0

    left = (LAST - h1["t"] >= 6.0).to_numpy()
    lost_c = np.array([is_lost(r.uid, r.cutter_id, r.t) for r in h1.itertuples()])
    lost_f = np.array([is_lost(r.uid, r.follower_id, r.t) for r in h1.itertuples()])
    sdc = (h1["sdc"] == 1).to_numpy()
    out = s46.records_from(acc)
    assert out["rows_with_6_s_left"] == {"sdc": int((left & sdc).sum()), "hdv": int((left & ~sdc).sum())}
    assert out["rows_lost_cutter"] == {"sdc": int((left & sdc & lost_c).sum()), "hdv": int((left & ~sdc & lost_c).sum())}
    assert out["share_lost_human_follower"] == round((left & ~sdc & lost_f).sum() / (left & ~sdc).sum(), 4) > 0
    assert (out["odds_ratio_lost_cutter"]["log_odds_ratio"]
            == s46.mantel_haenszel(h1[left].assign(y=lost_c[left].astype(int)), 10)["log_odds_ratio"])
    y = h1["y"].to_numpy().copy()
    _, credit = loops(w)
    rows = {r for r, o in zip(credit, w["att"]["outcome"], strict=True) if o == "crossed_lost" and r is not None}
    added = sorted(r for r in rows if y[r] == 0)
    y[added] = 1
    assert sum(out["crossed_lost_counted_as_cut_ins"].values()) == len(added) > 0
    assert out["h1_with_crossed_lost"]["log_odds_ratio"] == s46.mantel_haenszel(h1.assign(y=y), 10)["log_odds_ratio"]


# ---- lane strata and follower size -------------------------------------------------------------------

def test_lane_strata_are_the_keys_of_mantel_haenszel() -> None:
    w = world(4)
    acc: dict = {}
    s46.lane_strata_sums(acc, w["h1"])
    fine = w["h1"].assign(fb=np.digitize(w["h1"]["lag_gap"], [2.5, 5, 7.5, 10, 15, 20, 30, 40, 50]))
    assert list(acc) == ["lane_b", "side", "fine_gap", "lane_b_and_fine_gap"]
    for name, keys in (("lane_b", ("lane_b",)), ("side", ("side",)), ("fine_gap", ("fb",)),
                       ("lane_b_and_fine_gap", ("lane_b", "fb"))):
        out = s46.odds(acc[name], s46.LANE_STRATA[name])
        ref = s46.mantel_haenszel(fine, s46.EXTRA_BOOT, keys=keys)
        assert out["log_odds_ratio"] == ref["log_odds_ratio"] and out["percentile_ci"] == ref["ci"]
        assert out["extra_keys"] == list(keys) and list(out) == [*FORM, "cut_ins_in_those_strata"]


def test_follower_size_keeps_cars_and_every_row_of_the_sdc() -> None:
    w = world(7)
    h1, rec = w["h1"], w["rec"].copy()
    rec.loc[rec["object_id"] == 1, "length"] = 7.0                            # the SDC's own length does not matter
    size = {(r.uid, r.object_id): r.length for r in rec.itertuples()}
    length = np.array([size[(r.uid, r.follower_id)] for r in h1.itertuples()])
    acc: dict = {}
    s46.follower_size_sums(acc, h1, rec)
    out = s46.follower_size_from(acc)
    human = (h1["sdc"] == 0).to_numpy()
    keep = ~human | ((length >= 4.0) & (length < 6.0))
    assert out["human_followers_4_to_6_m"]["log_odds_ratio"] == s46.mantel_haenszel(h1[keep], 10)["log_odds_ratio"]
    assert out["sdc_length_m"] == [7.0]
    rows = out["rows_of_human_followers"]
    assert [rows[k]["n"] for k in s46.CAR_NAMES] == [int((human & (length == v)).sum()) for v in (3.5, 4.8, 9.0)]
    assert sum(v["share"] for v in rows.values()) == pytest.approx(1.0, abs=2e-4)
    with pytest.raises(ValueError, match="record"):                           # records of other scenarios
        s46.follower_size_sums({}, h1, rec.assign(uid=rec["uid"] + 1000))


def test_the_form_of_the_older_block_is_unchanged() -> None:
    """extra_strata as committed before D4 (00893e4), value for value and key for key."""
    def before(parts):
        out = {}
        for name, ps in parts.items():
            draws: list[float] = []
            r = s46.mh_combine(ps, s46.EXTRA_BOOT, draws_out=draws)
            lb = np.log(np.asarray(draws))
            est, se = r["log_odds_ratio"], float(np.std(lb[np.isfinite(lb)], ddof=1))
            out[name] = {"extra_keys": list(s46.EXTRA_STRATA[name]), "log_odds_ratio": est, "se": se,
                         "odds_ratio": round(math.exp(est), 4),
                         "ci95": [round(math.exp(est - 1.96 * se), 4), round(math.exp(est + 1.96 * se), 4)],
                         "percentile_ci": r["ci"], "strata_with_both": r["strata_with_both"],
                         "segments_with_both": r["segments_with_both"],
                         "cut_ins_in_those_strata": r["cut_ins_in_those_strata"]}
        return out

    h1 = world(8)["h1"]
    parts = {name: [s46.mh_segments(h1, keys)] for name, keys in s46.EXTRA_STRATA.items()}
    now, then = s46.extra_strata(parts), before(parts)
    assert now == then and [list(v) for v in now.values()] == [list(v) for v in then.values()]


# ---- the tables that go with the opportunity parts ----------------------------------------------------

def test_companions_are_the_parts_of_the_same_scenarios(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(events, "default_root", lambda: tmp_path)
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    assert (s46.companion("/x/opportunity_dev/training_20s/part-007.parquet", "attempts")
            == Path("/x/attempts_dev/training_20s/part-007.parquet"))
    assert (s46.companion("/x/opportunity/validation_seg/part-000.parquet", "records")
            == Path("/x/records/validation_seg/part-000.parquet"))
    uid = [make_uid("training_20s", 3, 1), make_uid("training_20s", 4, 1)]
    part = "training_20s/part-000.parquet"
    base = {"uid": uid, "dev": [True, False]}
    for table, extra in (("opportunity_dev", {c: [0, 0] for c in s46.RAW if c not in base}),
                         ("attempts_dev", {"t_on": [1.0, 2.0]}),
                         ("records_dev", {"length": [4.0, 5.0]})):
        (tmp_path / table / "training_20s").mkdir(parents=True)
        pd.DataFrame({**base, **extra}).to_parquet(tmp_path / table / part)
    raw, att, rec = s46.companions(str(tmp_path / "opportunity_dev" / part), [("dev", "==", True)])
    assert [len(d) for d in (raw, att, rec)] == [1, 1, 1] and att["t_on"].tolist() == [1.0]      # the sample's rows only
    for table in ("opportunity", "attempts", "records"):
        (tmp_path / f"{table}_dev").rename(tmp_path / table)                  # the full tables, as the confirmation run reads them
    monkeypatch.setattr(sample, "name", lambda: "confirm")
    monkeypatch.setattr(s46, "as_pinned", lambda p: p)
    raw, att, rec = s46.companions(str(tmp_path / "opportunity" / part), [("dev", "==", False)])
    assert [d["uid"].tolist() for d in (raw, att, rec)] == [uid[1:]] * 3 and att["t_on"].tolist() == [2.0]    # the other rows only


def test_s46_stops_before_any_work_without_the_attempts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(events, "default_root", lambda: tmp_path)
    monkeypatch.setattr(sample, "output_file", lambda name: tmp_path / name)
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    monkeypatch.setattr(s46.s45, "parts", lambda *a, **k: pytest.fail("work before the check"))
    p = tmp_path / "opportunity_dev/training_20s/part-000.parquet"
    p.parent.mkdir(parents=True)
    pd.DataFrame({"uid": [1], "dev": [True]}).to_parquet(p)
    with pytest.raises(SystemExit, match="s25_attempts"):
        s46.main([])


@pytest.mark.parametrize(("name", "args", "older"), [("dev", [], True), ("dev", ["--d4-only"], False), ("confirm", [], False)])
def test_a_frozen_run_is_d4_only_without_an_argument(name: str, args: list[str], older: bool, tmp_path, monkeypatch) -> None:
    """The guard refuses arguments on a frozen sample (womdcut.sample), so the older blocks have to stay out by themselves."""
    class Reached(Exception):
        pass

    def reached(what: str):
        def stop(*_):
            raise Reached(what)
        return stop

    monkeypatch.setattr(sample, "name", lambda: name)
    monkeypatch.setattr(sample, "output_file", lambda file: tmp_path / file)
    monkeypatch.setattr(s46.s45, "_paths", lambda: ([__file__], None))
    monkeypatch.setattr(s46, "companion", lambda path, table: Path(path))
    n = 40
    d = pd.DataFrame({"uid": 1, "t": np.arange(n) * 0.5, "cutter_id": 7, "follower_id": 2, "lane_a": 1, "lane_b": 2, "sdc": np.arange(n) % 2,
                      "y": 0, "weight": 1.0, "lag_gap": 9.0, "sdc_dist": 20.0, "mining": "neither", "leader_b_is_sdc": False, "lead_gap": 5.0,
                      **{c: 1.0 for c in s46.TERMS if c != "lag_gap"}})
    monkeypatch.setattr(s46.s45, "parts", lambda: iter([d]))
    monkeypatch.setattr(s46, "older_sums", reached("older"))
    monkeypatch.setattr(s46, "junction_sums", reached("d4"))
    with pytest.raises(Reached, match="older" if older else "d4"):
        s46.main(args)


# ---- complete records (s48) ----------------------------------------------------------------------------

def _dynamics(seed: int = 0, n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"uid": rng.integers(0, 250, n), "is_sdc": rng.random(n) < 0.2, "lag_is_sdc": rng.random(n) < 0.25,
                      "mining": rng.choice(["neither", "one", "pair"], n, p=[0.8, 0.15, 0.05]),
                      "lag_gap_path_on": rng.uniform(1, 40, n), "lag_v_rear_on": rng.uniform(3, 30, n),
                      "lag_closing_on": rng.normal(0, 2, n), "duration": rng.uniform(1, 6, n)})
    d.loc[d["is_sdc"], "lag_is_sdc"] = False
    d["a_before"], d["a_during"] = rng.normal(0, 0.5, n), rng.normal(0, 0.5, n)
    d["response"] = d["a_during"] - d["a_before"] + 0.02 * d["lag_gap_path_on"] - 0.3 * d["lag_is_sdc"]
    d["f_min_after"] = rng.normal(-1, 0.5, n)
    d.loc[rng.random(n) < 0.1, "response"] = np.nan
    d.loc[rng.random(n) < 0.05, "duration"] = np.nan
    return d


def test_the_regression_is_that_of_s50() -> None:
    d = _dynamics()
    assert s48.BASE == s50.BASE and s48.MODEL_COLS == s50.MODEL_COLS
    for group, col in (("lag_is_sdc", "response"), ("lag_is_sdc", "f_min_after"), ("is_sdc", "response")):
        x = d[~d["is_sdc"]] if group == "lag_is_sdc" else d[~d["lag_is_sdc"]]
        r, ref = s48.base_regression(x[x["mining"] == "neither"], group, col), s50.ols(x, group, col)
        assert {k: r[k] for k in ref} == ref
        assert r["ci95"] == [round(ref["estimate"] - 1.96 * ref["se"], 4), round(ref["estimate"] + 1.96 * ref["se"], 4)]


def test_near_the_sdc_are_the_regressions_of_s50_over_fewer_human_pairs() -> None:
    d = _dynamics(4)
    rng = np.random.default_rng(5)
    d = d.assign(sdc_dist_lag_x=np.where(d["lag_is_sdc"], 0.0, rng.uniform(5, 90, len(d))), thw_0=rng.uniform(0.5, 4.0, len(d)),
                 open_3=rng.normal(0, 0.4, len(d)) + 0.2 * d["lag_is_sdc"])
    d.loc[rng.random(len(d)) < 0.1, "thw_0"] = np.nan
    out = s48.near_sdc(d[d["mining"] == "neither"], d[~d["is_sdc"]])
    assert list(out) == ["all", "within_15_m", "within_30_m", "within_45_m"]
    for name, limit in (("all", 1e9), ("within_15_m", 15), ("within_30_m", 30), ("within_45_m", 45)):
        x = d[d["is_sdc"] | d["lag_is_sdc"] | (d["sdc_dist_lag_x"] <= limit)]
        f, c = x[~x["is_sdc"]], x[~x["lag_is_sdc"]]
        for h, ref in (("H2", s50.ols(f, "lag_is_sdc", "response")), ("H3", s50.ols(f, "lag_is_sdc", "f_min_after")),
                       ("H4", s50.ols(f, "lag_is_sdc", "open_3", "thw_0")), ("H5", s50.ols(c, "is_sdc", "response"))):
            assert {k: out[name][h][k] for k in ref} == ref
    assert out["within_15_m"]["H2"]["n_hdv"] < out["within_30_m"]["H2"]["n_hdv"] < out["all"]["H2"]["n_hdv"]
    assert out["within_15_m"]["H2"]["n_sdc"] == out["all"]["H2"]["n_sdc"]


def test_complete_records_split_the_events_and_lose_none() -> None:
    d = _dynamics(1)
    acc = [f"acc_{h}" for h in s48.ACC_H]
    rng = np.random.default_rng(2)

    def measured(x: pd.DataFrame) -> pd.DataFrame:
        a = pd.DataFrame(rng.normal(size=(len(x), len(acc))), index=x.index, columns=acc)
        a.iloc[::3, 4] = np.nan                                     # one point missing: not complete
        a.iloc[::5] = np.nan
        return x.join(a)

    neither = d[d["mining"] == "neither"]
    hc, b2 = measured(d[~d["is_sdc"]]), measured(neither[~neither["lag_is_sdc"]])      # as main() passes them
    out = s48.complete_records(neither, hc, b2)
    x = neither[~neither["is_sdc"]]
    full = np.isfinite(hc.loc[x.index, acc]).all(axis=1)
    for name, y in (("complete", x[full]), ("other", x[~full])):
        r = out[name]["follower_is_sdc"]
        assert r["events"] == {"sdc": int(y["lag_is_sdc"].sum()), "hdv": int((~y["lag_is_sdc"]).sum())}
        ref = s50.ols(y, "lag_is_sdc", "response")
        got = r["regression"]["H2_response"]
        assert got["estimate"] == ref["estimate"] and got["se"] == ref["se"] and got["n_sdc"] == ref["n_sdc"]
        v = y.loc[y["lag_is_sdc"], "response"]
        assert r["means"]["response"]["sdc"] == {"n": int(v.notna().sum()), "mean": round(v.mean(), 4)}
        assert set(r["regression"]) == {"H2_response", "H3_f_min_after"}
    assert set(out["other"]["cutter_is_sdc"]["regression"]) == {"H5_response"}
    total = [sum(out[k]["cutter_is_sdc"]["events"].values()) for k in ("complete", "other")]
    assert sum(total) == int((~neither["lag_is_sdc"]).sum()) and min(total) > 0


def test_a_small_group_gets_counts_only() -> None:
    d = _dynamics(3, n=60)
    d["mining"], d["lag_is_sdc"] = "neither", np.arange(60) < 9
    assert set(s48.base_regression(d.fillna(0.1), "lag_is_sdc", "response")) == {"n_sdc", "n_hdv"}


def test_a_frozen_sample_reads_only_the_pinned_parts(tmp_path, monkeypatch) -> None:
    s53 = s46.s53
    monkeypatch.setattr(s53, "PINNED", tmp_path / "pinned.json")
    monkeypatch.setattr(s53.events, "default_root", lambda: tmp_path)
    for t in ("opportunity", "attempts", "records"):
        for split, parts in (("training_20s", 2), ("validation_seg", 1 if t == "records" else 2)):
            (tmp_path / t / split).mkdir(parents=True)
            for k in range(parts):
                (tmp_path / t / split / f"part-00{k}.parquet").write_text(f"{t} {split} {k}")
    assert s53.main([]) == 0 and not s53.PINNED.exists()                                         # only --write writes
    assert s53.main(["--write"]) == 0
    first = s53.PINNED.read_text()
    pinned = json.loads(first)
    assert sorted(pinned) == ["attempts/training_20s", "records/training_20s"]                   # the other split is not complete
    assert pinned["records/training_20s"]["part-001.parquet"] == hashlib.sha256(b"records training_20s 1").hexdigest()
    part, other = tmp_path / "attempts/training_20s/part-001.parquet", tmp_path / "attempts/validation_seg/part-000.parquet"
    monkeypatch.setattr(s46.sample, "name", lambda: "dev")
    assert s46.as_pinned(other) == other
    monkeypatch.setattr(s46.sample, "name", lambda: "confirm")
    assert s46.as_pinned(part) == part
    with pytest.raises(ValueError):
        s46.as_pinned(other)                                                                     # a table that is not in the file
    (tmp_path / "records/validation_seg/part-001.parquet").write_text("now complete")
    assert s53.main(["--write"]) == 0
    now = json.loads(s53.PINNED.read_text())
    assert len(now) == 4 and all(now[k] == v for k, v in pinned.items()) and s46.as_pinned(other) == other
    part.write_text("another table")
    with pytest.raises(ValueError):
        s46.as_pinned(part)
    assert s53.main(["--write"]) == 1 and json.loads(s53.PINNED.read_text()) == now              # never written over
    (tmp_path / "records/training_20s/part-002.parquet.tmp").write_text("")
    assert not s53.complete(tmp_path, "training_20s")


def test_companions_are_read_as_pinned(tmp_path, monkeypatch) -> None:
    seen, table = [], pd.DataFrame({"uid": [1], "dev": [False], **dict.fromkeys(s46.RAW[2:], [0])})
    for t in ("opportunity", "attempts", "records"):
        (tmp_path / t / "s").mkdir(parents=True)
        table.to_parquet(tmp_path / t / "s" / "part-000.parquet")
    monkeypatch.setattr(s46, "as_pinned", lambda p: seen.append(p) or p)
    monkeypatch.setattr(s46.sample, "keep", lambda dev: ~dev)
    s46.companions(str(tmp_path / "opportunity/s/part-000.parquet"), None)
    assert [p.parents[1].name for p in seen] == ["attempts", "records"]


# ---- gaps found by single changes of the code (to be appended to tests/test_post_hoc_d4.py) ----------------------------------

def test_lane_changes_are_those_of_the_same_part_and_sample(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    (tmp_path / "events/training_20s").mkdir(parents=True)
    for k in (0, 1):
        uid = [make_uid("training_20s", 3 + 2 * k, 1), make_uid("training_20s", 4 + 2 * k, 1)]
        pd.DataFrame({"uid": uid, "dev": [True, False], "object_id": 10 * k + 5, "t_on": 1.0, "t_touch": 2.0, "t_x": 3.0, "valid": True}).to_parquet(
            tmp_path / f"events/training_20s/part-00{k}.parquet")
    got = s46.lane_changes(str(tmp_path / "opportunity_dev/training_20s/part-001.parquet"))
    assert got["object_id"].tolist() == [15] and got["dev"].all()


def test_alike_takes_the_bands_of_h1_and_the_attempts_of_every_stored_row(monkeypatch) -> None:
    w, seen = world(9), {}
    h1 = w["h1"].assign(left=(w["h1"]["side"] == "left").astype(int), lead_gap_f=100.0, lane_end_100=0)
    monkeypatch.setattr(s46.rl, "columns", lambda rows, rec, ev, tries: seen.update(rec=rec, ev=ev, tries=tries) or rows)
    x = s46.alike(h1, w["raw"], w["att"].assign(t_reach=w["att"]["t_on"] + 1.0), w["rec"], "lane changes")
    assert x["gb"].tolist() == [sum(v >= c for c in (5, 10, 20, 40)) for v in h1["lag_gap"]]
    assert x["vb"].tolist() == [sum(v >= c for c in (8, 15)) for v in h1["v_c"]]
    assert x["to_left"].tolist() == h1["left"].tolist() and 0 < h1["left"].sum() < len(h1)
    assert seen["rec"] is w["rec"] and seen["ev"] == "lane changes"
    assert set(np.flatnonzero(seen["tries"]["touch"].notna())) == {i for i in loops(w)[1] if i is not None}


def test_a_car_is_four_to_six_metres_long() -> None:
    h1 = world(7)["h1"].iloc[:4].assign(uid=1, cutter_id=101, follower_id=[2, 3, 4, 5], sdc=0, y=0, t=1.0)
    rec = pd.DataFrame({"uid": 1, "object_id": [2, 3, 4, 5, 101], "length": [3.99, 4.0, 5.99, 6.0, 4.5], "t_last": LAST, "run_start": [[0.0]] * 5, "run_end": [[LAST]] * 5})
    acc: dict = {}
    s46.follower_size_sums(acc, h1, rec)
    assert acc["rows"].tolist() == [1, 2, 1]


def test_the_pooled_odds_ratio_has_two_thousand_draws(monkeypatch) -> None:
    drawn = []
    real = np.random.default_rng

    class Counting:
        def __init__(self, seed: int) -> None:
            self.rng = real(seed)

        def multinomial(self, n: int, p: np.ndarray, size: int) -> np.ndarray:
            drawn.append(size)
            return self.rng.multinomial(n, p, size=size)

    rng = real(3)
    x = pd.DataFrame({"uid": rng.integers(0, 40, 800), "sdc": rng.integers(0, 2, 800), "lag_gap": rng.uniform(0, 60, 800), "v_c": 5.0, "done": rng.random(800) < 0.5})
    x.loc[x["lag_gap"] > 40, "sdc"] = 0                                             # a band with one kind of follower only
    monkeypatch.setattr(s46.np.random, "default_rng", Counting)
    r = s46.pooled_odds(x)
    assert sum(drawn) == 2000 and r["strata_with_both"] == 4


def test_near_the_sdc_is_the_distance_of_the_follower_and_counts_have_a_least_size() -> None:
    d = _dynamics(6).assign(mining="neither", sdc_dist_lag_x=30.0, sdc_dist_cutter_x=5.0, thw_0=1.0, open_3=0.1)
    out = s48.near_sdc(d, d[~d["is_sdc"]])
    assert out["within_15_m"]["H2"]["n_hdv"] == 0 < out["within_30_m"]["H2"]["n_hdv"] and s48.NEAR_SDC == (15.0, 30.0, 45.0)
    few = _dynamics(3, n=80).fillna(0.1).assign(lag_is_sdc=lambda z: np.arange(80) < 15)
    assert "estimate" in s48.base_regression(few, "lag_is_sdc", "response") and "estimate" not in s48.base_regression(few[1:], "lag_is_sdc", "response")


def test_a_lost_crossing_of_a_row_with_a_cut_in_is_not_added() -> None:
    w = world(3)
    rows = {r for r, o in zip(loops(w)[1], w["att"]["outcome"], strict=True) if o == "crossed_lost" and r is not None}
    h1, acc = w["h1"].assign(y=0), {}
    h1.loc[min(rows), "y"] = 1
    s46.records_sums(acc, h1, w["raw"], w["att"], w["rec"])
    assert acc["also"].sum() == len(rows) - 1 > 0


def test_limits_belong_to_their_classes() -> None:
    w, acc, near = world(5), {}, {}
    s46.attempt_sums(acc, w["h1"], w["raw"], w["att"].assign(reach_max=0.3))
    assert (acc["y_attempts"] == acc["y_attempts_reach_0.3_m"]).all() and acc["y_attempts"].sum() > 0
    s46.estimator_sums(near, w["h1"].assign(sdc_dist=30.0))
    assert all(ps[0]["strata_with_both"] > 0 for ps in near.values())
    assert s46.FINE_GAP == (2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
    att = pd.DataFrame({"junction": [False, True, False], "sep_min": [ar.SIDE_BY_SIDE, 9.0, ar.SIDE_BY_SIDE - 0.01]})
    assert ar.side_by_side(att).tolist() == [True, False, False]


def test_s48_main_takes_the_events_with_neither_participant_mined(tmp_path, monkeypatch) -> None:
    ev, seen = _dynamics(8), {}
    columns = ("thw_before", "thw_0", "thw_1", "thw_3", "thw_5", "open_3", "recovery_3", "recovery_5")
    monkeypatch.setattr(s48.sample, "output_file", lambda name: tmp_path / name)
    monkeypatch.setattr(s48.sample, "stamp", lambda r: r)
    monkeypatch.setattr(s48.s43, "load", lambda: ev)
    monkeypatch.setattr(s48.s44, "measure", lambda x: x)
    monkeypatch.setattr(s48.s44, "contrast", lambda *a: {})
    for name, f in {"measure": lambda x: x.assign(**dict.fromkeys(columns, 1.0)), "regression": lambda *a: {}, "curves": lambda *a: {}, "near_sdc": lambda *a: {},
                    "complete_records": lambda dyn, human_cutter, b2: seen.update(dyn=dyn.index, b2=b2.index) or {}}.items():
        monkeypatch.setattr(s48, name, f)
    assert s48.main([]) == 0
    neither = ev["mining"] == "neither"
    assert seen["dyn"].equals(ev.index[neither]) and seen["b2"].equals(ev.index[neither & ~ev["lag_is_sdc"]])

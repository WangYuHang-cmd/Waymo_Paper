"""Post hoc blocks of s46 on junctions and on the two estimators of H1 near the SDC (deviations D4 and V2)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("s46", Path(__file__).resolve().parents[1] / "scripts" / "s46_dev_cutin_checks.py")
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)
s45 = s46.s45


def rows(n_seg: int = 600, seed: int = 4) -> pd.DataFrame:
    """Analysis rows (s45.parts) of `n_seg` segments: in a third of them no follower is the SDC, in a third all are."""
    rng = np.random.default_rng(seed)
    n = n_seg * 40
    uid = np.repeat(np.arange(1, n_seg + 1), 40)
    share = np.where(uid % 3 == 0, 0.0, np.where(uid % 3 == 1, 1.0, 0.3))
    sdc = (rng.random(n) < share).astype(int)
    has_lead, has_own = rng.integers(0, 2, n), rng.integers(0, 2, n)
    return pd.DataFrame({
        "uid": uid, "t": np.tile(np.arange(40) * 0.5, n_seg), "cutter_id": 7, "follower_id": np.where(sdc == 1, 1, 2), "lane_a": 1, "lane_b": 2,
        "sdc": sdc, "y": (rng.random(n) < 0.08 * (1 + sdc)).astype(int), "weight": 1.0, "lag_gap": rng.uniform(0.5, 60, n),
        "v_c": rng.uniform(3, 25, n), "sdc_dist": rng.uniform(0, 80, n), "mining": rng.choice(["neither", "one", "pair"], n, p=[0.7, 0.2, 0.1]),
        "leader_b_is_sdc": False, "has_lead": has_lead, "lead_gap_f": np.where(has_lead == 1, rng.uniform(0, 100, n), 100.0),
        "has_own": has_own, "own_thw_f": np.where(has_own == 1, rng.uniform(0, 9, n), 10.0), "lane_end_100": rng.integers(0, 2, n),
        "left": rng.integers(0, 2, n), "freeway": rng.integers(0, 2, n), "junction": rng.integers(0, 2, n)})


def test_matches_equal_plain_loops() -> None:
    d = rows(90)
    d = d[d["t"] < 4.0]                                                  # few rows per segment: strata with one kind only
    d.index = d.index[::-1]                                              # flags follow the index, not the position
    got = s46.matches(d)
    assert list(got) == s46.MATCH_FLAGS and got.index.equals(d.index) and all(got[c].dtype.kind == "b" for c in got)
    recs = d.assign(gb=np.digitize(d["lag_gap"], s46.GAP_CUTS), vb=np.digitize(d["v_c"], s46.SPEED_CUTS)).to_dict("records")
    for m in s46.NEAR_M:
        inside = [r for r in recs if r["mining"] == "neither" and r["sdc_dist"] <= m]
        for name, keys in s46.MATCHED.items():
            kinds: dict = {}
            for r in inside:
                kinds.setdefault(tuple(r[k] for k in keys), set()).add(r["sdc"])
            want = [r["mining"] == "neither" and r["sdc_dist"] <= m and len(kinds[tuple(r[k] for k in keys)]) == 2 for r in recs]
            assert got[f"{name}_{m}"].tolist() == want and 0 < sum(want) < len(want)
        assert (got[f"matched_strata_{m}"] <= got[f"matched_segments_{m}"]).all()


def test_estimators_use_the_matched_rows() -> None:
    d = rows()
    h1 = d[(d["mining"] == "neither") & (d["sdc_dist"] <= 60)]
    acc: dict = {}
    for part in (h1[h1["uid"] <= 250], h1[h1["uid"] > 250]):
        s46.estimator_sums(acc, part)
    t = s45.thin(d.join(s46.matches(d)))
    out = s46.estimators_from(acc, t)
    assert list(out) == ["within_30_m", "within_60_m"]
    for m in s46.NEAR_M:
        got = out[f"within_{m}_m"]
        assert list(got) == ["within_segment", "matched_segments", "matched_strata"]
        assert got["within_segment"]["odds_ratio"] == pytest.approx(s46.mantel_haenszel(h1[h1["sdc_dist"] <= m], 200)["odds_ratio"], abs=6e-4)
        x = t[(t["mining"] == "neither") & (t["sdc_dist"] <= m) & (t["uid"] % 3 == 2)]       # segments with both kinds
        both = x.groupby("uid")["sdc"].transform("nunique") == 2
        assert got["matched_segments"]["rows"] >= both.sum() > 0
        assert got["matched_strata"]["rows"] < got["matched_segments"]["rows"] < ((t["mining"] == "neither") & (t["sdc_dist"] <= m)).sum()
        assert got["matched_segments"] == s45.fit(t[t[f"matched_segments_{m}"]], s45.TOTAL)


def test_a_fit_that_diverges_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    d = rows(60)
    want = {"error": "the fit diverges", "events": int(d["y"].sum()), "rows": len(d)}
    monkeypatch.setattr(s46.s45, "fit", lambda d, formula: {"odds_ratio": 1.2, "ci": [np.nan, np.nan]})
    assert s46.logit(d) == want

    def overflow(d: pd.DataFrame, formula: str) -> dict:
        raise OverflowError("math range error")

    monkeypatch.setattr(s46.s45, "fit", overflow)
    assert s46.logit(d) == want
    for other in ({"events": 3, "events_sdc": 1}, {"error": "LinAlgError: Singular matrix"}, {"odds_ratio": 1.2, "ci": [1.1, 1.3]}):
        monkeypatch.setattr(s46.s45, "fit", lambda d, formula, r=other: r)
        assert s46.logit(d) == other


def test_the_flags_do_not_change_the_older_fits() -> None:
    d = rows()
    plain, flagged = s45.thin(d)[s46.NEAR_FIT], s45.thin(d.join(s46.matches(d)))[[*s46.NEAR_FIT, *s46.MATCH_FLAGS]]
    pd.testing.assert_frame_equal(plain, flagged[s46.NEAR_FIT])
    out = s46.near(plain)
    assert out == s46.near(flagged) and all(np.isfinite(fit["ci"]).all() for x in out.values() for fit in x.values())


def test_junction_blocks_split_h1() -> None:
    d = rows()
    h1 = d[(d["mining"] == "neither") & (d["sdc_dist"] <= 60)]
    acc: dict = {}
    for part in (h1[h1["uid"] <= 100], h1[h1["uid"] > 100]):
        s46.junction_sums(acc, part)
    assert list(acc) == ["outside_junctions", "in_junctions"]
    for j, name in s46.JUNCTIONS:
        want = s46.mantel_haenszel(h1[h1["junction"] == j], 200)
        got = s46.odds(acc[name])
        assert got["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"]) and got["cut_ins_in_those_strata"] == want["cut_ins_in_those_strata"]


# ---- gaps found by single changes of the code (to be appended to tests/test_post_hoc_d4_estimators.py; needs `import json`) ---

def test_main_hands_every_block_its_rows(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = {f"part {k}": rows(40, seed=k).assign(uid=lambda z, k=k: z["uid"] + 1000 * k, lead_gap=50.0, side="left") for k in (0, 1)}
    att = pd.DataFrame({"junction": [False, True, False], "sep_min": [3.5, 3.5, 0.0]})
    got: dict = {"collect": [], "attempts": [], "result": []}
    monkeypatch.setattr(s46.sample, "output_file", lambda name: tmp_path / name)
    monkeypatch.setattr(s46.sample, "stamp", lambda r: r)
    monkeypatch.setattr(s45, "_paths", lambda: (list(parts), None))
    monkeypatch.setattr(s45, "parts", lambda: iter(parts.values()))
    for name, f in {"companion": lambda p, table: tmp_path, "companions": lambda p, filters: (f"raw {p}", att, f"rec {p}"), "lane_changes": lambda p: f"changes {p}",
                    "alike": lambda *a: a, "attempt_sums": lambda acc, h1, raw, a: got["attempts"].append((raw, len(a))), "follower_size_sums": lambda *a: None,
                    "records_sums": lambda *a: None, "follower_size_from": lambda *a: {}, "records_from": lambda *a: {}, "attempts_from": lambda *a: {}}.items():
        monkeypatch.setattr(s46, name, f)
    monkeypatch.setattr(s46.lfl, "collect", lambda acc, a: got["collect"].append(a))
    monkeypatch.setattr(s46.lfl, "result", lambda acc, *a: got["result"].append(a) or {})
    assert s46.main(["--d4-only"]) == 0
    fits, all_sums = [], {}
    for (p, d), (h1, raw, _, rec, ev) in zip(parts.items(), got["collect"], strict=True):
        assert h1.index.equals(d.index[(d["mining"] == "neither") & (d["sdc_dist"] <= 60)]) and (raw, rec, ev) == (f"raw {p}", f"rec {p}", f"changes {p}")
        fits.append(s45.thin(d.join(s46.matches(d))))
        s46.estimator_sums(all_sums, d[(d["mining"] == "neither") & (d["sdc_dist"] <= 60)])
    assert [n for _, n in got["attempts"]] == [3, 1, 3, 1] and got["result"] == [(2000,)]           # all attempts, then those side by side
    res = json.loads((tmp_path / "cutin_checks.json").read_text())
    assert res["post_hoc_h1_estimators"] == json.loads(json.dumps(s46.estimators_from(all_sums, pd.concat(fits, ignore_index=True))))


def test_the_matched_strata_are_those_of_h1() -> None:
    assert s46.MATCHED == {"matched_segments": ["uid"], "matched_strata": ["uid", "gb", "vb"]}

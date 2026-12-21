"""Post hoc blocks of s46 (extra H1 strata, balance of H1's rows) and s48 (event-time curves): deviations D3 and V1."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _scripts / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s46 = _load("s46", "s46_dev_cutin_checks.py")
s48 = _load("s48", "s48_dev_headway_recovery.py")


def _risk_set(seed: int = 1, n: int = 60_000) -> pd.DataFrame:
    """Rows whose onset depends on the room ahead only, while the SDC has more room ahead: H1's strata alone are
    confounded, the room-ahead bands remove it."""
    rng = np.random.default_rng(seed)
    sdc = rng.integers(0, 2, n)
    band = np.minimum(rng.integers(0, 4, n) + sdc, 4)                       # 0 = no leader, 1..4 = lead bands
    centre = np.array([0.0, 5.0, 15.0, 30.0, 60.0])
    lead_gap = np.where(band == 0, np.nan, centre[band] + rng.uniform(-2, 2, n))
    y = (rng.uniform(size=n) < 0.01 * (1 + band)).astype(int)
    return pd.DataFrame({"uid": rng.integers(0, 400, n), "sdc": sdc, "y": y, "weight": 1.0,
                         "lag_gap": rng.uniform(0, 60, n), "v_c": rng.uniform(3, 25, n), "v_f": rng.uniform(3, 25, n),
                         "closing_lag": rng.normal(size=n), "sdc_dist": rng.uniform(0, 60, n), "lead_gap": lead_gap,
                         "has_lead": (band > 0).astype(int), "own_thw_f": rng.uniform(0, 10, n),
                         "has_own": rng.integers(0, 2, n), "freeway": 0, "junction": 0, "left": 1})


def test_extra_strata_as_h1_repeats_mantel_haenszel_and_room_ahead_removes_its_confounding() -> None:
    d = s46.bands(_risk_set())
    parts = {name: [s46.mh_segments(d, keys)] for name, keys in s46.EXTRA_STRATA.items()}
    out = s46.extra_strata(parts)
    ref = s46.mantel_haenszel(d, s46.EXTRA_BOOT)
    assert out["as_H1"]["log_odds_ratio"] == ref["log_odds_ratio"] and out["as_H1"]["percentile_ci"] == ref["ci"]
    assert out["as_H1"]["odds_ratio"] > 1.15                       # confounded by the room ahead
    lo, hi = out["room_ahead"]["ci95"]
    assert lo < 1.0 < hi and abs(np.log(out["room_ahead"]["odds_ratio"])) < 0.1
    assert out["all_three"]["extra_keys"] == ["db", "lb", "hb"]


def test_bands_put_missing_leaders_in_band_zero() -> None:
    d = pd.DataFrame({"sdc_dist": [10.0, 50.0], "has_lead": [0, 1], "lead_gap": [np.nan, 25.0], "has_own": [1, 0],
                      "own_thw_f": [1.5, 10.0]})
    b = s46.bands(d)
    assert b["db"].tolist() == [0, 3] and b["lb"].tolist() == [0, 3] and b["hb"].tolist() == [2, 0]


def test_balance_sums_over_parts_equals_the_whole() -> None:
    d = _risk_set(seed=3, n=5000)
    whole, parts = {}, {}
    s46.balance_sums(whole, d)
    for p in (d.iloc[:1500], d.iloc[1500:]):
        s46.balance_sums(parts, p)
    a, b = s46.balance_from(whole), s46.balance_from(parts)
    assert a["sdc"]["rows"] == b["sdc"]["rows"] == int((d["sdc"] == 1).sum())
    x = d[(d["sdc"] == 1) & (d["has_lead"] == 1)]
    assert np.isclose(a["sdc"]["mean"]["lead_gap"], x["lead_gap"].mean(), atol=1e-3)     # only rows with a leader
    assert a["standardized_difference"] == b["standardized_difference"]
    assert np.isclose(a["hdv"]["opportunity_hours"], (d["sdc"] == 0).sum() * 0.5 / 3600, atol=0.01)


def test_curve_uses_balanced_events_and_clusters_by_segment() -> None:
    rng = np.random.default_rng(4)
    n = 200
    d = pd.DataFrame({"uid": rng.integers(0, 80, n), "g": rng.uniform(size=n) < 0.3})
    for j, c in enumerate(("p0", "p1", "p2")):
        d[c] = rng.normal(size=n) - 0.5 * d["g"] * j
    d.loc[0, "p1"] = np.nan                                              # incomplete: not in the balanced set
    r = s48.curve(d, "g", ["p0", "p1", "p2"], n_boot=300)
    x = d.iloc[1:]
    assert r["n_sdc"] + r["n_hdv"] == n - 1 and r["segments"] == x["uid"].nunique()
    assert np.allclose(r["sdc"]["mean"], x.loc[x["g"], ["p0", "p1", "p2"]].mean(), atol=1e-4)
    assert np.allclose(r["difference"]["mean"], np.array(r["sdc"]["mean"]) - np.array(r["hdv"]["mean"]), atol=2e-4)
    lo, hi = r["difference"]["ci"][2]
    assert lo < r["difference"]["mean"][2] < hi


def test_curve_with_too_few_events_reports_counts_only() -> None:
    d = pd.DataFrame({"uid": range(20), "g": [True] * 5 + [False] * 15, "p": 0.0})
    assert set(s48.curve(d, "g", ["p"])) == {"n_sdc", "n_hdv", "segments"}


def test_rate_of_change_stays_inside_the_run_of_finite_values() -> None:
    t = np.arange(10) * 0.1
    v = np.array([np.nan, 1, 2, 3, 4, 5, np.nan, 9, 9, 9], dtype=float)
    r = s48.rate_of_change(t, v, 3)
    assert np.allclose(r[1:6], 10.0) and np.isnan(r[[0, 6, 7, 8, 9]]).all()
    assert np.isnan(s48.rate_of_change(t, v, 6)).all()

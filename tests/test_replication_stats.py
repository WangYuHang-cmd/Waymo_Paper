"""Statistics of scripts/s31_replication.py on small hand-made event tables."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("s31", Path(__file__).resolve().parents[1] / "scripts" / "s31_replication.py")
s31 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s31)


def events(n_av: int, n_hdv: int, gap_av: float, gap_hdv: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_av + n_hdv
    is_av = np.arange(n) < n_av
    gap = np.where(is_av, gap_av, gap_hdv) + rng.normal(0, 2.0, n)
    v_c = rng.uniform(8, 16, n)
    v_t = v_c - np.where(rng.random(n) < 0.1, -1.0, 1.0)          # the target is faster in about 10%
    closing = v_t - v_c
    return pd.DataFrame({
        "uid": np.arange(n) // 2, "target_id": 1, "cutter_id": 2, "target_is_sdc": is_av, "phys_key": [str(i) for i in range(n)],
        "t_e": 30, "side": np.where(np.arange(n) % 5 < 2, 1, -1), "gap": gap, "cutin_speed_kmh": 3.6 * v_c,
        "target_speed_kmh": 3.6 * v_t, "speed_diff_kmh": 3.6 * (v_c - v_t), "closing": closing,
        "ttc": np.where(closing > 0, gap / np.where(closing > 0, closing, 1.0), np.nan), "duration": 0.6,
        "dmin_gap": gap, "dmin_center": gap + 5, "dmin_net": gap + 0.5, "lead_drop_kmh": 1.0})


def test_selection_statistics_and_distance() -> None:
    ev = events(706, 3172, 7.6, 9.6)
    sel = s31.selection_stats(ev)
    assert sel["n_av"] == 706 and sel["n_hdv"] == 3172 and sel["duration"] == pytest.approx(0.6)
    assert sel["left_share"] == pytest.approx((np.arange(706) % 5 < 2).mean())
    assert sel["D"] == pytest.approx(abs(sel["left_share"] - 297 / 706) / 0.1)       # counts and duration match exactly
    half = s31.selection_stats(events(353, 3172, 7.6, 9.6))
    assert half["D"] == pytest.approx(math.log(2) + abs(half["left_share"] - 297 / 706) / 0.1)
    assert s31.selection_stats(ev[ev["target_is_sdc"]])["D"] == math.inf            # a group without events
    assert "gap" not in " ".join(sel)                                                # no outcome among the statistics


def test_outcomes_criteria_and_effect_sizes() -> None:
    ev = events(706, 3172, 7.6, 9.6)
    o = s31.outcome_stats(ev)
    assert o["gap_av"] == pytest.approx(7.6, abs=0.25) and o["gap_hdv"] == pytest.approx(9.6, abs=0.15)
    assert o["gap_diff"] == pytest.approx(o["gap_av"] - o["gap_hdv"]) and o["gap_diff"] < -1.5
    a, b = ev.loc[ev.target_is_sdc, "gap"].to_numpy(), ev.loc[~ev.target_is_sdc, "gap"].to_numpy()
    brute = (np.sign(a[:, None] - b[None, :])).mean()                               # P(a > b) - P(a < b)
    assert o["cliffs_delta"] == pytest.approx(brute, abs=1e-9)
    assert o["cohen_d"] == pytest.approx((a.mean() - b.mean()) / 2.0, abs=0.1) and o["mw_p"] < 1e-10
    assert o["closing_share_av"] == pytest.approx(0.1, abs=0.04) and o["n_ttc_av"] == int((ev.closing[ev.target_is_sdc] > 0).sum())
    assert o["left_av"] + o["right_av"] == 706
    crit = s31.criteria(o)
    assert crit["R1 median gap difference in [-3.0, -1.0] m"] and crit["R2 group medians within 1.0 m of 7.58 and 9.57"]
    assert crit["R7 difference negative for target speeds of 40-65 km/h"]
    same = s31.outcome_stats(events(706, 3172, 9.6, 9.6))
    assert not s31.criteria(same)["R1 median gap difference in [-3.0, -1.0] m"]
    assert s31.outcome_stats(events(3, 50, 7.0, 9.0)) == {"n_av": 3, "n_hdv": 50}   # too few events: counts only


def test_the_published_cliffs_delta_follows_from_the_published_u() -> None:
    """delta = 2U / (n1 n2) - 1 with the paper's U = 973,721 gives -0.130, not the -0.14 printed in the paper."""
    assert 2 * 973721 / (706 * 3172) - 1 == pytest.approx(-0.1304, abs=5e-4)


def test_cluster_bootstrap_covers_the_medians() -> None:
    ev = events(400, 1200, 7.6, 9.6, seed=3)
    ci = s31.cluster_bootstrap(ev, 300, seed=2)
    o = s31.outcome_stats(ev)
    for key in ("gap_av", "gap_hdv", "gap_diff"):
        lo, hi = ci[f"{key}_ci"]
        assert lo < o[key] < hi and hi - lo < 1.5
    assert ci == s31.cluster_bootstrap(ev, 300, seed=2)                             # deterministic for a seed

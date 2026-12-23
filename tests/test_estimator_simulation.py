"""scripts/s52_estimator_simulation.py on made-up rows: the bookkeeping after a cut-in, and the estimators where nothing follows one."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("s52", Path(__file__).resolve().parents[1] / "scripts" / "s52_estimator_simulation.py")
s52 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s52)


def world(segments: int = 400, cutters: int = 4, steps: int = 20, seed: int = 0) -> pd.DataFrame:
    """Every cutter has a row each 0.5 s, half of the cutters ahead of the SDC, the others ahead of a human follower."""
    rng = np.random.default_rng(seed)
    n = segments * cutters * steps
    cutter = np.repeat(np.arange(segments * cutters), steps)
    step = np.tile(np.arange(steps) * 5, segments * cutters)
    sdc = (cutter % 2 == 0).astype(np.int8)
    x = pd.DataFrame({"segment": cutter // cutters, "cutter": cutter, "follower": cutter // cutters * 2 + sdc, "step": step,
                      "band": rng.integers(0, 15, n), "sdc": sdc, "y": 0, "junction": 0, "beside": 1, "lane": -1, "lag_gap": rng.uniform(1, 40, n), "lon": 0.0,
                      "left": 10.0 - step / 10, "seg_left": 10.0 - step / 10, "need": np.nan})
    x = x.astype(s52.COLUMNS)
    i = rng.choice(np.flatnonzero(x["step"].to_numpy() < 50), n // 50, replace=False)
    x.loc[i, "y"], x.loc[i, "need"] = 1, rng.uniform(2.0, 4.0, len(i)).astype(np.float32)
    return x


def arrays(x: pd.DataFrame, rate: float) -> dict:
    return {**{k: x[k].to_numpy() for k in ("step", "band", "sdc", "seg_left", "follower", "lag_gap", "lon", "segment", "cutter")},
            "rate": np.full(len(x), rate), "segments": int(x["segment"].max()) + 1, "cutters": int(x["cutter"].max()) + 1, "beside_only": False}


def test_what_follows_a_cut_in():
    x = world()
    needs = np.array([2.0])
    change = {1: {"stay": 0.0, "turn": 1.0}, 0: {"stay": 1.0, "turn": 0.0}}
    a = arrays(x, 0.01)
    full = s52.draw(a, needs, 1.0, "unchanged", change, np.random.default_rng(3))
    gone = s52.draw(a, needs, 1.0, "gone", change, np.random.default_rng(3))
    turned = s52.draw(a, needs, 1.0, "as_recorded", change, np.random.default_rng(3))
    # nothing follows: every row of the segments with a cut-in
    assert len(full["y"]) == 80 * len(np.unique(full["segment"])) and full["y"].sum() >= gone["y"].sum() > 0
    # no row of the cutter after it: at most one cut-in of a cutter, and fewer rows
    assert len(gone["y"]) < len(turned["y"]) < len(full["y"])
    # the rows ahead of the SDC turn into rows ahead of a human follower after 2 s, the others stay: fewer rows of the SDC than of the others
    assert turned["sdc"].sum() < full["sdc"].sum()
    assert (1 - turned["sdc"]).sum() + 3 * turned["y"].sum() * 1.2 > (1 - full["sdc"]).sum()


def test_followers_of_the_cutters_farther_ahead():
    x = world(segments=1, cutters=2, steps=20).assign(sdc=1, follower=0, band=0)
    x["lag_gap"] = np.where(x["cutter"] == 0, 5.0, 20.0)
    a = {**arrays(x, 0.0), "beside_only": True}
    a["rate"] = np.where((x["cutter"] == 0) & (x["step"] == 10), 1e9, 0.0)                  # the near cutter cuts in at 1 s, across the line at 2 s
    change = {k: {"stay": 1.0, "turn": 0.0} for k in (0, 1)}
    d = s52.draw(a, np.array([2.0]), 1.0, "others_too", change, np.random.default_rng(0))
    far = 20 - 0                                                                          # its rows stay, with the near cutter behind it from 2 s on
    assert (d["sdc"] == 0).sum() == (np.arange(20) * 5 > 20).sum() and len(d["y"]) == far + 20 - 3
    x["lag_gap"] = np.where(x["cutter"] == 0, 12.0, 20.0)                                   # now that vehicle is not beside the SDC
    a["lag_gap"] = x["lag_gap"].to_numpy()
    d = s52.draw(a, np.array([2.0]), 1.0, "others_too", change, np.random.default_rng(0))
    assert (d["sdc"] == 0).sum() == 0 and len(d["y"]) == far + 20 - 3 - (np.arange(20) * 5 > 20).sum()


@pytest.mark.parametrize("odds_ratio", [1.0, 2.0])
def test_both_estimators_find_the_value_where_nothing_follows(odds_ratio: float):
    x = world(segments=300)
    rng = np.random.default_rng(1)
    a = arrays(x, 0.004)
    t = [s52.tables(d, d["y"]) for d in (s52.draw(a, np.array([2.0]), odds_ratio, "unchanged", {}, rng) for _ in range(60))]
    for k in s52.ESTIMATORS:
        log, se = s52.estimate(k, s52.pooled([v[k] for v in t], a["segments"]))
        assert abs(log - math.log(odds_ratio)) < 4 * se and se < 0.06, (k, log, se)


def test_aftermath_and_records():
    x = world()
    c = s52.aftermath(x, np.random.default_rng(0))                 # the made-up cut-ins change nothing: every row of the cutter stays
    assert all(abs(c[k]["stay"] - 1) < 0.12 and c[k]["turn"] < 0.05 for k in (0, 1)) and c[1]["cut_ins"] + c[0]["cut_ins"] > 500
    assert all(abs(v - 1) < 0.05 for v in s52.records_alone(x).values())                    # the same records ahead of both kinds
    x["left"] = np.where(x["sdc"] == 1, x["left"], x["left"] * 0.5).astype(np.float32)
    assert all(v > 1.2 for v in s52.records_alone(x).values())
    quick = x.assign(need=0.0)                                                             # cut-ins that need no time lose nothing
    assert all(abs(v - 1) < 0.05 for v in s52.records_alone(x, quick).values())

"""Deviation D2 (post hoc): drive components of segments that share instants, and the drive-clustered H1 bootstrap."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import drives

_scripts = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _scripts / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _timeline(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(1, 2**62, n, dtype=np.int64).astype(np.uint64)


def test_components_of_links_segments_that_share_instants() -> None:
    rng = np.random.default_rng(3)
    t1, t2, t3 = _timeline(rng, 400), _timeline(rng, 200), _timeline(rng, 300)
    fps = {11: t1[0:199], 12: t1[150:349],          # share 49 steps: one drive (dev 11, confirmation 12)
           13: t1[330:400],                          # shares 19 steps with 12 (< MIN_MATCH): not linked
           21: t2[0:199],                            # alone
           31: t3[0:199], 32: t3[60:259], 33: t3[100:299]}   # three confirmation segments of one drive
    dev = {11: True}
    d = drives.components_of(fps, lambda u: dev.get(u, False)).set_index("uid")
    assert d.loc[12, "drive"] == 11 and d.loc[11, "n_drive"] == 2
    assert d.loc[13, "drive"] == 13 and d.loc[13, "n_drive"] == 1
    assert bool(d.loc[11, "other_subset"]) and bool(d.loc[12, "other_subset"])
    assert not d.loc[11, "independent"] and not d.loc[12, "independent"]     # mixed subsets: neither is kept
    assert d.loc[[31, 32, 33], "drive"].eq(31).all() and d.loc[31, "n_drive"] == 3
    assert d.loc[31, "independent"] and not d.loc[32, "independent"] and not d.loc[33, "independent"]
    assert d.loc[21, "independent"] and d.loc[13, "independent"]
    s = drives.summary(d.reset_index(), ~d["dev"].to_numpy())
    assert s == {"segments": 6, "sharing_instants": 4, "sharing_with_other_subset": 1, "independent": 3, "drives": 4}


def _risk_set(seed: int = 5, n_seg: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 20_000
    d = pd.DataFrame({"uid": rng.integers(0, n_seg, n).astype(np.uint32) + 50_331_648,
                      "lag_gap": rng.uniform(0, 60, n), "v_c": rng.uniform(0, 25, n), "sdc": rng.integers(0, 2, n),
                      "weight": 1.0})
    d["y"] = (rng.uniform(size=n) < 0.03 * (1 + 0.6 * d["sdc"])).astype(int)
    return d


def test_mh_clustered_with_one_cluster_per_segment_equals_mh() -> None:
    s50 = _load("s50", "s50_confirmatory.py")
    d = _risk_set()
    ident = pd.Series(d["uid"].unique().astype(np.int64), index=d["uid"].unique().astype(np.int64))
    a, b = s50._mh(d), s50.mh_clustered(d, (), ident)
    for k in ("estimate", "se", "n_sdc", "n_hdv", "segments", "percentile_ci_or"):
        assert a[k] == b[k], k
    assert b["clusters"] == d["uid"].nunique()


def test_mh_clustered_merging_segments_keeps_the_estimate() -> None:
    s50 = _load("s50", "s50_confirmatory.py")
    d = _risk_set(seed=9)
    u = np.sort(d["uid"].unique().astype(np.int64))
    drive = pd.Series(u - (u % 3), index=u)                  # three segments per drive
    a, b = s50._mh(d), s50.mh_clustered(d, (), drive)
    assert np.isclose(a["estimate"], b["estimate"], rtol=0, atol=1e-12)
    assert b["clusters"] == len(np.unique(u - (u % 3)))

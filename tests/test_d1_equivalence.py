"""Deviation D1 (memory): the blockwise computations equal the frozen ones."""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_scripts = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _scripts / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s46 = _load("s46", "s46_dev_cutin_checks.py")
s45 = s46.s45


@pytest.mark.parametrize("chunk", [700, 200_000])
def test_logit_cluster_equals_statsmodels(chunk, monkeypatch) -> None:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    monkeypatch.setattr(s45, "CHUNK", chunk)
    rng = np.random.default_rng(7)
    n = 8000
    x = pd.DataFrame({"uid": rng.integers(0, 400, n), "sdc": rng.integers(0, 2, n), "a": rng.normal(size=n),
                      "c": rng.uniform(0, 40, n)})
    x["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-3 + 0.4 * x["sdc"] + 0.3 * x["a"] - 0.02 * x["c"])))).astype(int)
    x["weight"] = np.where((x["y"] == 0) & (x["sdc"] == 0) & (rng.uniform(size=n) < 0.5), 4.0, 1.0)
    f = "y ~ sdc + a + bs(c, df=4)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(f, data=x, family=sm.families.Binomial(), freq_weights=x["weight"]).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    params, bse = s45.glm_cluster(f, x)
    np.testing.assert_allclose(params.to_numpy(), m.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(bse.to_numpy(), m.bse.to_numpy(), rtol=1e-10)


def test_mantel_haenszel_by_parts_equals_all_rows() -> None:
    rng = np.random.default_rng(3)
    n = 20000
    d = pd.DataFrame({"uid": np.sort(rng.integers(0, 600, n)), "lag_gap": rng.uniform(0, 60, n),
                      "v_c": rng.uniform(3, 30, n), "sdc": rng.integers(0, 2, n), "weight": 1.0})
    d["y"] = (rng.uniform(size=n) < 0.05 + 0.03 * d["sdc"]).astype(int)
    whole = s46.mantel_haenszel(d, 300)
    cuts = [0, 5000, 11000, n]                     # parts never split a segment: cut at segment boundaries
    bounds = [int(np.searchsorted(d["uid"].to_numpy(), d["uid"].iloc[c], side="left")) if c < n else n for c in cuts]
    parts = [s46.mh_segments(d.iloc[a:b]) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    assert s46.mh_combine(parts, 300) == whole

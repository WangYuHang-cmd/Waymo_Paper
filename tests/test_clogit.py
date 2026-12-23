"""womdcut.clogit: conditional logistic regression on counted rows."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from statsmodels.discrete.conditional_models import ConditionalLogit

from womdcut import clogit


def rows(seed: int, strata: int = 120, per: int = 12, p: int = 3, one_event: bool = True) -> tuple[np.ndarray, ...]:
    """x [m, p] of zeros and ones, events y (one per stratum if one_event, else at random) and strata, one row each."""
    rng = np.random.default_rng(seed)
    m = strata * per
    st, x = np.repeat(np.arange(strata), per), (rng.random((m, p)) < 0.4).astype(float)
    eta = x @ np.array([0.7, -0.5, 0.2])[:p] + rng.normal(0, 1, strata)[st]
    if one_event:
        y = np.zeros(m)
        for s in range(strata):
            i = np.flatnonzero(st == s)
            y[rng.choice(i, p=np.exp(eta[i]) / np.exp(eta[i]).sum())] = 1
    else:
        y = (rng.random(m) < 1 / (1 + np.exp(2.0 - eta))).astype(float)
    return x, y, st


def log_likelihood(b: np.ndarray, x: np.ndarray, d: np.ndarray, st: np.ndarray) -> float:
    e = x @ b
    return sum((d[st == s] * e[st == s]).sum() - d[st == s].sum() * np.log(np.exp(e[st == s]).sum()) for s in np.unique(st))


def test_one_event_per_stratum_is_the_conditional_likelihood_of_statsmodels() -> None:
    x, y, st = rows(0)
    r, ref = clogit.fit(x, np.ones(len(x)), y, st, st), ConditionalLogit(y, x, groups=st).fit(disp=0)
    assert r["converged"] and np.allclose(r["beta"], ref.params, atol=2e-3)       # their optimiser stops earlier:
    assert log_likelihood(r["beta"], x, y, st) >= log_likelihood(ref.params, x, y, st)
    assert np.allclose(np.sqrt(np.diag(r["cov"])), ref.bse, rtol=0.15)          # sandwich against the information


def test_weighted_events_maximise_the_weighted_likelihood() -> None:
    x, y, st = rows(1, strata=40, one_event=False)
    d = y * np.random.default_rng(2).uniform(1.0, 2.0, len(y))
    best = minimize(lambda b: -log_likelihood(b, x, d, st), np.zeros(3), method="BFGS", options={"gtol": 1e-9})
    assert np.allclose(clogit.fit(x, np.ones(len(x)), d, st, st)["beta"], best.x, atol=1e-5)


def test_counting_equal_rows_together_changes_nothing() -> None:
    x, y, st = rows(3, one_event=False)
    d, cluster = y * np.random.default_rng(4).uniform(1.0, 2.0, len(y)), st // 3
    code = np.unique(np.column_stack([st, x]), axis=0, return_inverse=True)
    m = len(code[0])
    a = clogit.fit(x, np.ones(len(x)), d, st, cluster)
    b = clogit.fit(code[0][:, 1:], np.bincount(code[1], minlength=m), np.bincount(code[1], weights=d, minlength=m),
                   code[0][:, 0], code[0][:, 0] // 3)
    assert m < len(x) and np.allclose(a["beta"], b["beta"]) and np.allclose(a["cov"], b["cov"])
    order = np.random.default_rng(5).permutation(len(x))
    c = clogit.fit(x[order], np.ones(len(x)), d[order], st[order] * 7 + 3, cluster[order])
    assert np.allclose(a["beta"], c["beta"]) and np.allclose(a["cov"], c["cov"])


def test_the_covariance_is_that_of_the_estimate_over_clusters() -> None:
    """Strata come in fives with the same events: the standard error of the clusters is what repeated samples show."""
    got = []
    for seed in range(300):
        x, y, st = rows(100 + seed, strata=40, p=1)
        x, y = np.tile(x, (5, 1)), np.tile(y, 5)
        s5 = np.concatenate([st + 40 * k for k in range(5)])
        r = clogit.fit(x, np.ones(len(x)), y, s5, s5 % 40)
        got.append((r["beta"][0], np.sqrt(r["cov"][0, 0])))
    beta, se = np.array(got).T
    assert np.mean(se) == pytest.approx(np.std(beta), rel=0.12)


def test_a_covariate_without_variation_and_a_fit_without_events_on_one_side() -> None:
    x, y, st = rows(7)
    flat = np.column_stack([x, np.ones(len(x)), st % 2])
    r, ref = clogit.fit(flat, np.ones(len(x)), y, st, st), clogit.fit(x, np.ones(len(x)), y, st, st)
    assert r["converged"] and np.allclose(r["beta"][:3], ref["beta"]) and (r["beta"][3:] == 0).all() and np.isnan(np.diag(r["cov"])[3:]).all()
    none = clogit.fit(x[:, :1], np.ones(len(x)), y * (x[:, 0] == 0), st, st)              # no event where x = 1
    assert np.isnan(none["cov"][0, 0]) and none["beta"][0] == -clogit.LARGEST


def test_a_covariate_that_runs_away_leaves_the_others_where_they_would_be_without_its_rows() -> None:
    x, y, st = rows(8, one_event=False)
    y = y * (x[:, 1] == 0)                                                                 # no event where x_1 = 1
    r, m = clogit.fit(x, np.ones(len(x)), y, st, st), x[:, 1] == 0
    ref = clogit.fit(x[m][:, [0, 2]], np.ones(m.sum()), y[m], st[m], st[m])
    assert r["converged"] and r["beta"][1] == -clogit.LARGEST and np.isnan(r["cov"][1]).all()
    assert np.allclose(r["beta"][[0, 2]], ref["beta"], atol=1e-3) and np.allclose(np.diag(r["cov"])[[0, 2]], np.diag(ref["cov"]), rtol=1e-3)


def test_the_influence_of_a_cluster_is_what_beta_loses_without_it() -> None:
    x, y, st = rows(9, strata=400, one_event=False)
    d, cluster = y * np.random.default_rng(10).uniform(0.2, 2.0, len(y)), 900 - st // 4         # codes that fall as the strata rise
    r = clogit.fit(x, np.ones(len(x)), d, st, cluster)
    m, names = len(r["influence"]), np.unique(cluster)
    assert m == 100 and np.allclose(r["influence"].sum(axis=0), 0, atol=1e-9)
    assert np.allclose(r["influence"].T @ r["influence"] * m / (m - 1), r["cov"])
    without = np.array([r["beta"] - clogit.fit(x[cluster != c], np.ones((cluster != c).sum()), d[cluster != c], st[cluster != c], cluster[cluster != c])["beta"] for c in names])
    assert np.abs(without - r["influence"]).max() < 0.1 * np.abs(r["influence"]).max()
    assert np.allclose(np.sqrt((without ** 2).sum(axis=0)), np.sqrt((r["influence"] ** 2).sum(axis=0)), rtol=0.03)

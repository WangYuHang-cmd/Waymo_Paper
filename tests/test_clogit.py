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


def crossed(seed: int, drives: int = 40, roads: int = 40, passes: int = 1200) -> tuple[np.ndarray, ...]:
    """One stratum of six rows per pass of a drive along a road; one row in six is x = 1, with odds of its own on every road (mean 0 on the log scale)."""
    rng = np.random.default_rng(seed)
    drive, road, effect = rng.integers(0, drives, passes), rng.integers(0, roads, passes), rng.normal(0, 0.6, roads)
    x = np.zeros((passes, 6))
    x[:, 0] = 1.0
    chance = np.exp(x * effect[road][:, None])
    y = (np.arange(6) == (rng.random((passes, 1)) * chance.sum(1, keepdims=True) > np.cumsum(chance, axis=1)).sum(1, keepdims=True)).astype(float)
    return x.reshape(-1, 1), y.ravel(), np.repeat(np.arange(passes), 6), np.repeat(drive, 6), np.repeat(road, 6)


def test_two_ways_of_going_together_are_seen_in_repeated_samples() -> None:
    got = []
    for seed in range(300):
        x, y, st, drive, road = crossed(seed)
        pair = drive * 100 + road
        r, codes = clogit.fit(x, np.ones(len(x)), y, st, pair, each=True), np.unique(pair)
        both = clogit.two_ways(r, codes // 100, codes % 100)
        got.append((r["beta"][0], np.sqrt(both["cov"][0, 0]), np.sqrt(clogit.fit(x, np.ones(len(x)), y, st, drive)["cov"][0, 0])))
    beta, se, over_drives = np.array(got).T
    assert np.mean(se) == pytest.approx(np.std(beta), rel=0.12) and np.mean(over_drives) < 0.85 * np.std(beta)


def test_two_ways_with_one_kind_of_unit_is_the_jackknife_over_it() -> None:
    x, y, st = rows(7, strata=600, one_event=False)
    size = np.r_[np.full(6, 25), np.full(30, 5)]                                         # six units hold half of the strata
    cluster = np.repeat(np.arange(len(size)), size)[np.unique(st, return_inverse=True)[1] % size.sum()]
    r = clogit.fit(x, np.ones(len(x)), y, st, cluster, each=True)
    unit = np.arange(len(r["influence"]))
    without = np.array([clogit.fit(x[i], np.ones(i.sum()), y[i], st[i], cluster[i])["beta"] for i in (cluster != c for c in range(len(size)))])
    want = np.sqrt(((without - r["beta"]) ** 2).sum(0) * (len(size) - 1) / len(size))
    for first, second in ((unit, unit), (unit, np.zeros_like(unit)), (np.zeros_like(unit), unit)):          # one unit that holds all tells nothing
        both = clogit.two_ways(r, first, second)
        assert np.sqrt(np.diag(both["cov"])) == pytest.approx(want, rel=0.02) and both["beta"] is r["beta"]
        if first is second:                                                               # all three variances are one: as many as its effective units
            share = np.linalg.inv(r["information"].sum(0)) @ r["information"] @ np.linalg.inv(r["information"].sum(0))
            effective = 1 / np.square(np.diagonal(share, axis1=1, axis2=2) / np.diag(np.linalg.inv(r["information"].sum(0)))).sum(0)
            assert both["df"] == pytest.approx(effective) and (effective < 0.6 * len(size)).all()
        else:
            assert (both["df"] == 1).all()                                                # at least one, also where one unit holds all
    assert (want > 0.98 * np.sqrt(np.diag(r["cov"]))).all() and (want > 1.02 * np.sqrt(np.diag(r["cov"]))).any()
    assert clogit.two_ways({"converged": False}, unit, unit) == {"converged": False}


def test_a_unit_that_alone_tells_of_a_covariate_can_be_left_out() -> None:
    x, y, st = rows(8, one_event=False)
    cluster = np.unique(st, return_inverse=True)[1] // 4
    only = np.where(cluster == 5, np.random.default_rng(3).normal(size=len(y)), 0.0)
    r, plain = (clogit.fit(z, np.ones(len(z)), y, st, cluster, each=True) for z in (np.column_stack([x, only]), x))
    unit = np.arange(len(r["influence"]))
    with_it, alone = (np.sqrt(np.diag(clogit.two_ways(q, unit, unit)["cov"])) for q in (r, plain))
    assert np.isfinite(with_it).all() and with_it[:-1] == pytest.approx(alone, rel=0.1)


def test_the_degrees_of_freedom_are_those_of_the_variance_itself() -> None:
    """With independent strata: the variance of two_ways()' variance over repeated samples, against 2 v^2 / df before the limit by the number of units."""
    rng = np.random.default_rng(8)
    size = np.outer(1 / np.arange(1, 13), 1 / np.arange(1, 9) ** 0.5)                      # information of the pairs of 12 and 8 units of unlike size
    share, s = size / size.sum(), rng.normal(size=(50_000, *size.shape)) * np.sqrt(size / size.sum())
    v = np.square(s.sum(2)).sum(1) + np.square(s.sum(1)).sum(1) - np.square(s).sum((1, 2))
    a, b, c = (1 / np.square(q).sum() for q in (share.sum(1), share.sum(0), share))
    want = 2 * v.mean() ** 2 / v.var()
    assert v.mean() == pytest.approx(1, abs=0.01) and clogit.freedom(1.0, (1.0, a, 1000), (1.0, b, 1000), (1.0, c, 1000)) == pytest.approx(want, rel=0.03)
    assert clogit.freedom(1.0, (1.0, a, 1000), (1.0, b, 4), (1.0, c, 1000)) == 3 and clogit.freedom(1.0, (1.0, a, 1000), (1.0, b, 1), (1.0, c, 1000)) == 1
    assert clogit.freedom(1.0, (1.0, a, 1000), (0.2, b, 1000), (0.2, b, 1000)) == pytest.approx(a)        # nothing goes together within the second kind


def test_units_without_information_do_not_count() -> None:
    x, y, st = rows(11, strata=60, one_event=False)
    idle = np.arange(4)                                                                   # strata of like rows: nothing to tell
    x, y = np.vstack([x, np.repeat(x[:4], 3, axis=0)]), np.r_[y, np.tile([1.0, 0.0, 0.0], 4)]
    code = np.r_[np.unique(st, return_inverse=True)[1], 1000 + np.repeat(idle, 3)]
    r = clogit.fit(x, np.ones(len(x)), y, code, np.where(code < 1000, code % 20, code), each=True)
    unit = np.arange(len(r["influence"]))
    df = clogit.two_ways(r, unit, unit)["df"]
    assert len(unit) == 24 and (df <= 19).all() and df.max() > 15


def test_the_reach_of_an_interval() -> None:
    assert (clogit.reach(0.95), clogit.reach(0.90)) == (1.96, 1.645)
    assert clogit.reach(0.95, 35) == pytest.approx(2.0301, abs=1e-4) and clogit.reach(0.90, 35) == pytest.approx(1.6896, abs=1e-4)
    assert clogit.reach(0.95, 1e9) == pytest.approx(1.96, abs=1e-4)


def test_the_influence_of_a_cluster_is_what_beta_loses_without_it() -> None:
    x, y, st = rows(9, strata=400, one_event=False)
    d, cluster = y * np.random.default_rng(10).uniform(0.2, 2.0, len(y)), 900 - st // 4         # codes that fall as the strata rise
    r = clogit.fit(x, np.ones(len(x)), d, st, cluster)
    m, infl = 100, r["influence"]
    assert infl.shape == (m, 3) and np.allclose(infl.sum(axis=0), 0, atol=1e-9) and np.allclose(infl.T @ infl * m / (m - 1), r["cov"])
    without = []
    for c in np.unique(cluster):
        i = cluster != c
        without.append(r["beta"] - clogit.fit(x[i], np.ones(i.sum()), d[i], st[i], cluster[i])["beta"])
    assert np.abs(without - infl).max() < 0.1 * np.abs(infl).max()
    assert np.allclose(np.linalg.norm(without, axis=0), np.linalg.norm(infl, axis=0), rtol=0.03)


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


def small_table(seed: int, strata: int = 20) -> tuple[np.ndarray, ...]:
    """Three rows per stratum and few strata for ten covariates of very different sizes, as in the smallest cells of deviation D4."""
    rng = np.random.default_rng(seed)
    n = 3 * strata
    gap, lead, own = rng.gamma(1.5, 11.0, n), rng.random(n) < 0.7, rng.random(n) < 0.6
    x = np.column_stack([rng.integers(0, 2, n), *(np.digitize(gap, (5, 10, 20, 40)) == i for i in range(1, 5)), gap,
                         np.where(lead, rng.uniform(-5, 60, n), 100.0), lead, np.where(own, rng.uniform(0, 6, n), 10.0), own]).astype(float)
    eta = 0.12 * gap + 0.05 * x[:, 6] + 4.0 * lead + 0.3 * x[:, 8] + 2.0 * own + rng.gumbel(size=n)
    st = np.repeat(np.arange(strata), 3)
    return x, (eta == np.maximum.reduceat(eta, np.arange(0, n, 3))[st]).astype(float), st


def test_small_tables_reach_the_maximum_within_the_limits() -> None:
    """At the maximum over the box the score is zero, or points outwards for a coefficient at the limit."""
    held = 0
    for seed in range(60):
        x, y, st = small_table(seed)
        r = clogit.fit(x, np.ones(len(x)), y, st, st)
        b, known, at_limit = r["beta"], np.isfinite(np.diag(r["cov"])), np.abs(r["beta"]) == clogit.LARGEST
        score, own = y @ x, 0.0
        for s in np.unique(st):
            q, e = x[st == s], np.exp((x @ b)[st == s])
            mean = e @ q / e.sum()
            score, own = score - mean, own + e @ (q - mean) ** 2 / e.sum()
        assert r["converged"] and (np.abs(b) <= clogit.LARGEST).all()
        assert np.abs(score[~at_limit]).max(initial=0) < 1e-6 and (score * b)[at_limit].min(initial=0) > -1e-6
        assert not known[at_limit | (b == 0)].any() and known[~at_limit & (own > 1e-6)].all() and (np.diag(r["cov"])[known] > 0).all()
        held += int(at_limit.any())
    assert 10 < held < 60


def test_no_estimate_where_the_maximum_is_not_a_single_point() -> None:
    x, y, st = rows(9)
    twice = clogit.fit(np.column_stack([x, x[:, 2]]), np.ones(len(x)), y, st, st)                                              # one covariate given twice
    assert not twice["converged"] and np.isnan(twice["cov"]).all()
    few = [clogit.fit(*(q := small_table(seed, 5))[:1], np.ones(15), q[1], q[2], q[2]) for seed in range(30)]                     # five events, ten covariates
    assert sum(not r["converged"] for r in few) > 5 and all(np.nanmin(np.diag(r["cov"]), initial=0) >= 0 for r in few)


def test_the_factor_for_few_clusters() -> None:
    x, y, st = rows(6, strata=20)
    one, m = clogit.fit(x, np.ones(len(x)), y, st, st), len(x)
    two = clogit.fit(np.tile(x, (2, 1)), np.ones(2 * m), np.tile(y, 2), np.r_[st, st + 20], np.r_[st, st + 20])       # every cluster twice
    assert one["converged"] and np.allclose(one["cov"] / two["cov"], 2 * (20 / 19) / (40 / 39))


def test_the_score_is_zero_at_the_estimate() -> None:
    for seed in range(6):
        x, y, st = rows(seed, one_event=False)
        b = clogit.fit(x, np.ones(len(x)), y, st, st)["beta"]
        up, down = (np.array([log_likelihood(b + h * e, x, y, st) for e in np.eye(3)]) for h in (1e-4, -1e-4))
        assert np.abs((up - down) / 2e-4).max() < 1e-5

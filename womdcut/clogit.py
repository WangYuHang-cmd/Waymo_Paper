"""Conditional logistic regression on counted rows: the events of a stratum against the rows of the same stratum.

Rows of a stratum with the same covariates x are counted together: n rows and d events among them (a sum of weights where a
recorded event stands for more than one; n counts every row once). With S = sum of n exp(x b) and D = sum of d over a
stratum, the log likelihood is sum of d (x b) - sum of D log S (Breslow's form; with one event per stratum it is the exact
conditional likelihood). Whatever is the same for all rows of a stratum drops out, and strata without an event add nothing.
The covariance is the sandwich over clusters of strata. `influence` [clusters, p], the clusters in the order of their codes:
what each adds to beta to first order (its score x bread; NaN where cov is, None without convergence). cov is the sum of the
products of its rows x m / (m - 1), m clusters; the influences of a difference of two fits are the differences of theirs.
two_ways() is the covariance for strata that go together in two ways, e.g. within a day and within a stretch of road, for few
units of unlike size: by the jackknife in place of the sandwich.
"""
from __future__ import annotations

import numpy as np

LARGEST = 12.0        # the largest coefficient, up or down
FLAT = 1e-6           # information along a direction, against that of the single covariates, below which the strata say nothing about it


def fit(x: np.ndarray, n: np.ndarray, d: np.ndarray, stratum: np.ndarray, cluster: np.ndarray, steps: int = 200, each: bool = False) -> dict:
    """x [m, p], n [m], d [m]; stratum [m] and cluster [m]: any codes, one cluster per stratum. Returns beta [p], cov [p, p],
    the log likelihood and whether the fit converged. beta is the maximum of the likelihood over coefficients of at most LARGEST. A covariate
    that does not differ within any stratum has beta 0. One with no event, or nothing but events, on one side of it runs away
    to LARGEST; its rows then hardly count, or count alone. Both have NaN in cov. Where the maximum is not a single point
    (the events say nothing about some combination of the other covariates) the fit has not converged. each: also the `score`
    [clusters, q] and the `information` [clusters, q, q] of each cluster at beta, for the q covariates with a variance (two_ways)."""
    order = np.argsort(stratum, kind="stable")
    x, n, d = (np.asarray(v, dtype=float)[order] for v in (x, n, d))
    _, first, st = np.unique(np.asarray(stratum)[order], return_index=True, return_inverse=True)
    total, p = np.add.reduceat(d, first), x.shape[1]

    def at(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """mean of x in each stratum, information, log likelihood"""
        eta = x @ b
        top = np.maximum.reduceat(eta, first)
        e = n * np.exp(eta - top[st])
        s = np.add.reduceat(e, first)
        mean = np.add.reduceat(e[:, None] * x, first, axis=0) / s[:, None]
        return mean, (x * (e * (total / s)[st])[:, None]).T @ x - (mean * total[:, None]).T @ mean, float(d @ eta - total @ (top + np.log(s)))

    def newton(b: np.ndarray, slope: np.ndarray, info: np.ndarray) -> np.ndarray:
        """The step from b. Those at LARGEST that the likelihood or the step pushes outwards stay."""
        free, move = varies & ((np.abs(b) < LARGEST) | (slope * b < 0)), np.zeros(p)
        while free.any():
            move = np.zeros(p)
            move[free] = np.linalg.solve(info[np.ix_(free, free)], slope[free])
            out = free & (np.abs(b) >= LARGEST) & (move * b > 0)
            if not out.any():
                break
            free &= ~out
            move[out] = 0.0
        return move if free.any() else np.zeros(p)

    beta, cov = np.zeros(p), np.full((p, p), np.nan)
    mean, info, value = at(beta)
    varies, done = np.diag(info) > 1e-9 * total.sum(), False
    for _ in range(steps):
        slope = d @ x - total @ mean
        try:
            move = newton(beta, slope, info)
        except np.linalg.LinAlgError:
            break
        rise, short = slope @ move, np.abs(move).max(initial=0.0) < 1e-9                    # rise: about the square of the distance to the maximum in standard errors
        if short or rise < 1e-18:                                                          # a long last step (along a combination without information) is not taken
            beta, done = np.clip(beta + short * move, -LARGEST, LARGEST), True
            break
        room = np.divide(LARGEST - np.sign(move) * beta, np.abs(move), out=np.full(p, np.inf), where=move != 0)
        share = min(1.0, room.min())                                                       # as far as the first coefficient that reaches LARGEST
        while True:                                                                        # the likelihood is concave: a short enough step makes it rise
            new = np.where(room <= share, np.sign(move) * LARGEST, beta + share * move)
            mean, info, v = at(new)
            if v >= value + 1e-4 * share * rise - 1e-10 * (1.0 + abs(value)):
                break
            share /= 2
        beta, value = new, v
    if done:
        mean, info, _ = at(beta)
        own, outwards = np.diag(info), (d @ x - total @ mean) * np.sign(beta)
        away = (np.abs(beta) >= LARGEST) & (outwards > 1e-6 * own)                         # outwards / own: its own Newton step, about 1 for one that runs away
        free = varies & ~away & (own > 1e-9 * total.sum())
        done = free.any() and bool(np.linalg.eigvalsh(info[np.ix_(free, free)] / np.sqrt(np.outer(own[free], own[free])))[0] > FLAT)
    if done:
        score = np.add.reduceat(d[:, None] * x, first, axis=0) - total[:, None] * mean            # [strata, p]
        _, code = np.unique(np.asarray(cluster)[order][first], return_inverse=True)
        g = np.stack([np.bincount(code, weights=score[:, j]) for j in np.flatnonzero(free)], axis=1)
        bread = np.linalg.inv(info[np.ix_(free, free)])
        cov[np.ix_(free, free)] = bread @ (g.T @ g) @ bread * (len(g) / max(len(g) - 1, 1))
        influence = np.full((len(g), p), np.nan)
        influence[:, free] = g @ bread
    r = {"beta": beta, "cov": cov, "log_likelihood": value, "converged": bool(done), "influence": influence if done else None}
    if done and each:
        a, m, e = x[:, free], mean[:, free], n * np.exp(x @ beta - np.maximum.reduceat(x @ beta, first)[st])
        e *= (total / np.add.reduceat(e, first))[st]
        i, j = np.triu_indices(a.shape[1])
        of = np.stack([np.bincount(code[st], weights=e * a[:, k] * a[:, q]) - np.bincount(code, weights=total * m[:, k] * m[:, q]) for k, q in zip(i, j, strict=True)], axis=1)
        information = np.empty((len(g), a.shape[1], a.shape[1]))
        information[:, i, j] = information[:, j, i] = of
        r |= {"score": g, "information": information}
    return r


def two_ways(r: dict, first: np.ndarray, second: np.ndarray) -> dict:
    """The fit r (made with `each`), whose clusters are the pairs of two kinds of unit, with the covariance for strata that go together within a unit of
    either kind: that over the first plus that over the second less that over the pairs (Cameron, Gelbach and Miller 2011). Each is that of the jackknife
    about the estimate, with every unit left out by one Newton step, and no variance is less than that over either kind alone (MacKinnon, Nielsen and Webb
    2024, 2025): the sandwich is too small where few units hold most of the information. first, second [clusters]: the units of each pair, in the order of
    the clusters. What the strata without a unit say nothing about stays as it is when the unit is left out."""
    if not r["converged"]:
        return r
    free, whole = np.isfinite(np.diag(r["cov"])), r["information"].sum(0)
    scale = 1 / np.sqrt(np.diag(whole))

    def over(unit: np.ndarray) -> np.ndarray:
        code = np.unique(unit, return_inverse=True)[1]
        order = np.argsort(code, kind="stable")
        start = np.flatnonzero(np.diff(code[order], prepend=-1))
        score, own = (np.add.reduceat(r[k][order], start, axis=0) for k in ("score", "information"))
        value, along = np.linalg.eigh((whole - own) * np.outer(scale, scale))
        back = np.divide(1.0, value, out=np.zeros_like(value), where=value > FLAT)                       # [units, q]
        step = scale * np.einsum("uij,uj,ukj,uk->ui", along, back, along, score * scale)
        return step.T @ step * ((len(start) - 1) / len(start))

    one, two, both = over(first), over(second), over(np.arange(len(first)))
    v, cov = one + two - both, r["cov"].copy()
    np.fill_diagonal(v, np.maximum.reduce([np.diag(v), np.diag(one), np.diag(two)]))
    cov[np.ix_(free, free)] = v
    return {**r, "cov": cov}

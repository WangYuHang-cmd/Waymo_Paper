"""Conditional logistic regression on counted rows: the events of a stratum against the rows of the same stratum.

Rows of a stratum with the same covariates x are counted together: n rows and d events among them (a sum of weights where a
recorded event stands for more than one; n counts every row once). With S = sum of n exp(x b) and D = sum of d over a
stratum, the log likelihood is sum of d (x b) - sum of D log S (Breslow's form; with one event per stratum it is the exact
conditional likelihood). Whatever is the same for all rows of a stratum drops out, and strata without an event add nothing.
The covariance is the sandwich over clusters of strata. `influence` [clusters, p], the clusters in the order of their codes:
what each adds to beta to first order (its score x bread; NaN where cov is, None without convergence). cov is the sum of the
products of its rows x m / (m - 1), m clusters; the influences of a difference of two fits are the differences of theirs.
"""
from __future__ import annotations

import numpy as np

LARGEST = 12.0        # a coefficient that passes this runs away: no event, or nothing but events, on one side of its covariate


def fit(x: np.ndarray, n: np.ndarray, d: np.ndarray, stratum: np.ndarray, cluster: np.ndarray, steps: int = 60) -> dict:
    """x [m, p], n [m], d [m]; stratum [m] and cluster [m]: any codes, one cluster per stratum. Returns beta [p], cov [p, p]
    and whether the fit converged. A covariate that does not differ within any stratum has beta 0, one that runs away is
    held at LARGEST (its rows then hardly count, or count alone) while the others are fitted; both have NaN in cov."""
    order = np.argsort(stratum, kind="stable")
    x, n, d = (np.asarray(v, dtype=float)[order] for v in (x, n, d))
    _, first, st = np.unique(np.asarray(stratum)[order], return_index=True, return_inverse=True)
    total, p = np.add.reduceat(d, first), x.shape[1]

    def at(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eta = x @ b
        e = n * np.exp(eta - np.maximum.reduceat(eta, first)[st])
        s = np.add.reduceat(e, first)
        mean = np.add.reduceat(e[:, None] * x, first, axis=0) / s[:, None]
        return mean, (x * (e * (total / s)[st])[:, None]).T @ x - (mean * total[:, None]).T @ mean

    beta, cov = np.zeros(p), np.full((p, p), np.nan)
    free = np.diag(at(beta)[1]) > 1e-9 * total.sum()
    done = False
    for _ in range(steps):
        mean, info = at(beta)
        try:
            step = np.linalg.solve(info[np.ix_(free, free)], (d @ x - total @ mean)[free])
        except np.linalg.LinAlgError:
            break
        beta[free] += np.clip(step, -2.0, 2.0)
        away = free & (np.abs(beta) > LARGEST)
        if away.any():
            beta[away], free = np.sign(beta[away]) * LARGEST, free & ~away
        elif np.abs(step).max(initial=0.0) < 1e-9:
            done = bool(free.any())
            break
    if done:
        mean, info = at(beta)
        score = np.add.reduceat(d[:, None] * x, first, axis=0) - total[:, None] * mean            # [strata, p]
        _, code = np.unique(np.asarray(cluster)[order][first], return_inverse=True)
        g = np.stack([np.bincount(code, weights=score[:, j]) for j in np.flatnonzero(free)], axis=1)
        bread = np.linalg.inv(info[np.ix_(free, free)])
        cov[np.ix_(free, free)] = bread @ (g.T @ g) @ bread * (len(g) / max(len(g) - 1, 1))
        influence = np.full((len(g), p), np.nan)
        influence[:, free] = g @ bread
    return {"beta": beta, "cov": cov, "converged": done, "influence": influence if done else None}

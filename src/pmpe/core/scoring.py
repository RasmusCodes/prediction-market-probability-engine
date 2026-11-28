"""Proper scoring rules and their decompositions.

A scoring rule S(p, y) rewards a probability forecast p after outcome y is seen. It is *proper* if reporting your
true belief q minimises the expected loss, and *strictly proper* if q is the unique minimiser:

    E_{Y~q} S(q, Y) <= E_{Y~q} S(p, Y)   for all p.

Brier (quadratic) loss: S(p, y) = (p - y)^2.  Expected loss q(1-p)^2 + (1-q)p^2; derivative 2(p - q) = 0 at p = q.
Log loss: S(p, y) = -[y log p + (1-y) log(1-p)].  Expected loss is the cross-entropy H(q, p) = H(q) + KL(q || p),
minimised at p = q with minimum H(q) - the entropy. The log score is the only proper rule that depends on the
outcome's probability alone (locality), which is why it links to information theory and to Kelly betting.
Absolute loss |p - y| is NOT proper: expected loss q + p(1 - 2q) is linear in p, so the optimum is to report 0 or 1.

Murphy decomposition (exact, Stephenson et al. 2008). Bin the forecasts; for bin k with n_k forecasts, mean forecast
f_k and observed frequency o_k, and overall frequency o:

    Brier = REL - RES + UNC + WBV - WBC
    REL = sum_k n_k (f_k - o_k)^2 / N        reliability (calibration error, lower is better)
    RES = sum_k n_k (o_k - o)^2 / N          resolution (how much the bins separate outcomes, higher is better)
    UNC = o (1 - o)                          uncertainty of the outcome itself
    WBV, WBC                                 within-bin variance and covariance terms; both vanish when every bin
                                             holds a single forecast value.
"""
from __future__ import annotations

import math

import numpy as np

from .special import norm_cdf, norm_pdf

__all__ = [
    "brier", "log_loss", "absolute_loss", "spherical_score", "brier_multi", "log_loss_multi", "rps",
    "crps_gaussian", "crps_ensemble", "murphy_decomposition", "skill_score", "expected_score", "optimal_report",
    "pointwise_brier", "pointwise_log_loss", "SCORES",
]

EPS = 1e-12


def pointwise_brier(p, y):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return (p - y) ** 2


def pointwise_log_loss(p, y, eps: float = EPS, base: float = math.e):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    out = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    return out / math.log(base)


def brier(p, y) -> float:
    """Mean Brier loss (0 = perfect, 0.25 = always say 50%)."""
    return float(np.mean(pointwise_brier(p, y)))


def log_loss(p, y, eps: float = EPS, base: float = math.e) -> float:
    """Mean log loss (natural log by default; base=2 gives bits)."""
    return float(np.mean(pointwise_log_loss(p, y, eps, base)))


def absolute_loss(p, y) -> float:
    """Mean |p - y|: an IMPROPER rule, included to show why properness matters."""
    return float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))


def spherical_score(p, y) -> float:
    """Mean spherical score p_y / ||p||_2 (positively oriented: higher is better); strictly proper."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    norm = np.sqrt(p ** 2 + (1 - p) ** 2)
    return float(np.mean(np.where(y > 0.5, p, 1 - p) / norm))


def brier_multi(P, Y) -> float:
    """Multi-category Brier: sum over categories of squared error, averaged over cases. Y one-hot."""
    P = np.asarray(P, dtype=float)
    Y = np.asarray(Y, dtype=float)
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def log_loss_multi(P, y_idx, eps: float = EPS) -> float:
    P = np.clip(np.asarray(P, dtype=float), eps, 1.0)
    y_idx = np.asarray(y_idx, dtype=int)
    return float(-np.mean(np.log(P[np.arange(P.shape[0]), y_idx])))


def rps(P, y_idx) -> float:
    """Ranked probability score for ordered categories: sum_m (F_m - O_m)^2 over cumulative distributions.

    For a strike ladder ("X above K_1", ..., "X above K_M") the RPS equals the sum of the Brier losses of the
    individual "above" contracts, so a coherent ladder can be scored as one distributional forecast.
    """
    P = np.asarray(P, dtype=float)
    y_idx = np.asarray(y_idx, dtype=int)
    F = np.cumsum(P, axis=1)[:, :-1]
    O = (np.arange(P.shape[1] - 1)[None, :] >= y_idx[:, None]).astype(float)
    return float(np.mean(np.sum((F - O) ** 2, axis=1)))


def crps_gaussian(mu, sigma, x) -> np.ndarray:
    """Closed form CRPS of N(mu, sigma^2) at x (Gneiting & Raftery 2007):
    sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],  z = (x - mu)/sigma."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return sigma * (z * (2 * np.asarray(norm_cdf(z)) - 1) + 2 * np.asarray(norm_pdf(z)) - 1 / math.sqrt(math.pi))


def crps_ensemble(samples, x) -> float:
    """CRPS of the empirical distribution of ``samples`` at x: E|X - x| - E|X - X'|/2.

    The double sum over pairs is computed in O(m log m) from sorted samples:
    sum_i sum_j |X_i - X_j| = 2 sum_i (2i - m - 1) X_(i)  (i = 1..m).
    """
    s = np.sort(np.asarray(samples, dtype=float))
    m = s.size
    term1 = np.mean(np.abs(s - x))
    i = np.arange(1, m + 1)
    pair_sum = 2.0 * np.sum((2 * i - m - 1) * s)
    return float(term1 - pair_sum / (2.0 * m * m))


def murphy_decomposition(p, y, n_bins: int | None = 10, strategy: str = "uniform") -> dict:
    """Exact Brier decomposition. ``n_bins=None`` bins by unique forecast value (then WBV = WBC = 0)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    N = p.size
    if n_bins is None:
        _, bin_id = np.unique(p, return_inverse=True)
    else:
        if strategy == "quantile":
            edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        else:
            edges = np.linspace(0, 1, n_bins + 1)
        bin_id = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    o_bar = y.mean()
    rel = res = wbv = wbc = 0.0
    for k in np.unique(bin_id):
        m = bin_id == k
        nk = m.sum()
        fk = p[m].mean()
        ok = y[m].mean()
        rel += nk * (fk - ok) ** 2
        res += nk * (ok - o_bar) ** 2
        wbv += np.sum((p[m] - fk) ** 2)
        wbc += 2.0 * np.sum((p[m] - fk) * (y[m] - ok))
    rel, res, wbv, wbc = rel / N, res / N, wbv / N, wbc / N
    unc = o_bar * (1 - o_bar)
    bs = brier(p, y)
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc, "wbv": wbv, "wbc": wbc,
            "identity_error": bs - (rel - res + unc + wbv - wbc), "n": int(N)}


def skill_score(score, reference) -> float:
    """1 - score/reference for loss-oriented scores: 1 = perfect, 0 = no better than the reference, < 0 worse."""
    return float(1.0 - score / reference)


def _score_point(rule: str, p: float, y: int) -> float:
    if rule == "brier":
        return (p - y) ** 2
    if rule == "log":
        p = min(max(p, EPS), 1 - EPS)
        return -math.log(p if y == 1 else 1 - p)
    if rule == "absolute":
        return abs(p - y)
    if rule == "spherical":  # converted to a loss so that every rule is minimised
        return -((p if y == 1 else 1 - p) / math.sqrt(p * p + (1 - p) ** 2))
    raise ValueError(rule)


def expected_score(rule: str, p, q):
    """Expected loss when reporting p while the true probability is q: q S(p,1) + (1-q) S(p,0)."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    out = np.array([q * _score_point(rule, pi, 1) + (1 - q) * _score_point(rule, pi, 0) for pi in p])
    return out if out.size > 1 else float(out[0])


def optimal_report(rule: str, q: float, grid: int = 10001) -> float:
    """The report that minimises expected loss under belief q (q itself for proper rules)."""
    ps = np.linspace(0, 1, grid)
    return float(ps[np.argmin(expected_score(rule, ps, q))])


SCORES = {"brier": brier, "log_loss": log_loss, "spherical": spherical_score, "absolute": absolute_loss}

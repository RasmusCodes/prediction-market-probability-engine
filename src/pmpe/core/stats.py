"""Statistical workhorses used by calibration, aggregation and the research studies.

Logistic regression by iteratively reweighted least squares (IRLS)
-----------------------------------------------------------------
Model: P(y=1 | x) = sigma(x'b) with sigma the logistic function. The log-likelihood and its derivatives are

    l(b)      = sum_i [ y_i x_i'b - log(1 + exp(x_i'b)) ] - (lambda/2) ||b_-0||^2
    grad l(b) = X'(y - p) - lambda b_-0
    hess l(b) = -X' W X - lambda I_-0,      W = diag(p_i (1 - p_i)),

where the ridge penalty skips the intercept. Newton's method b <- b - H^{-1} g can be rewritten as a weighted least
squares problem on the "working response" z = Xb + W^{-1}(y - p): that is IRLS. Each step solves a symmetric
positive definite system (Cholesky). The inverse of -H at the optimum estimates the covariance of b.

Forecast comparison
-------------------
Diebold-Mariano: for loss series a_t, b_t define d_t = a_t - b_t. Under H0: E d = 0,
    DM = mean(d) / sqrt(LRV(d) / n),
with LRV the long-run (HAC) variance, here Newey-West with Bartlett weights. The Harvey-Leybourne-Newbold
correction scales DM for small samples and uses Student t with n-1 degrees of freedom.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .special import expit, norm_cdf

__all__ = [
    "LogitFit", "logistic_irls", "logit_cluster_cov", "newey_west_lrv", "diebold_mariano", "moving_block_indices",
    "stationary_bootstrap_indices", "bootstrap_ci", "cluster_bootstrap_ci", "holm", "wilson_interval",
    "t_sf", "paired_mean_test",
]


@dataclass
class LogitFit:
    coef: np.ndarray
    cov: np.ndarray
    loglik: float
    iterations: int
    converged: bool

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    def predict(self, X, offset=None) -> np.ndarray:
        eta = np.asarray(X, dtype=float) @ self.coef
        if offset is not None:
            eta = eta + offset
        return expit(eta)


def logistic_irls(X, y, *, weights=None, l2: float = 0.0, offset=None, max_iter: int = 100,
                  tol: float = 1e-10, intercept_index: int | None = 0) -> LogitFit:
    """Fit logistic regression by Newton-Raphson / IRLS.

    Parameters
    ----------
    X : (n, k) design matrix (include a column of ones for an intercept).
    y : (n,) outcomes in [0, 1] (fractional outcomes are allowed: the likelihood is then a cross-entropy).
    weights : optional case weights.
    l2 : ridge penalty lambda; not applied to the column ``intercept_index``.
    offset : optional known term added to the linear predictor (used for "prior log-odds" offsets).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    pen = np.full(k, l2, dtype=float)
    if intercept_index is not None and 0 <= intercept_index < k:
        pen[intercept_index] = 0.0
    b = np.zeros(k)
    converged = False
    ll_old = -np.inf
    it = 0
    for it in range(1, max_iter + 1):
        eta = X @ b + off
        p = expit(eta)
        grad = X.T @ (w * (y - p)) - pen * b
        W = w * p * (1.0 - p)
        H = (X * W[:, None]).T @ X + np.diag(pen)
        H += 1e-12 * np.eye(k)
        try:
            L = np.linalg.cholesky(H)
            step = np.linalg.solve(L.T, np.linalg.solve(L, grad))
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # step halving keeps the penalised log-likelihood increasing (Newton can overshoot under separation)
        t = 1.0
        for _ in range(30):
            b_new = b + t * step
            eta_new = X @ b_new + off
            ll_new = float(np.sum(w * (y * eta_new - np.logaddexp(0.0, eta_new))) - 0.5 * np.sum(pen * b_new ** 2))
            if ll_new >= ll_old - 1e-12:
                break
            t *= 0.5
        b = b_new
        if abs(ll_new - ll_old) < tol * (1.0 + abs(ll_new)) and np.max(np.abs(t * step)) < 1e-8:
            ll_old = ll_new
            converged = True
            break
        ll_old = ll_new
    eta = X @ b + off
    p = expit(eta)
    W = w * p * (1.0 - p)
    H = (X * W[:, None]).T @ X + np.diag(pen) + 1e-12 * np.eye(k)
    cov = np.linalg.inv(H)
    return LogitFit(coef=b, cov=cov, loglik=ll_old, iterations=it, converged=converged)


def logit_cluster_cov(X, y, fit: LogitFit, groups) -> np.ndarray:
    """Cluster-robust (sandwich) covariance of logistic-regression coefficients.

    bread = (X'WX)^-1, meat = sum_g (sum_{i in g} x_i (y_i - p_i)) (...)' , V = c * bread meat bread with the
    small-sample factor c = G/(G-1) (n-1)/(n-k). Observations in one cluster (e.g. every strike of one data
    release) share a shock, so their scores are summed before squaring.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = expit(X @ fit.coef)
    W = p * (1 - p)
    bread = np.linalg.inv((X * W[:, None]).T @ X)
    s = X * (y - p)[:, None]
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    S = np.zeros((uniq.size, X.shape[1]))
    np.add.at(S, inv, s)
    meat = S.T @ S
    n, k = X.shape
    G = uniq.size
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    return c * bread @ meat @ bread


def newey_west_lrv(x, lags: int | None = None) -> float:
    """Long-run variance with Bartlett weights 1 - j/(L+1) (Newey and West 1987).

    Default L = floor(4 (n/100)^(2/9)), the usual rule of thumb.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if lags is None:
        lags = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    u = x - x.mean()
    lrv = float(u @ u) / n
    for j in range(1, min(lags, n - 1) + 1):
        gamma = float(u[j:] @ u[:-j]) / n
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * gamma
    return max(lrv, 1e-300)


def t_sf(t: float, df: float) -> float:
    """Survival function of Student t, P(T > t), via the incomplete beta function."""
    from .special import betainc
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return tail if t > 0 else 1.0 - tail


def diebold_mariano(loss_a, loss_b, h: int = 1, lags: int | None = None, hln: bool = True) -> dict:
    """Test equal expected loss of two forecasts evaluated on the same outcomes.

    Negative statistic = forecast A has lower loss. Returns the statistic, two-sided p-value and mean difference.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 3:
        return {"n": n, "mean_diff": float("nan"), "stat": float("nan"), "p_value": float("nan")}
    if lags is None:
        lags = max(h - 1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lrv = newey_west_lrv(d, lags)
    stat = d.mean() / math.sqrt(lrv / n)
    if hln:
        stat *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        p = 2.0 * t_sf(abs(stat), n - 1)
    else:
        p = 2.0 * (1.0 - float(norm_cdf(abs(stat))))
    return {"n": int(n), "mean_diff": float(d.mean()), "stat": float(stat), "p_value": float(min(1.0, p)),
            "lags": int(lags)}


def paired_mean_test(diff, lags: int | None = None) -> dict:
    """HAC t-test that the mean of a series is zero (used for trading P&L per trade or per period)."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 3:
        return {"n": n, "mean": float("nan"), "t": float("nan"), "p_value": float("nan")}
    lrv = newey_west_lrv(d, lags if lags is not None else 0)
    se = math.sqrt(lrv / n)
    t = d.mean() / se
    return {"n": int(n), "mean": float(d.mean()), "se": float(se), "t": float(t),
            "p_value": float(min(1.0, 2.0 * t_sf(abs(t), n - 1)))}


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one moving-block bootstrap resample (Kunsch 1989): concatenate random blocks of length ``block``."""
    block = max(1, min(block, n))
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano (1994) stationary bootstrap: geometric block lengths with mean ``mean_block``, wrapping."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    jumps = rng.random(n) < p
    starts = rng.integers(0, n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % n
    return idx


def bootstrap_ci(stat_fn, *arrays, n_boot: int = 2000, alpha: float = 0.05, block: int | None = None,
                 seed: int = 0) -> dict:
    """Percentile bootstrap CI of ``stat_fn(*arrays)``; ``block`` > 1 uses the stationary bootstrap for time series."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = arrays[0].shape[0]
    point = float(stat_fn(*arrays))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, block, rng) if block and block > 1 else rng.integers(0, n, n)
        stats[b] = stat_fn(*[a[idx] for a in arrays])
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi), "se": float(np.nanstd(stats, ddof=1)),
            "n_boot": n_boot}


def cluster_bootstrap_ci(stat_fn, clusters, *arrays, n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0) -> dict:
    """Resample whole clusters (e.g. all strikes of one data release) with replacement.

    Markets on the same release share one outcome draw, so treating them as independent overstates precision.
    """
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    arrays = [np.asarray(a) for a in arrays]
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(uniq.size)]
    point = float(stat_fn(*arrays))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([members[g] for g in pick])
        stats[b] = stat_fn(*[a[idx] for a in arrays])
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi), "se": float(np.nanstd(stats, ddof=1)),
            "n_boot": n_boot, "n_clusters": int(uniq.size)}


def holm(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def wilson_interval(k, n, alpha: float = 0.05):
    """Wilson score interval for a binomial proportion (good coverage even for small n or p near 0/1)."""
    from .special import norm_ppf
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = float(norm_ppf(1 - alpha / 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        phat = k / n
        den = 1 + z * z / n
        centre = (phat + z * z / (2 * n)) / den
        half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half

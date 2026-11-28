"""Monte Carlo simulation for probabilities that have no closed form.

Plain Monte Carlo. To estimate theta = E f(X), draw X_1..X_n and average: theta_hat = (1/n) sum f(X_i). By the
central limit theorem theta_hat ~ N(theta, Var f(X) / n), so the standard error falls like 1/sqrt(n): ten times the
accuracy costs a hundred times the samples. For a probability (f an indicator) SE = sqrt(p (1 - p) / n).

Variance reduction
    Antithetic variates: pair U with 1 - U (or Z with -Z). If f is monotone the pair's errors are negatively
        correlated and the average of the pair has lower variance.
    Control variates: if C has a known mean mu_C, use theta_hat - beta (C_bar - mu_C) with
        beta = Cov(f, C) / Var(C); the variance falls by the factor 1 - corr(f, C)^2.
    Importance sampling: for rare events sample from g instead of f and weight by f(x)/g(x); the self-normalised
        version divides by the sum of weights. Effective sample size (sum w)^2 / sum w^2 tells how many plain draws
        the weighted sample is worth.

Correlated events (Gaussian copula)
    To simulate k binary events with marginal probabilities p_j and dependence, draw Z ~ N(0, R) and set
    event_j = 1{Z_j < Phi^{-1}(p_j)}. Each event keeps its probability exactly; R controls co-movement. The
    probability that all events happen is an orthant probability of the multivariate normal, which the tests check
    against SciPy's Genz algorithm.
"""
from __future__ import annotations

import math

import numpy as np

from .special import norm_cdf, norm_ppf

__all__ = [
    "mc_probability", "running_estimate", "antithetic_normal_mean", "control_variate", "importance_sampling",
    "correlated_binaries", "joint_event_probabilities", "portfolio_pnl_distribution", "cholesky_psd",
]


def mc_probability(indicator: np.ndarray, alpha: float = 0.05) -> dict:
    """Estimate, standard error and normal-approximation CI of a probability from 0/1 draws."""
    x = np.asarray(indicator, dtype=float)
    n = x.size
    p = float(x.mean())
    se = math.sqrt(max(p * (1 - p), 1e-300) / n)
    z = float(norm_ppf(1 - alpha / 2))
    return {"p": p, "se": se, "lo": max(0.0, p - z * se), "hi": min(1.0, p + z * se), "n": n}


def running_estimate(x: np.ndarray, every: int = 1) -> dict:
    """Cumulative mean and +-2 SE band after each draw: the convergence picture of Monte Carlo."""
    x = np.asarray(x, dtype=float)
    n = np.arange(1, x.size + 1)
    mean = np.cumsum(x) / n
    m2 = np.cumsum(x * x) / n
    sd = np.sqrt(np.maximum(m2 - mean ** 2, 0.0))
    se = sd / np.sqrt(n)
    idx = np.arange(every - 1, x.size, every)
    return {"n": n[idx], "mean": mean[idx], "lo": (mean - 2 * se)[idx], "hi": (mean + 2 * se)[idx]}


def antithetic_normal_mean(f, n_pairs: int, rng: np.random.Generator) -> dict:
    """E f(Z), Z ~ N(0,1), from n_pairs antithetic pairs (Z, -Z); returns estimate and SE vs plain MC."""
    z = rng.standard_normal(n_pairs)
    pair = 0.5 * (f(z) + f(-z))
    plain = f(rng.standard_normal(2 * n_pairs))
    return {"antithetic": float(pair.mean()), "antithetic_se": float(pair.std(ddof=1) / math.sqrt(n_pairs)),
            "plain": float(plain.mean()), "plain_se": float(plain.std(ddof=1) / math.sqrt(2 * n_pairs))}


def control_variate(y, c, c_mean: float) -> dict:
    """Control-variate estimate of E y using c with known mean c_mean."""
    y = np.asarray(y, dtype=float)
    c = np.asarray(c, dtype=float)
    cov = np.cov(y, c, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    adj = y - beta * (c - c_mean)
    n = y.size
    return {"estimate": float(adj.mean()), "se": float(adj.std(ddof=1) / math.sqrt(n)), "beta": float(beta),
            "plain": float(y.mean()), "plain_se": float(y.std(ddof=1) / math.sqrt(n)),
            "variance_reduction": float(1 - adj.var(ddof=1) / y.var(ddof=1))}


def importance_sampling(f_vals, log_p, log_q, self_normalised: bool = True) -> dict:
    """E_p f(X) from draws X ~ q: weights w = p(X)/q(X)."""
    f_vals = np.asarray(f_vals, dtype=float)
    lw = np.asarray(log_p, dtype=float) - np.asarray(log_q, dtype=float)
    w = np.exp(lw - lw.max())
    n = f_vals.size
    if self_normalised:
        est = float(np.sum(w * f_vals) / np.sum(w))
    else:
        w_true = np.exp(lw)
        est = float(np.mean(w_true * f_vals))
    ess = float(w.sum() ** 2 / np.sum(w * w))
    return {"estimate": est, "ess": ess, "n": n}


def cholesky_psd(R) -> np.ndarray:
    """Cholesky factor of a correlation matrix, nudging the diagonal if it is only semi-definite."""
    R = np.asarray(R, dtype=float)
    for jitter in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        try:
            return np.linalg.cholesky(R + jitter * np.eye(R.shape[0]))
        except np.linalg.LinAlgError:
            continue
    w, V = np.linalg.eigh(R)
    return V @ np.diag(np.sqrt(np.clip(w, 0, None)))


def correlated_binaries(p, R, n: int, rng: np.random.Generator, antithetic: bool = False) -> np.ndarray:
    """(n, k) 0/1 matrix with P(event_j) = p_j and Gaussian-copula dependence R."""
    p = np.asarray(p, dtype=float)
    L = cholesky_psd(R)
    if antithetic:
        half = rng.standard_normal((n // 2, p.size))
        Z = np.vstack([half, -half])
    else:
        Z = rng.standard_normal((n, p.size))
    X = Z @ L.T
    thr = np.asarray(norm_ppf(p), dtype=float)
    return (X < thr[None, :]).astype(np.int8)


def joint_event_probabilities(p, R, n: int = 200_000, seed: int = 0) -> dict:
    """Monte Carlo probabilities of 'all', 'none', 'at least one' and the implied pairwise outcome correlation."""
    rng = np.random.default_rng(seed)
    E = correlated_binaries(p, R, n, rng)
    k = E.shape[1]
    out = {"p_all": mc_probability(E.all(axis=1)), "p_none": mc_probability(~E.any(axis=1)),
           "p_any": mc_probability(E.any(axis=1)), "marginals": E.mean(axis=0).tolist(),
           "independent_all": float(np.prod(p)), "outcome_corr": np.corrcoef(E, rowvar=False).tolist() if k > 1 else [[1.0]]}
    return out


def portfolio_pnl_distribution(positions, prices, p, R, fees, n: int = 100_000, seed: int = 0) -> dict:
    """Distribution of the P&L of a book of binary contracts with correlated outcomes.

    positions[j] > 0: contracts of YES bought at prices[j]; < 0: YES sold (NO bought) at prices[j].
    fees[j]: total fee paid on the position. P&L per contract: YES holder gets 1 - price if the event happens,
    -price if not.
    """
    rng = np.random.default_rng(seed)
    positions = np.asarray(positions, dtype=float)
    prices = np.asarray(prices, dtype=float)
    E = correlated_binaries(p, R, n, rng).astype(float)
    pnl = (E - prices[None, :]) @ positions - float(np.sum(fees))
    q = np.quantile(pnl, [0.01, 0.05, 0.5, 0.95, 0.99])
    var95 = -q[1]
    es95 = -float(pnl[pnl <= q[1]].mean())
    return {"mean": float(pnl.mean()), "sd": float(pnl.std(ddof=1)), "p_loss": float((pnl < 0).mean()),
            "q01": float(q[0]), "q05": float(q[1]), "median": float(q[2]), "q95": float(q[3]), "q99": float(q[4]),
            "var95": float(var95), "es95": es95, "worst": float(pnl.min()), "best": float(pnl.max()),
            "analytic_mean": float(((np.asarray(p) - prices) * positions).sum() - float(np.sum(fees))),
            "hist": np.histogram(pnl, bins=40)}


def normal_orthant_check(p, R) -> float:
    """P(all events) under the copula via SciPy's multivariate normal CDF (Genz), for validation only."""
    from scipy.stats import multivariate_normal
    thr = np.asarray(norm_ppf(np.asarray(p, dtype=float)), dtype=float)
    return float(multivariate_normal(mean=np.zeros(thr.size), cov=np.asarray(R, dtype=float)).cdf(thr))


_ = norm_cdf  # re-exported for convenience in notebooks

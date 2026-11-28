"""Calibration: do events forecast at p happen a fraction p of the time?

Reliability table / diagram
    Group forecasts into bins; plot the observed frequency of each bin against its mean forecast. A calibrated
    forecaster lies on the diagonal. Each bin's frequency gets a Wilson interval, and ``consistency_bands`` gives
    the spread a *perfectly calibrated* forecaster would show with the same forecasts (Brocker & Smith 2007), which
    is the right yardstick: with few cases per bin, points wander off the diagonal by chance.

Summary statistics
    ECE   = sum_k (n_k/N) |o_k - f_k|            expected calibration error (bin dependent)
    Spiegelhalter Z = sum (y - p)(1 - 2p) / sqrt(sum (1 - 2p)^2 p (1 - p))   ~ N(0,1) under calibration
    Hosmer-Lemeshow C = sum_g (O_g - E_g)^2 / (E_g (1 - E_g/n_g))            ~ chi2(G - 2), rough

Recalibration maps, all fitted on training data only
    Platt / logistic recalibration: logit q = a + b logit p. Slope b < 1 means the forecasts were too extreme,
        b > 1 too timid (Cox 1958). The fitted (a, b) are themselves the most useful calibration diagnostic.
    Beta calibration (Kull et al. 2017): logit q = c + a log p - b log(1 - p); contains Platt as a = b.
    Isotonic regression: the best non-decreasing step function in squared error, found by the
        pool-adjacent-violators algorithm (PAVA): scan left to right, and whenever a block's mean exceeds the next
        block's mean, merge them into their weighted average. O(n) after sorting.
"""
from __future__ import annotations

import numpy as np

from .special import expit, logit
from .stats import logistic_irls, wilson_interval

__all__ = [
    "reliability_table", "ece", "mce", "spiegelhalter_z", "hosmer_lemeshow", "consistency_bands", "pava",
    "IsotonicCalibrator", "PlattCalibrator", "BetaCalibrator", "calibration_slope_intercept",
]


def _bin_ids(p, n_bins: int, strategy: str):
    p = np.asarray(p, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        if edges.size < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    return ids, edges


def reliability_table(p, y, n_bins: int = 10, strategy: str = "uniform", alpha: float = 0.05) -> list[dict]:
    """Rows: bin edges, count, mean forecast, observed frequency, Wilson interval of the frequency."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ids, edges = _bin_ids(p, n_bins, strategy)
    rows = []
    for k in range(edges.size - 1):
        m = ids == k
        n = int(m.sum())
        if n == 0:
            continue
        hits = float(y[m].sum())
        lo, hi = wilson_interval(hits, n, alpha)
        rows.append({"bin": k, "lo_edge": float(edges[k]), "hi_edge": float(edges[k + 1]), "n": n,
                     "mean_p": float(p[m].mean()), "freq": hits / n, "freq_lo": float(lo), "freq_hi": float(hi)})
    return rows


def ece(p, y, n_bins: int = 10, strategy: str = "uniform") -> float:
    rows = reliability_table(p, y, n_bins, strategy)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["freq"] - r["mean_p"]) for r in rows))


def mce(p, y, n_bins: int = 10, strategy: str = "uniform") -> float:
    rows = reliability_table(p, y, n_bins, strategy)
    return float(max(abs(r["freq"] - r["mean_p"]) for r in rows))


def spiegelhalter_z(p, y) -> dict:
    """Spiegelhalter (1986) test of calibration; |Z| > 1.96 rejects at 5%."""
    from .special import norm_cdf
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    z = float(num / den) if den > 0 else float("nan")
    return {"z": z, "p_value": float(2 * (1 - norm_cdf(abs(z)))) if np.isfinite(z) else float("nan")}


def hosmer_lemeshow(p, y, groups: int = 10) -> dict:
    """Hosmer-Lemeshow goodness of fit over deciles of risk. Sensitive to the grouping; report, don't worship."""
    from scipy.stats import chi2  # distribution tail only
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, groups)
    stat = 0.0
    for c in chunks:
        if c.size == 0:
            continue
        o = y[c].sum()
        e = p[c].sum()
        n = c.size
        var = e * (1 - e / n)
        if var > 0:
            stat += (o - e) ** 2 / var
    df = groups - 2
    return {"stat": float(stat), "df": df, "p_value": float(chi2.sf(stat, df))}


def consistency_bands(p, n_bins: int = 10, strategy: str = "uniform", n_sim: int = 2000, alpha: float = 0.1,
                      seed: int = 0) -> list[dict]:
    """Where a perfectly calibrated forecaster's bin frequencies would fall, given these exact forecasts.

    Simulate y* ~ Bernoulli(p) many times and take quantiles of each bin's observed frequency.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    ids, edges = _bin_ids(p, n_bins, strategy)
    out = []
    for k in range(edges.size - 1):
        m = ids == k
        n = int(m.sum())
        if n == 0:
            continue
        sims = (rng.random((n_sim, n)) < p[m][None, :]).mean(axis=1)
        lo, hi = np.quantile(sims, [alpha / 2, 1 - alpha / 2])
        out.append({"bin": k, "mean_p": float(p[m].mean()), "band_lo": float(lo), "band_hi": float(hi), "n": n})
    return out


def pava(y, w=None) -> np.ndarray:
    """Pool-adjacent-violators: non-decreasing least-squares fit to y (already ordered by the predictor).

    Maintains a stack of blocks (value, weight, length). A new point starts its own block; while the last block's
    value is below the one before it, the two are merged into their weighted mean. Every merge removes a
    violation and no merge can create a new one to the left, so one pass suffices.
    """
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    vals, wts, lens = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi)
        wts.append(wi)
        lens.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, l2 = vals.pop(), wts.pop(), lens.pop()
            v1, w1, l1 = vals.pop(), wts.pop(), lens.pop()
            wsum = w1 + w2
            vals.append((v1 * w1 + v2 * w2) / wsum)
            wts.append(wsum)
            lens.append(l1 + l2)
    return np.repeat(vals, lens)


class IsotonicCalibrator:
    """Monotone recalibration map p -> q fitted by PAVA, evaluated by linear interpolation between block centres."""

    def fit(self, p, y, w=None):
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(p, kind="mergesort")
        ps, ys = p[order], y[order]
        ws = None if w is None else np.asarray(w, dtype=float)[order]
        # ties in p must share one fitted value: aggregate them first
        uniq, start = np.unique(ps, return_index=True)
        ends = np.append(start[1:], ps.size)
        wy = ys if ws is None else ys * ws
        ww = np.ones_like(ys) if ws is None else ws
        sum_wy = np.add.reduceat(wy, start)
        sum_w = np.add.reduceat(ww, start)
        fitted = pava(sum_wy / sum_w, sum_w)
        self.x_ = uniq
        self.y_ = np.clip(fitted, 0.0, 1.0)
        self.n_ = ends - start
        return self

    def predict(self, p):
        return np.interp(np.asarray(p, dtype=float), self.x_, self.y_)


class PlattCalibrator:
    """logit q = a + b logit p, fitted by IRLS (optionally ridge-shrunk towards a=0, b=1 via an offset)."""

    def __init__(self, l2: float = 0.0, shrink_to_identity: bool = False):
        self.l2 = l2
        self.shrink_to_identity = shrink_to_identity

    def fit(self, p, y, w=None):
        z = logit(p)
        X = np.column_stack([np.ones_like(z), z])
        if self.shrink_to_identity:
            # fit deviations from the identity map: logit q = z + a + (b-1) z; ridge pulls (a, b-1) to zero
            fit = logistic_irls(X, y, weights=w, l2=self.l2, offset=z, intercept_index=None)
            self.a_, self.b_ = float(fit.coef[0]), float(fit.coef[1] + 1.0)
        else:
            fit = logistic_irls(X, y, weights=w, l2=self.l2)
            self.a_, self.b_ = float(fit.coef[0]), float(fit.coef[1])
        self.cov_ = fit.cov
        return self

    def predict(self, p):
        return expit(self.a_ + self.b_ * logit(p))


class BetaCalibrator:
    """Kull et al. (2017): logit q = c + a ln p - b ln(1 - p). a = b recovers Platt scaling."""

    def __init__(self, l2: float = 0.0):
        self.l2 = l2

    def fit(self, p, y, w=None):
        p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
        X = np.column_stack([np.ones_like(p), np.log(p), -np.log1p(-p)])
        fit = logistic_irls(X, y, weights=w, l2=self.l2)
        self.c_, self.a_, self.b_ = (float(v) for v in fit.coef)
        return self

    def predict(self, p):
        p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
        return expit(self.c_ + self.a_ * np.log(p) - self.b_ * np.log1p(-p))


def calibration_slope_intercept(p, y) -> dict:
    """Logistic recalibration coefficients with standard errors: (intercept a, slope b). Ideal: a = 0, b = 1."""
    z = logit(p)
    X = np.column_stack([np.ones_like(z), z])
    fit = logistic_irls(X, y)
    se = fit.se
    return {"intercept": float(fit.coef[0]), "intercept_se": float(se[0]), "slope": float(fit.coef[1]),
            "slope_se": float(se[1]), "n": int(np.size(y))}

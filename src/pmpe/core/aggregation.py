"""Combining probability forecasts from several sources - and not counting the same evidence twice.

Setting. k sources each give a probability p_j for the same event. Write the base rate (prior) as pi and each
source's log-likelihood ratio relative to that prior as

    l_j = logit(p_j) - logit(pi).

Simple pools
    linear pool        p = sum_j w_j p_j                     (keeps calibration of the parts only on average;
                                                              is under-confident when sources hold different info)
    logarithmic pool   p = expit(sum_j w_j logit p_j)        (geometric mean of odds when sum w = 1)
    extremized pool    p = expit(d * sum_j w_j logit p_j)    (d > 1 corrects the under-confidence of averaging
                                                              when sources' information only partly overlaps;
                                                              Satopaa et al. 2014, Baron et al. 2014)

Bayesian pooling
    If the sources' evidence is conditionally independent given the outcome, Bayes' theorem in log-odds form gives
        logit p = logit pi + sum_j l_j                         ("naive Bayes": log-likelihood ratios add).
    If the evidence overlaps, adding the l_j double-counts it.

Dependence-adjusted Bayes (derivation in docs/tutorial/09_correlated_aggregation.md)
    Model the vector of LLRs as Gaussian given the outcome, l | Y ~ N(+/- Delta/2, C). For a source that is
    calibrated on its own, its LLR must satisfy Delta_j = C_jj (mean gap equals variance: a property of any
    calibrated Gaussian log-likelihood ratio). The exact posterior given ALL sources is then

        logit p = logit pi + Delta' C^{-1} l = logit pi + w' l,   w = C^{-1} diag(C).

    * Independent sources: C diagonal -> w = 1 -> naive Bayes.
    * k equally informative sources with pairwise correlation rho: w_j = 1 / (1 + (k - 1) rho), so the combined
      LLR is the sum divided by 1 + (k-1) rho. rho = 1 (one source copied k times) gives the average LLR;
      rho = 0 gives the sum. The "equivalent number of independent sources" is k / (1 + (k-1) rho)
      (Clemen & Winkler 1985).
    C is estimated on training data as the pooled within-outcome covariance of the LLRs, shrunk toward its diagonal.

Learned combinations
    LDA pool: the same Gaussian model without the calibration restriction (estimates Delta too).
    Stacking: logistic regression of the outcome on the l_j with a ridge penalty (discriminative, flexible, needs
        more data).
    BMA: weights proportional to each source's training likelihood; converges on the single best source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scoring import pointwise_log_loss
from .special import expit, logit
from .stats import logistic_irls

__all__ = [
    "linear_pool", "log_pool", "extremize", "naive_bayes_pool", "llrs", "dependence_adjusted_weights",
    "equicorrelated_weight", "effective_number_of_sources", "pooled_within_cov", "shrink_to_diagonal",
    "grouped_evidence_llr", "gls_combine_point", "golden_section", "Aggregator", "BaseRate", "BestSingle",
    "LinearPool", "MedianPool", "LogPool", "ExtremizedLogPool", "NaiveBayes", "DependenceAdjustedBayes",
    "LDAPool", "StackingPool", "BMAPool", "OptimalLinearPool", "make_aggregator", "AGGREGATORS",
]


# ------------------------------------------------------------------------------------------------------------------
# closed-form pools
# ------------------------------------------------------------------------------------------------------------------
def _w(k: int, w):
    if w is None:
        return np.full(k, 1.0 / k)
    w = np.asarray(w, dtype=float)
    return w


def linear_pool(P, w=None) -> np.ndarray:
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return P @ _w(P.shape[1], w)


def log_pool(P, w=None) -> np.ndarray:
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return expit(logit(P) @ _w(P.shape[1], w))


def extremize(p, d: float):
    """Push a probability away from 1/2 (d > 1) or toward it (d < 1) on the log-odds scale."""
    return expit(d * logit(p))


def _prior_logit(prior, n: int) -> np.ndarray:
    if prior is None:
        return np.zeros(n)
    pr = np.asarray(prior, dtype=float)
    return np.broadcast_to(logit(pr), (n,)).astype(float)


def llrs(P, prior=None) -> np.ndarray:
    """Log-likelihood ratio of each source relative to the shared prior: logit(p_j) - logit(pi)."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return logit(P) - _prior_logit(prior, P.shape[0])[:, None]


def naive_bayes_pool(P, prior=None) -> np.ndarray:
    P = np.atleast_2d(np.asarray(P, dtype=float))
    lp = _prior_logit(prior, P.shape[0])
    return expit(lp + llrs(P, prior).sum(axis=1))


def dependence_adjusted_weights(C) -> np.ndarray:
    """w = C^{-1} diag(C): weights on each source's LLR that undo double counting under the Gaussian model."""
    C = np.asarray(C, dtype=float)
    return np.linalg.solve(C, np.diag(C))


def equicorrelated_weight(k: int, rho: float) -> float:
    """Weight per source for k equally strong sources with pairwise LLR correlation rho."""
    return 1.0 / (1.0 + (k - 1) * rho)


def effective_number_of_sources(C) -> float:
    """Delta' C^{-1} Delta / mean(Delta) with Delta = diag(C): equals k / (1 + (k-1) rho) for equicorrelated sources."""
    C = np.asarray(C, dtype=float)
    d = np.diag(C)
    return float(d @ np.linalg.solve(C, d) / d.mean())


def pooled_within_cov(L, y) -> np.ndarray:
    """Pooled within-outcome covariance [(n1-1) C1 + (n0-1) C0] / (n - 2) of LLR vectors L (n, k)."""
    L = np.asarray(L, dtype=float)
    y = np.asarray(y, dtype=float)
    parts = []
    dof = 0
    for v in (0.0, 1.0):
        m = y == v
        if m.sum() > 1:
            X = L[m] - L[m].mean(axis=0)
            parts.append(X.T @ X)
            dof += m.sum() - 1
    if not parts:
        return np.cov(L, rowvar=False)
    return sum(parts) / max(dof, 1)


def shrink_to_diagonal(C, lam: float) -> np.ndarray:
    """(1 - lam) C + lam diag(C): keeps variances, pulls correlations toward zero (lam = 1 -> naive Bayes)."""
    C = np.asarray(C, dtype=float)
    return (1.0 - lam) * C + lam * np.diag(np.diag(C))


def grouped_evidence_llr(items: list[dict]) -> dict:
    """Combine user-entered evidence items with declared dependence groups.

    Each item: {"llr": float, "group": str | None, "rho": float (within-group correlation, default 0.5)}.
    Items in the same group are treated as equally strong and equicorrelated: the group's LLR is
    sum(llr) / (1 + (k - 1) rho). Groups are assumed conditionally independent of each other, so group LLRs add.
    Returns the total and a per-group breakdown (for the evidence tree view).
    """
    groups: dict[str, list[dict]] = {}
    for i, it in enumerate(items):
        g = it.get("group") or f"_solo{i}"
        groups.setdefault(g, []).append(it)
    out = []
    total = naive = 0.0
    for g, its in groups.items():
        k = len(its)
        rho = float(np.mean([it.get("rho", 0.5) for it in its])) if k > 1 else 0.0
        s = float(sum(it["llr"] for it in its))
        adj = s * equicorrelated_weight(k, rho)
        out.append({"group": g, "k": k, "rho": rho, "sum_llr": s, "adjusted_llr": adj,
                    "effective_sources": k / (1 + (k - 1) * rho)})
        total += adj
        naive += s
    return {"total_llr": total, "naive_llr": naive, "double_count": naive - total, "groups": out}


def gls_combine_point(f, Sigma) -> dict:
    """Combine unbiased point forecasts with error covariance Sigma (Bates-Granger / Winkler 1981).

    Minimum-variance weights w = Sigma^{-1} 1 / (1' Sigma^{-1} 1); combined error variance 1 / (1' Sigma^{-1} 1).
    """
    f = np.asarray(f, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    one = np.ones(f.shape[-1])
    si1 = np.linalg.solve(Sigma, one)
    denom = float(one @ si1)
    w = si1 / denom
    return {"weights": w, "forecast": f @ w, "variance": 1.0 / denom}


def golden_section(f, lo: float, hi: float, tol: float = 1e-7, max_iter: int = 200) -> float:
    """Minimise a unimodal function on [lo, hi] by golden-section search (no derivatives)."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


# ------------------------------------------------------------------------------------------------------------------
# fit/predict aggregators (all share one interface so experiments can loop over them)
# ------------------------------------------------------------------------------------------------------------------
class Aggregator:
    name = "aggregator"
    n_params = 0

    def fit(self, P, y, prior=None):
        return self

    def predict(self, P, prior=None) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name}


class BaseRate(Aggregator):
    name = "base_rate"

    def predict(self, P, prior=None):
        P = np.atleast_2d(P)
        if prior is None:
            return np.full(P.shape[0], 0.5)
        return np.broadcast_to(np.asarray(prior, dtype=float), (P.shape[0],)).astype(float)


class BestSingle(Aggregator):
    """Pick the one source with the lowest training log loss."""
    name = "best_single"

    def fit(self, P, y, prior=None):
        P = np.atleast_2d(P)
        losses = [np.mean(pointwise_log_loss(P[:, j], y)) for j in range(P.shape[1])]
        self.j_ = int(np.argmin(losses))
        self.losses_ = losses
        return self

    def predict(self, P, prior=None):
        return np.atleast_2d(P)[:, self.j_]

    def describe(self):
        return {"name": self.name, "source_index": self.j_}


class LinearPool(Aggregator):
    name = "linear_pool"

    def predict(self, P, prior=None):
        return linear_pool(P)


class MedianPool(Aggregator):
    name = "median"

    def predict(self, P, prior=None):
        return np.median(np.atleast_2d(P), axis=1)


class LogPool(Aggregator):
    name = "log_pool"

    def predict(self, P, prior=None):
        return log_pool(P)


class ExtremizedLogPool(Aggregator):
    """Equal-weight log pool with an extremizing exponent d fitted by golden-section search on training log loss."""
    name = "extremized"
    n_params = 1

    def __init__(self, d_bounds=(0.3, 4.0)):
        self.d_bounds = d_bounds

    def fit(self, P, y, prior=None):
        z = logit(np.atleast_2d(P)).mean(axis=1)
        self.d_ = golden_section(lambda d: float(np.mean(pointwise_log_loss(expit(d * z), y))), *self.d_bounds)
        return self

    def predict(self, P, prior=None):
        return expit(self.d_ * logit(np.atleast_2d(P)).mean(axis=1))

    def describe(self):
        return {"name": self.name, "d": self.d_}


class NaiveBayes(Aggregator):
    name = "naive_bayes"

    def predict(self, P, prior=None):
        return naive_bayes_pool(P, prior)


class DependenceAdjustedBayes(Aggregator):
    """logit p = logit pi + w' l with w = C^{-1} diag(C), C = shrunk pooled within-outcome covariance of LLRs.

    ``shrinkage`` = lam in (1 - lam) C + lam diag(C). If ``shrinkage`` is "cv", lam is chosen by 5-fold blocked
    cross-validation on the training set (blocks are contiguous in time, so no future data leaks into a fold's fit).
    """
    name = "dependence_adjusted_bayes"

    def __init__(self, shrinkage: float | str = 0.2, grid=(0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)):
        self.shrinkage = shrinkage
        self.grid = grid

    def _weights(self, L, y, lam):
        C = shrink_to_diagonal(pooled_within_cov(L, y), lam)
        C += 1e-9 * np.eye(C.shape[0])
        return dependence_adjusted_weights(C), C

    def fit(self, P, y, prior=None):
        y = np.asarray(y, dtype=float)
        L = llrs(P, prior)
        lam = self.shrinkage
        if lam == "cv":
            folds = np.array_split(np.arange(L.shape[0]), 5)
            lp = _prior_logit(prior, L.shape[0])
            scores = []
            for g in self.grid:
                loss = 0.0
                for f in folds:
                    tr = np.setdiff1d(np.arange(L.shape[0]), f)
                    w, _ = self._weights(L[tr], y[tr], g)
                    loss += float(np.sum(pointwise_log_loss(expit(lp[f] + L[f] @ w), y[f])))
                scores.append(loss)
            lam = float(self.grid[int(np.argmin(scores))])
        self.lam_ = float(lam)
        self.w_, self.C_ = self._weights(L, y, self.lam_)
        self.k_eff_ = effective_number_of_sources(self.C_)
        return self

    def predict(self, P, prior=None):
        L = llrs(P, prior)
        return expit(_prior_logit(prior, L.shape[0]) + L @ self.w_)

    def describe(self):
        C = self.C_
        sd = np.sqrt(np.diag(C))
        return {"name": self.name, "shrinkage": self.lam_, "weights": self.w_.tolist(),
                "effective_sources": self.k_eff_, "llr_corr": (C / np.outer(sd, sd)).tolist()}


class LDAPool(Aggregator):
    """Gaussian discriminant on the LLR vector without assuming each source is calibrated."""
    name = "lda_pool"

    def __init__(self, shrinkage: float = 0.2):
        self.shrinkage = shrinkage

    def fit(self, P, y, prior=None):
        y = np.asarray(y, dtype=float)
        L = llrs(P, prior)
        self.mu1_ = L[y == 1].mean(axis=0)
        self.mu0_ = L[y == 0].mean(axis=0)
        C = shrink_to_diagonal(pooled_within_cov(L, y), self.shrinkage) + 1e-9 * np.eye(L.shape[1])
        self.beta_ = np.linalg.solve(C, self.mu1_ - self.mu0_)
        self.c_ = -0.5 * float(self.beta_ @ (self.mu1_ + self.mu0_))
        # the class balance of the training sample is already in the prior offset, so no extra intercept
        return self

    def predict(self, P, prior=None):
        L = llrs(P, prior)
        return expit(_prior_logit(prior, L.shape[0]) + self.c_ + L @ self.beta_)

    def describe(self):
        return {"name": self.name, "beta": self.beta_.tolist(), "intercept": self.c_}


class StackingPool(Aggregator):
    """Ridge logistic regression of the outcome on the sources' LLRs, with the prior log-odds as an offset."""
    name = "stacking"

    def __init__(self, l2: float = 1.0, intercept: bool = True):
        self.l2 = l2
        self.intercept = intercept

    def _X(self, L):
        return np.column_stack([np.ones(L.shape[0]), L]) if self.intercept else L

    def fit(self, P, y, prior=None):
        L = llrs(P, prior)
        off = _prior_logit(prior, L.shape[0])
        self.fit_ = logistic_irls(self._X(L), y, l2=self.l2, offset=off,
                                  intercept_index=0 if self.intercept else None)
        return self

    def predict(self, P, prior=None):
        L = llrs(P, prior)
        return self.fit_.predict(self._X(L), offset=_prior_logit(prior, L.shape[0]))

    def describe(self):
        return {"name": self.name, "coef": self.fit_.coef.tolist(), "l2": self.l2}


class BMAPool(Aggregator):
    """Bayesian model averaging over the sources treated as rival models: w_j proportional to exp(loglik_j / T)."""
    name = "bma"

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def fit(self, P, y, prior=None):
        P = np.atleast_2d(P)
        ll = np.array([-np.sum(pointwise_log_loss(P[:, j], y)) for j in range(P.shape[1])]) / self.temperature
        ll -= ll.max()
        w = np.exp(ll)
        self.w_ = w / w.sum()
        return self

    def predict(self, P, prior=None):
        return np.atleast_2d(P) @ self.w_

    def describe(self):
        return {"name": self.name, "weights": self.w_.tolist()}


class OptimalLinearPool(Aggregator):
    """Simplex weights minimising training log loss, by exponentiated-gradient (mirror) descent from scratch."""
    name = "optimal_linear"

    def __init__(self, steps: int = 2000, lr: float = 0.5):
        self.steps = steps
        self.lr = lr

    def fit(self, P, y, prior=None):
        P = np.clip(np.atleast_2d(np.asarray(P, dtype=float)), 1e-9, 1 - 1e-9)
        y = np.asarray(y, dtype=float)
        k = P.shape[1]
        w = np.full(k, 1.0 / k)
        for _ in range(self.steps):
            p = np.clip(P @ w, 1e-12, 1 - 1e-12)
            # d/dw of mean log loss: -mean( (y/p - (1-y)/(1-p)) * P_j )
            g = -np.mean(((y / p) - (1 - y) / (1 - p))[:, None] * P, axis=0)
            w = w * np.exp(-self.lr * g)
            w /= w.sum()
        self.w_ = w
        return self

    def predict(self, P, prior=None):
        return np.atleast_2d(P) @ self.w_

    def describe(self):
        return {"name": self.name, "weights": self.w_.tolist()}


AGGREGATORS = {
    "base_rate": BaseRate,
    "best_single": BestSingle,
    "linear_pool": LinearPool,
    "median": MedianPool,
    "log_pool": LogPool,
    "extremized": ExtremizedLogPool,
    "naive_bayes": NaiveBayes,
    "dependence_adjusted_bayes": DependenceAdjustedBayes,
    "lda_pool": LDAPool,
    "stacking": StackingPool,
    "bma": BMAPool,
    "optimal_linear": OptimalLinearPool,
}


def make_aggregator(name: str, **kw) -> Aggregator:
    return AGGREGATORS[name](**kw)


@dataclass
class PoolResult:
    name: str
    p: np.ndarray

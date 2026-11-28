"""Information theory for forecasts.

Entropy           H(p) = -sum_i p_i log p_i                 (uncertainty of a distribution; bits with log2)
Cross-entropy     H(q, p) = -sum_i q_i log p_i              (expected log loss of forecast p when truth is q)
KL divergence     KL(q || p) = sum_i q_i log(q_i / p_i) = H(q, p) - H(q) >= 0   (Gibbs' inequality)
Mutual information I(X; Y) = H(Y) - H(Y | X) = KL( P(X,Y) || P(X)P(Y) )

Two links that the rest of the engine relies on:

1. Log loss and information. The expected log loss of a forecast decomposes into irreducible uncertainty plus the
   divergence from the truth: E[logloss] = H(q) + KL(q || p). The improvement of a forecast over the base rate,
   averaged over cases, estimates the mutual information between the forecast and the outcome - "how many bits
   about the outcome the forecast carries".

2. Kelly betting. A bettor with beliefs b who stakes Kelly fractions against a market whose prices r act as fair
   odds (o_i = 1 / r_i) grows wealth at the expected log rate (Cover & Thomas 2006, ch. 6)

       W(b) = E_q log(b_Y / r_Y) = KL(q || r) - KL(q || b),

   where q is the true distribution. So the growth rate is exactly "how much closer to the truth you are than the
   market", measured in KL. A forecaster who is further from the truth than the market (KL(q||b) > KL(q||r)) loses
   money at the full-Kelly stake even when individual "edges" look large. ``kelly_growth_identity`` verifies this
   numerically.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "entropy", "binary_entropy", "cross_entropy", "kl_divergence", "binary_kl", "js_divergence",
    "mutual_information", "conditional_entropy", "information_gain", "expected_information_gain",
    "kelly_growth_rate", "kelly_growth_identity", "binned_mutual_information", "logloss_information",
]


def _log(x, base):
    return np.log(x) / math.log(base)


def entropy(p, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * _log(p, base)))


def binary_entropy(p, base: float = 2.0):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(p > 0, p * _log(np.where(p > 0, p, 1), base), 0.0)
              + np.where(p < 1, (1 - p) * _log(np.where(p < 1, 1 - p, 1), base), 0.0))
    return h if h.ndim else float(h)


def cross_entropy(q, p, base: float = 2.0) -> float:
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    m = q > 0
    if np.any(p[m] <= 0):
        return math.inf
    return float(-np.sum(q[m] * _log(p[m], base)))


def kl_divergence(q, p, base: float = 2.0) -> float:
    """KL(q || p); infinite if p puts zero mass where q does not."""
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    m = q > 0
    if np.any(p[m] <= 0):
        return math.inf
    return float(np.sum(q[m] * _log(q[m] / p[m], base)))


def binary_kl(q, p, base: float = 2.0):
    """KL(Bern(q) || Bern(p)) elementwise."""
    q = np.asarray(q, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q > 0, q * _log(np.where(q > 0, q, 1) / p, base), 0.0)
        t0 = np.where(q < 1, (1 - q) * _log(np.where(q < 1, 1 - q, 1) / (1 - p), base), 0.0)
    out = t1 + t0
    return out if out.ndim else float(out)


def js_divergence(q, p, base: float = 2.0) -> float:
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    m = 0.5 * (q + p)
    return 0.5 * kl_divergence(q, m, base) + 0.5 * kl_divergence(p, m, base)


def mutual_information(joint, base: float = 2.0) -> float:
    """I(X;Y) from a two-way joint probability table."""
    joint = np.asarray(joint, dtype=float)
    joint = joint / joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    m = joint > 0
    return float(np.sum(joint[m] * _log(joint[m] / (px @ py)[m], base)))


def conditional_entropy(joint, base: float = 2.0) -> float:
    """H(Y | X) for a table indexed [x, y]: sum_x P(x) H(Y | X = x)."""
    joint = np.asarray(joint, dtype=float)
    joint = joint / joint.sum()
    px = joint.sum(axis=1)
    h = 0.0
    for i, pxi in enumerate(px):
        if pxi > 0:
            h += pxi * entropy(joint[i] / pxi, base)
    return float(h)


def information_gain(prior, posterior, base: float = 2.0) -> dict:
    """What one observation taught us: entropy reduction and KL(posterior || prior)."""
    prior = np.atleast_1d(np.asarray(prior, dtype=float))
    posterior = np.atleast_1d(np.asarray(posterior, dtype=float))
    if prior.size == 1:
        prior = np.array([prior[0], 1 - prior[0]])
        posterior = np.array([posterior[0], 1 - posterior[0]])
    return {"entropy_prior": entropy(prior, base), "entropy_posterior": entropy(posterior, base),
            "entropy_reduction": entropy(prior, base) - entropy(posterior, base),
            "kl_posterior_prior": kl_divergence(posterior, prior, base)}


def expected_information_gain(prior, likelihood, base: float = 2.0) -> float:
    """Value of an experiment before seeing it: I(H; E) = sum_e P(e) KL(P(H|e) || P(H)).

    ``likelihood[h, e] = P(E = e | H = h)``. Equals the mutual information of the joint P(h) P(e|h). A single
    observation can raise entropy (surprising evidence), but the expected entropy reduction is never negative.
    """
    prior = np.asarray(prior, dtype=float)
    likelihood = np.asarray(likelihood, dtype=float)
    return mutual_information(prior[:, None] * likelihood, base)


def kelly_growth_rate(q, b, r, base: float = math.e) -> float:
    """Expected log growth E_q log(b_Y / r_Y) of proportional (Kelly) betting with beliefs b at market prices r."""
    q = np.asarray(q, dtype=float)
    b = np.asarray(b, dtype=float)
    r = np.asarray(r, dtype=float)
    m = q > 0
    return float(np.sum(q[m] * _log(b[m] / r[m], base)))


def kelly_growth_identity(q, b, r, base: float = math.e) -> dict:
    """Check W(b) = KL(q||r) - KL(q||b) and report both sides."""
    w = kelly_growth_rate(q, b, r, base)
    rhs = kl_divergence(q, r, base) - kl_divergence(q, b, base)
    return {"growth_rate": w, "kl_market": kl_divergence(q, r, base), "kl_bettor": kl_divergence(q, b, base),
            "rhs": rhs, "difference": w - rhs}


def binned_mutual_information(x, y, n_bins: int = 10, base: float = 2.0, strategy: str = "quantile") -> float:
    """Plug-in estimate of I(X; Y) for a continuous predictor x and binary y by binning x.

    Plug-in MI is biased upward by roughly (bins - 1)(classes - 1) / (2 N ln 2) bits (Miller-Madow); we subtract that
    first-order term.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if strategy == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(np.min(x), np.max(x), n_bins + 1)
    ids = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, max(edges.size - 2, 0))
    k = int(ids.max()) + 1
    joint = np.zeros((k, 2))
    np.add.at(joint, (ids, y), 1.0)
    n = joint.sum()
    mi = mutual_information(joint / n, base)
    nonempty_bins = int((joint.sum(axis=1) > 0).sum())
    bias = (nonempty_bins - 1) * (2 - 1) / (2.0 * n) / math.log(base)
    return float(max(mi - bias, 0.0))


def logloss_information(p_forecast, p_reference, y, base: float = 2.0) -> float:
    """Average log-loss improvement of a forecast over a reference forecast (bits per case).

    With the base rate as reference this estimates the information the forecast carries about the outcome.
    """
    from .scoring import pointwise_log_loss
    return float(np.mean(pointwise_log_loss(p_reference, y, base=base) - pointwise_log_loss(p_forecast, y, base=base)))

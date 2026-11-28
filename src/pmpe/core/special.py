"""Special functions implemented from scratch (and mirrored line by line in ``web/engine.js``).

Why not just call SciPy?  Two reasons: the learning goal of this project, and the browser terminal, which must
reproduce the Python numbers exactly. Every function here is tested against ``scipy.special`` in
``tests/test_special.py``.

Normal CDF
----------
Phi(x) = 1/2 + phi(x) * (x + x^3/3 + x^5/(3*5) + ...) for |x| <= 3 (Marsaglia 2004, a Taylor series of the
integral of the density), and the Laplace continued fraction for the Mills ratio in the tails:

    Q(x) = 1 - Phi(x) = phi(x) / (x + 1/(x + 2/(x + 3/(x + ...))))     for x > 3,

evaluated backwards from a fixed depth so that the Python and JavaScript versions perform identical operations.

Normal quantile
---------------
Acklam's rational approximation (relative error about 1e-9), followed by one Halley step on Phi(x) - p = 0,
which brings it to full double precision.

Log-gamma and the incomplete beta function
------------------------------------------
Lanczos approximation (g = 7, nine coefficients) for log Gamma; the regularized incomplete beta I_x(a, b) by the
continued fraction of Numerical Recipes (modified Lentz), using the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) where the
fraction converges slowly. The beta quantile inverts I_x by bisection, which is slow but cannot fail.
"""
from __future__ import annotations

import math

import numpy as np

LOG_SQRT_2PI = 0.91893853320467274178  # log(sqrt(2*pi))
SQRT_2PI = 2.5066282746310002


# --------------------------------------------------------------------------------------------------------------
# logistic helpers
# --------------------------------------------------------------------------------------------------------------
def expit(x):
    """Numerically stable logistic function 1 / (1 + exp(-x)).

    For x >= 0 we evaluate 1/(1+e^{-x}); for x < 0 we use e^{x}/(1+e^{x}). Either form alone overflows for large
    |x| of one sign.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out if out.ndim else float(out)


def logit(p, eps: float = 1e-12):
    """log(p / (1 - p)) with p clipped to [eps, 1 - eps] so that certain forecasts stay finite."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    out = np.log(p) - np.log1p(-p)
    return out if out.ndim else float(out)


def log1pexp(x):
    """Softplus log(1 + e^x) without overflow: x + log1p(e^{-x}) for x > 0."""
    x = np.asarray(x, dtype=float)
    out = np.where(x > 0, x + np.log1p(np.exp(-np.abs(x))), np.log1p(np.exp(np.minimum(x, 0.0))))
    return out if out.ndim else float(out)


def logsumexp(a, axis=None):
    """log(sum(exp(a))) computed as m + log(sum(exp(a - m))) with m = max(a)."""
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    if axis is None:
        return float(s.reshape(()))
    return np.squeeze(s, axis=axis)


# --------------------------------------------------------------------------------------------------------------
# normal distribution
# --------------------------------------------------------------------------------------------------------------
def _norm_cdf_scalar(x: float) -> float:
    if x != x:  # NaN
        return float("nan")
    if x > 3.0:
        return 1.0 - _norm_upper_tail(x)
    if x < -3.0:
        return _norm_upper_tail(-x)
    # Marsaglia's Taylor series: Phi(x) = 1/2 + phi(x) * sum_k x^(2k+1) / (1*3*5*...*(2k+1))
    s = x
    t = 0.0
    b = x
    q = x * x
    i = 1.0
    while s != t:
        i += 2.0
        b *= q / i
        t = s
        s += b
    return 0.5 + s * math.exp(-0.5 * q - LOG_SQRT_2PI)


def _norm_upper_tail(x: float) -> float:
    """Q(x) = 1 - Phi(x) for x > 3 through the Laplace continued fraction of the Mills ratio."""
    if x > 38.0:
        return 0.0
    f = x
    for k in range(120, 0, -1):
        f = x + k / f
    return math.exp(-0.5 * x * x - LOG_SQRT_2PI) / f


def norm_cdf(x):
    """Standard normal CDF Phi(x), elementwise."""
    xa = np.asarray(x, dtype=float)
    out = np.vectorize(_norm_cdf_scalar, otypes=[float])(xa)
    return out if out.ndim else float(out)


def norm_pdf(x):
    x = np.asarray(x, dtype=float)
    out = np.exp(-0.5 * x * x - LOG_SQRT_2PI)
    return out if out.ndim else float(out)


def norm_logcdf(x):
    """log Phi(x); for x < -3 uses log of the continued-fraction tail so that it stays accurate far out."""
    def one(v: float) -> float:
        if v < -3.0:
            # log Q(|v|) = -v^2/2 - log sqrt(2 pi) - log(continued fraction); valid however far out v is
            f = -v
            for k in range(120, 0, -1):
                f = -v + k / f
            return -0.5 * v * v - LOG_SQRT_2PI - math.log(f)
        return math.log(_norm_cdf_scalar(v))

    xa = np.asarray(x, dtype=float)
    out = np.vectorize(one, otypes=[float])(xa)
    return out if out.ndim else float(out)


_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
      -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
      -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
      4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
_P_LOW = 0.02425


def _norm_ppf_scalar(p: float) -> float:
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        return float("nan")
    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    elif p <= 1.0 - _P_LOW:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log1p(-p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    # one Halley step on f(x) = Phi(x) - p. For p > 1/2 write it as (1 - p) - Q(x), Q = 1 - Phi, which avoids
    # subtracting two numbers that are both close to one.
    if p > 0.5:
        upper = _norm_upper_tail(x) if x > 3.0 else 1.0 - _norm_cdf_scalar(x)
        e = (1.0 - p) - upper
    else:
        e = _norm_cdf_scalar(x) - p
    u = e * SQRT_2PI * math.exp(0.5 * x * x)
    return x - u / (1.0 + 0.5 * x * u)


def norm_ppf(p):
    """Standard normal quantile Phi^{-1}(p)."""
    pa = np.asarray(p, dtype=float)
    out = np.vectorize(_norm_ppf_scalar, otypes=[float])(pa)
    return out if out.ndim else float(out)


# --------------------------------------------------------------------------------------------------------------
# gamma and beta functions
# --------------------------------------------------------------------------------------------------------------
_LANCZOS_G = 7.0
_LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7)


def lgamma(x: float) -> float:
    """log|Gamma(x)| by the Lanczos approximation (relative error ~1e-15 for x > 0)."""
    if x < 0.5:
        # reflection: Gamma(x) Gamma(1-x) = pi / sin(pi x)
        return math.log(math.pi / abs(math.sin(math.pi * x))) - lgamma(1.0 - x)
    x -= 1.0
    a = _LANCZOS[0]
    t = x + _LANCZOS_G + 0.5
    for i in range(1, 9):
        a += _LANCZOS[i] / (x + i)
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def lbeta(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _betacf(a: float, b: float, x: float, max_iter: int = 500, eps: float = 3e-16) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz, Numerical Recipes 6.4)."""
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) = P(X <= x) for X ~ Beta(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = a * math.log(x) + b * math.log1p(-x) - lbeta(a, b)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def betaincinv(a: float, b: float, p: float, tol: float = 1e-14) -> float:
    """Quantile of Beta(a, b): solve I_x(a, b) = p by bisection (about 50 steps, guaranteed to converge)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def beta_logpdf(x: float, a: float, b: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return -math.inf
    return (a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - lbeta(a, b)

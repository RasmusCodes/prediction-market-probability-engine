"""Bayesian updating with conjugate priors, plus a brute-force grid version to check them against.

Beta-binomial (the workhorse for "how often does X happen")
    Prior p ~ Beta(a, b), density proportional to p^(a-1) (1-p)^(b-1).
    Likelihood of k successes in n trials: proportional to p^k (1-p)^(n-k).
    Posterior: multiply and read off the exponents -> Beta(a + k, b + n - k). The prior acts like a + b pseudo-
    observations, a of them successes; the posterior mean (a + k)/(a + b + n) is a weighted average of the prior
    mean a/(a+b) and the sample frequency k/n with weights (a+b) and n. That weighted average IS shrinkage toward the
    base rate, and it is why a base rate can improve calibration when n is small.
    Marginal likelihood: P(k | n) = C(n, k) B(a + k, b + n - k) / B(a, b)  (beta-binomial distribution).

Empirical Bayes
    With many groups (firms, cities, ...) estimate (a, b) by maximising the product of the groups' marginal
    likelihoods, then shrink each group's frequency toward the fitted population mean.

Normal with known variance
    Prior mu ~ N(m0, v0), observation x ~ N(mu, v). Posterior precision = 1/v0 + 1/v, posterior mean =
    precision-weighted average (m0/v0 + x/v) / (1/v0 + 1/v). Precisions add; that is the Gaussian counterpart of
    log-likelihood ratios adding.

Normal-inverse-gamma (unknown mean and variance)
    mu | s2 ~ N(m, s2/k), s2 ~ InvGamma(alpha, beta). After n observations with mean xbar and sum of squares S:
    k' = k + n, m' = (k m + n xbar)/k', alpha' = alpha + n/2, beta' = beta + S/2 + k n (xbar - m)^2 / (2 k').
    The predictive distribution of a new observation is Student t with 2 alpha' degrees of freedom, location m',
    scale^2 = beta' (k' + 1) / (alpha' k') - heavier tails than a normal when little data has been seen.

Gamma-Poisson for counts: rate ~ Gamma(alpha, beta) -> Gamma(alpha + sum x, beta + n); predictive negative binomial.
Dirichlet-multinomial for several exclusive outcomes: Dirichlet(alpha) -> Dirichlet(alpha + counts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .special import betainc, betaincinv, lbeta, lgamma, logsumexp

__all__ = [
    "BetaBinomial", "beta_from_mean_strength", "beta_binomial_logpmf", "empirical_bayes_beta", "NormalKnownVar",
    "NormalInverseGamma", "GammaPoisson", "DirichletMultinomial", "grid_posterior",
]


def beta_binomial_logpmf(k, n, a, b):
    """log P(k | n, a, b) for the beta-binomial distribution."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    lg = np.vectorize(lgamma)
    lb = np.vectorize(lbeta)
    log_choose = lg(n + 1) - lg(k + 1) - lg(n - k + 1)
    return log_choose + lb(a + k, b + n - k) - lbeta(a, b)


def beta_from_mean_strength(mean: float, strength: float) -> tuple[float, float]:
    """Beta prior worth ``strength`` pseudo-observations centred on ``mean``: a = mean*s, b = (1-mean)*s."""
    return mean * strength, (1.0 - mean) * strength


@dataclass
class BetaBinomial:
    a: float = 1.0
    b: float = 1.0
    history: list = field(default_factory=list)

    def update(self, k: float, n: float, label: str | None = None) -> "BetaBinomial":
        """Observe k successes in n trials; returns self (posterior), keeping the path for plots."""
        self.history.append({"label": label, "k": k, "n": n, "a_before": self.a, "b_before": self.b})
        self.a += k
        self.b += n - k
        return self

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def var(self) -> float:
        s = self.a + self.b
        return self.a * self.b / (s * s * (s + 1.0))

    @property
    def mode(self) -> float:
        if self.a > 1 and self.b > 1:
            return (self.a - 1) / (self.a + self.b - 2)
        return float("nan")

    def cdf(self, x: float) -> float:
        return betainc(self.a, self.b, x)

    def interval(self, level: float = 0.9) -> tuple[float, float]:
        """Equal-tailed credible interval."""
        t = (1.0 - level) / 2.0
        return betaincinv(self.a, self.b, t), betaincinv(self.a, self.b, 1.0 - t)

    def prob_above(self, x: float) -> float:
        """Posterior probability that the true rate exceeds x."""
        return 1.0 - betainc(self.a, self.b, x)

    def predictive_logpmf(self, k: int, m: int) -> float:
        """log P(k successes in the next m trials) - beta-binomial predictive."""
        return float(beta_binomial_logpmf(k, m, self.a, self.b))

    def log_marginal(self, k: float, n: float) -> float:
        """log evidence of data (k, n) under the CURRENT prior (before updating)."""
        return float(beta_binomial_logpmf(k, n, self.a, self.b))

    def pdf_grid(self, n: int = 201) -> tuple[np.ndarray, np.ndarray]:
        x = np.linspace(0.0005, 0.9995, n)
        lp = (self.a - 1) * np.log(x) + (self.b - 1) * np.log1p(-x) - lbeta(self.a, self.b)
        return x, np.exp(lp)


def empirical_bayes_beta(k, n, init: tuple[float, float] | None = None) -> dict:
    """Fit a population Beta(a, b) to many groups by maximum marginal likelihood.

    Parameterised as mean mu = a/(a+b) (logit scale) and strength s = a + b (log scale) for an unconstrained
    optimisation. Returns a, b and every group's shrunken posterior mean (a + k)/(a + b + n).
    """
    from scipy.optimize import minimize  # generic optimiser; the likelihood itself is ours

    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    ok = n > 0
    k, n = k[ok], n[ok]
    freq = k / n
    if init is None:
        m = float(np.clip(np.average(freq, weights=n), 1e-3, 1 - 1e-3))
        v = float(np.average((freq - m) ** 2, weights=n))
        nbar = float(n.mean())
        # method of moments: Var(freq) ~ m(1-m)/nbar + m(1-m)/(s+1) * (1 - 1/nbar)
        between = max(v - m * (1 - m) / nbar, 1e-6)
        s0 = float(np.clip(m * (1 - m) / between - 1.0, 0.5, 1e4))
    else:
        m = init[0] / (init[0] + init[1])
        s0 = init[0] + init[1]

    def nll(theta):
        mu = 1.0 / (1.0 + math.exp(-theta[0]))
        s = math.exp(theta[1])
        a, b = mu * s, (1 - mu) * s
        return -float(np.sum(beta_binomial_logpmf(k, n, a, b)))

    res = minimize(nll, x0=np.array([math.log(m / (1 - m)), math.log(s0)]), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    mu = 1.0 / (1.0 + math.exp(-res.x[0]))
    s = math.exp(res.x[1])
    a, b = mu * s, (1 - mu) * s
    return {"a": a, "b": b, "mean": mu, "strength": s, "loglik": -float(res.fun), "converged": bool(res.success),
            "shrunk": (a + k) / (a + b + n), "raw": freq}


@dataclass
class NormalKnownVar:
    """Unknown mean, known observation variance."""
    mean: float
    var: float

    def update(self, x: float, obs_var: float) -> "NormalKnownVar":
        prec = 1.0 / self.var + 1.0 / obs_var
        self.mean = (self.mean / self.var + x / obs_var) / prec
        self.var = 1.0 / prec
        return self


@dataclass
class NormalInverseGamma:
    m: float = 0.0
    k: float = 1e-6
    alpha: float = 1.0
    beta: float = 1.0

    def update(self, xs) -> "NormalInverseGamma":
        xs = np.asarray(xs, dtype=float)
        n = xs.size
        if n == 0:
            return self
        xbar = float(xs.mean())
        S = float(np.sum((xs - xbar) ** 2))
        k_new = self.k + n
        m_new = (self.k * self.m + n * xbar) / k_new
        self.beta = self.beta + 0.5 * S + self.k * n * (xbar - self.m) ** 2 / (2.0 * k_new)
        self.alpha = self.alpha + 0.5 * n
        self.m, self.k = m_new, k_new
        return self

    def predictive(self) -> dict:
        """Student-t predictive: degrees of freedom, location, scale."""
        df = 2.0 * self.alpha
        scale = math.sqrt(self.beta * (self.k + 1.0) / (self.alpha * self.k))
        return {"df": df, "loc": self.m, "scale": scale}

    def predictive_cdf(self, x: float) -> float:
        from .stats import t_sf
        p = self.predictive()
        t = (x - p["loc"]) / p["scale"]
        return 1.0 - t_sf(t, p["df"])


@dataclass
class GammaPoisson:
    alpha: float = 1.0
    beta: float = 1.0  # rate parameter

    def update(self, counts) -> "GammaPoisson":
        counts = np.atleast_1d(np.asarray(counts, dtype=float))
        self.alpha += counts.sum()
        self.beta += counts.size
        return self

    @property
    def mean(self) -> float:
        return self.alpha / self.beta

    def predictive_pmf(self, x: int) -> float:
        """Negative binomial: P(X = x) = C(x + alpha - 1, x) (beta/(beta+1))^alpha (1/(beta+1))^x."""
        a, b = self.alpha, self.beta
        logp = (lgamma(x + a) - lgamma(a) - lgamma(x + 1) + a * math.log(b / (b + 1)) - x * math.log(b + 1))
        return math.exp(logp)

    def predictive_prob_at_least(self, x: int) -> float:
        return 1.0 - sum(self.predictive_pmf(i) for i in range(x))


@dataclass
class DirichletMultinomial:
    alpha: np.ndarray

    def __post_init__(self):
        self.alpha = np.asarray(self.alpha, dtype=float)

    def update(self, counts) -> "DirichletMultinomial":
        self.alpha = self.alpha + np.asarray(counts, dtype=float)
        return self

    @property
    def mean(self) -> np.ndarray:
        return self.alpha / self.alpha.sum()


def grid_posterior(log_prior, log_lik, grid) -> dict:
    """Numerical Bayes on a grid: posterior proportional to prior x likelihood, normalised by log-sum-exp.

    Works for any one-parameter model; used in the tests to confirm the conjugate formulas and in the browser
    visualiser to draw prior, likelihood and posterior on the same axis.
    """
    grid = np.asarray(grid, dtype=float)
    lp = np.asarray(log_prior(grid), dtype=float)
    ll = np.asarray(log_lik(grid), dtype=float)
    dx = np.gradient(grid)
    post = lp + ll
    log_z = logsumexp(post + np.log(dx))
    density = np.exp(post - log_z)
    prior_d = np.exp(lp - logsumexp(lp + np.log(dx)))
    lik_d = np.exp(ll - logsumexp(ll + np.log(dx)))
    mean = float(np.sum(grid * density * dx))
    return {"grid": grid, "posterior": density, "prior": prior_d, "likelihood": lik_d, "mean": mean,
            "log_evidence": float(log_z)}

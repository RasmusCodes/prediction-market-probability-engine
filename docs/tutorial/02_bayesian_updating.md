# 2. Bayesian updating with conjugate priors

## Intuition

"How often does this firm beat its consensus?" After three quarters with three beats, the raw frequency says 100%.
Nobody believes that. Bayesian updating makes the doubt explicit: start from a *prior* (what firms in general do),
let the data move you, and let the amount of movement depend on how much data there is. Conjugate priors make
this a matter of adding counts.

## Derivation

### Beta-binomial

Prior: the unknown rate $\theta$ has density $\pi(\theta) \propto \theta^{a-1}(1-\theta)^{b-1}$, i.e.
$\theta \sim \text{Beta}(a, b)$. Likelihood of $k$ successes in $n$ trials:
$P(k \mid \theta) = \binom{n}{k}\theta^{k}(1-\theta)^{n-k}$. Posterior, by Bayes' theorem:

$$\pi(\theta \mid k) \propto \theta^{k}(1-\theta)^{n-k}\cdot\theta^{a-1}(1-\theta)^{b-1}
= \theta^{a+k-1}(1-\theta)^{b+n-k-1},$$

which is again a beta density: $\theta \mid k \sim \text{Beta}(a+k,\; b+n-k)$. The prior behaves like $a+b$
earlier observations, $a$ of them successes.

**Posterior mean as shrinkage.**

$$E[\theta \mid k] = \frac{a + k}{a + b + n}
= \underbrace{\frac{a+b}{a+b+n}}_{w}\cdot\frac{a}{a+b} + (1-w)\cdot\frac{k}{n}.$$

The estimate is a weighted average of the prior mean (the base rate) and the sample frequency, with weight
$w = (a+b)/(a+b+n)$ on the base rate. With $n = 3$ and a prior worth $a + b = 10$ observations, the base rate
still carries 77% of the weight.

**Predictive distribution.** The probability of the next success is the posterior mean. For $k'$ successes in $m$
future trials, integrate over $\theta$:

$$P(k' \mid k) = \binom{m}{k'}\frac{B(a+k+k',\, b+n-k+m-k')}{B(a+k,\, b+n-k)},$$

the beta-binomial distribution ($B$ is the beta function). The same formula with the prior parameters gives the
*marginal likelihood* $P(k \mid a, b)$ of the data, used for empirical Bayes below.

**Credible interval.** The 90% equal-tailed interval is $[F^{-1}(0.05), F^{-1}(0.95)]$ of the posterior beta, where
$F$ is the regularised incomplete beta function $I_x(a, b)$.

### Empirical Bayes: learning the prior from many groups

With many firms, estimate $(a, b)$ by maximising the product of the firms' marginal likelihoods:

$$\hat a, \hat b = \arg\max_{a,b}\sum_g \log\binom{n_g}{k_g} + \log B(a + k_g, b + n_g - k_g) - \log B(a, b).$$

We optimise over $\mu = a/(a+b)$ on the logit scale and $s = a + b$ on the log scale (both unconstrained), starting
from a method-of-moments guess: between-group variance $\approx \mu(1-\mu)/(s+1)$ after removing the binomial noise
$\mu(1-\mu)/\bar n$. Each firm's estimate is then shrunk toward the population: $(\hat a + k_g)/(\hat a + \hat b + n_g)$.

### Normal mean with known variance

Prior $\mu \sim N(m_0, v_0)$, one observation $x \sim N(\mu, v)$. Completing the square in the exponent gives a
normal posterior with **precisions adding**: $1/v_1 = 1/v_0 + 1/v$ and
$m_1 = v_1\,(m_0/v_0 + x/v)$ - a precision-weighted average. This is the Gaussian twin of log-likelihood ratios
adding, and the reason forecasts with independent errors are combined with inverse-variance weights.

### Unknown mean and variance (normal-inverse-gamma)

With $\mu \mid \sigma^2 \sim N(m, \sigma^2/k)$ and $\sigma^2 \sim \text{InvGamma}(\alpha, \beta)$, after $n$
observations with mean $\bar x$ and sum of squares $S$:

$$k' = k + n,\quad m' = \frac{k m + n\bar x}{k'},\quad \alpha' = \alpha + \tfrac{n}{2},\quad
\beta' = \beta + \tfrac{S}{2} + \frac{k n(\bar x - m)^2}{2k'}.$$

The predictive distribution of a new observation is Student $t$ with $2\alpha'$ degrees of freedom, location $m'$
and scale $\sqrt{\beta'(k'+1)/(\alpha' k')}$ - fatter-tailed than a normal while the variance is uncertain.

### Counts and categories

Gamma-Poisson: rate $\lambda \sim \text{Gamma}(\alpha, \beta)$, counts $x_i \sim \text{Poisson}(\lambda)$, posterior
$\text{Gamma}(\alpha + \sum x_i, \beta + n)$, predictive negative binomial. Dirichlet-multinomial: add the counts of
each category to its Dirichlet parameter (useful for cut / hold / hike style outcomes).

## Implementation

`src/pmpe/core/bayes.py`: `BetaBinomial` (update, mean, interval, prob_above, predictive_logpmf, log_marginal,
history for plotting), `empirical_bayes_beta`, `NormalKnownVar`, `NormalInverseGamma`, `GammaPoisson`,
`DirichletMultinomial`, `grid_posterior` (brute-force numerical Bayes used to check the conjugate formulas).
Special functions are our own (`core/special.py`): log-gamma by the Lanczos approximation, the regularised
incomplete beta by its continued fraction (modified Lentz algorithm), its inverse by bisection.

## Checks against libraries

`tests/test_bayes.py`: posterior mean against a 20,001-point grid posterior; credible interval, tail probability
and predictive pmf against `scipy.stats.beta` and `scipy.stats.betabinom`; Student $t$ predictive against
`scipy.stats.t`; negative-binomial predictive against `scipy.stats.nbinom`. `tests/test_special.py` checks
log-gamma and the incomplete beta against `math.lgamma` and `scipy.special` to $10^{-12}$.

## Synthetic example with a known answer

3,000 groups with true rates drawn from Beta(6, 3) and 5-40 trials each. Empirical Bayes recovers the population
mean $0.667$ within $0.01$ and the strength $a + b = 9$ within 15%, and the shrunk estimates have lower mean squared
error against the true rates than the raw frequencies (`test_empirical_bayes_recovers_population_prior`).
Study S2 (`results/synthetic/s2_regret.csv`) maps where shrinkage helps: with 2 observations per group the raw
frequency's excess log loss is 0.64 nats against 0.054 for empirical Bayes; with 100 observations they converge
(0.0051 vs 0.0043). The pooled base rate alone beats the raw frequency only while groups have five observations or
fewer.

## On real data

Study E updates each firm's beat rate from its last twelve announcements with a population prior refitted every
January. On the 2012-2026 test set the shrunk firm history beats the raw firm frequency (E-H3: log-loss difference
-0.0012, Holm p 0.044) - small, because the calibration map already shrinks the raw frequencies somewhat.

## Assumptions, limitations, numerical stability

* Conjugacy is a modelling choice: a beta prior is convenient, not true. With enough data the prior washes out; with
  little data, check sensitivity to it.
* Empirical Bayes uses the data twice (to set the prior and to update it). With many groups this is harmless; with
  few it understates uncertainty.
* Beta and gamma functions overflow quickly; everything is computed as log-gamma differences and exponentiated at
  the end. The continued fraction for $I_x(a,b)$ converges fast only for $x < (a+1)/(a+b+2)$; otherwise the code
  uses the symmetry $I_x(a,b) = 1 - I_{1-x}(b,a)$.

![Prior, likelihood and posterior after three beats in three quarters](figures/beta_update.svg)

## In the terminal

*Bayesian updating* tab, upper panel: set the prior mean and strength and the observed successes and trials; the
chart overlays prior, likelihood and posterior and prints the weighted-average formula with your numbers.

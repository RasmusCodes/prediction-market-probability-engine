# 10. Monte Carlo simulation

## Intuition

Some probabilities have no formula: the chance that three correlated macro releases all beat consensus, the
distribution of a book of positions across dependent markets. Monte Carlo replaces the integral with an average over
random draws, and the central limit theorem says how accurate the average is.

## Derivation

**Plain Monte Carlo.** To estimate $\theta = E f(X)$ draw $X_1..X_n$ and average:
$\hat\theta = \frac1n\sum_i f(X_i)$. By the law of large numbers $\hat\theta \to \theta$; by the central limit
theorem $\hat\theta \approx N(\theta, \operatorname{Var}f(X)/n)$, so the standard error is
$\operatorname{sd}(f)/\sqrt n$. For a probability ($f$ an indicator) $\text{SE} = \sqrt{p(1-p)/n}$. Ten times the
accuracy costs a hundred times the draws.

**Antithetic variates.** Use pairs $(Z, -Z)$. The variance of the pair average is
$\tfrac12[\operatorname{Var}f + \operatorname{Cov}(f(Z), f(-Z))]$; if $f$ is monotone the covariance is negative and
the variance falls.

**Control variates.** If $C$ has a known mean $\mu_C$, estimate $\theta$ by $\bar f - \beta(\bar C - \mu_C)$.
Its variance $\operatorname{Var}f - 2\beta\operatorname{Cov}(f,C) + \beta^2\operatorname{Var}C$ is minimised at
$\beta^* = \operatorname{Cov}(f,C)/\operatorname{Var}C$, where it equals $(1 - \rho_{fC}^2)\operatorname{Var}f$.

**Importance sampling.** For rare events draw from a proposal $g$ that puts mass where the event happens and
reweight: $E_p f(X) = E_g[f(X)\,p(X)/g(X)]$, unbiased whenever $g > 0$ wherever $pf \ne 0$. The self-normalised
version divides by the sum of the weights (useful when $p$ is known only up to a constant). The effective sample size
$(\sum w)^2/\sum w^2$ measures how well the weighted sample represents $p$ as a whole; for a single tail probability
the better gauge is the estimator's relative standard error.

**Correlated events by Gaussian copula.** To simulate events with marginal probabilities $p_j$ and dependence, draw
$Z \sim N(0, R)$ (via the Cholesky factor $R = LL^\top$, $Z = L\varepsilon$) and set
$\text{event}_j = \mathbb 1\{Z_j < \Phi^{-1}(p_j)\}$. Each event keeps its probability exactly; $R$ controls how they
move together. The probability that all happen is an orthant probability of the multivariate normal.

## Implementation

`src/pmpe/core/montecarlo.py`: `mc_probability`, `running_estimate` (the convergence path with a $\pm2$ SE band),
`antithetic_normal_mean`, `control_variate`, `importance_sampling`, `cholesky_psd`, `correlated_binaries`,
`joint_event_probabilities`, `portfolio_pnl_distribution` (P&L of a book of binary contracts with correlated
outcomes: mean, quantiles, VaR, expected shortfall), and `normal_orthant_check` for validation. The normal quantile
$\Phi^{-1}$ is our own (Acklam's approximation plus one Halley step, chapter 1's `special.py`).

## Checks against libraries

`tests/test_montecarlo_sizing.py`: copula marginals within 0.004 of the targets; P(all three events) within four
standard errors of SciPy's `multivariate_normal.cdf` (Genz's algorithm); antithetic and control-variate standard
errors below plain Monte Carlo's; the importance-sampling tail estimate within 3% of $1 - \Phi(4)$.

## Synthetic examples with known answers (numbers from the code)

* $E[e^{Z/2}] = e^{1/8} = 1.13315$: 40,000 plain draws give SE 0.0030; 20,000 antithetic pairs give SE 0.0014; with
  $Z$ itself as the control variate the variance falls by 87.5%.
* $P(Z > 4) = 3.17\times10^{-5}$: 50,000 plain draws see one or two hits; 50,000 draws from $N(4, 1)$ reweighted
  estimate $3.12\times10^{-5}$.
* Three events with probabilities 0.30, 0.60, 0.45 and copula correlations 0.5, 0.2, 0.4: P(all three) = 0.1453
  (SE 0.0006) by simulation, 0.1454 by Genz's algorithm, against 0.081 if they were independent - positive dependence
  almost doubles the joint probability, which is why a book of "independent-looking" positions on related releases
  carries more risk than it seems.

## Assumptions, limitations, numerical stability

* Monte Carlo error is statistical and must be reported (the code returns standard errors and intervals).
* Results depend on the pseudo-random generator only through their sampling error; studies fix seeds for
  reproducibility. The browser uses a different generator (mulberry32), so its simulations agree with the Python
  ones statistically, not digit for digit; the deterministic functions agree exactly (chapter 12).
* A Gaussian copula has no tail dependence: joint extremes are rarer than in many real crises. Treat its tail
  numbers as optimistic.

![Running Monte Carlo estimate with its two-standard-error band](figures/mc_convergence.svg)

## In the terminal

*Scenario simulator* tab: set probabilities, a correlation and positions; the histogram of P&L, P(all), P(none), the
5% quantile and expected shortfall come from a seeded simulation run in your browser.

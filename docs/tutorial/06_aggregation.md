# 6. Combining forecasts

## Intuition

You have several probabilities for the same event: a base rate, an analyst survey, a nowcast, a market price. How
should they be combined? Averaging feels safe but throws information away when the sources know different things;
multiplying likelihood ratios (Bayes) uses all the information but assumes the sources' evidence is independent.
Which one wins depends on how much the sources overlap and how much data you have to learn the overlap - the
subject of the three real-data studies and simulation S1.

## Derivation

Write $\pi$ for the base rate used as the common prior and $\ell_j = \operatorname{logit}p_j - \operatorname{logit}\pi$
for source $j$'s log-likelihood ratio relative to it.

**Linear pool** $p = \sum_j w_j p_j$ ($w_j \ge 0$, $\sum w_j = 1$). If each source is calibrated, so is the pool *on
average*, but it is under-confident whenever the sources hold different information: two independent sources that
each say 80% justify more than 80%, and the average says exactly 80%. It is also the only pool that keeps
"marginalisation" consistent, which is why it is the default in expert elicitation.

**Logarithmic pool** $p \propto \prod_j p_j^{w_j}$, i.e. $\operatorname{logit} p = \sum_j w_j\operatorname{logit}p_j$
for weights summing to one (geometric mean of odds). It is *externally Bayesian*: updating each source on shared
evidence and then pooling gives the same result as pooling then updating.

**Extremizing.** $\operatorname{logit}p = d\sum_j w_j\operatorname{logit}p_j$ with $d > 1$ (Satopaa et al. 2014;
Baron et al. 2014) corrects the under-confidence of averaging when information is only partly shared. With prior
$1/2$ and $k$ equally informative sources with LLR correlation $\rho$, the exact answer (chapter 7) is the average
log-odds times $d = k/(1 + (k-1)\rho)$; the test `test_extremizing_learns_the_known_exponent` recovers $d = 2.5$
for $k = 4, \rho = 0.2$. With an unbalanced prior one exponent cannot fix the prior and the evidence at once, and the
fitted $d$ lands in between.

**Naive Bayes.** If the sources' evidence is conditionally independent given the outcome, Bayes' theorem in log-odds
form (chapter 1) gives

$$\operatorname{logit}p = \operatorname{logit}\pi + \sum_j \ell_j.$$

Each source contributes its full weight of evidence. This is exact under independence and over-confident otherwise.

**Stacking.** Learn the combination: logistic regression of the outcome on the $\ell_j$,
$\operatorname{logit}P(Y=1) = \operatorname{logit}\pi + \beta_0 + \sum_j\beta_j\ell_j$, with a ridge penalty. It can
discount correlated sources and correct miscalibrated ones, but its $k+1$ parameters need data; with few events it
overfits.

**Bayesian model averaging.** Treat each source as a rival model; weight it by its training likelihood,
$w_j \propto \exp(\text{loglik}_j)$, and mix the probabilities linearly. With many observations the weights
concentrate on the single best source, so BMA behaves like "pick the best" - it is a model-selection device, not a
combination of complementary information.

**Optimal linear weights.** Minimise training log loss over the simplex. The code uses exponentiated-gradient
(mirror) descent, $w \leftarrow w\odot e^{-\eta\nabla}/\text{normaliser}$, which stays on the simplex without
projections.

### The forecast combination puzzle

Learned weights should beat equal weights, yet out of sample they often do not: the estimation error in the weights
costs more than the weights gain (Smith and Wallis 2009). Simulation S1 shows the trade-off directly: with 50
training cases stacking's excess log loss is 0.053 nats, with 5,000 it is 0.0006; dependence-adjusted Bayes, which
estimates only a covariance matrix, is close to exact from 200 cases on (excess 0.003).

## Implementation

`src/pmpe/core/aggregation.py`: closed forms `linear_pool`, `log_pool`, `extremize`, `naive_bayes_pool`, `llrs`;
fit/predict classes with one interface - `BaseRate`, `BestSingle`, `LinearPool`, `MedianPool`, `LogPool`,
`ExtremizedLogPool` (golden-section search for $d$), `NaiveBayes`, `DependenceAdjustedBayes`, `LDAPool`,
`StackingPool`, `BMAPool`, `OptimalLinearPool`. `src/pmpe/research/common.py` holds the out-of-fold machinery that
fits learned aggregators only on source probabilities that were themselves produced out of sample.

## Checks against libraries

`tests/test_aggregation.py`: stacking coefficients against `sklearn.linear_model.LogisticRegression`; optimal
linear weights against `scipy.optimize.minimize(method="SLSQP")`; naive Bayes equal to the exact posterior for
independent Gaussian sources; extremizing recovering the known exponent.

## What the studies found

| Setting | Winner | Why |
|---|---|---|
| Recessions, 1990-2024: 4 correlated sources, 14 events out of sample | the SPF survey alone (log loss 0.239), then simple pools (0.25-0.27); naive Bayes worst (0.497) | few events: learned weights are noisy; the sources share information, so adding their LLRs double-counts |
| Earnings beats, 2012-2026: 4 sources, 41,814 announcements | stacking (0.5583) and dependence-adjusted Bayes (0.5589); linear pool 0.5818 | plenty of data; sources carry largely different information, so averaging dilutes them |
| Simulation S1 (known truth) | dependence-adjusted Bayes in 58 of 96 settings; naive Bayes in all 24 settings with independent sources; log pool in 12 settings where equally strong sources are highly correlated ($\rho = 0.9$ with up to 1,000 training cases, or $\rho = 0.6$ with 50) | at $\rho = 0.9$ the exact weight per source, $1/(1 + (k-1)\rho)$, is close to plain averaging, and the log pool has no weights to estimate |

## Assumptions, limitations

* Every method here combines probabilities for the *same* event. Sources that forecast related but different events
  (a 12-month recession probability versus next quarter's) must first be mapped to the target event - the source
  calibration maps of the studies do that on training data.
* Averaging and Bayesian pooling answer different questions: averaging describes disagreement among experts who saw
  the same evidence, Bayesian pooling accumulates evidence. Which one fits depends on how the sources were formed.

## In the terminal

*Evidence tree* tab: enter evidence, group what is related, and compare the naive and dependence-adjusted posteriors.
*Event explorer*: the recession sources and every aggregator quarter by quarter.

# 3. Proper scoring rules

## Intuition

A probability forecast can't be "right" or "wrong" on a single event: 70% rain and no rain is not a mistake. It can
be judged over many events by a *scoring rule*, a penalty that depends on the forecast and the outcome. The rule
must not reward lying: if you believe 70%, reporting 70% should give the best expected score. Rules with that
property are called **proper**. Ranking forecasters with an improper rule rewards exaggeration.

## Derivation

Let $S(p, y)$ be a loss (lower is better). If your belief is $q$, the expected loss of reporting $p$ is

$$\bar S(p; q) = q\,S(p, 1) + (1 - q)\,S(p, 0).$$

$S$ is **proper** if $\bar S(q; q) \le \bar S(p; q)$ for all $p$, and **strictly proper** if $q$ is the unique
minimiser.

**Brier (quadratic) loss** $S(p, y) = (p - y)^2$:

$$\bar S(p; q) = q(1-p)^2 + (1-q)p^2,\qquad \frac{d\bar S}{dp} = -2q(1-p) + 2(1-q)p = 2(p - q) = 0
\;\Rightarrow\; p = q,$$

and the second derivative is $2 > 0$: strictly proper.

**Log loss** $S(p, y) = -[y \log p + (1-y)\log(1-p)]$:

$$\bar S(p; q) = -q\log p - (1-q)\log(1-p) = \underbrace{H(q)}_{\text{entropy}} + \underbrace{\mathrm{KL}(q\,\|\,p)}_{\ge 0}.$$

Gibbs' inequality says $\mathrm{KL}(q\|p) \ge 0$ with equality only at $p = q$: strictly proper. The minimum,
$H(q)$, is the irreducible uncertainty of the event. The log score is the only proper rule whose penalty depends
only on the probability assigned to what happened (locality); that is what ties it to information theory
(chapter 5) and to Kelly betting (chapter 11).

**Absolute loss** $S(p, y) = |p - y|$ is **not** proper: $\bar S(p; q) = q(1-p) + (1-q)p = q + p(1 - 2q)$ is
linear in $p$, so the minimum is at $p = 1$ whenever $q > 1/2$. It rewards rounding every forecast to 0 or 1.

**Spherical score** (a reward) $p_y / \sqrt{p^2 + (1-p)^2}$ is also strictly proper.

### Murphy decomposition of the Brier score

Group forecasts into bins $k$ with $n_k$ cases, mean forecast $\bar f_k$ and observed frequency $\bar o_k$; let
$\bar o$ be the overall frequency. Inside bin $k$ write
$f_i - y_i = (f_i - \bar f_k) + (\bar f_k - \bar o_k) + (\bar o_k - y_i)$, square and sum. The cross terms
$2(\bar f_k - \bar o_k)\sum_i (f_i - \bar f_k)$ and $2(\bar f_k - \bar o_k)\sum_i(\bar o_k - y_i)$ vanish, leaving

$$\sum_{i \in k}(f_i - y_i)^2 = \sum_{i\in k}(f_i - \bar f_k)^2 + n_k(\bar f_k - \bar o_k)^2
+ n_k\bar o_k(1 - \bar o_k) - 2\sum_{i\in k}(f_i - \bar f_k)(y_i - \bar o_k).$$

Summing over bins and using the variance decomposition $\bar o(1-\bar o) = \frac1N\sum_k n_k \bar o_k(1-\bar o_k)
+ \frac1N\sum_k n_k(\bar o_k - \bar o)^2$:

$$\text{Brier} = \underbrace{\tfrac1N\textstyle\sum_k n_k(\bar f_k - \bar o_k)^2}_{\text{reliability}}
- \underbrace{\tfrac1N\textstyle\sum_k n_k(\bar o_k - \bar o)^2}_{\text{resolution}}
+ \underbrace{\bar o(1-\bar o)}_{\text{uncertainty}} + \text{WBV} - \text{WBC}.$$

Reliability measures calibration (small is good), resolution measures how well the forecasts separate events from
non-events (large is good), uncertainty is a property of the outcomes alone. The within-bin variance and covariance
terms vanish when each bin holds a single forecast value; including them makes the identity exact for any binning
(Stephenson, Coelho and Jolliffe 2008).

### Ladders, distributions and skill

A Kalshi strike ladder ("CPI above 0.0%, 0.1%, ...") is a distribution in disguise. The **ranked probability score**
of a distribution over ordered bins, $\sum_m (F_m - O_m)^2$ with $F$ and $O$ cumulative, equals the sum of the Brier
losses of the "above $K_m$" contracts - so a coherent ladder can be scored as one forecast. For continuous outcomes
the **CRPS** $\int (F(z) - \mathbb 1\{z \ge x\})^2 dz$ has the closed form
$\sigma[z(2\Phi(z) - 1) + 2\varphi(z) - 1/\sqrt\pi]$ for a normal forecast ($z = (x-\mu)/\sigma$), and for a sample
$X_1..X_m$ equals $E|X - x| - \tfrac12 E|X - X'|$, computed in $O(m\log m)$ from sorted samples using
$\sum_{i,j}|X_i - X_j| = 2\sum_i (2i - m - 1)X_{(i)}$.

A **skill score** compares with a reference: $1 - S/S_{\text{ref}}$ (0 = no better than the reference, e.g. the
base rate).

### Comparing two forecasters

On the same outcomes, the loss difference $d_t = S(p^A_t, y_t) - S(p^B_t, y_t)$ has mean zero if neither is better.
The Diebold-Mariano statistic $\bar d / \sqrt{\widehat{\mathrm{LRV}}(d)/n}$ uses a long-run (Newey-West) variance
because $d_t$ can be autocorrelated; the Harvey-Leybourne-Newbold correction adjusts it for small samples. When many
outcomes share a shock (all firms reporting in one quarter, all strikes of one CPI release), losses are averaged
within the shared unit first, or a cluster bootstrap is used.

## Implementation

`src/pmpe/core/scoring.py`: `brier`, `log_loss` (natural log or bits), `spherical_score`, `absolute_loss`,
`rps`, `crps_gaussian`, `crps_ensemble`, `murphy_decomposition` (exact five-term identity, reports its own
numerical error), `skill_score`, `expected_score` and `optimal_report` (properness, numerically).
`src/pmpe/core/stats.py`: `diebold_mariano`, `newey_west_lrv`, bootstrap helpers.

## Checks against libraries

`tests/test_scoring.py`: Brier and log loss against `sklearn.metrics.brier_score_loss` and `log_loss`; the Murphy
identity holds to $10^{-12}$ for every binning; the optimal report equals $q$ for Brier, log and spherical rules and is
0 or 1 for the absolute rule; the normal CRPS against numerical integration with `scipy.integrate.quad`; the
ensemble CRPS against the brute-force double sum; RPS of a ladder against the sum of its Brier losses.

## Assumptions, limitations, numerical stability

* Log loss is infinite for a confident miss ($p = 0$ for an event that happens). Forecasts are clipped at
  $10^{-12}$ for scoring; a forecaster who reports 0 or 1 should be penalised heavily, and is.
* Binned reliability depends on the bins; report the Murphy decomposition with its bin count, and prefer the
  calibration slope (chapter 4) for small samples.
* Scores are averages over events: with 14 recessions (study R) differences of 0.03 nats are noise. The tests and
  bootstrap intervals in the results files say how much is.

![Expected loss against the reported probability for a belief of 0.7](figures/properness.svg)

![Murphy decomposition of the recession forecasts](figures/murphy_recession.svg)

## In the terminal

*Calibration* tab: reliability diagrams and Murphy bars for every study; the *Math* tab plots the expected loss of
each rule against the reported probability for a belief you choose.

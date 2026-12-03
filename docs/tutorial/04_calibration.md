# 4. Calibration

## Intuition

A forecaster is *calibrated* if, among all the times they said 30%, the event happened about 30% of the time. It is
the property that makes a probability usable as a price or a betting stake. Calibration is not accuracy: always
forecasting the base rate is perfectly calibrated and useless. The Murphy decomposition (chapter 3) keeps the two
apart: reliability is calibration, resolution is usefulness.

## Derivation and methods

### Reliability tables, with honest error bars

Bin the forecasts; for each bin compare the mean forecast $\bar f_k$ with the observed frequency $\bar o_k$. Two kinds
of error bar matter:

* **Wilson interval** for $\bar o_k$ (a binomial proportion with $n_k$ cases):
  $\frac{\hat p + z^2/2n \pm z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n}$. Better than $\hat p \pm z\sqrt{\hat
  p(1-\hat p)/n}$ near 0 and 1 and for small bins.
* **Consistency bands** (Brocker and Smith 2007): simulate outcomes $y^* \sim \text{Bernoulli}(f_i)$ from the
  forecasts themselves, many times, and record each bin's frequency. The band shows how far a *perfectly
  calibrated* forecaster's points would stray by chance with these exact forecasts.

### Summary tests

**Spiegelhalter's Z.** Under calibration $E[y_i] = p_i$, so $\sum (y_i - p_i)(1 - 2p_i)$ has mean zero and variance
$\sum (1-2p_i)^2 p_i(1-p_i)$; their ratio is approximately standard normal. The weight $(1 - 2p_i)$ makes the
statistic equal to the Brier score's deviation from its expectation under calibration.

**Hosmer-Lemeshow** groups forecasts into deciles of risk and compares observed with expected counts,
$C = \sum_g (O_g - E_g)^2 / [E_g(1 - E_g/n_g)]$, roughly $\chi^2_{G-2}$. Sensitive to the grouping.

**Calibration slope and intercept** (Cox 1958): fit $\operatorname{logit} P(Y=1) = a + b\operatorname{logit} p$ by
logistic regression. A calibrated forecaster has $a = 0, b = 1$. A slope below 1 means the forecasts are too
extreme (over-confident); above 1, too timid. The fitted line is itself a recalibration map.

### Recalibration maps (fitted on training data only)

* **Platt / logistic recalibration**: the $(a, b)$ above.
* **Beta calibration** (Kull, Silva Filho and Flach 2017): $\operatorname{logit} q = c + a\ln p - b\ln(1-p)$, which
  contains Platt as $a = b$ and can bend the two tails differently.
* **Isotonic regression**: the best non-decreasing step function in squared error. The **pool-adjacent-violators
  algorithm** scans the forecasts in increasing order, keeps a stack of blocks with their mean outcome, and whenever
  the last block's mean is below the previous block's, merges the two into their weighted mean. Each merge removes a
  violation and cannot create one to its left, so one pass suffices; the result is the least-squares fit subject to
  monotonicity.

### Logistic regression by IRLS (used by Platt, stacking, the source maps and the tests)

For $P(y=1\mid x) = \sigma(x^\top\beta)$ the log-likelihood is $\ell(\beta) = \sum_i y_i x_i^\top\beta -
\log(1 + e^{x_i^\top\beta})$ with gradient $X^\top(y - p)$ and Hessian $-X^\top W X$, $W = \text{diag}(p_i(1-p_i))$.
Newton's step $\beta \leftarrow \beta + (X^\top W X)^{-1}X^\top(y - p)$ is a weighted least-squares fit to the
working response $z = X\beta + W^{-1}(y - p)$ - iteratively reweighted least squares. A ridge penalty
$\tfrac\lambda2\|\beta\|^2$ (not on the intercept) adds $\lambda\beta$ to the gradient and $\lambda I$ to the
Hessian and keeps the fit finite under separation. The inverse Hessian at the optimum estimates the coefficients'
covariance; with clustered data the sandwich $H^{-1}\big(\sum_g s_g s_g^\top\big)H^{-1}$ of per-cluster score sums
$s_g$ replaces it.

## Implementation

`src/pmpe/core/calibration.py`: `reliability_table`, `consistency_bands`, `ece`, `mce`, `spiegelhalter_z`,
`hosmer_lemeshow`, `pava`, `IsotonicCalibrator`, `PlattCalibrator` (optionally shrunk toward the identity map),
`BetaCalibrator`, `calibration_slope_intercept`. `src/pmpe/core/stats.py`: `logistic_irls` (with offsets, weights
and ridge), `logit_cluster_cov`, `wilson_interval`.

## Checks against libraries

`tests/test_calibration.py`: PAVA and the isotonic calibrator (including tied forecasts) against
`sklearn.isotonic.IsotonicRegression`; Platt coefficients and their standard errors against `statsmodels` `Logit`;
recalibration improves out-of-sample log loss for all three maps; Spiegelhalter's Z has mean about 0 and standard
deviation about 1 over 200 calibrated samples and rejects a miscalibrated forecaster. `tests/test_aggregation.py`
checks the ridge IRLS fit against scikit-learn's `LogisticRegression`.

## Synthetic example with a known answer

Forecasts generated so that the true map is $\operatorname{logit} q = 0.3 + 0.5\operatorname{logit} p$ (an
over-confident forecaster). On 20,000 cases the Platt fit recovers slope $0.5 \pm 0.05$ and intercept
$0.3 \pm 0.05$ (`test_platt_recovers_known_slope_and_matches_statsmodels`).

## On real data

* Study M, test period: the Kalshi mid 24 hours before close has calibration slope 1.00 (intercept -0.31) on 948
  macro markets; the nowcast model 0.87.
* Study R: naive Bayes pooling of four correlated recession indicators has slope 0.27 - wildly over-confident -
  while the linear pool's slope of 1.9 says it is too timid.
* Study E: after the validation-stage fix (source maps relative to the drifting base rate) the Bayesian aggregators
  have slopes between 0.87 (naive Bayes) and 1.05 (stacking), while the linear and log pools have slopes of about
  2.3 - far too timid, because averaging dilutes sources that carry different information.

## Assumptions, limitations, numerical stability

* Calibration is a property of a forecaster *on a population of events*. A forecaster can be calibrated overall and
  badly miscalibrated within a domain or a horizon; the dashboard breaks results down by domain for that reason.
* Recalibration maps fitted on the evaluation data look excellent and mean nothing; every map in the studies is fitted
  on earlier data only.
* IRLS can diverge under (quasi-)separation; step halving and the ridge term keep it stable.

![Reliability of the Kalshi price and the nowcast model on the study M test markets](figures/reliability_macro.svg)

## In the terminal

*Calibration* tab: reliability diagrams with Wilson bars for each study and each aggregator, Murphy bars, slopes.

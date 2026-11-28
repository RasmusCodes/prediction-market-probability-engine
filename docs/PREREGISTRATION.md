# Pre-registration

Written 2026-11-27, before any outcome data for the studies below was loaded. The commit that adds this file is
pushed to the public repository before the first test-period evaluation, so GitHub's push time dates it. Any
analysis not listed here is reported as exploratory. Test periods are evaluated once; the code hash of the run
that evaluates them is stored in each result manifest.

## Research questions

| # | Question | Studies |
|---|---|---|
| Q1 | When does Bayesian aggregation outperform simple averaging? | S1, R, E |
| Q2 | How much information is already incorporated into market prices? | M, I |
| Q3 | Can base rates improve forecast calibration? | S2, E |
| Q4 | How should correlated sources be handled? | S1, R, E |
| Q5 | Does a probability difference translate into positive expected value after costs? | S3, M |

## Aggregators compared (same set in every study)

`base_rate`, `best_single` (chosen on training data), `linear_pool` (equal weights), `median`, `log_pool`,
`extremized` (exponent fitted on training data), `naive_bayes` (log-likelihood ratios add, base-rate prior),
`dependence_adjusted_bayes` (LLR weights C^-1 diag(C) from the pooled within-outcome LLR covariance, shrinkage
chosen by 5-fold blocked cross-validation inside the training window), `stacking` (ridge logistic regression on the
sources' LLRs, l2 = 1, prior log-odds as offset), `bma`, `optimal_linear`.

Before aggregation each source is mapped to a probability for the study's target event by a univariate logistic
regression fitted on training data only (its own calibration map). The LLR of a source is its calibrated logit
minus the logit of the base rate used as the prior at that time.

Primary loss: log loss (natural log). Secondary: Brier score, Murphy decomposition, calibration slope/intercept.
Comparisons use Diebold-Mariano tests with Newey-West variance (HAC) on the appropriate time-series unit, and
bootstrap confidence intervals (stationary bootstrap for time series, cluster bootstrap where observations share an
outcome draw). Families of hypotheses are Holm-adjusted at 5%.

## S - synthetic studies (known truth; simulation, no inference claims)

* **S1 aggregation regimes.** Sources whose LLRs are jointly Gaussian given the outcome, each individually
  calibrated. Grid: k in {2, 4, 8}; LLR correlation rho in {0, 0.3, 0.6, 0.9}; equal or unequal strengths;
  training size n in {50, 200, 1000, 5000}; test size 20,000; 50 replications per cell. Report log-loss regret
  against the exact posterior for every aggregator.
* **S2 base-rate shrinkage.** Beta-binomial groups with heterogeneity a + b in {2, 10, 50} and n per group in
  {2, 5, 20, 100}: raw frequency vs pooled base rate vs empirical-Bayes shrinkage, scored on each group's next
  outcomes.
* **S3 edge realisation.** True probability p*, market = p* plus logit noise (sd sigma_m), model = p* plus
  logit noise (sd sigma_q); spread and Kalshi taker fees; trade when model EV after costs > 0. Report realised vs
  apparent EV per trade as a function of sigma_q / sigma_m.

## R - US recessions (real data, quarterly)

* **Target:** Y_t = 1 if any month of quarter t+1 lies in an NBER recession (months after a peak through the
  trough), NBER chronology from data.nber.org.
* **Origins:** every quarter from 1968Q4. A source's value enters at origin t only if it was published by the
  SPF release date of quarter t (Philadelphia Fed release-date file).
* **Sources:** (1) SPF anxious index (mean probability of a decline in real GDP in the following quarter),
  survey of quarter t; (2) 10-year minus 3-month Treasury spread, average over the three months of quarter t-3
  (NY Fed file); (3) real-time Sahm rule indicator, value for the first month of quarter t (FRED SAHMREALTIME);
  (4) initial claims momentum, log change of the 4-week average of unadjusted claims over the same weeks a year
  earlier, last full week before the SPF release (DOL ETA 539); prior = expanding mean of known outcomes.
* **Information lag:** a training pair (t', Y_t') may be used at origin t only if t'+1 <= t-6 (NBER dates are
  announced with long delays).
* **Evaluation:** walk-forward with refits every quarter; out-of-sample origins 1990Q1-2024Q4 (target quarters to
  2025Q1, leaving at least 18 months for NBER dating).
* **Hypotheses (Holm family R):** R-H1 dependence-adjusted Bayes has lower out-of-sample log loss than naive
  Bayes; R-H2 dependence-adjusted Bayes has lower log loss than the linear pool. One-sided DM tests, HAC lag 4.
  Only four recessions fall in the test window, so the power is low; a null result is weak evidence.

## E - earnings beats (real data, I/B/E/S, S&P 500 ever-members)

* **Event:** I/B/E/S quarterly actual EPS strictly above the consensus mean EPS (unadjusted summary file,
  fpi = 6, forecast period end equal to the actual's period end).
* **Decision time:** one day before the announcement date. The consensus is the latest monthly summary with
  statistics date at least two days before the announcement and at most 45 days before it.
* **Data screen:** drop |actual - consensus| > 10 x max(stdev, 0.02, 0.1 x |consensus|) (split mismatches
  between unadjusted actuals and estimates, data errors) and report the count.
* **Sources at the decision time:** (1) firm history: the firm's beats in its previous up-to-12 announcements,
  shrunk toward the population by empirical-Bayes beta-binomial (prior refitted each year on data before that
  year); (2) revisions: (numup - numdown) / numest in the consensus record; (3) dispersion: log(1 + stdev /
  max(|consensus|, 0.05)); (4) season so far: beat rate of all announcements in the previous 30 days (at least 20,
  else missing and filled with the prior); prior = beat rate of all announcements in the previous 8 calendar
  quarters ("rolling base rate").
* **Splits:** training from 1993; models refitted at the start of each year on everything announced before it;
  test = announcements 2012-01-01 to the end of the data (one-time evaluation). 2006-2011 serves as the
  validation window for checking the pipeline.
* **Hypotheses (Holm family E):** E-H1 dependence-adjusted Bayes beats the linear pool; E-H2 dependence-adjusted
  Bayes beats naive Bayes; E-H3 the empirical-Bayes firm-history forecast beats the raw firm frequency
  (calibrated in the same way); E-H4 the rolling base rate beats the expanding (all-history) base rate. Log loss,
  one-sided DM tests on calendar-quarter average loss differences (HAC lag 4).

## M - macro releases versus Kalshi markets (real data)

* **Markets:** settled Kalshi markets in KXCPI, KXCPICORE, KXCPIYOY, KXCPICOREYOY, KXGDP, KXPAYROLLS and KXU3.
  Outcome = Kalshi's settlement. Contract terms (strike type, rounding of the published value) are applied
  explicitly.
* **Decision time:** 24 hours before the market's close; market probability = mid of the hourly bid/ask close
  at that time; markets without a two-sided quote then are excluded and counted.
* **Model sources:** CPI families: Cleveland Fed inflation nowcast (latest published before the decision time),
  with a normal error whose standard deviation is estimated on training-window nowcast errors; GDP: Atlanta Fed
  GDPNow, same method; payrolls and unemployment: trailing-history base-rate distributions. A base-rate
  distribution (trailing 10 years, 2 years for payrolls) is a second source for every family. The model is the
  aggregation of these sources; it never sees market prices.
* **Split:** training = markets closing before 2024-07-01; test = markets closing from 2024-07-01.
* **Hypotheses (Holm family M):** M-H1 the model adds information beyond the market: in a logistic regression of
  the outcome on the market logit and the model logit (test period), the model coefficient is positive
  (one-sided, standard errors clustered by release); M-H2 the market has lower log loss than the model (two-sided
  DM on release-level average loss); M-H3 a rule that buys the side with model EV after taker fees above 2 cents,
  one contract per market at the quoted ask, earns a positive mean P&L per contract (one-sided, cluster bootstrap
  by release). Thresholds 0 and 5 cents are reported as sensitivity only.

## I - information flow across domains (real data, descriptive)

Kalshi settled binary markets grouped into the seven domains (corporate earnings and KPIs, M&A, regulatory and
legal decisions, macro releases, recessions, product launches, politics). At 30 days, 7 days, 1 day and 1 hour
before close: log-loss skill of the market mid against the domain's training-period base rate, Murphy
decomposition and calibration slope, with cluster bootstrap by event. Descriptive; no trading claims.

## What would change the plan

Data that cannot be obtained as described is replaced by the nearest available source and the change is listed
in `docs/RESULTS.md` under "Deviations from the pre-registration", with the reason.

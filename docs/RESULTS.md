# Results

Pre-registered in `docs/PREREGISTRATION.md` (first commit `aa789fc`, pushed 2026-11-28 04:22 UTC). Each test window was
scored once; the numbers below come from `results/<study>/summary.json`, whose manifests record the code commit and
input hashes. "Holm p" is adjusted within each study's family of hypotheses.

## Answers to the five research questions

| Question | Answer | Evidence |
|---|---|---|
| Q1. When does Bayesian aggregation outperform simple averaging? | When sources carry different information and there is enough data to learn their overlap. With few events and overlapping sources, simple averaging (or the single best expert) wins. | E: dependence-adjusted Bayes beats the linear pool by 0.023 nats per forecast (Holm p 8e-17). R: it loses to the linear pool (+0.027, not significant) with 14 events. S1: best in 58 of 96 settings. |
| Q2. How much information is already in market prices? | For US macro releases, all of what public nowcasts carry. Prices resolve most of the uncertainty a week before close. | M: the model's weight next to the market is 0.049 (t 0.46); market log loss 0.409 vs model 0.510 (Holm p 1.5e-5). I: skill over the base rate 0.32 at 7 days, 0.36 at 1 hour. |
| Q3. Can base rates improve forecast calibration? | Yes: shrinking short histories toward a base rate helps, and a recent base rate beats an all-history one when the rate drifts. | E: shrunk firm history beats raw (-0.0012, Holm p 0.044); rolling base rate beats expanding (-0.027, Holm p 6e-6). S2: shrinkage cuts excess log loss from 0.64 to 0.05 nats with two observations. |
| Q4. How should correlated sources be handled? | Never by adding their log-likelihood ratios. Down-weight them by their estimated overlap (w = C^-1 diag(C)), shrink the estimate toward independence, and fall back to averaging when the overlap cannot be estimated. | R: naive Bayes is the worst forecast (0.497 vs 0.356 for the base rate). S1: naive Bayes' excess loss rises to 0.53 at correlation 0.9; the adjustment stays at or below 0.006. |
| Q5. Does a probability difference translate into positive EV after costs? | Not here. Apparent edges shrink to losses once fees, spreads and the model's own error are counted. | M: the 2-cent rule lost 4.6 cents per contract on 636 trades (apparent edge +16.1 cents). S3: apparent edges overstate realised ones whenever the model is noisier than the market. |

## R - US recession next quarter (1990Q1-2024Q4, 140 quarters, 14 recession targets)

Sources: SPF anxious index, 10y-3m spread three quarters earlier, real-time Sahm rule, initial-claims momentum.

| Forecast | Log loss | Brier | Calibration slope |
|---|---|---|---|
| SPF anxious index alone | 0.239 | 0.073 | 0.92 |
| optimal linear weights | 0.246 | 0.075 | 1.56 |
| linear pool | 0.266 | 0.075 | 1.89 |
| log pool | 0.267 | 0.081 | 1.13 |
| dependence-adjusted Bayes | 0.293 | 0.087 | 0.55 |
| yield-curve source alone | 0.297 | 0.091 | 0.68 |
| base rate | 0.356 | 0.098 | - |
| stacking | 0.369 | 0.101 | 0.33 |
| naive Bayes | 0.497 | 0.101 | 0.27 |

* R-H1 (dependence-adjusted Bayes beats naive Bayes): -0.204 nats, one-sided p 0.085, Holm 0.17 - **not supported** at
  5%, direction as expected (bootstrap 95% interval -0.557 to +0.011).
* R-H2 (beats the linear pool): +0.027, p 0.63 - **not supported**.
* Why: with 14-23 training events the estimated LLR covariance is noisy; at the last origin it gave the Sahm source a
  weight of -3.3 (shrinkage 0.2), which over-reacts. Simple pools have nothing to estimate.

## E - EPS beats the consensus (S&P 500 ever-members, 2012-01 to 2026-08, 41,814 announcements, 59 quarters)

Beat rate rose from 62.7% (2012) to 75.9% (2026). Sources: empirical-Bayes firm history, revisions, dispersion,
season-so-far beat rate; prior: rolling two-year base rate.

| Forecast | Log loss | Calibration slope |
|---|---|---|
| stacking | 0.5583 | 1.05 |
| dependence-adjusted Bayes | 0.5589 | 0.99 |
| naive Bayes | 0.5609 | 0.87 |
| optimal linear | 0.5708 | 1.73 |
| firm history alone (empirical Bayes) | 0.5737 | 1.09 |
| linear pool | 0.5818 | 2.29 |
| rolling base rate | 0.6045 | - |
| expanding base rate | 0.6309 | - |

| Hypothesis | Difference | Holm p | Verdict |
|---|---|---|---|
| E-H1 dependence-adjusted Bayes beats the linear pool | -0.0231 | 8.2e-17 | supported |
| E-H2 dependence-adjusted Bayes beats naive Bayes | -0.0019 | 0.0017 | supported |
| E-H3 empirical-Bayes firm history beats raw frequency | -0.0012 | 0.044 | supported |
| E-H4 rolling base rate beats expanding base rate | -0.0271 | 5.8e-6 | supported |

Effective number of sources at the last refit: 3.6 of 4 (the sources overlap little, so the adjustment is small).

## M - Kalshi macro markets vs a model from public nowcasts (July 2024 - November 2026, 948 markets, 171 releases)

Families: CPI and core CPI month-on-month and year-on-year, GDP advance estimate, payrolls, unemployment rate. The model
(Cleveland Fed nowcast, GDPNow, or BLS history, with training-window error scales; selected by blocked cross-validation)
never sees prices. Prices: mid 24 hours before close.

| Hypothesis | Estimate | Holm p | Verdict |
|---|---|---|---|
| M-H1 model adds information beyond the market | weight 0.049 (cluster SE 0.106), t 0.46 | 0.65 | not supported |
| M-H2 market and model differ | market better by 0.092 nats (DM -4.72) | 1.5e-5 | supported: market better |
| M-H3 2-cent rule earns positive P&L after fees | -4.65 cents per contract, 636 trades (95% CI -9.6 to -0.1) | 0.97 | not supported |

Sensitivity: 0-cent rule -4.0 cents (729 trades), 5-cent rule -4.9 cents (540). Realised edge was -0.29 times the
apparent one. Only core CPI month-on-month came close (model log loss 0.370 vs market 0.372; the 2-cent rule +0.3 cents
on 66 trades, not significant).

## I - Information in Kalshi prices by domain (descriptive)

Same markets at each horizon (balanced panel), log-loss skill over the domain's base rate:

| Domain | 7 days | 1 day | 1 hour | Markets |
|---|---|---|---|---|
| macro releases | 0.32 | 0.35 | 0.36 | 494 |
| corporate earnings and KPIs | 0.17 | 0.26 | 0.35 | 104 |
| regulatory decisions | 0.48 | 0.55 | 0.65 | 20 |

M&A and recession markets were too few for any horizon; product-launch and political markets had too few quoted at all
three horizons for the balanced panel (see `info_flow.csv` for the unbalanced numbers).

## S - Simulations with a known truth

* S1 (96 settings x 50 replications): naive Bayes excess log loss 0.000 / 0.102 / 0.276 / 0.526 at source correlation
  0 / 0.3 / 0.6 / 0.9; dependence-adjusted Bayes 0.001-0.006; log pool 0.04-0.15; best aggregator: dependence-adjusted
  58, naive Bayes 24 (all independent settings), log pool 12 (equally strong, highly correlated sources).
* S2: with 2 observations per group, excess log loss raw 0.641, pooled base rate 0.083, empirical Bayes 0.054; with 100,
  0.005 / 0.083 / 0.004.
* S3: with model noise 0.8 (log-odds sd), the raw model shows +10.1 cents of apparent EV and realises -2.0 cents;
  shrinking toward the market cuts the apparent EV to +1.0 cents. With independent errors shrinkage makes apparent equal
  realised; with correlated model and market errors it does not.

## Deviations from the pre-registration

* **Claims** from FRED `ICNSA` (same DOL series, weekly from 1967) because the DOL `ar539.csv` file starts in 1986.
* **SPF release dates** before 1990Q2 are unknown; the 15th of each quarter's second month is used.
* **E, validation stage** (before any test announcement was scored): source maps take the rolling prior's log-odds as
  an offset, with rate-type features relative to it. Without it, every pool's mean forecast in the 2006-2011 validation
  window was 0.56-0.60 against an observed 0.655, because the maps remembered older, lower beat rates.
* **M, validation stage** (training markets only): nowcast error scales are estimated on releases in the training window
  (2021-07 to the split), as written; an earlier draft used the 2013-2024 archive, whose errors were about half as large.
* **M implementation details** fixed before the test: quotes from the last hourly candle within 72 hours of T-24h;
  median and 1.4826 x MAD normal fits; payroll and unemployment histories from BLS latest-vintage data.

## Live ledger

33 forecasts recorded 2026-12-01 for the November 2026 payrolls and unemployment-rate markets, each next to the Kalshi
quote seen at the same moment. All 33 resolved on 2026-12-04 from Kalshi's settlement values (payrolls first print
-6,000, unemployment rate 4.0%). Chain verified; both heads anchored in `ledger/ANCHORS.md` (seq 32 and seq 65).

| Set | Forecasts | Model Brier | Market Brier |
|---|---|---|---|
| All resolved | 33 | 0.2299 (log loss 0.6116) | - |
| With a two-sided quote | 25 | 0.3034 | 0.2907 |
| of which payrolls | 19 | 0.3683 | 0.3507 |
| of which unemployment rate | 6 | 0.0979 | 0.1009 |

The market scored better on the quoted set, as it did in study M. All 33 forecasts settled on one release day, and
markets settled by the same report share one surprise, so this is one observation of model against market, not a
test; study M (948 markets, 171 releases) is the test. `pmpe live daily` keeps adding forecasts and resolutions, and
the terminal reads the current ledger from this repository (`pmpe live summary` prints these numbers).

## Limitations

* Recession evidence is thin (14 events); the macro test spans 171 releases over 28 months.
* Kalshi prices are taken at one decision time with hourly granularity; executable size at the quote is not modelled
  beyond the displayed depth.
* I/B/E/S data cover S&P 500 ever-members only; beats are against the last monthly consensus snapshot, not the final
  pre-announcement consensus.
* The domain templates for M&A, regulatory decisions, product launches and politics are supported by the engine and the
  descriptive study, but have no outcome-level forecasting study of their own.
* Market prices come from Kalshi only. The fee model also handles proportional-fee venues, but no other venue's prices
  are collected or compared.
* Evidence enters as source probabilities (surveys, nowcasts, base rates, market prices) or as items a user types in;
  there is no news-ingestion pipeline.
* The live ledger has one release day of resolved forecasts so far.
* Nothing here is investment advice; no strategy in this repository showed an edge after costs out of sample.

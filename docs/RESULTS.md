# Results

Pre-registered in `docs/PREREGISTRATION.md` (first commit `aa789fc`, pushed 2026-11-28 04:22 UTC). Each test window was
scored once; the numbers below come from `results/<study>/summary.json`, whose manifests record the code commit and
input hashes. "Holm p" is adjusted within each study's family of hypotheses.

## Answers to the five research questions

| Question | Answer | Evidence |
|---|---|---|
| Q1. When does Bayesian aggregation outperform simple averaging? | When sources carry different information and there is enough data to learn their overlap. With few events and overlapping sources, simple averaging (or the single best expert) wins. | E: dependence-adjusted Bayes beats the linear pool by 0.023 nats per forecast (Holm p 8e-17). R: it loses to the linear pool (+0.027, not significant) with 14 events. S1: best in 58 of 96 settings. |
| Q2. How much information is already in market prices? | For US macro releases, all of what public nowcasts carry. Prices resolve most of the uncertainty a week before close. | M: the model's weight next to the market is 0.049 (t 0.46); market log loss 0.409 vs model 0.510 (Holm p 1.5e-5). V: Kalshi and Polymarket price the same 281 propositions alike (correlation 0.989; log loss 0.366 vs 0.377, p 0.52). I: skill over the base rate 0.32 at 7 days, 0.36 at 1 hour. |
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

## V - Kalshi vs Polymarket on the same propositions (June 2024 - September 2026, 281 pairs, 50 release dates)

Pre-registered as Addendum V (2026-12-12). A pair is a settled Kalshi market and the Polymarket brackets whose union
pays on exactly the same published values: CPI and core CPI (month-on-month and year-on-year), unemployment rate and
FOMC decisions, plus payroll near-matches that differ only when the first print equals the strike. GDP has no exact
match (Kalshi's strikes sit on Polymarket's bracket edges) and drops out. Both venues are priced 24 hours before
Kalshi's close: Kalshi at the mid of the last hourly quote, Polymarket at the last three-hour midpoint of every bracket,
normalised over the event's brackets. The outcome is Kalshi's result. Of 336 matched Kalshi markets with a two-sided
quote, 44 were dropped because the Polymarket bracket midpoints summed outside [0.90, 1.10], and 11 because a bracket
had no price.

| Hypothesis | Estimate | Holm p | Verdict |
|---|---|---|---|
| V-H1 Kalshi and Polymarket log losses differ | Kalshi lower by 0.008 nats (mean of 50 release-date averages; DM -0.65) | 1.00 | not supported |
| V-H2 Polymarket adds information beyond Kalshi | weight -0.07 (cluster SE 0.44), t -0.15 | 1.00 | not supported |
| V-H3 Kalshi adds information beyond Polymarket | weight 1.18 (cluster SE 0.46), t 2.54 | 0.022 | supported, but see below |

The two venues price the same proposition almost identically: correlation 0.989, median gap 2.4 points (mean 3.6),
and a quarter of the gaps exceed 5 points. Log loss is 0.366 for Kalshi and 0.377 for Polymarket; Brier 0.114 and
0.117. Every family is within 0.09 nats; the widest gaps are in payrolls (mean 5.0 points) and core CPI
month-on-month (4.3). Kalshi's median quote was 0.5 hours old at the decision time; the oldest Polymarket bracket
price in an event had a median age of 12.5 hours, mostly in quiet tail brackets.

Polymarket settled every union whole (no 50-50 or price resolutions). In 10 of the 281 pairs its settlement differs
from Kalshi's result. Nine are releases disrupted by the autumn-2025 federal shutdown, where each venue applied its own
fallback: the September 2025 jobs report, published on 2025-11-20 (4 payroll pairs and 1 unemployment pair), October
2025 CPI (3) and November 2025 CPI (1). The tenth is December 2025 payrolls, which printed exactly +50,000: the one
value at which a payroll near-match pays differently. V-H3 rests on these pairs. Without them (the pre-registered
sensitivity, 271 pairs), V-H3 has t 0.14 (p 0.44) and V-H2 has t 1.49 (p 0.07). It survives with exact matches only
(236 pairs, t 3.36), since 5 of the 10 are exact matches, and with unnormalised sums and no bracket-sum filter (t 4.32).
On ordinary releases the two venues carry the same information. Kalshi's extra information comes from releases where
the venues' settlement rules diverged. Midpoints are not executable prices, so none of this is an arbitrage result.

A first run (`V-2026-12-12-8bd36d86`) took the price-history response's final observation as the price at the decision
time. For a settled market that point carries the settlement price. Its numbers are kept in
`results/venues/run1_invalid/` and are not results (Addendum V, Correction 2).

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
* **V, before the run:** the near-match test missed open-ended top brackets and dropped payroll pairs the rule
  includes. Fixed before any price was read (Addendum V, Correction 1).
* **V, first run invalid:** the parser kept the price-history response's final observation, which carries the
  settlement price for settled markets. The fix keeps only full three-hour buckets, and settlement status now also reads
  Gamma's `umaResolutionStatus`. Prices were downloaded again and the study re-run once (Addendum V, Correction 2).
  The re-run (`V-2026-12-13-1a4bc98f`) is the result reported above.

## Live ledger

90 forecasts over two releases, each recorded next to the Kalshi quote seen at the same moment: 33 recorded 2026-12-01
for the November 2026 payrolls and unemployment-rate markets, resolved 2026-12-04 from Kalshi's settlement values
(payrolls first print -6,000, unemployment rate 4.0%), and 57 recorded 2026-12-09 for the November CPI markets,
resolved 2026-12-10 (headline CPI -0.1% month on month and 3.7% year on year; core CPI 0.2% and 2.9%). Chain verified;
every head anchored in `ledger/ANCHORS.md` (seq 32, 65, 122 and 179).

| Set | Forecasts | Model Brier | Market Brier |
|---|---|---|---|
| All resolved | 90 | 0.1027 (log loss 0.2986) | - |
| With a two-sided quote | 42 | 0.2185 (log loss 0.6200) | 0.1895 (log loss 0.5542) |
| of which payrolls, 4 Dec | 19 | 0.3683 | 0.3507 |
| of which unemployment rate, 4 Dec | 6 | 0.0979 | 0.1009 |
| of which CPI (headline and core, month on month and year on year), 10 Dec | 17 | 0.0937 | 0.0406 |

The market scored better on the quoted set on both release days (on 34 of the 42 quoted forecasts), as it did in study
M. Markets settled by the same report share one surprise, so the two release days are two observations of model
against market, not a test; study M (948 markets, 171 releases) is the test. `pmpe live daily` keeps adding forecasts
and resolutions, and
the terminal reads the current ledger from this repository (`pmpe live summary` prints these numbers). After
publishing the ledger, the same job refreshes `results/venues/ledger_polymarket.csv`: Polymarket's price for each
forecast's proposition at the forecast time, where study V's matching finds one (descriptive, not a test).

## Limitations

* Recession evidence is thin (14 events); the macro test spans 171 releases over 28 months.
* Kalshi prices are taken at one decision time with hourly granularity; executable size at the quote is not modelled
  beyond the displayed depth.
* I/B/E/S data cover S&P 500 ever-members only; beats are against the last monthly consensus snapshot, not the final
  pre-announcement consensus.
* The domain templates for M&A, regulatory decisions, product launches and politics are supported by the engine and the
  descriptive study, but have no outcome-level forecasting study of their own.
* Market prices come from Kalshi and, in study V and the ledger comparison, from Polymarket. Polymarket's history is
  kept at three-hour resolution for settled markets, and both venues' series are midpoints, not executable prices with
  size. Polymarket's fee schedule is modelled (`PolymarketFee`), but no strategy is tested across venues.
* Evidence enters as source probabilities (surveys, nowcasts, base rates, market prices), as items a user types in, or
  as news headlines (`pmpe.news`: GDELT or RSS, only what was published before the forecast, syndicated copies merged).
  Headlines need a reader's likelihood ratio, and no study here tests whether scored news improves forecasts; the share
  of news already in the market price (default 0.95) is borrowed from study M, not measured.
* The live ledger has two release days of resolved forecasts so far.
* Nothing here is investment advice; no strategy in this repository showed an edge after costs out of sample.

# 11. Markets, fees and position sizing

## Intuition

A model says 55%, the market trades at 44-46 cents. Is that an opportunity? Only if (1) both numbers refer to the same
event, (2) the gap survives the spread and the fee, (3) the model is closer to the truth than the market, and (4) the
position is sized so that being wrong does not ruin you. Each condition is a piece of mathematics.

## 1. Same event: contract terms

A Kalshi CPI contract "above 0.2%" settles on the month-over-month change *as first published by the BLS, rounded to
one decimal*. The published value exceeds 0.2 only if it is 0.3 or more, i.e. if the unrounded change is at least
0.25. In general, for a strike $K$ and published precision $10^{-d}$:

$$\text{pays} \iff \operatorname{round}(X) > K \iff X \ge v^* - \tfrac12 10^{-d},\qquad
v^* = \text{smallest published value above } K.$$

Strikes are first snapped to the published grid when they differ from it only by floating-point noise (4.099999 is
4.1), but not otherwise: a payroll strike of 215,999 jobs means "216,000 or more", i.e. an unrounded change of at least
215,500. For a model with predictive CDF $F$, $P(\text{pays}) = 1 - F(v^* - \tfrac12 10^{-d})$. Other terms that
change the event: first print versus revised data, scheduled release time (contracts close minutes before it), and
void or scalar settlements (Kalshi settles some markets at a non-binary value; scoring must use the venue's
settlement, never a reconstructed outcome).

## 2. What a price says about the probability

* **Mid** $(b + a)/2$; **microprice** $(a\,s_b + b\,s_a)/(s_a + s_b)$ leans toward the side with less size.
* **No-trade band.** A risk-neutral trader buys YES only if $q > a + f(a)$ and sells only if $q < b - f(b)$, so the
  quote is consistent with every belief in $[\,b - f,\ a + f\,]$.
* **De-vigging** an exhaustive set of outcomes whose prices sum to more than one: multiplicative (divide by the sum),
  additive (subtract the excess equally), power (find $k$ with $\sum p_i^k = 1$), and Shin's method, which models the
  margin as protection against insiders and takes more from long shots.
* **Prices are not unbiased probabilities.** Long shots are often overpriced and thin markets compressed toward 50%.
  A calibration map from price to probability, fitted on earlier resolved markets and shrunk toward the identity,
  is the honest correction (`MarketCalibrator`).

## 3. Expected value after costs

Kalshi's taker fee is $\lceil 0.07 \cdot C \cdot P(1-P)\cdot 100\rceil / 100$ dollars for $C$ contracts at price
$P$ (series multipliers scale the 0.07; some series also charge makers 0.0175). Rounding up per fill makes one
contract at 50 cents cost 2 cents, not 1.75. With model probability $q$:

$$\text{EV(buy YES at } a) = q - a - f(a),\qquad \text{EV(buy NO at } 1 - b) = b - q - f(1 - b).$$

The model-minus-mid difference must exceed half the spread plus the fee before either is positive.

## 4. Kelly sizing

Spend a fraction $s$ of wealth on YES contracts with all-in cost $c$ (price plus fee per contract). Wealth becomes
$W(1 + s\,b)$ if the event happens ($b = (1-c)/c$ net odds) and $W(1 - s)$ if not. Maximise expected log growth
$g(s) = q\log(1 + sb) + (1-q)\log(1-s)$:

$$g'(s) = \frac{qb}{1 + sb} - \frac{1-q}{1-s} = 0 \;\Longrightarrow\; s^* = q - \frac{1-q}{b} = \frac{q - c}{1 - c}.$$

At the optimum $g(s^*) = q\log\frac qc + (1-q)\log\frac{1-q}{1-c} = \mathrm{KL}(\text{Bern}(q)\,\|\,\text{Bern}(c))$: the
growth rate is the information-theoretic edge over the price after costs (chapter 5).

**Uncertainty about $q$.** For a single binary bet $g(s)$ is linear in $q$, so averaging over a posterior for $q$ gives
the Kelly fraction of the posterior mean. Uncertainty protects you only through *where that mean is*: a model should
be combined with the market (treated as another source, chapter 6) before sizing, and fractional Kelly
($\lambda s^*$, $\lambda < 1$) hedges model error. Betting full Kelly on twice the true edge gives zero growth.

**Risk constraints.** The engine takes the smallest of: fractional Kelly, a maximum share of bankroll at risk, a
maximum dollar loss, the displayed depth (or a share of it) and a position limit; then removes contracts until the
rounded fee still leaves the minimum required edge. The binding constraint is reported.

**Several correlated contracts.** Maximise the average of $\log(1 + \sum_j s_j r_{j})$ over simulated outcome
scenarios (chapter 10), with $s \ge 0$, $\sum s_j \le$ budget and per-position caps. The objective is concave; the code
uses projected gradient ascent with backtracking (projection onto the capped simplex by bisection on a shift) and the
test compares it with SciPy's SLSQP.

## 5. The winner's curse: why apparent edges shrink

Among many markets, those where the model disagrees most with the price are disproportionately the ones where the
*model* is wrong. Suppose the market's log-odds error has standard deviation $\sigma_m$ and the model's $\sigma_q$,
independent. The best combination in log-odds is the precision-weighted average, putting weight
$\sigma_m^2/(\sigma_m^2 + \sigma_q^2)$ on the model; the raw model's apparent edge overstates the realisable one by
the inverse of that factor. Simulation S3 (20,000 markets per setting, 2-cent spread, Kalshi fees, averaged over
settings):

| Model noise $\sigma_q$ | Raw model: apparent EV | realised | Shrunk toward market: apparent | realised |
|---|---|---|---|---|
| 0.1 | +3.6c | +3.4c | +3.2c | +3.7c |
| 0.8 | +10.1c | -2.0c | +1.0c | -2.0c |

With independent errors, shrinking makes the apparent edge honest (apparent = realised); with errors correlated
between model and market (both read the same news), the simple shrinkage is not enough
(`results/synthetic/s3_edge_realisation.csv`).

## What the real-data study found (study M)

On 948 Kalshi macro markets (July 2024 - November 2026) a model built from the Cleveland Fed and Atlanta Fed nowcasts
lost to the market price 24 hours before close (log loss 0.510 vs 0.409) and added no information beyond it
(encompassing weight 0.049, t = 0.46). Buying whenever the model's EV after fees exceeded 2 cents lost 4.6 cents per
contract on 636 trades, against an apparent edge of +16.1 cents: realised edge was -0.29 times the apparent one.

## Implementation

`src/pmpe/markets/contracts.py` (fee models, `SettlementRule`, `threshold_probability`), `markets/implied.py`
(`Quote`, mid, microprice, `no_trade_band`, `devig`, `MarketCalibrator`), `markets/compare.py`
(`compare_model_to_market`), `core/sizing.py` (`kelly_fraction`, `kelly_growth`, `RiskLimits`,
`size_binary_position`, `walk_book`, `portfolio_kelly`, `shrink_to_market`, `prob_edge_positive`),
`research/macro_markets.py` (`payout_threshold`).

## Checks

`tests/test_markets_ledger.py`: fee rounding examples, the rounding rule, de-vig sums, EV formulas;
`tests/test_montecarlo_sizing.py`: the Kelly fraction maximises growth on a grid and its growth equals the KL
divergence; sizing respects every cap; the portfolio optimiser matches SLSQP. The browser calculator reproduces the
Python EV and sizing numbers (`web/test/golden.json`).

![Expected log growth against the fraction bet: Kelly optimum and double Kelly](figures/kelly_growth.svg)

![Apparent and realised edge as model noise grows, raw and shrunk toward the market (simulation S3)](figures/s3_edge.svg)

## In the terminal

*Market vs model* tab: the calculator with the no-trade band, Kelly and constraints; study M's evidence and the S3
simulation below it. *Probability dashboard*: the same comparison for every live forecast.

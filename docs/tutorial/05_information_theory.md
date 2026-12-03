# 5. Information theory

## Intuition

How *uncertain* is an event, how much does a piece of evidence *tell* you, and how much better is your forecast than
the market's? Information theory measures all three in the same unit - bits - and links them to log loss and to the
growth rate of a bettor.

## Derivation

**Entropy** of a distribution $p$: $H(p) = -\sum_i p_i\log_2 p_i$. A fair coin has 1 bit; an event with probability
0.05 has $H = 0.29$ bits. It is the expected log loss of the *true* distribution scored against itself - the
irreducible part of any forecaster's log loss.

**Cross-entropy and KL divergence.** Forecasting $p$ when the truth is $q$ costs, on average,

$$H(q, p) = -\sum_i q_i \log p_i = H(q) + \mathrm{KL}(q\,\|\,p),\qquad
\mathrm{KL}(q\,\|\,p) = \sum_i q_i\log\frac{q_i}{p_i}.$$

**Gibbs' inequality** $\mathrm{KL}(q\|p) \ge 0$: apply Jensen's inequality to the concave $\log$,
$-\mathrm{KL} = \sum_i q_i \log(p_i/q_i) \le \log\sum_i q_i (p_i/q_i) = \log 1 = 0$, with equality iff $p = q$. This
is why the log score is proper (chapter 3).

**Mutual information.** $I(X;Y) = H(Y) - H(Y\mid X) = \mathrm{KL}(P_{XY}\,\|\,P_X P_Y)$: how many bits $X$ tells you
about $Y$ on average. For a forecast $F$ of an event $Y$, the average log-loss gain of $F$ over the base rate
estimates $I(F; Y)$ when $F$ is calibrated - that is the "bits per market" column of study I.

**Information gain of evidence.** After evidence $e$ the posterior moves from $P(H)$ to $P(H\mid e)$; the
gain is $\mathrm{KL}(P(H\mid e)\,\|\,P(H))$. A single surprising observation can *raise* the entropy of your belief,
but on average it cannot: $E_e[H(P(H\mid e))] = H(H\mid E) \le H(H)$, and the expected gain
$\sum_e P(e)\,\mathrm{KL}(P(H\mid e)\|P(H)) = I(H;E) \ge 0$. This is the value-of-information calculation for
deciding which evidence to gather.

### The Kelly identity: edge is a difference of KL divergences

Bet on an event with outcomes $i$, market prices $r_i$ (fair odds $1/r_i$), your beliefs $b_i$, truth $q_i$. Kelly's
proportional betting stakes the fraction $b_i$ of wealth on outcome $i$, so wealth is multiplied by $b_Y/r_Y$ when
$Y$ happens. The expected log growth is

$$W = \sum_i q_i\log\frac{b_i}{r_i} = \sum_i q_i\log\frac{q_i}{r_i} - \sum_i q_i\log\frac{q_i}{b_i}
= \mathrm{KL}(q\,\|\,r) - \mathrm{KL}(q\,\|\,b).$$

(Cover and Thomas, *Elements of Information Theory*, ch. 6.) You grow only if your beliefs are closer to the truth
than the market's prices are, in KL. Large apparent "edges" against the market are worthless if your model is further
from the truth than the market - which is exactly what study M finds on Kalshi's macro markets.

## Implementation

`src/pmpe/core/information.py`: `entropy`, `binary_entropy`, `cross_entropy`, `kl_divergence`, `binary_kl`,
`js_divergence`, `mutual_information`, `conditional_entropy`, `information_gain`, `expected_information_gain`,
`kelly_growth_rate`, `kelly_growth_identity`, `binned_mutual_information` (with the Miller-Madow bias correction),
`logloss_information`.

## Checks against libraries

`tests/test_information.py`: entropy and KL against `scipy.stats.entropy`; mutual information against
`sklearn.metrics.mutual_info_score`; conditional entropy against $H(Y) - I(X;Y)$; expected information gain against
the explicit sum over outcomes.

## Synthetic example with a known answer

Truth $q = (0.55, 0.45)$, market $r = (0.5, 0.5)$, bettor $b = (0.6, 0.4)$: the identity holds to $10^{-14}$, and
400,000 simulated bets reproduce the growth rate to $3\times10^{-4}$. A bettor with $b = (0.8, 0.2)$ - "more edge" in
the naive sense - has negative growth (`test_kelly_growth_identity_and_simulation`).

## Assumptions, limitations, numerical stability

* $\mathrm{KL}(q\|p)$ is infinite if $p$ gives zero probability to something $q$ does not; the code returns
  `inf` rather than a large number.
* Plug-in mutual information from binned data is biased upward by about $(\text{bins} - 1)(\text{classes} - 1)/2N$
  nats; `binned_mutual_information` subtracts that first-order term.

![Log-loss skill of Kalshi prices over the base rate, same markets at 7 days, 1 day and 1 hour before close](figures/info_flow.svg)

## In the terminal

*Market vs model* tab: the growth-rate view of an edge; *Overview*: bits per market by domain and horizon (study I).

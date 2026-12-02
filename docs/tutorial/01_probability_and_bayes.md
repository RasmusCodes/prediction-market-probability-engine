# 1. Probability, conditioning and Bayes' theorem

## Intuition

A forecast is a probability *given what you know*. New information changes what you know, so the probability must
change in a disciplined way. Bayes' theorem is that discipline: it says how much a piece of evidence should move
you, and it separates two things people routinely confuse - how likely the evidence is if the event is going to
happen, and how likely the event is given the evidence.

## Derivation

**Conditional probability.** For events $A$ and $B$ with $P(B) > 0$,

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$

Read it as: restrict the world to the outcomes where $B$ happened, and ask what share of them also have $A$.

**Product rule.** Rearranging gives $P(A \cap B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$.

**Bayes' theorem.** Divide the two expressions for $P(A \cap B)$ by $P(B)$:

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}.$$

**Law of total probability.** If $H_1, \dots, H_m$ partition the outcomes (exactly one is true),

$$P(E) = \sum_{j=1}^{m} P(E \mid H_j)\,P(H_j),$$

so for a hypothesis set

$$P(H_i \mid E) = \frac{P(E \mid H_i)\,P(H_i)}{\sum_j P(E \mid H_j)\,P(H_j)}.$$

**Odds form.** For two hypotheses $H$ and $\bar H$, divide Bayes' theorem for $H$ by the one for $\bar H$. The
awkward denominator $P(E)$ cancels:

$$\underbrace{\frac{P(H \mid E)}{P(\bar H \mid E)}}_{\text{posterior odds}}
= \underbrace{\frac{P(E \mid H)}{P(E \mid \bar H)}}_{\text{likelihood ratio } \Lambda}
\times \underbrace{\frac{P(H)}{P(\bar H)}}_{\text{prior odds}}.$$

**Log-odds form.** Take logs:

$$\operatorname{logit} P(H \mid E) = \operatorname{logit} P(H) + \log \Lambda.$$

The term $\log\Lambda$ is the *weight of evidence* (I. J. Good). Positive weight moves you toward $H$.

**Several pieces of evidence.** For $E_1, E_2$,
$P(E_1, E_2 \mid H) = P(E_1 \mid H)\,P(E_2 \mid E_1, H)$. If the evidence is *conditionally independent given the
hypothesis* - $P(E_2 \mid E_1, H) = P(E_2 \mid H)$, and the same under $\bar H$ - the likelihood ratios multiply
and the weights of evidence add:

$$\operatorname{logit} P(H \mid E_1, E_2) = \operatorname{logit} P(H) + \log\Lambda_1 + \log\Lambda_2.$$

That "if" is the whole problem of chapter 7: two analysts reading the same data are not conditionally independent,
and adding their weights counts the data twice.

**Sequential updating.** Because addition commutes, updating on $E_1$ then $E_2$ ends where updating on $E_2$ then
$E_1$ does; yesterday's posterior is today's prior.

## Implementation

`src/pmpe/core/probability.py`: `bayes_rule` (probability form, returns the posterior and $P(E)$),
`bayes_rule_log` (the same in log space), `bayes_binary`, `likelihood_ratio`, `log_likelihood_ratio`,
`update_log_odds`, `posterior_path` (the sequence of posteriors, for plotting), `conditional`, `marginal`,
`total_probability`, `independence_gap`.

## Checks

`tests/test_probability.py` checks the three forms against each other, the classic diagnostic-test example, that
sequential updates commute (every ordering of three items ends at the same posterior), and the conditional and
marginal tables against hand calculations.

## Synthetic example with a known answer

A condition affects 1% of people. A test detects it 99% of the time and gives a false positive 5% of the time. After
a positive test,

$$P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} = \frac{0.0099}{0.0594} = 16.7\%.$$

In odds: prior odds $1/99$, likelihood ratio $0.99 / 0.05 = 19.8$, posterior odds $0.2$, probability $1/6$. The
test is strong evidence (a factor of 20) applied to a very small prior - the base rate dominates. The same
structure appears in every domain the engine covers: an "approvable" FDA application still faces the base rate of
approvals, a strong earnings signal still faces the base rate of beats.

## Assumptions, limitations, numerical stability

* Bayes' theorem itself is an identity; everything rests on the likelihoods you feed it. Mis-stated likelihoods are
  the usual failure, and correlated evidence treated as independent is the most common way to mis-state them.
* Probabilities of 0 or 1 cannot be updated (their logit is infinite). The engine clips logits at
  $p \in [10^{-12}, 1 - 10^{-12}]$.
* Multiplying many small likelihoods underflows. `bayes_rule_log` works with log likelihoods and normalises with
  log-sum-exp: $\log\sum_i e^{a_i} = m + \log\sum_i e^{a_i - m}$ with $m = \max_i a_i$, so the largest term is
  $e^0 = 1$ and nothing underflows. The logistic function is evaluated as $1/(1+e^{-x})$ for $x \ge 0$ and
  $e^x/(1+e^x)$ for $x < 0$, which never overflows.

## In the terminal

*Bayesian updating* tab, lower panel: enter a prior and evidence items as $P(E\mid H)$, $P(E\mid\bar H)$ pairs and
watch the log-odds waterfall and the probability after each step.

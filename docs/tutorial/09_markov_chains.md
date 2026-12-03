# 9. Markov chains

## Intuition

Many forecasting questions are about paths: will the Fed cut at one of the next three meetings, will the economy
enter recession within two years, will a deal that is under review close or collapse, and when? A Markov chain
models a system that moves between states with probabilities that depend only on where it is now. Path questions
then become matrix algebra.

## Derivation

A chain on states $1..m$ has transition matrix $P$ with $P_{ij} = P(X_{t+1} = j \mid X_t = i)$; rows sum to one.

**n-step transitions (Chapman-Kolmogorov).** Conditioning on the state after one step,
$P(X_{t+2} = j \mid X_t = i) = \sum_k P_{ik}P_{kj} = (P^2)_{ij}$, and by induction the n-step matrix is $P^n$. A
distribution $\pi_0$ evolves as $\pi_n = \pi_0 P^n$. The code computes $P^n$ by repeated squaring
($P^{13} = P^8 P^4 P^1$), which needs $O(\log n)$ matrix products.

**Stationary distribution.** $\pi = \pi P$ with $\sum_i\pi_i = 1$. Writing it as $(P^\top - I)\pi = 0$, the equations
are linearly dependent (rows of $P$ sum to one), so replace one of them with the normalisation and solve. If the
chain is irreducible (every state reachable from every other) $\pi$ is unique, $\pi_j$ is the long-run share of time
in $j$, and the mean return time to $j$ is $1/\pi_j$. If it is also aperiodic, $\pi_0P^n \to \pi$ from any start
(power iteration).

**Absorbing chains.** Order the states as transient then absorbing: $P = \begin{pmatrix} Q & R\\ 0 & I\end{pmatrix}$.
The expected number of visits to transient state $j$ starting from $i$ is
$\sum_{n\ge0}(Q^n)_{ij}$; the series converges because $Q^n \to 0$, and

$$N = \sum_{n=0}^{\infty} Q^n = (I - Q)^{-1}\quad(\text{multiply } \textstyle\sum Q^n \text{ by } I - Q
\text{ and telescope}).$$

* Absorption probabilities: $B = NR$ ($B_{ia}$ = probability of ending in absorbing state $a$ from $i$): sum over the
  number of steps spent in transient states before jumping to $a$.
* Expected steps to absorption: $t = N\mathbf 1$; variance $(2N - I)t - t\circ t$.

**Hitting a state within $n$ steps.** Make the target absorbing and read $(P'^n)_{\text{start},\text{target}}$.

**Estimation.** From observed sequences, the maximum-likelihood estimate is $\hat P_{ij} = n_{ij}/n_i$ (transition
counts). With a Dirichlet($\alpha$) prior on each row the posterior mean is $(n_{ij} + \alpha)/(n_i + m\alpha)$,
which keeps unseen transitions possible.

## Implementation

`src/pmpe/core/markov.py`: `matrix_power`, `MarkovChain` (`n_step`, `distribution_after`, `path_distributions`,
`stationary` by linear solve, `stationary_power`, `communicating_classes`, `is_irreducible`, `period`,
`absorbing_analysis`, `hitting_probability`, `simulate`) and `estimate_transition_matrix`.

## Checks against libraries

`tests/test_markov.py`: `matrix_power` against `numpy.linalg.matrix_power`; the stationary distribution against the
leading eigenvector and against `quantecon.MarkovChain`; power iteration converges to the same answer; hitting
probabilities against 40,000 simulated paths; transition estimates from a 200,000-step simulated path within 0.01 of
the true matrix.

## Synthetic example with a known answer

Gambler's ruin with fair bets between 0 and $N = 6$: the probability of reaching $N$ from $i$ is $i/N$ and the expected
duration is $i(N - i)$. `absorbing_analysis` reproduces both exactly (`test_gamblers_ruin_absorption_known_answers`).

## Illustrative business-cycle chain

With quarterly states expansion / slowdown / recession and
$P = \begin{pmatrix}0.90 & 0.08 & 0.02\\ 0.15 & 0.80 & 0.05\\ 0.25 & 0.25 & 0.50\end{pmatrix}$ (illustrative, not
estimated), the long-run shares are 62.3%, 32.0% and 5.7%; from expansion the chance of at least one recession quarter
within 8 quarters is 18.6%; the mean time between recession quarters is $1/0.057 = 17.6$ quarters.

## Assumptions, limitations

* The Markov property is strong: recessions are not memoryless, and the Fed's next move depends on more than its
  last one. Chains are best used for bookkeeping of paths given estimated transition probabilities, not as the
  forecast itself.
* Transition matrices estimated from rare events (recessions, deal failures) are noisy; the Dirichlet prior keeps them
  sensible.

![n-step state probabilities of the illustrative business-cycle chain](figures/markov_flow.svg)

## In the terminal

*Scenario simulator* tab: edit a 3-state chain and see the n-step distributions, the stationary law and hitting
probabilities; a deal-pipeline chain gives absorption probabilities and the expected time to close.

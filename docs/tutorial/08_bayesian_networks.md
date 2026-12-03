# 8. Bayesian networks

## Intuition

Chapter 7 handled correlated evidence with one number per pair of sources. A Bayesian network describes *why* evidence
is correlated: a common cause, a chain of influence, or two causes of one effect. With the structure written down,
the rules of probability say exactly which pieces of evidence add information and which only repeat it.

## Derivation

**Factorisation.** A Bayesian network is a directed acyclic graph with one conditional probability table per node:

$$P(X_1, \dots, X_n) = \prod_{i=1}^{n} P\big(X_i \mid \operatorname{pa}(X_i)\big).$$

This follows from the chain rule $P(X_1..X_n) = \prod_i P(X_i \mid X_1..X_{i-1})$ (variables in topological order)
plus the modelling assumption that each variable depends on its predecessors only through its parents.

**The three connections.** For a path $A - B - C$:

| Structure | Example | $A$ and $C$ without observing $B$ | after observing $B$ |
|---|---|---|---|
| chain $A \to B \to C$ | hostile regulator $\to$ second request $\to$ wide spread | dependent | independent |
| fork $A \leftarrow B \to C$ | second request $\leftarrow$ hostile regulator $\to$ deal fails | dependent | independent |
| collider $A \to B \leftarrow C$ | hostile regulator $\to$ deal fails $\leftarrow$ financing problem | independent | **dependent** |

The collider row is "explaining away": two independent causes become dependent once their common effect is seen.

**d-separation.** $X$ and $Y$ are independent given $Z$ in every distribution that factorises over the graph if every
path between them is blocked: some chain or fork node on it is in $Z$, or some collider on it has neither itself
nor any descendant in $Z$. The code checks this with the reachability ("Bayes-ball") algorithm of Koller and
Friedman (Algorithm 3.1): walk from $X$, tracking whether each node was entered from a child or a parent, and pass
through a node only as the three rules allow.

### Exact inference

**Enumeration.** $P(Q \mid e) \propto \sum_{\text{hidden}} \prod_i P(x_i \mid \operatorname{pa}_i)$ with the evidence
fixed. Exact, but the joint table has $\prod_i |X_i|$ entries.

**Variable elimination.** Push each sum inward as far as it goes. To eliminate a hidden variable $H$: multiply only
the factors that mention $H$ and sum $H$ out,

$$\tau(\text{other vars}) = \sum_h \prod_{f \ni H} f.$$

Repeat until only the query remains, then normalise; the normaliser is $P(e)$. The cost is exponential only in the
largest intermediate factor, which the elimination order controls; the code picks, at each step, the variable whose
elimination creates the smallest factor (a greedy heuristic - finding the best order is NP-hard).

**Factor algebra.** A factor is an array with one axis per variable. A product aligns shared variables on the same
axis and multiplies by broadcasting; marginalising sums an axis; conditioning on evidence slices an axis.

### Approximate inference: likelihood weighting

Sample the non-evidence variables forward from their tables, keep the evidence variables fixed, and weight each
sample by $\prod_{e} P(e \mid \operatorname{pa}(e))$. The weighted frequency estimates the posterior. The effective
sample size $(\sum w)^2 / \sum w^2$ says how many unweighted samples the weighted ones are worth; it collapses when the
evidence is unlikely.

## Implementation

`src/pmpe/core/bayesnet.py`: `Factor` (product, marginalize, reduce, normalize), `BayesianNetwork` (add_node with
CPT checks, `query_enumeration`, `query_ve` with an optional trace of every intermediate factor, `forward_sample`,
`likelihood_weighting`, `d_separated`, `markov_blanket`, `to_dict`/`from_dict`). The browser port (`web/pmpe.js`,
`bnQuery`) uses exact enumeration, which is cheap for small networks.

## Checks against a library

`tests/test_bayesnet.py`: variable elimination equals enumeration for several evidence sets; both equal pgmpy's
`VariableElimination` to $10^{-12}$; d-separation answers for chain, fork and collider; likelihood weighting within
0.01 of the exact answer; JSON round trip.

## Worked example (illustrative parameters, chosen for teaching)

A merger needs regulatory clearance and financing. A hostile regulator (prior 30%) makes a second request likely
(75% vs 20%) and the deal unlikely to close; financing fails 5% of the time; a second request widens the arbitrage
spread. Exact answers from the code:

| Evidence | P(deal closes) |
|---|---|
| none | 76.4% |
| wide spread | 70.7% |
| second request | 61.3% |
| second request and wide spread | 61.3% |

* The wide spread adds nothing once the second request is known: the spread depends on the regulator only through
  the second request (a chain), so the second request blocks the path. Adding both as independent evidence would
  count the regulator signal twice - chapter 7's problem, seen structurally.
* Explaining away: if the deal failed, financing was fine with probability 80.5%; learning that the regulator was
  hostile raises it to 91.5% (the regulator explains the failure); learning that it was not hostile lowers it to 51.4%.
* Likelihood weighting with 20,000 samples estimates P(closes | wide spread) as 0.710 (exact 0.707) with an effective
  sample size of 16,027.

## Assumptions, limitations

* The graph is an assumption. Leaving out a common cause makes two pieces of evidence look independent when they are
  not, which reintroduces double counting.
* The tables need numbers. In the engine's M&A and regulatory templates they are illustrative; for real use they
  come from base rates (chapter 2) or from markets.
* Exact inference is exponential in the treewidth of the graph; large networks need approximate methods.

## In the terminal

*Evidence tree* tab, lower panel: set any node to yes or no and watch every marginal update; the table below shows
the intermediate factors of variable elimination for the second-request example.

# Mathematical tutorial

Twelve chapters that build the engine from first principles. Each chapter follows the same pattern:

1. **Intuition** - what problem the idea solves.
2. **Derivation** - the equations, step by step.
3. **Implementation** - the from-scratch NumPy code in `src/pmpe/` that implements it.
4. **Check against a trusted library** - the test in `tests/` that compares it with SciPy, scikit-learn,
   statsmodels, pgmpy or quantecon.
5. **Assumptions, limitations and numerical stability.**
6. **A synthetic example with a known answer** - also a test.
7. **Where to see the intermediate calculations** - the tab of the browser terminal (`web/`) that draws them.

| # | Chapter | Code | Library check | Terminal tab |
|---|---|---|---|---|
| 1 | [Probability, conditioning and Bayes' theorem](01_probability_and_bayes.md) | `core/probability.py` | `test_probability.py` | Bayesian updating |
| 2 | [Bayesian updating with conjugate priors](02_bayesian_updating.md) | `core/bayes.py`, `core/special.py` | SciPy distributions | Bayesian updating |
| 3 | [Proper scoring rules](03_scoring_rules.md) | `core/scoring.py`, `core/stats.py` | scikit-learn metrics | Calibration |
| 4 | [Calibration](04_calibration.md) | `core/calibration.py` | scikit-learn isotonic, statsmodels Logit | Calibration |
| 5 | [Information theory](05_information_theory.md) | `core/information.py` | SciPy entropy, scikit-learn MI | Market vs model |
| 6 | [Combining forecasts](06_aggregation.md) | `core/aggregation.py` | scikit-learn LogisticRegression, SciPy SLSQP | Evidence tree |
| 7 | [Correlated sources: not counting evidence twice](07_correlated_sources.md) | `core/aggregation.py` | exact Gaussian posterior | Evidence tree |
| 8 | [Bayesian networks](08_bayesian_networks.md) | `core/bayesnet.py` | pgmpy | Evidence tree |
| 9 | [Markov chains](09_markov_chains.md) | `core/markov.py` | quantecon, NumPy | Scenario simulator |
| 10 | [Monte Carlo simulation](10_monte_carlo.md) | `core/montecarlo.py` | SciPy multivariate normal (Genz) | Scenario simulator |
| 11 | [Markets, fees and position sizing](11_markets_fees_kelly.md) | `markets/`, `core/sizing.py` | SciPy SLSQP | Market vs model |
| 12 | [Honest evaluation: ledgers, pre-registration and tests](12_evaluation.md) | `ledger/`, `research/common.py` | tamper tests | Probability dashboard, Experiments |

Notation: $Y \in \{0, 1\}$ is the outcome, $p$ a forecast probability, $q$ a true probability,
$\operatorname{logit}(p) = \log\frac{p}{1-p}$ and $\sigma(x) = \frac{1}{1+e^{-x}}$ its inverse. Logs are natural
unless written $\log_2$ (bits).

The figures in `figures/` are produced by `scripts/make_figures.py` from the same code.

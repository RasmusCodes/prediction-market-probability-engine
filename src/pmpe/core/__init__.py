"""From-scratch probability mathematics.

Modules
-------
probability  conditional probability, Bayes' theorem, odds and log-odds
special      normal CDF/quantile, log-gamma helpers, regularized incomplete beta (own implementations)
stats        logistic regression by IRLS, HAC variance, Diebold-Mariano, bootstrap, Holm
scoring      Brier, log loss, spherical, RPS, CRPS, Murphy decomposition, properness checks
calibration  reliability tables, ECE, Spiegelhalter, Hosmer-Lemeshow, PAVA isotonic, Platt, beta calibration
information  entropy, cross-entropy, KL, mutual information, information gain, Kelly growth identity
bayes        conjugate updating (beta-binomial, normal, gamma-Poisson), grid posteriors, empirical Bayes
aggregation  linear/log/extremized pools, naive Bayes, dependence-adjusted Bayes, stacking, BMA
bayesnet     discrete Bayesian networks: factors, variable elimination, enumeration, sampling, d-separation
markov       Markov chains: n-step, stationary, absorbing chains, estimation, hitting probabilities
montecarlo   Monte Carlo estimators, variance reduction, Gaussian-copula correlated events
sizing       Kelly sizing with fees, fractional Kelly, constrained portfolio Kelly
"""

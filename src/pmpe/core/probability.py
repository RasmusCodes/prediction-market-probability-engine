"""Conditional probability and Bayes' theorem, in three equivalent forms.

1. Probability form.  For hypotheses H_1..H_m that partition the outcome space and evidence E,

       P(H_i | E) = P(E | H_i) P(H_i) / sum_j P(E | H_j) P(H_j).

   The denominator is the law of total probability, P(E) = sum_j P(E | H_j) P(H_j).

2. Odds form (two hypotheses).  Dividing Bayes' theorem for H by the one for not-H cancels P(E):

       O(H | E) = O(H) * LR,          LR = P(E | H) / P(E | not H).

3. Log-odds form.  Taking logs turns the product into a sum:

       logit P(H | E) = logit P(H) + log LR.

   Each piece of evidence contributes an additive "weight of evidence" log LR (Good 1950). If E_1 and E_2 are
   conditionally independent given H and given not-H, their log likelihood ratios add. If they are not, adding them
   double-counts: that is the central problem handled in ``pmpe.core.aggregation``.

All functions accept NumPy arrays. Computations that multiply many small numbers are done in log space with
log-sum-exp normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .special import expit, logit, logsumexp

__all__ = [
    "odds", "prob_from_odds", "likelihood_ratio", "log_likelihood_ratio", "bayes_rule", "bayes_rule_log",
    "bayes_binary", "update_log_odds", "posterior_path", "total_probability", "conditional", "marginal",
    "independence_gap", "BayesStep",
]


def odds(p):
    p = np.asarray(p, dtype=float)
    out = p / (1.0 - p)
    return out if out.ndim else float(out)


def prob_from_odds(o):
    o = np.asarray(o, dtype=float)
    out = o / (1.0 + o)
    return out if out.ndim else float(out)


def likelihood_ratio(p_e_given_h, p_e_given_not_h):
    """LR = P(E|H) / P(E|not H). LR > 1 is evidence for H."""
    return np.asarray(p_e_given_h, dtype=float) / np.asarray(p_e_given_not_h, dtype=float)


def log_likelihood_ratio(p_e_given_h, p_e_given_not_h):
    """Weight of evidence log LR (natural log; divide by log 2 for bits)."""
    return np.log(np.asarray(p_e_given_h, dtype=float)) - np.log(np.asarray(p_e_given_not_h, dtype=float))


def bayes_rule(prior, likelihood):
    """Posterior over a discrete hypothesis set.

    Parameters
    ----------
    prior : array (m,) of P(H_i), summing to one.
    likelihood : array (m,) of P(E | H_i) (need not sum to one).

    Returns
    -------
    posterior : array (m,)
    evidence : float, P(E) = sum_i P(E|H_i) P(H_i)  (the law of total probability)
    """
    prior = np.asarray(prior, dtype=float)
    likelihood = np.asarray(likelihood, dtype=float)
    if np.any(prior < 0) or not np.isclose(prior.sum(), 1.0):
        raise ValueError("prior must be a probability vector")
    joint = prior * likelihood
    evidence = float(joint.sum())
    if evidence <= 0:
        raise ValueError("evidence has zero probability under every hypothesis")
    return joint / evidence, evidence


def bayes_rule_log(log_prior, log_likelihood):
    """Same as :func:`bayes_rule` in log space: log posterior = log prior + log lik - logsumexp(log prior + log lik)."""
    s = np.asarray(log_prior, dtype=float) + np.asarray(log_likelihood, dtype=float)
    log_evidence = logsumexp(s)
    return s - log_evidence, float(log_evidence)


def bayes_binary(prior, p_e_given_h, p_e_given_not_h):
    """P(H | E) for a binary hypothesis by the probability form (identical to the odds form)."""
    prior = np.asarray(prior, dtype=float)
    num = p_e_given_h * prior
    den = num + p_e_given_not_h * (1.0 - prior)
    out = num / den
    return out if np.ndim(out) else float(out)


def update_log_odds(prior, llrs):
    """Posterior probability after adding log likelihood ratios to the prior log-odds.

    Valid when the pieces of evidence are conditionally independent given H and given not-H.
    """
    return expit(logit(prior) + np.sum(np.asarray(llrs, dtype=float)))


@dataclass
class BayesStep:
    """One step of a sequential update, kept for visualisation."""
    label: str
    llr: float
    prior_logit: float
    posterior_logit: float

    @property
    def prior(self) -> float:
        return float(expit(self.prior_logit))

    @property
    def posterior(self) -> float:
        return float(expit(self.posterior_logit))


def posterior_path(prior: float, evidence: list[tuple[str, float]]) -> list[BayesStep]:
    """Sequential updating: the posterior after each item becomes the prior for the next.

    The final posterior does not depend on the order of the items (addition commutes); the path does, which is
    why a visualiser shows the path but a ledger stores only the end point and its inputs.
    """
    lo = float(logit(prior))
    steps = []
    for label, llr in evidence:
        steps.append(BayesStep(label, float(llr), lo, lo + float(llr)))
        lo += float(llr)
    return steps


def total_probability(p_b, p_a_given_b):
    """P(A) = sum_b P(A | B=b) P(B=b)."""
    p_b = np.asarray(p_b, dtype=float)
    p_a_given_b = np.asarray(p_a_given_b, dtype=float)
    return float(np.sum(p_b * p_a_given_b))


def marginal(joint, keep_axes):
    """Marginal of a joint probability table, keeping the listed axes."""
    joint = np.asarray(joint, dtype=float)
    keep = tuple(np.atleast_1d(keep_axes))
    drop = tuple(i for i in range(joint.ndim) if i not in keep)
    return joint.sum(axis=drop)


def conditional(joint, target_axis: int, given_axis: int):
    """P(target | given) from a two-way (or higher, marginalised first) joint table.

    Definition: P(A=a | B=b) = P(A=a, B=b) / P(B=b), defined only where P(B=b) > 0.
    Returns a table indexed [given, target] whose rows sum to one.
    """
    joint = np.asarray(joint, dtype=float)
    two = marginal(joint, sorted((target_axis, given_axis)))
    if target_axis < given_axis:
        two = two.T  # rows = given
    p_given = two.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(p_given > 0, two / p_given, np.nan)
    return out


def independence_gap(joint):
    """max |P(A,B) - P(A)P(B)| for a two-way table: zero if and only if A and B are independent."""
    joint = np.asarray(joint, dtype=float)
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    return float(np.max(np.abs(joint - pa * pb)))

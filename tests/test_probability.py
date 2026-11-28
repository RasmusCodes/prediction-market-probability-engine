import itertools

import numpy as np
import pytest

from pmpe.core import probability as pr
from pmpe.core.special import logit


def test_bayes_rule_diagnostic_test_example():
    # prevalence 1%, sensitivity 99%, false positive rate 5%: the classic base-rate example
    post, evidence = pr.bayes_rule([0.01, 0.99], [0.99, 0.05])
    assert evidence == pytest.approx(0.01 * 0.99 + 0.99 * 0.05)
    assert post[0] == pytest.approx(0.0099 / 0.0594)
    assert pr.bayes_binary(0.01, 0.99, 0.05) == pytest.approx(post[0])


def test_odds_and_log_odds_forms_agree():
    prior, a, b = 0.3, 0.8, 0.25
    p1 = pr.bayes_binary(prior, a, b)
    p2 = pr.prob_from_odds(pr.odds(prior) * pr.likelihood_ratio(a, b))
    p3 = pr.update_log_odds(prior, [pr.log_likelihood_ratio(a, b)])
    assert p1 == pytest.approx(p2) == pytest.approx(p3)


def test_log_space_rule_matches_probability_space():
    prior = np.array([0.2, 0.5, 0.3])
    lik = np.array([1e-200, 3e-201, 7e-199])  # would underflow if multiplied naively in a long chain
    post, _ = pr.bayes_rule(prior, lik)
    lpost, _ = pr.bayes_rule_log(np.log(prior), np.log(lik))
    assert np.allclose(np.exp(lpost), post)


def test_sequential_updates_commute():
    ev = [("a", 0.7), ("b", -0.2), ("c", 1.1)]
    finals = {round(pr.posterior_path(0.4, list(perm))[-1].posterior, 12) for perm in itertools.permutations(ev)}
    assert len(finals) == 1
    path = pr.posterior_path(0.4, ev)
    assert path[0].prior == pytest.approx(0.4)
    assert path[-1].posterior_logit == pytest.approx(logit(0.4) + 1.6)


def test_conditional_and_total_probability_from_a_joint_table():
    # joint P(A, B) with A on axis 0, B on axis 1
    joint = np.array([[0.10, 0.20], [0.30, 0.40]])
    c = pr.conditional(joint, target_axis=0, given_axis=1)  # P(A | B), rows indexed by B
    assert np.allclose(c.sum(axis=1), 1)
    assert c[0, 1] == pytest.approx(0.30 / 0.40)
    p_b = joint.sum(axis=0)
    p_a1_given_b = c[:, 1]
    assert pr.total_probability(p_b, p_a1_given_b) == pytest.approx(joint[1].sum())
    assert pr.independence_gap(np.outer([0.3, 0.7], [0.6, 0.4])) == pytest.approx(0.0, abs=1e-15)
    assert pr.independence_gap(joint) > 0

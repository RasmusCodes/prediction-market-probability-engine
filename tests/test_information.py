import math

import numpy as np
import pytest
from scipy.stats import entropy as sp_entropy
from sklearn.metrics import mutual_info_score

from pmpe.core import information as inf


def test_entropy_kl_cross_entropy():
    q = np.array([0.5, 0.3, 0.2])
    p = np.array([0.4, 0.4, 0.2])
    assert inf.entropy(q) == pytest.approx(sp_entropy(q, base=2))
    assert inf.kl_divergence(q, p) == pytest.approx(sp_entropy(q, p, base=2))
    assert inf.cross_entropy(q, p) == pytest.approx(inf.entropy(q) + inf.kl_divergence(q, p))
    assert inf.kl_divergence(q, np.array([0.5, 0.5, 0.0])) == math.inf
    assert inf.binary_entropy(0.5) == pytest.approx(1.0)
    assert inf.binary_kl(0.3, 0.6) == pytest.approx(sp_entropy([0.3, 0.7], [0.6, 0.4], base=2))


def test_mutual_information_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 5000)
    y = (rng.random(5000) < 0.2 + 0.15 * x).astype(int)
    joint = np.zeros((4, 2))
    np.add.at(joint, (x, y), 1)
    ours = inf.mutual_information(joint / joint.sum(), base=math.e)
    assert ours == pytest.approx(mutual_info_score(x, y), rel=1e-10)
    assert inf.conditional_entropy(joint, base=2) == pytest.approx(
        inf.entropy(joint.sum(axis=0) / joint.sum()) - inf.mutual_information(joint, base=2))


def test_expected_information_gain_is_mutual_information_and_nonnegative():
    prior = np.array([0.7, 0.3])
    lik = np.array([[0.9, 0.1], [0.2, 0.8]])  # P(e | h)
    eig = inf.expected_information_gain(prior, lik)
    joint = prior[:, None] * lik
    pe = joint.sum(axis=0)
    manual = sum(pe[e] * inf.kl_divergence(joint[:, e] / pe[e], prior) for e in range(2))
    assert eig == pytest.approx(manual)
    assert eig > 0


def test_kelly_growth_identity_and_simulation():
    q = np.array([0.55, 0.45])   # truth
    r = np.array([0.5, 0.5])     # market prices (fair odds 2)
    b = np.array([0.6, 0.4])     # bettor's beliefs, used as Kelly allocations
    res = inf.kelly_growth_identity(q, b, r)
    assert abs(res["difference"]) < 1e-14
    rng = np.random.default_rng(3)
    outcomes = rng.random(400_000) < q[0]
    log_growth = np.where(outcomes, np.log(b[0] / r[0]), np.log(b[1] / r[1]))
    assert log_growth.mean() == pytest.approx(res["growth_rate"], abs=3e-4)
    # a bettor further from the truth than the market loses money at full Kelly
    assert inf.kelly_growth_rate(q, np.array([0.8, 0.2]), r) < 0


def test_binned_mi_detects_signal_and_not_noise():
    rng = np.random.default_rng(9)
    x = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-1.5 * x))).astype(int)
    noise = rng.normal(size=20000)
    assert inf.binned_mutual_information(x, y) > 0.1
    assert inf.binned_mutual_information(noise, y) < 0.002

import numpy as np
import pytest
from scipy import integrate
from sklearn.metrics import brier_score_loss, log_loss as sk_log_loss

from pmpe.core import scoring as sc
from pmpe.core.special import norm_cdf


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    q = rng.beta(2, 3, 4000)
    y = (rng.random(4000) < q).astype(float)
    p = np.clip(q + rng.normal(0, 0.08, q.size), 0.01, 0.99)
    return p, y


def test_brier_and_log_loss_match_sklearn(data):
    p, y = data
    assert sc.brier(p, y) == pytest.approx(brier_score_loss(y, p), rel=1e-12)
    assert sc.log_loss(p, y) == pytest.approx(sk_log_loss(y, p), rel=1e-12)
    assert sc.log_loss(p, y, base=2) == pytest.approx(sk_log_loss(y, p) / np.log(2), rel=1e-12)


@pytest.mark.parametrize("bins", [None, 5, 10, 20])
def test_murphy_decomposition_is_exact(data, bins):
    p, y = data
    d = sc.murphy_decomposition(p, y, n_bins=bins)
    assert abs(d["identity_error"]) < 1e-12
    if bins is None:
        assert abs(d["wbv"]) < 1e-15 and abs(d["wbc"]) < 1e-12


def test_properness():
    for q in [0.03, 0.2, 0.5, 0.71]:
        for rule in ["brier", "log", "spherical"]:
            assert sc.optimal_report(rule, q) == pytest.approx(q, abs=2e-4)
        # the absolute score rewards exaggeration: it is not proper
        assert sc.optimal_report("absolute", q) in (0.0, 1.0)


def test_crps_gaussian_against_numerical_integral():
    mu, sigma, x = 0.2, 0.15, 0.41
    f = lambda t: (float(norm_cdf((t - mu) / sigma)) - (t >= x)) ** 2
    num = integrate.quad(f, mu - 12 * sigma, x, limit=200)[0] + integrate.quad(f, x, mu + 12 * sigma, limit=200)[0]
    assert float(sc.crps_gaussian(mu, sigma, x)) == pytest.approx(num, rel=1e-7)


def test_crps_ensemble_matches_brute_force():
    rng = np.random.default_rng(3)
    s = rng.normal(size=300)
    x = 0.37
    brute = np.mean(np.abs(s - x)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :]))
    assert sc.crps_ensemble(s, x) == pytest.approx(brute, rel=1e-12)


def test_rps_of_a_ladder_equals_sum_of_brier_scores():
    # bins: (-inf, k1], (k1, k2], (k2, inf) ; "above k_j" contracts have P = 1 - F_j
    P = np.array([[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]])
    y_idx = np.array([1, 2])
    above = 1 - np.cumsum(P, axis=1)[:, :-1]
    hit = (np.arange(2)[None, :] < y_idx[:, None]).astype(float)  # outcome above k_j
    assert sc.rps(P, y_idx) == pytest.approx(np.mean(np.sum((above - hit) ** 2, axis=1)))

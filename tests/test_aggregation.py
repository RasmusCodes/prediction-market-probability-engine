import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from pmpe.core import aggregation as ag
from pmpe.core.scoring import log_loss
from pmpe.core.special import expit, logit


def gaussian_llr_world(n, s2, rho, prior=0.3, seed=0):
    """Sources whose LLRs are jointly Gaussian given the outcome with means +-s2/2 and covariance C.

    Each source is individually calibrated by construction; the exact posterior is logit(prior) + Delta' C^-1 l.
    """
    rng = np.random.default_rng(seed)
    s2 = np.asarray(s2, dtype=float)
    k = s2.size
    sd = np.sqrt(s2)
    R = np.full((k, k), rho) + (1 - rho) * np.eye(k)
    C = R * np.outer(sd, sd)
    y = (rng.random(n) < prior).astype(float)
    mean = np.where(y[:, None] == 1, s2 / 2, -s2 / 2)
    L = mean + rng.multivariate_normal(np.zeros(k), C, n)
    P = expit(logit(prior) + L)
    exact = expit(logit(prior) + L @ np.linalg.solve(C, s2))
    return P, y, C, exact


def test_each_simulated_source_is_calibrated():
    from pmpe.core.calibration import calibration_slope_intercept
    P, y, _, _ = gaussian_llr_world(40000, [1.0, 2.0, 0.5], 0.6, seed=1)
    for j in range(3):
        cs = calibration_slope_intercept(P[:, j], y)
        assert cs["slope"] == pytest.approx(1.0, abs=0.05)


def test_naive_bayes_is_exact_for_independent_sources():
    P, y, C, exact = gaussian_llr_world(2000, [1.0, 1.5, 0.7], 0.0, seed=2)
    assert np.allclose(ag.naive_bayes_pool(P, 0.3), exact, atol=1e-9)


def test_dependence_adjusted_weights_reproduce_exact_posterior():
    P, y, C, exact = gaussian_llr_world(2000, [1.0, 1.5, 0.7], 0.6, seed=3)
    w = ag.dependence_adjusted_weights(C)
    L = ag.llrs(P, 0.3)
    assert np.allclose(expit(logit(0.3) + L @ w), exact, atol=1e-9)


def test_equicorrelated_weight_and_effective_sources():
    k, rho, s2 = 5, 0.4, 1.3
    C = s2 * (np.full((k, k), rho) + (1 - rho) * np.eye(k))
    w = ag.dependence_adjusted_weights(C)
    assert np.allclose(w, ag.equicorrelated_weight(k, rho))
    assert ag.effective_number_of_sources(C) == pytest.approx(k / (1 + (k - 1) * rho))


def test_estimated_dependence_adjustment_beats_naive_bayes_out_of_sample():
    P, y, C, exact = gaussian_llr_world(20000, [1.0, 1.0, 1.0, 1.0], 0.7, seed=4)
    tr, te = slice(0, 10000), slice(10000, None)
    dab = ag.DependenceAdjustedBayes(shrinkage=0.0).fit(P[tr], y[tr], 0.3)
    nb = ag.NaiveBayes().fit(P[tr], y[tr], 0.3)
    ll_dab = log_loss(dab.predict(P[te], 0.3), y[te])
    ll_nb = log_loss(nb.predict(P[te], 0.3), y[te])
    ll_exact = log_loss(exact[te], y[te])
    assert ll_dab < ll_nb
    assert ll_dab - ll_exact < 0.002
    assert dab.k_eff_ == pytest.approx(4 / (1 + 3 * 0.7), rel=0.1)


def test_averaging_is_right_when_sources_are_copies():
    P, y, _, exact = gaussian_llr_world(5000, [1.0, 1.0, 1.0], 0.999, seed=5)
    # with near-identical sources the log pool (average logit) is near exact and naive Bayes is badly overconfident
    assert log_loss(ag.log_pool(P), y) < log_loss(ag.naive_bayes_pool(P, 0.3), y)


def test_stacking_matches_sklearn_logistic_regression():
    P, y, _, _ = gaussian_llr_world(4000, [1.0, 2.0], 0.3, seed=6)
    st = ag.StackingPool(l2=2.0).fit(P, y, prior=None)
    Lf = logit(P)
    sk = LogisticRegression(C=1 / 2.0, tol=1e-12, max_iter=10000).fit(Lf, y)
    assert np.allclose(st.fit_.coef[1:], sk.coef_[0], atol=1e-5)
    assert st.fit_.coef[0] == pytest.approx(sk.intercept_[0], abs=1e-5)


def test_optimal_linear_pool_matches_scipy_slsqp():
    rng = np.random.default_rng(8)
    q = rng.random(3000)
    y = (rng.random(3000) < q).astype(float)
    P = np.column_stack([np.clip(q + rng.normal(0, s, q.size), 0.02, 0.98) for s in (0.05, 0.15, 0.3)])
    ours = ag.OptimalLinearPool(steps=4000).fit(P, y).w_
    obj = lambda w: log_loss(P @ w, y)
    ref = minimize(obj, np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, options={"ftol": 1e-14}).x
    assert obj(ours) <= obj(ref) + 1e-7
    assert np.allclose(ours, ref, atol=2e-3)


def test_extremizing_learns_the_known_exponent():
    # prior 1/2, four equally strong sources with LLR correlation 0.2: the exact posterior log-odds is
    # sum(l) / (1 + 3 * 0.2) = 4 / 1.6 * mean(l), so the optimal extremizing exponent is d = 2.5
    P, y, _, exact = gaussian_llr_world(40000, [0.8, 0.8, 0.8, 0.8], 0.2, prior=0.5, seed=9)
    ex = ag.ExtremizedLogPool().fit(P, y)
    assert ex.d_ == pytest.approx(2.5, abs=0.15)
    assert log_loss(ex.predict(P), y) < log_loss(ag.log_pool(P), y)
    # with an unbalanced prior one exponent cannot fix both the prior and the evidence: d lands in between
    P2, y2, _, _ = gaussian_llr_world(40000, [0.8, 0.8, 0.8, 0.8], 0.2, prior=0.3, seed=10)
    assert 1.0 < ag.ExtremizedLogPool().fit(P2, y2).d_ < 2.5


def test_grouped_evidence_and_point_combination():
    res = ag.grouped_evidence_llr([{"llr": 1.0, "group": "jobs", "rho": 0.5}, {"llr": 1.0, "group": "jobs", "rho": 0.5},
                                   {"llr": -0.4}])
    assert res["naive_llr"] == pytest.approx(1.6)
    assert res["total_llr"] == pytest.approx(2.0 / 1.5 - 0.4)
    Sigma = np.array([[1.0, 0.5], [0.5, 2.0]])
    g = ag.gls_combine_point(np.array([1.0, 2.0]), Sigma)
    w = np.linalg.solve(Sigma, np.ones(2))
    assert np.allclose(g["weights"], w / w.sum())
    assert g["variance"] < 1.0

import numpy as np
import pytest
from scipy import stats

from pmpe.core import bayes as bz


def test_beta_binomial_posterior_matches_grid_and_scipy():
    post = bz.BetaBinomial(2, 5).update(7, 20)
    assert (post.a, post.b) == (9, 18)
    g = bz.grid_posterior(lambda x: stats.beta(2, 5).logpdf(x), lambda x: stats.binom(20, x).logpmf(7),
                          np.linspace(1e-6, 1 - 1e-6, 20001))
    assert g["mean"] == pytest.approx(post.mean, abs=1e-6)
    lo, hi = post.interval(0.9)
    assert lo == pytest.approx(stats.beta(9, 18).ppf(0.05), abs=1e-10)
    assert hi == pytest.approx(stats.beta(9, 18).ppf(0.95), abs=1e-10)
    assert post.prob_above(0.4) == pytest.approx(stats.beta(9, 18).sf(0.4), abs=1e-12)
    assert post.predictive_logpmf(3, 10) == pytest.approx(stats.betabinom(10, 9, 18).logpmf(3), abs=1e-10)


def test_posterior_mean_is_weighted_average_of_prior_and_data():
    a, b, k, n = 3.0, 7.0, 12, 20
    post = bz.BetaBinomial(a, b).update(k, n)
    w_prior = (a + b) / (a + b + n)
    assert post.mean == pytest.approx(w_prior * a / (a + b) + (1 - w_prior) * k / n)


def test_sequential_equals_batch_update():
    seq = bz.BetaBinomial(1, 1)
    for k, n in [(1, 3), (0, 2), (4, 5)]:
        seq.update(k, n)
    batch = bz.BetaBinomial(1, 1).update(5, 10)
    assert (seq.a, seq.b) == (batch.a, batch.b)
    assert len(seq.history) == 3


def test_empirical_bayes_recovers_population_prior():
    rng = np.random.default_rng(0)
    a_true, b_true = 6.0, 3.0
    theta = rng.beta(a_true, b_true, 3000)
    n = rng.integers(5, 40, 3000)
    k = rng.binomial(n, theta)
    fit = bz.empirical_bayes_beta(k, n)
    assert fit["mean"] == pytest.approx(a_true / (a_true + b_true), abs=0.01)
    assert fit["strength"] == pytest.approx(a_true + b_true, rel=0.15)
    # shrinkage beats the raw frequency in mean squared error against the truth
    assert np.mean((fit["shrunk"] - theta) ** 2) < np.mean((fit["raw"] - theta) ** 2)


def test_normal_updates_and_student_t_predictive():
    nk = bz.NormalKnownVar(0.0, 4.0).update(2.0, 1.0)
    assert nk.mean == pytest.approx(1.6) and nk.var == pytest.approx(0.8)
    rng = np.random.default_rng(2)
    xs = rng.normal(0.25, 0.1, 30)
    nig = bz.NormalInverseGamma(m=0.2, k=1.0, alpha=2.0, beta=0.02).update(xs)
    pred = nig.predictive()
    for x in [0.0, 0.2, 0.4]:
        ref = stats.t(df=pred["df"], loc=pred["loc"], scale=pred["scale"]).cdf(x)
        assert nig.predictive_cdf(x) == pytest.approx(ref, abs=1e-10)


def test_gamma_poisson_predictive_is_negative_binomial():
    gp = bz.GammaPoisson(2.0, 1.0).update([3, 1, 4, 2])
    ref = stats.nbinom(gp.alpha, gp.beta / (gp.beta + 1))
    for x in range(8):
        assert gp.predictive_pmf(x) == pytest.approx(ref.pmf(x), rel=1e-10)
    dm = bz.DirichletMultinomial([1, 1, 1]).update([5, 2, 0])
    assert np.allclose(dm.mean, np.array([6, 3, 1]) / 10)

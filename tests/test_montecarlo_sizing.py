import math

import numpy as np
import pytest
from scipy.optimize import minimize

from pmpe.core import montecarlo as mc
from pmpe.core import sizing as sz
from pmpe.core.special import norm_cdf


def test_correlated_binaries_keep_marginals_and_match_genz():
    p = np.array([0.3, 0.6, 0.45])
    R = np.array([[1, 0.5, 0.2], [0.5, 1, 0.4], [0.2, 0.4, 1.0]])
    res = mc.joint_event_probabilities(p, R, n=400_000, seed=1)
    assert np.allclose(res["marginals"], p, atol=0.004)
    genz = mc.normal_orthant_check(p, R)
    assert res["p_all"]["p"] == pytest.approx(genz, abs=4 * res["p_all"]["se"] + 1e-3)
    assert res["p_all"]["p"] > res["independent_all"]  # positive dependence raises the joint probability


def test_variance_reduction_methods():
    rng = np.random.default_rng(2)
    f = lambda z: np.exp(0.5 * z)  # monotone: antithetic helps
    r = mc.antithetic_normal_mean(f, 20000, rng)
    assert r["antithetic_se"] < r["plain_se"]
    z = rng.standard_normal(20000)
    y = np.exp(0.5 * z)
    cv = mc.control_variate(y, z, 0.0)
    assert cv["variance_reduction"] > 0.5
    assert cv["estimate"] == pytest.approx(math.exp(0.125), abs=4 * cv["se"])


def test_importance_sampling_rare_tail():
    rng = np.random.default_rng(3)
    shift = 4.0
    x = rng.normal(shift, 1.0, 50000)
    logp = -0.5 * x ** 2
    logq = -0.5 * (x - shift) ** 2
    est = mc.importance_sampling((x > 4).astype(float), logp, logq, self_normalised=False)
    truth = 1 - float(norm_cdf(4.0))
    assert est["estimate"] == pytest.approx(truth, rel=0.03)


def test_kelly_fraction_maximises_growth():
    q, c = 0.6, 0.48
    s_star = sz.kelly_fraction(q, c)
    grid = np.linspace(0, 0.99, 9901)
    g = [sz.kelly_growth(q, c, s) for s in grid]
    assert grid[int(np.argmax(g))] == pytest.approx(s_star, abs=2e-4)
    # growth at the optimum equals KL(Bern(q) || Bern(c)) in nats
    kl = q * math.log(q / c) + (1 - q) * math.log((1 - q) / (1 - c))
    assert sz.kelly_growth(q, c, s_star) == pytest.approx(kl, rel=1e-12)
    assert sz.kelly_fraction(0.4, 0.45) == 0.0


def test_size_binary_position_respects_limits():
    fee = lambda price, n: math.ceil(0.07 * n * price * (1 - price) * 100 - 1e-9) / 100
    lim = sz.RiskLimits(bankroll=10_000, kelly_multiplier=0.25, max_fraction_per_position=0.02,
                        min_edge_per_contract=0.01)
    out = sz.size_binary_position(0.62, 0.50, fee, lim, depth=5000)
    assert out["binding"] == "max_fraction"
    assert out["max_loss"] <= 0.02 * 10_000 + 1e-9
    thin = sz.size_binary_position(0.62, 0.50, fee, lim, depth=40)
    assert thin["binding"] == "depth" and thin["contracts"] == 40
    none = sz.size_binary_position(0.515, 0.50, fee, lim)
    assert none["contracts"] == 0 and none["binding"] == "min_edge"


def test_portfolio_kelly_matches_single_bet_and_scipy():
    q, c = 0.6, 0.5
    R = np.array([[(1 - c) / c], [-1.0]])
    one = sz.portfolio_kelly(R, weights=[q, 1 - q])
    assert one["fractions"][0] == pytest.approx(sz.kelly_fraction(q, c), abs=1e-4)
    rng = np.random.default_rng(4)
    p = np.array([0.55, 0.62, 0.4])
    cost = np.array([0.5, 0.55, 0.33])
    Rcorr = np.array([[1, 0.6, 0.3], [0.6, 1, 0.2], [0.3, 0.2, 1]])
    E = mc.correlated_binaries(p, Rcorr, 20000, rng).astype(float)
    ret = (E - cost) / cost
    ours = sz.portfolio_kelly(ret, budget=1.0)
    obj = lambda s: -np.mean(np.log(1 + ret @ s))
    ref = minimize(obj, np.full(3, 0.05), method="SLSQP", bounds=[(0, 1)] * 3,
                   constraints={"type": "ineq", "fun": lambda s: 1 - s.sum()}, options={"ftol": 1e-12})
    assert -ours["growth"] <= ref.fun + 1e-7
    assert np.allclose(ours["fractions"], ref.x, atol=5e-3)

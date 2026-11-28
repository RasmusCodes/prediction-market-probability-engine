import math

import numpy as np
import pytest
from scipy import special as sp

from pmpe.core import special as s


def test_norm_cdf_matches_scipy_including_tails():
    x = np.concatenate([np.linspace(-37, 37, 1481), [-8.5, -3.0000001, 2.9999999, 3.0, 5.5]])
    ours = s.norm_cdf(x)
    ref = sp.ndtr(x)
    # absolute accuracy everywhere, relative accuracy in the lower tail
    assert np.max(np.abs(ours - ref)) < 2e-15
    lower = x < -3
    assert np.max(np.abs(ours[lower] / ref[lower] - 1)) < 1e-12


def test_norm_logcdf_far_tail():
    for v in [-5.0, -10.0, -30.0, -40.0]:
        assert s.norm_logcdf(v) == pytest.approx(sp.log_ndtr(v), rel=1e-10)


def test_norm_ppf_matches_scipy():
    p = np.concatenate([np.logspace(-300, -1, 300), np.linspace(0.01, 0.99, 99), 1 - np.logspace(-15, -2, 50)])
    ours = s.norm_ppf(p)
    ref = sp.ndtri(p)
    rel = np.abs(ours - ref) / np.maximum(1.0, np.abs(ref))
    assert np.max(rel) < 1e-12
    assert s.norm_ppf(0.5) == pytest.approx(0.0, abs=1e-15)


def test_lgamma_and_betainc():
    for x in [0.1, 0.5, 1.0, 2.5, 10.0, 171.3, 1e4]:
        assert s.lgamma(x) == pytest.approx(math.lgamma(x), rel=1e-13, abs=1e-13)
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, b = rng.uniform(0.2, 60, 2)
        x = rng.uniform(0, 1)
        assert s.betainc(a, b, x) == pytest.approx(sp.betainc(a, b, x), abs=1e-12)
    for a, b, q in [(2, 3, 0.05), (0.5, 0.5, 0.9), (30, 70, 0.5), (1.5, 400, 0.99)]:
        assert s.betaincinv(a, b, q) == pytest.approx(sp.betaincinv(a, b, q), abs=1e-11)


def test_logistic_helpers_are_stable():
    assert s.expit(800.0) == 1.0 and s.expit(-800.0) == pytest.approx(0.0, abs=1e-300)
    x = np.linspace(-30, 30, 61)
    assert np.allclose(s.expit(x), sp.expit(x), rtol=1e-14, atol=0)
    # round trip: exact enough where 1 - p is still representable; logit clips at 1e-12 by design
    xi = np.linspace(-20, 20, 41)
    assert np.allclose(s.logit(s.expit(xi)), xi, atol=1e-6)
    assert np.isfinite(s.logit(1.0)) and s.logit(1.0) == pytest.approx(-s.logit(0.0))
    assert s.logsumexp([1000.0, 1000.0]) == pytest.approx(1000.0 + math.log(2))
    assert np.allclose(s.log1pexp(x), np.logaddexp(0, x))

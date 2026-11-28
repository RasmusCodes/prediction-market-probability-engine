import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression

from pmpe.core import calibration as cal
from pmpe.core.special import expit, logit


def miscalibrated(n=20000, slope=0.5, intercept=0.3, seed=0):
    """Forecasts whose true calibration map is logit q = intercept + slope * logit p (known answer)."""
    rng = np.random.default_rng(seed)
    p = expit(rng.normal(0, 1.6, n))
    q = expit(intercept + slope * logit(p))
    y = (rng.random(n) < q).astype(float)
    return p, y, q


def test_pava_matches_sklearn_isotonic():
    rng = np.random.default_rng(1)
    x = np.sort(rng.random(500))
    y = (rng.random(500) < x).astype(float)
    ours = cal.pava(y)
    ref = IsotonicRegression().fit_transform(np.arange(500), y)
    assert np.allclose(ours, ref, atol=1e-12)
    assert np.all(np.diff(ours) >= -1e-15)


def test_isotonic_calibrator_with_ties_matches_sklearn():
    rng = np.random.default_rng(2)
    p = np.round(rng.random(3000), 2)
    y = (rng.random(3000) < p ** 1.5).astype(float)
    ours = cal.IsotonicCalibrator().fit(p, y).predict(p)
    ref = IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(p)
    assert np.max(np.abs(ours - ref)) < 1e-10


def test_platt_recovers_known_slope_and_matches_statsmodels():
    p, y, _ = miscalibrated()
    c = cal.PlattCalibrator().fit(p, y)
    assert c.b_ == pytest.approx(0.5, abs=0.05)
    assert c.a_ == pytest.approx(0.3, abs=0.05)
    X = sm.add_constant(logit(p))
    ref = sm.Logit(y, X).fit(disp=0)
    assert np.allclose([c.a_, c.b_], ref.params, atol=1e-7)
    assert np.allclose(np.sqrt(np.diag(c.cov_)), ref.bse, rtol=1e-5)


def test_recalibration_improves_out_of_sample_log_loss():
    from pmpe.core.scoring import log_loss
    p, y, q = miscalibrated(seed=4)
    tr, te = slice(0, 10000), slice(10000, None)
    for C in (cal.PlattCalibrator(), cal.BetaCalibrator(), cal.IsotonicCalibrator()):
        C.fit(p[tr], y[tr])
        assert log_loss(C.predict(p[te]), y[te]) < log_loss(p[te], y[te])
    # nothing beats the truth
    assert log_loss(q[te], y[te]) <= log_loss(cal.PlattCalibrator().fit(p[tr], y[tr]).predict(p[te]), y[te]) + 1e-3


def test_calibration_tests_behave_under_null_and_alternative():
    rng = np.random.default_rng(5)
    zs = []
    for _ in range(200):
        p = rng.random(400)
        y = (rng.random(400) < p).astype(float)
        zs.append(cal.spiegelhalter_z(p, y)["z"])
    zs = np.array(zs)
    assert abs(zs.mean()) < 0.25 and 0.8 < zs.std() < 1.2
    p, y, _ = miscalibrated(n=5000)
    assert abs(cal.spiegelhalter_z(p, y)["z"]) > 3
    assert cal.hosmer_lemeshow(p, y)["p_value"] < 0.01


def test_reliability_table_and_bands():
    p, y, _ = miscalibrated(slope=1.0, intercept=0.0, n=8000, seed=8)  # perfectly calibrated
    rows = cal.reliability_table(p, y, n_bins=10)
    assert sum(r["n"] for r in rows) == 8000
    inside = sum(r["freq_lo"] <= r["mean_p"] <= r["freq_hi"] for r in rows)
    assert inside >= 8
    bands = cal.consistency_bands(p, n_bins=10)
    assert all(b["band_lo"] <= b["mean_p"] <= b["band_hi"] for b in bands)
    assert cal.ece(p, y) < 0.03

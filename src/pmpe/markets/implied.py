"""What does a market price say about the probability? Several answers, none of them "exactly p".

* The mid (bid + ask)/2 is the usual point estimate; the microprice weights the side with more size against it
  (an order-book imbalance signal).
* The no-trade band. A risk-neutral trader buys YES only if q > ask + fee and sells only if q < bid - fee, so the
  quote is consistent with any belief in [bid - fee, ask + fee]. Wide spreads mean the price pins the probability
  down only loosely.
* Exclusive outcome sets (Fed: cut/hold/hike; CPI brackets) usually sum to more than one at the asks (the
  "overround"). De-vigging spreads that excess back: multiplicative (normalise), additive, power (find k with
  sum p_i^k = 1) or Shin's model (an insider-trading model that removes more margin from long shots).
* Systematic bias. Prices are not unbiased probabilities: long shots tend to be overpriced in many venues, and
  thin markets are compressed toward 50%. A calibration map p -> q learned on resolved markets of the same kind,
  out of sample, is the honest way to turn a price into a probability estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from ..core.calibration import PlattCalibrator
from ..core.special import expit, logit

__all__ = ["Quote", "mid", "microprice", "no_trade_band", "devig", "MarketCalibrator", "market_probability"]


@dataclass
class Quote:
    bid: float | None
    ask: float | None
    bid_size: float | None = None
    ask_size: float | None = None
    last: float | None = None
    volume_24h: float | None = None
    open_interest: float | None = None
    ts: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def two_sided(self) -> bool:
        return self.bid is not None and self.ask is not None and 0 < self.bid < self.ask < 1

    @property
    def spread(self) -> float | None:
        return (self.ask - self.bid) if self.two_sided else None


def mid(q: Quote) -> float | None:
    if q.two_sided:
        return 0.5 * (q.bid + q.ask)
    return q.last


def microprice(q: Quote) -> float | None:
    if not q.two_sided or not q.bid_size or not q.ask_size:
        return mid(q)
    return (q.ask * q.bid_size + q.bid * q.ask_size) / (q.bid_size + q.ask_size)


def no_trade_band(q: Quote, fee) -> tuple[float, float] | None:
    """Beliefs for which neither buying YES at the ask nor selling at the bid has positive expected value."""
    if not q.two_sided:
        return None
    return q.bid - fee.taker(q.bid, 100) / 100.0, q.ask + fee.taker(q.ask, 100) / 100.0


def _shin(pi: np.ndarray) -> np.ndarray:
    S = pi.sum()

    def probs(z):
        return (np.sqrt(z * z + 4 * (1 - z) * pi * pi / S) - z) / (2 * (1 - z))

    lo, hi = 0.0, 0.999
    for _ in range(200):
        z = 0.5 * (lo + hi)
        if probs(z).sum() > 1:
            lo = z
        else:
            hi = z
    return probs(0.5 * (lo + hi))


def devig(prices, method: str = "multiplicative") -> np.ndarray:
    """Turn the prices of an exhaustive set of exclusive outcomes into probabilities summing to one."""
    pi = np.asarray(prices, dtype=float)
    if method == "multiplicative":
        return pi / pi.sum()
    if method == "additive":
        return pi - (pi.sum() - 1.0) / pi.size
    if method == "power":
        lo, hi = 0.01, 100.0
        for _ in range(200):
            k = math.sqrt(lo * hi)
            if np.sum(pi ** k) > 1:
                lo = k
            else:
                hi = k
        p = pi ** math.sqrt(lo * hi)
        return p / p.sum()
    if method == "shin":
        p = _shin(pi)
        return p / p.sum()
    raise ValueError(method)


class MarketCalibrator:
    """Map a market price to a probability with a logistic recalibration fitted on resolved markets.

    The fit is shrunk toward the identity map (ridge on the deviation), so with little data it barely moves
    the price. Fit only on markets resolved BEFORE the ones it is applied to.
    """

    def __init__(self, l2: float = 5.0):
        self.cal = PlattCalibrator(l2=l2, shrink_to_identity=True)
        self.fitted = False

    def fit(self, prices, outcomes):
        self.cal.fit(np.clip(prices, 0.01, 0.99), outcomes)
        self.fitted = True
        return self

    def __call__(self, price):
        if not self.fitted:
            return np.asarray(price, dtype=float)
        return self.cal.predict(np.clip(price, 0.005, 0.995))

    def describe(self) -> dict:
        return {"intercept": getattr(self.cal, "a_", 0.0), "slope": getattr(self.cal, "b_", 1.0)}


def market_probability(q: Quote, calibrator: MarketCalibrator | None = None, method: str = "mid") -> dict:
    """Point estimate of the probability implied by a quote, raw and calibrated."""
    raw = microprice(q) if method == "microprice" else mid(q)
    if raw is None:
        return {"raw": None, "calibrated": None}
    cal = float(calibrator(raw)) if calibrator is not None else raw
    return {"raw": float(raw), "calibrated": cal, "method": method,
            "logit_shift": float(logit(cal) - logit(raw)) if raw not in (0, 1) else 0.0}


_ = expit

"""Contract conventions: payouts, fees and settlement rules.

A market price is only comparable with a model probability once both refer to the SAME event. The contract terms
decide what that event is:

* Rounding. Kalshi's CPI contracts settle on the month-over-month change "as first published by the BLS", which is
  rounded to one decimal. "Above 0.2%" therefore means the published 0.3% or more, i.e. an unrounded change of at
  least 0.25%. A model of the unrounded change must be evaluated at K + 0.05, not at K.
* Strict vs weak inequalities ("above" vs "at or above") matter whenever the published value is discrete.
* First print vs revised data. Payrolls, GDP and CPI are revised; contracts settle on a stated release.
* Void / scalar settlements. Some contracts settle at a non-binary value (Kalshi sports props on players who did not
  play settle "scalar"; Polymarket can resolve 50-50). Scoring must use the venue's settlement value.
* Fees. Kalshi charges roundup(rate x C x P x (1 - P)) dollars per fill, rate 0.07 for takers (0.0175 for makers on
  series that charge makers); the series ``fee_multiplier`` scales the rate. Rounding per fill makes single
  contracts expensive: one contract at 50c costs 2c in fees, not 1.75c. Verify the schedule before relying on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

__all__ = ["FeeModel", "KalshiFee", "ProportionalFee", "ZeroFee", "SettlementRule", "Contract",
           "threshold_probability", "kalshi_fee_from_series"]


class FeeModel:
    name = "zero"

    def taker(self, price: float, contracts: float) -> float:
        return 0.0

    def maker(self, price: float, contracts: float) -> float:
        return 0.0

    def to_dict(self) -> dict:
        return {"name": self.name}


@dataclass
class ZeroFee(FeeModel):
    name: str = "zero"


@dataclass
class KalshiFee(FeeModel):
    taker_rate: float = 0.07
    maker_rate: float = 0.0
    name: str = "kalshi_quadratic"

    @staticmethod
    def _fee(rate: float, price: float, contracts: float) -> float:
        if rate <= 0 or contracts <= 0:
            return 0.0
        cents = rate * contracts * price * (1.0 - price) * 100.0
        return math.ceil(cents - 1e-9) / 100.0

    def taker(self, price: float, contracts: float) -> float:
        return self._fee(self.taker_rate, price, contracts)

    def maker(self, price: float, contracts: float) -> float:
        return self._fee(self.maker_rate, price, contracts)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProportionalFee(FeeModel):
    """fee = rate x contracts x min(p, 1 - p), rounded up to the cent; rate 0 by default (most Polymarket markets)."""
    rate: float = 0.0
    name: str = "proportional"

    def taker(self, price: float, contracts: float) -> float:
        if self.rate <= 0 or contracts <= 0:
            return 0.0
        return math.ceil(self.rate * contracts * min(price, 1 - price) * 100.0 - 1e-9) / 100.0

    def to_dict(self) -> dict:
        return asdict(self)


def kalshi_fee_from_series(series: dict) -> KalshiFee:
    """Build the fee model from a Kalshi /series record (fee_type, fee_multiplier)."""
    mult = float(series.get("fee_multiplier") or 1.0)
    ftype = series.get("fee_type") or "quadratic"
    maker = 0.0175 * mult if ftype == "quadratic_with_maker_fees" else 0.0
    return KalshiFee(taker_rate=0.07 * mult, maker_rate=maker)


@dataclass
class SettlementRule:
    """How the underlying number maps to a payout.

    comparator: 'gt' (above), 'ge' (at or above), 'lt', 'le', 'between' (lower <= x <= upper, both inclusive after
    rounding). ``decimals`` is the precision of the published value (1 for CPI % changes, 0 for payrolls in
    thousands, ...). None means the underlying is continuous and unrounded.
    """
    source: str
    measure: str
    comparator: str
    strike: float | None = None
    lower: float | None = None
    upper: float | None = None
    decimals: int | None = None
    release: str = "first print"
    notes: str = ""

    def pays(self, value: float) -> bool:
        v = round(value, self.decimals) if self.decimals is not None else value
        c = self.comparator
        if c == "gt":
            return v > self.strike
        if c == "ge":
            return v >= self.strike
        if c == "lt":
            return v < self.strike
        if c == "le":
            return v <= self.strike
        if c == "between":
            return self.lower <= v <= self.upper
        raise ValueError(c)


def threshold_probability(cdf, rule: SettlementRule) -> float:
    """P(contract pays) for an underlying with continuous predictive CDF ``cdf``, honouring the rounding rule.

    With half-unit h = 10^-decimals / 2:  round(x) > K  <=>  x >= K + h  (strictly above K means the next published
    value up), round(x) >= K <=> x >= K - h, round(x) < K <=> x < K - h, round(x) <= K <=> x < K + h, and
    L <= round(x) <= U <=> L - h <= x < U + h.
    """
    h = 0.0 if rule.decimals is None else 0.5 * 10.0 ** (-rule.decimals)
    c = rule.comparator
    if c == "gt":
        return 1.0 - cdf(rule.strike + h)
    if c == "ge":
        return 1.0 - cdf(rule.strike - h)
    if c == "lt":
        return cdf(rule.strike - h)
    if c == "le":
        return cdf(rule.strike + h)
    if c == "between":
        return cdf(rule.upper + h) - cdf(rule.lower - h)
    raise ValueError(c)


@dataclass
class Contract:
    venue: str
    ticker: str
    title: str
    event_id: str
    domain: str
    rule: SettlementRule | None = None
    fee: FeeModel = field(default_factory=ZeroFee)
    payout: float = 1.0
    tick: float = 0.01
    close_time: str | None = None
    rules_text: str = ""
    possible_results: tuple = ("yes", "no")

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("rule", "fee")}
        d["rule"] = asdict(self.rule) if self.rule else None
        d["fee"] = self.fee.to_dict()
        return d

import json

import numpy as np
import pytest

from pmpe.core.special import norm_cdf
from pmpe.ledger import Ledger
from pmpe.markets.compare import compare_model_to_market
from pmpe.markets.contracts import KalshiFee, SettlementRule, kalshi_fee_from_series, threshold_probability
from pmpe.markets.implied import MarketCalibrator, Quote, devig, microprice, no_trade_band


def test_kalshi_fee_rounding():
    f = KalshiFee()
    assert f.taker(0.50, 1) == pytest.approx(0.02)      # 1.75c rounds up to 2c
    assert f.taker(0.50, 100) == pytest.approx(1.75)
    assert f.taker(0.10, 1) == pytest.approx(0.01)
    assert f.taker(0.97, 10) == pytest.approx(0.03)     # 0.07*10*0.97*0.03 = 2.04c -> 3c
    m = kalshi_fee_from_series({"fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1})
    assert m.maker(0.5, 100) == pytest.approx(0.44)      # 0.0175*100*0.25 = 43.75c -> 44c


def test_rounding_rule_shifts_the_threshold():
    # CPI MoM above 0.2% settles on the published one-decimal value: needs an unrounded change >= 0.25%
    rule = SettlementRule("BLS", "CPI-U SA MoM %", "gt", strike=0.2, decimals=1)
    cdf = lambda x: float(norm_cdf((x - 0.24) / 0.1))
    assert threshold_probability(cdf, rule) == pytest.approx(1 - cdf(0.25))
    assert threshold_probability(cdf, rule) < 1 - cdf(0.2)
    assert rule.pays(0.3) and not rule.pays(0.2)
    between = SettlementRule("BLS", "x", "between", lower=0.2, upper=0.3, decimals=1)
    assert threshold_probability(cdf, between) == pytest.approx(cdf(0.35) - cdf(0.15))


def test_devig_methods():
    prices = np.array([0.60, 0.30, 0.15])  # overround 1.05
    for m in ["multiplicative", "additive", "power", "shin"]:
        p = devig(prices, m)
        assert p.sum() == pytest.approx(1.0)
    shin = devig(prices, "shin")
    mult = devig(prices, "multiplicative")
    assert shin[2] < mult[2]  # Shin takes more margin from the long shot


def test_quote_estimators_and_band():
    q = Quote(bid=0.40, ask=0.44, bid_size=900, ask_size=100)
    assert microprice(q) == pytest.approx((0.44 * 900 + 0.40 * 100) / 1000)
    lo, hi = no_trade_band(q, KalshiFee())
    assert lo < 0.40 and hi > 0.44


def test_compare_model_to_market():
    q = Quote(bid=0.40, ask=0.44, bid_size=500, ask_size=500, volume_24h=5000)
    fee = KalshiFee()
    inside = compare_model_to_market(0.45, q, fee)
    assert inside["best_side"] is None          # 1c above the ask does not cover the fee
    yes = compare_model_to_market(0.55, q, fee, q_sd_logit=0.3)
    assert yes["best_side"] == "yes"
    assert yes["ev_buy_yes"] == pytest.approx(0.55 - 0.44 - fee.taker(0.44, 100) / 100)
    assert 0.5 < yes["p_edge_positive"] < 1.0
    no = compare_model_to_market(0.30, q, fee)
    assert no["best_side"] == "no" and no["ev_buy_no"] == pytest.approx(0.40 - 0.30 - fee.taker(0.60, 100) / 100)


def test_market_calibrator_shrinks_toward_identity_with_little_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 30)
    y = (rng.random(30) < p).astype(float)
    mc = MarketCalibrator(l2=50.0).fit(p, y)
    d = mc.describe()
    assert abs(d["slope"] - 1) < 0.3 and abs(d["intercept"]) < 0.3


def _ledger(tmp_path):
    led = Ledger(tmp_path / "f.jsonl")
    settle = {"source": "BLS", "rule": "MoM > 0.2 (rounded)"}
    led.add_forecast(event_id="CPI-26NOV-0.2", question="CPI MoM > 0.2%?", domain="macro", p=0.62,
                     close_time="2026-12-10T13:30:00Z", settlement=settle, sources=[{"name": "nowcast", "p": 0.6}],
                     aggregator="dependence_adjusted_bayes", model_version="test", market={"mid": 0.58},
                     ts="2026-12-01T12:00:00Z")
    led.add_forecast(event_id="EV-2", question="?", domain="macro", p=0.2, close_time="2026-12-02T00:00:00Z",
                     settlement=settle, sources=[], aggregator="x", model_version="test", ts="2026-12-03T00:00:00Z")
    led.add_resolution(event_id="CPI-26NOV-0.2", outcome=1, source="Kalshi result", ts="2026-12-10T14:00:00Z")
    led.add_resolution(event_id="EV-2", outcome=0, source="x", ts="2026-12-10T14:00:01Z")
    return led


def test_ledger_chain_verifies_and_scores(tmp_path):
    led = _ledger(tmp_path)
    v = led.verify()
    assert v["ok"] and v["records"] == 4
    rows = led.scored()
    assert rows[1]["late"] is True                       # forecast made after close is flagged
    s = led.summary()
    assert s["resolved_scored"] == 1
    assert s["brier"] == pytest.approx((0.62 - 1) ** 2)
    assert s["brier_market"] == pytest.approx((0.58 - 1) ** 2)


def test_ledger_detects_tampering(tmp_path):
    led = _ledger(tmp_path)
    lines = led.path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["p"] = 0.9  # retroactively "improve" a forecast
    lines[0] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    led.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v = led.verify()
    assert not v["ok"] and v["problems"][0]["seq"] == 0
    # deleting a record also breaks the chain
    led2 = _ledger(tmp_path / "b")
    lines = led2.path.read_text(encoding="utf-8").splitlines()
    led2.path.write_text("\n".join(lines[:1] + lines[2:]) + "\n", encoding="utf-8")
    assert not led2.verify()["ok"]


def test_ledger_refuses_double_resolution_and_backdating(tmp_path):
    led = _ledger(tmp_path)
    with pytest.raises(Exception):
        led.add_resolution(event_id="CPI-26NOV-0.2", outcome=0, source="again")
    with pytest.raises(Exception):
        led.add_note("backdated", ts="2020-01-01T00:00:00Z")

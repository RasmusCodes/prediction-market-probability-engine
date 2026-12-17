"""Risk guard: hard limits that config can only tighten, one isolated rejection per check, kill switch, logging."""
import dataclasses
import logging

import pytest

from kalshi_fakes import TICKER
from pmpe.execution.risk import (HARD_LIMITS, SIZE_CHECKS, AccountState, OpenOrder, OrderIntent, Position,
                                 RiskConfigError, RiskGuard, RiskLimits, limits_from_mapping, load_limits)
from pmpe.paths import REPO

ALL_CHECKS = ["kill_switch", "limit_order_only", "valid_order", *SIZE_CHECKS, "max_daily_loss_usd",
              "duplicate_order", "opposing_order"]


def guard(tmp_path, limits=None, sink=None):
    return RiskGuard(limits or RiskLimits(), tmp_path / "STOP_TRADING", sink=sink)


def good(**over):
    """Buy 5 YES at 0.40 with P(YES) 0.60: fee 0.09 (0.07 x 5 x 0.4 x 0.6 = 0.084, rounded up), cost $2.09,
    edge 0.182 per contract, quarter-Kelly cap 0.25 x 0.3127 x $100 = $7.82."""
    kw = dict(ticker=TICKER, side="yes", count=5, limit_price=0.40, p_yes=0.60)
    kw.update(over)
    return OrderIntent(**kw)


# ------------------------------------------------------------------------------------------------ limits config
def test_defaults_are_the_specified_limits():
    assert HARD_LIMITS == {"max_bankroll_usd": 100.0, "max_position_usd": 10.0, "max_open_exposure_usd": 80.0,
                           "max_daily_loss_usd": 15.0, "min_edge_after_fees": 0.04, "kelly_fraction": 0.25,
                           "limit_orders_only": True}
    assert RiskLimits().to_dict() == HARD_LIMITS


def test_the_shipped_config_equals_the_defaults():
    pytest.importorskip("yaml")
    assert load_limits(REPO / "config" / "risk_limits.yaml") == RiskLimits()


def test_a_missing_or_empty_config_gives_the_defaults(tmp_path):
    pytest.importorskip("yaml")
    assert load_limits(tmp_path / "missing.yaml") == RiskLimits()
    assert load_limits(None) == RiskLimits()
    (tmp_path / "empty.yaml").write_text("# nothing set\n", encoding="utf-8")
    assert load_limits(tmp_path / "empty.yaml") == RiskLimits()


def test_the_config_may_tighten_every_limit(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "risk.yaml"
    p.write_text("max_bankroll_usd: 50\nmax_position_usd: 5\nmax_open_exposure_usd: 40\nmax_daily_loss_usd: 7.5\n"
                 "min_edge_after_fees: 0.06\nkelly_fraction: 0.1\nlimit_orders_only: true\n", encoding="utf-8")
    assert load_limits(p) == RiskLimits(max_bankroll_usd=50.0, max_position_usd=5.0, max_open_exposure_usd=40.0,
                                        max_daily_loss_usd=7.5, min_edge_after_fees=0.06, kelly_fraction=0.1)


@pytest.mark.parametrize("data, needle", [
    ({"max_bankroll_usd": 1000}, "only tighten"),
    ({"max_position_usd": 10.01}, "only tighten"),
    ({"max_open_exposure_usd": 81}, "only tighten"),
    ({"max_daily_loss_usd": 16}, "only tighten"),
    ({"kelly_fraction": 0.5}, "only tighten"),
    ({"max_position_usd": 0}, "outside"),
    ({"max_daily_loss_usd": -5}, "outside"),
    ({"min_edge_after_fees": 0.01}, "hard floor"),
    ({"min_edge_after_fees": 1.0}, "hard floor"),
    ({"limit_orders_only": False}, "limit_orders_only must be true"),
    ({"limit_orders_only": "yes"}, "limit_orders_only must be true"),
    ({"max_loss_usd": 10}, "unknown key"),
    ({"max_position_usd": "5"}, "plain number"),
    ({"max_position_usd": True}, "plain number"),
    ({"max_position_usd": float("nan")}, "plain number"),
    ({"max_position_usd": float("inf")}, "plain number"),
    ({"max_position_usd": 10, "max_open_exposure_usd": 5}, "max_position_usd must not exceed"),
    ({"max_open_exposure_usd": 80, "max_bankroll_usd": 50}, "max_open_exposure_usd must not exceed"),
    ([("max_position_usd", 5)], "expected a mapping"),
])
def test_configs_that_loosen_or_garble_a_limit_are_refused(data, needle):
    with pytest.raises(RiskConfigError, match=needle):
        limits_from_mapping(data)


def test_a_loosening_yaml_file_is_refused(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "risk.yaml"
    p.write_text("max_position_usd: 50\nlimit_orders_only: no\n", encoding="utf-8")    # YAML reads "no" as false
    with pytest.raises(RiskConfigError) as e:
        load_limits(p)
    assert "max_position_usd" in str(e.value) and "limit_orders_only" in str(e.value)
    p.write_text("max_position_usd: [unclosed\n", encoding="utf-8")
    with pytest.raises(RiskConfigError, match="not valid YAML"):
        load_limits(p)


def test_limits_cannot_be_changed_at_run_time():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RiskLimits().max_position_usd = 1000.0


# ------------------------------------------------------------------------------------------------ decisions
def test_a_good_order_passes_every_check(tmp_path):
    d = guard(tmp_path).check(good(), AccountState())
    assert d.allowed and not d.reasons and [c.name for c in d.checks] == ALL_CHECKS
    assert good().fee() == pytest.approx(0.09) and good().cost_usd() == pytest.approx(2.09)


def test_the_kill_switch_refuses_everything(tmp_path):
    (tmp_path / "STOP_TRADING").write_text("", encoding="utf-8")
    d = guard(tmp_path).check(good(), AccountState())
    assert not d.allowed and d.failed == {"kill_switch"} and "all new orders refused" in d.reasons[0]
    (tmp_path / "STOP_TRADING").unlink()
    assert guard(tmp_path).check(good(), AccountState()).allowed


@pytest.mark.parametrize("over", [dict(order_type="market", limit_price=None), dict(order_type="market"),
                                  dict(limit_price=None)])
def test_market_orders_are_rejected(tmp_path, over):
    d = guard(tmp_path).check(good(**over), AccountState())
    assert not d.allowed and "limit_order_only" in d.failed
    assert d.failed <= {"limit_order_only", *SIZE_CHECKS}             # sizes are not evaluated, so they fail too


@pytest.mark.parametrize("over, needle", [
    (dict(limit_price=0.995), "outside 0.01-0.99"),
    (dict(limit_price=0.0), "outside 0.01-0.99"),
    (dict(count=0), "whole number"),
    (dict(count=2.5), "whole number"),
    (dict(count=True), "whole number"),
    (dict(side="maybe"), "not yes or no"),
    (dict(p_yes=1.0), "not inside (0, 1)"),
    (dict(ticker=""), "no ticker"),
])
def test_malformed_orders_are_rejected(tmp_path, over, needle):
    d = guard(tmp_path).check(good(**over), AccountState())
    assert not d.allowed and d.failed == {"valid_order", *SIZE_CHECKS}
    assert needle in next(c.detail for c in d.checks if c.name == "valid_order")


def test_min_edge_after_fees(tmp_path):
    # 1 contract at 0.40: fee 0.02 (0.0168 rounded up), so all-in 0.42; p 0.45 leaves 0.03 < 0.04
    d = guard(tmp_path).check(good(count=1, p_yes=0.45), AccountState())
    assert d.failed == {"min_edge_after_fees"} and "edge +0.0300" in d.reasons[0]
    assert guard(tmp_path).check(good(count=1, p_yes=0.46), AccountState()).allowed       # exactly 0.04 passes
    tight = RiskLimits(min_edge_after_fees=0.05)
    assert guard(tmp_path, tight).check(good(count=1, p_yes=0.46), AccountState()).failed == {"min_edge_after_fees"}


def test_min_edge_counts_the_fee_on_the_no_side(tmp_path):
    # buy 1 NO at 0.60 (YES bid 0.40) with P(YES) 0.35: q 0.65, all-in 0.62, edge 0.03
    d = guard(tmp_path).check(good(side="no", count=1, limit_price=0.60, p_yes=0.35), AccountState())
    assert d.failed == {"min_edge_after_fees"}


def test_kelly_fraction(tmp_path):
    # 20 at 0.40: cost $8.34 (fee 0.34) > 0.25 x (0.6 - 0.417) / 0.583 x $100 = $7.85, yet inside the $10 position cap
    d = guard(tmp_path).check(good(count=20), AccountState())
    assert d.failed == {"kelly_fraction"} and "$7.85" in d.reasons[0]
    assert guard(tmp_path).check(good(count=18), AccountState()).allowed           # 18: $7.51 fits


def test_kelly_uses_the_smaller_bankroll_when_the_account_holds_less(tmp_path):
    poor = AccountState(cash_usd=20.0)                                    # bankroll $20: cap 0.25 x 0.3127 x 20 = $1.56
    assert guard(tmp_path).check(good(), poor).failed == {"kelly_fraction"}


def test_max_position_per_ticker(tmp_path):
    state = AccountState(positions=(Position(TICKER, "yes", 22, 9.0),))   # $9 + $2.09 > $10
    d = guard(tmp_path).check(good(), state)
    assert d.failed == {"max_position_usd"} and "$9.00 already on" in d.reasons[0]
    other = AccountState(positions=(Position("KXOTHER-26DEC31-T1", "yes", 22, 9.0),))
    assert guard(tmp_path).check(good(), other).allowed                   # another ticker does not count


def test_open_orders_count_towards_the_position(tmp_path):
    state = AccountState(open_orders=(OpenOrder(TICKER, "yes", 20, 0.42, status="unknown"),))   # $8.40 open
    assert guard(tmp_path).check(good(), state).failed == {"max_position_usd", "duplicate_order"}


def test_max_open_exposure(tmp_path):
    state = AccountState(positions=(Position("KXOTHER-26DEC31-T1", "yes", 150, 79.0),))   # $79 + $2.09 > $80
    d = guard(tmp_path).check(good(), state)
    assert d.failed == {"max_open_exposure_usd"} and "open $79.00" in d.reasons[0]


def test_max_bankroll_by_cash(tmp_path):
    # $60 committed elsewhere and $2.00 cash: bankroll $62 keeps Kelly at $4.85, but the order costs more than the cash
    state = AccountState(positions=(Position("KXOTHER-26DEC31-T1", "yes", 100, 60.0),), cash_usd=2.0)
    d = guard(tmp_path).check(good(), state)
    assert d.failed == {"max_bankroll_usd"} and "cash $2.00" in d.reasons[0]


def test_max_bankroll_by_committed_capital(tmp_path):
    limits = RiskLimits(max_bankroll_usd=50.0, max_open_exposure_usd=50.0)
    state = AccountState(positions=(Position("KXOTHER-26DEC31-T1", "yes", 100, 49.0),))
    assert guard(tmp_path, limits).check(good(), state).failed == {"max_open_exposure_usd", "max_bankroll_usd"}


def test_max_daily_loss(tmp_path):
    d = guard(tmp_path).check(good(), AccountState(realized_pnl_today_usd=-15.0))
    assert d.failed == {"max_daily_loss_usd"} and "trading stops at -$15.00" in d.reasons[0]
    assert guard(tmp_path).check(good(), AccountState(realized_pnl_today_usd=-14.99)).allowed
    assert guard(tmp_path).check(good(), AccountState(realized_pnl_today_usd=+50.0)).allowed


def test_duplicate_orders_are_blocked(tmp_path):
    state = AccountState(open_orders=(OpenOrder(TICKER, "yes", 3, 0.40),))
    d = guard(tmp_path).check(good(), state)
    assert d.failed == {"duplicate_order"} and "1 open yes order(s)" in d.reasons[0]


@pytest.mark.parametrize("state", [
    AccountState(open_orders=(OpenOrder(TICKER, "no", 3, 0.60),)),
    AccountState(positions=(Position(TICKER, "no", 3, 1.80),)),
])
def test_opposing_orders_and_positions_are_blocked(tmp_path, state):
    d = guard(tmp_path).check(good(), state)
    assert d.failed == {"opposing_order"}


def test_a_flat_position_on_the_other_side_does_not_block(tmp_path):
    state = AccountState(positions=(Position(TICKER, "no", 0, 0.0),))
    assert guard(tmp_path).check(good(), state).allowed


def test_every_failed_check_is_reported(tmp_path):
    (tmp_path / "STOP_TRADING").touch()
    state = AccountState(open_orders=(OpenOrder(TICKER, "yes", 1, 0.40),), realized_pnl_today_usd=-20.0)
    d = guard(tmp_path).check(good(count=20), state)
    assert d.failed == {"kill_switch", "kelly_fraction", "max_daily_loss_usd", "duplicate_order"}
    assert len(d.reasons) == 4 and all(": " in r for r in d.reasons)
    js = d.to_dict()
    assert js["allowed"] is False and len(js["checks"]) == len(ALL_CHECKS) and js["intent"]["count"] == 20
    assert {c["name"] for c in js["checks"] if not c["passed"]} == d.failed


def test_evaluate_logs_and_records_every_decision(tmp_path, caplog):
    seen = []
    g = guard(tmp_path, sink=seen.append)
    with caplog.at_level(logging.INFO, logger="pmpe.execution.risk"):
        ok = g.evaluate(good(), AccountState())
        bad = g.evaluate(good(), AccountState(realized_pnl_today_usd=-15.0))
    assert ok.allowed and not bad.allowed and seen == [ok, bad]
    msgs = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert ("INFO", f"risk ALLOW buy YES {TICKER} 5 @ 0.40: all {len(ALL_CHECKS)} checks passed") in msgs
    assert any(lvl == "WARNING" and m.startswith("risk REJECT") and "max_daily_loss_usd" in m for lvl, m in msgs)


def test_the_fee_is_never_below_kalshis_schedule():
    assert good(fee_usd=0.0).fee() == pytest.approx(0.09)        # a planner that forgot the fee cannot slip through
    assert good(fee_usd=0.50).fee() == pytest.approx(0.50)       # a higher expected fee is kept

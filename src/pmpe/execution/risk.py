"""Deterministic pre-trade risk guard: every order passes ``RiskGuard.evaluate`` before it can be sent.

Limits come from config/risk_limits.yaml. Missing keys take the defaults below, which are also hard ceilings: the
file may tighten a limit but never loosen it. A looser value, an unknown key, a value that is not a plain number, or
``limit_orders_only: false`` is a configuration error, and the caller refuses to start (fail closed). Nothing at run
time (command-line flags, environment variables, briefs) can change a limit; raising a ceiling means editing
``HARD_LIMITS`` here, a reviewed code change.

Every check is evaluated, so a rejection lists all of its reasons:

    kill_switch            the STOP_TRADING file is absent
    limit_order_only       a limit order with a price (market orders are rejected)
    valid_order            side yes/no, price 1-99 c, a whole number of contracts >= 1, probability inside (0, 1)
    min_edge_after_fees    p(side) - price - fee per contract >= min_edge_after_fees
    kelly_fraction         order cost <= kelly_fraction x full-Kelly fraction x bankroll
    max_position_usd       the ticker's positions at cost + its open orders + this order <= max_position_usd
    max_open_exposure_usd  all positions + all open orders + this order <= max_open_exposure_usd
    max_bankroll_usd       capital committed after the order <= max_bankroll_usd, and the order <= the cash balance
    max_daily_loss_usd     realized P&L since 00:00 UTC (settlements net of cost and fees) > -max_daily_loss_usd
    duplicate_order        no open order on the same ticker and side
    opposing_order         no open order or position on the other side of the same ticker

The cost of an order is its maximum loss: price x contracts plus the fee. The guard uses the larger of the intent's
fee and Kalshi's standard taker schedule (0.07 x C x P x (1 - P), rounded up to the cent), so an error upstream can
only make it stricter. The bankroll for Kelly is max_bankroll_usd, or less when the account holds less.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ..core.sizing import kelly_fraction as full_kelly_fraction
from ..markets.contracts import KalshiFee

__all__ = ["HARD_LIMITS", "SIZE_CHECKS", "RiskConfigError", "RiskLimits", "load_limits", "limits_from_mapping",
           "OrderIntent", "OpenOrder", "Position", "AccountState", "Check", "RiskDecision", "RiskGuard"]

log = logging.getLogger("pmpe.execution.risk")

HARD_LIMITS = {
    "max_bankroll_usd": 100.0,
    "max_position_usd": 10.0,
    "max_open_exposure_usd": 80.0,
    "max_daily_loss_usd": 15.0,
    "min_edge_after_fees": 0.04,
    "kelly_fraction": 0.25,
    "limit_orders_only": True,
}
_RAISE_ONLY = {"min_edge_after_fees"}       # the config may raise this floor; every other number it may only lower
SIZE_CHECKS = ("min_edge_after_fees", "kelly_fraction", "max_position_usd", "max_open_exposure_usd",
               "max_bankroll_usd")
STANDARD_FEE = KalshiFee()
EPS = 1e-9


class RiskConfigError(ValueError):
    """The risk config is missing a dependency, malformed, or tries to loosen a hard limit."""


@dataclass(frozen=True)
class RiskLimits:
    max_bankroll_usd: float = HARD_LIMITS["max_bankroll_usd"]
    max_position_usd: float = HARD_LIMITS["max_position_usd"]
    max_open_exposure_usd: float = HARD_LIMITS["max_open_exposure_usd"]
    max_daily_loss_usd: float = HARD_LIMITS["max_daily_loss_usd"]
    min_edge_after_fees: float = HARD_LIMITS["min_edge_after_fees"]
    kelly_fraction: float = HARD_LIMITS["kelly_fraction"]
    limit_orders_only: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def limits_from_mapping(data, source: str = "risk config") -> RiskLimits:
    """Validate a {limit: value} mapping against the hard ceilings; raises RiskConfigError listing every problem."""
    if not isinstance(data, dict):
        raise RiskConfigError(f"{source}: expected a mapping of limit: value")
    errors = []
    unknown = sorted(str(k) for k in data if k not in HARD_LIMITS)
    if unknown:
        errors.append(f"unknown key(s) {', '.join(unknown)}")
    values = dict(HARD_LIMITS)
    for key, v in data.items():
        if key not in HARD_LIMITS:
            continue
        if key == "limit_orders_only":
            if v is not True:
                errors.append("limit_orders_only must be true: market orders are never allowed")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append(f"{key} must be a plain number, got {v!r}")
            continue
        v, bound = float(v), HARD_LIMITS[key]
        if key in _RAISE_ONLY:
            if not bound <= v < 1.0:
                errors.append(f"{key} = {v:g} is below the hard floor {bound:g} (or not below 1)")
                continue
        elif not 0.0 < v <= bound:
            errors.append(f"{key} = {v:g} is outside (0, {bound:g}]: the config can only tighten HARD_LIMITS")
            continue
        values[key] = v
    if not errors:
        if values["max_position_usd"] > values["max_open_exposure_usd"]:
            errors.append("max_position_usd must not exceed max_open_exposure_usd")
        if values["max_open_exposure_usd"] > values["max_bankroll_usd"]:
            errors.append("max_open_exposure_usd must not exceed max_bankroll_usd")
        if values["max_daily_loss_usd"] > values["max_bankroll_usd"]:
            errors.append("max_daily_loss_usd must not exceed max_bankroll_usd")
    if errors:
        raise RiskConfigError(f"{source}: " + "; ".join(errors))
    return RiskLimits(**values)


def load_limits(path: str | Path | None) -> RiskLimits:
    """Limits from a YAML file; the built-in (hard) defaults when the file does not exist."""
    if path is None or not Path(path).exists():
        log.warning("risk config %s not found: using the built-in limits", path)
        return RiskLimits()
    try:
        import yaml
    except ImportError:
        raise RiskConfigError("PyYAML is needed to read the risk config: pip install -e .[exec]") from None
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise RiskConfigError(f"{path}: not valid YAML ({e})") from None
    return limits_from_mapping({} if data is None else data, source=str(path))


@dataclass(frozen=True)
class OrderIntent:
    """An order the planner wants to send. ``side`` "yes" buys YES; "no" buys NO (sells YES at 1 - limit_price)."""
    ticker: str
    side: str
    count: int
    limit_price: float | None         # dollars per contract of ``side``; None means a market order (always rejected)
    p_yes: float                      # model probability that the market settles YES
    fee_usd: float = 0.0              # fee the planner expects for the whole order
    order_type: str = "limit"
    forecast_hash: str | None = None

    @property
    def q(self) -> float:
        """Probability that the contract bought pays out."""
        return self.p_yes if self.side == "yes" else 1.0 - self.p_yes

    def fee(self) -> float:
        """The fee the guard charges: never less than Kalshi's standard taker schedule."""
        try:
            return max(float(self.fee_usd), STANDARD_FEE.taker(float(self.limit_price), int(self.count)))
        except (TypeError, ValueError):
            return float(self.fee_usd)

    def cost_usd(self) -> float:
        """Maximum loss: price x contracts + fee."""
        return self.count * float(self.limit_price) + self.fee()

    def describe(self) -> str:
        price = "market" if self.limit_price is None else f"{float(self.limit_price):.2f}"
        return f"buy {self.side.upper()} {self.ticker} {self.count} @ {price}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OpenOrder:
    ticker: str
    side: str                         # yes | no
    count: float                      # contracts still open
    price: float                      # dollars per contract of ``side``
    status: str = "resting"
    client_order_id: str | None = None

    @property
    def cost_usd(self) -> float:
        return self.count * self.price


@dataclass(frozen=True)
class Position:
    ticker: str
    side: str                         # yes | no
    contracts: float
    cost_usd: float                   # cost basis


@dataclass(frozen=True)
class AccountState:
    """What the guard needs to know about the account. ``cash_usd`` None means unknown (dry-run)."""
    open_orders: tuple = ()
    positions: tuple = ()
    realized_pnl_today_usd: float = 0.0
    cash_usd: float | None = None
    source: str = "paper"

    def exposure(self, ticker: str | None = None) -> float:
        """Positions at cost plus open orders at their limit price, for one ticker or all."""
        return (sum(p.cost_usd for p in self.positions if ticker in (None, p.ticker))
                + sum(o.cost_usd for o in self.open_orders if ticker in (None, o.ticker)))

    def bankroll(self, limits: RiskLimits) -> float:
        if self.cash_usd is None:
            return limits.max_bankroll_usd
        return max(0.0, min(limits.max_bankroll_usd, self.cash_usd + self.exposure()))


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    checks: tuple
    intent: OrderIntent
    ts: str

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]

    @property
    def failed(self) -> set[str]:
        return {c.name for c in self.checks if not c.passed}

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "ts": self.ts, "intent": self.intent.to_dict(),
                "checks": [asdict(c) for c in self.checks], "reasons": self.reasons}


class RiskGuard:
    """Applies the limits to an order intent and the account state. ``sink`` receives every decision (for storage)."""

    def __init__(self, limits: RiskLimits, kill_switch: str | Path,
                 sink: Callable[[RiskDecision], None] | None = None):
        self.limits = limits
        self.kill_switch = Path(kill_switch)
        self.sink = sink

    def kill_switch_on(self) -> bool:
        return self.kill_switch.exists()

    def check(self, intent: OrderIntent, state: AccountState) -> RiskDecision:
        """The decision without logging it (the planner uses this to size orders)."""
        L = self.limits
        checks: list[Check] = []

        def add(name: str, ok: bool, detail: str):
            checks.append(Check(name, bool(ok), detail))

        killed = self.kill_switch_on()
        add("kill_switch", not killed,
            f"{self.kill_switch.name} present: all new orders refused" if killed else f"{self.kill_switch.name} absent")
        is_limit = intent.order_type == "limit" and intent.limit_price is not None
        add("limit_order_only", is_limit, "limit order" if is_limit else
            f"{intent.order_type} order without a limit price: only limit orders are allowed")
        problems = []
        if not isinstance(intent.ticker, str) or not intent.ticker:
            problems.append("no ticker")
        if intent.side not in ("yes", "no"):
            problems.append(f"side {intent.side!r} is not yes or no")
        if isinstance(intent.count, bool) or not isinstance(intent.count, int) or intent.count < 1:
            problems.append(f"count {intent.count!r} is not a whole number of contracts >= 1")
        price = intent.limit_price
        if price is not None and (isinstance(price, bool) or not isinstance(price, (int, float))
                                  or not 0.01 - EPS <= price <= 0.99 + EPS):
            problems.append(f"price {price!r} is outside 0.01-0.99")
        p = intent.p_yes
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 < p < 1.0:
            problems.append(f"model probability {p!r} is not inside (0, 1)")
        add("valid_order", not problems, "; ".join(problems) or "ticker, side, price, count and probability valid")

        if problems or not is_limit:
            for name in SIZE_CHECKS:
                add(name, False, "not evaluated: the order is invalid")
        else:
            n, fee = intent.count, intent.fee()
            cost = n * float(price) + fee
            unit = cost / n
            edge = intent.q - unit
            add("min_edge_after_fees", edge >= L.min_edge_after_fees - EPS,
                f"edge {edge:+.4f} per contract (p {intent.q:.4f} - price {float(price):.4f} - fee {fee / n:.4f}) "
                f"vs minimum {L.min_edge_after_fees:.4f}")
            bankroll = state.bankroll(L)
            cap = L.kelly_fraction * full_kelly_fraction(intent.q, unit) * bankroll
            add("kelly_fraction", cost <= cap + EPS,
                f"cost ${cost:.2f} vs {L.kelly_fraction:g} x Kelly x bankroll ${bankroll:.2f} = ${cap:.2f}")
            on_ticker = state.exposure(intent.ticker)
            add("max_position_usd", on_ticker + cost <= L.max_position_usd + EPS,
                f"${on_ticker:.2f} already on {intent.ticker} + ${cost:.2f} vs ${L.max_position_usd:.2f}")
            total = state.exposure()
            add("max_open_exposure_usd", total + cost <= L.max_open_exposure_usd + EPS,
                f"open ${total:.2f} + ${cost:.2f} vs ${L.max_open_exposure_usd:.2f}")
            cash_ok = state.cash_usd is None or cost <= state.cash_usd + EPS
            add("max_bankroll_usd", total + cost <= L.max_bankroll_usd + EPS and cash_ok,
                f"committed ${total:.2f} + ${cost:.2f} vs ${L.max_bankroll_usd:.2f}"
                + ("" if state.cash_usd is None else f"; cash ${state.cash_usd:.2f}"))
        pnl = float(state.realized_pnl_today_usd)
        add("max_daily_loss_usd", pnl > -L.max_daily_loss_usd,
            f"realized P&L today ${pnl:+.2f}; trading stops at -${L.max_daily_loss_usd:.2f}")
        same = [o for o in state.open_orders if o.ticker == intent.ticker and o.side == intent.side]
        add("duplicate_order", not same,
            f"{len(same)} open {intent.side} order(s) on {intent.ticker} already" if same else "no open order on this side")
        other = "no" if intent.side == "yes" else "yes"
        opp = ([f"open {o.side} order" for o in state.open_orders if o.ticker == intent.ticker and o.side == other]
               + [f"{p.side} position of {p.contracts:g}" for p in state.positions
                  if p.ticker == intent.ticker and p.side == other and p.contracts > 0])
        add("opposing_order", not opp, f"{', '.join(opp)} on {intent.ticker}" if opp else "nothing on the other side")
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return RiskDecision(allowed=all(c.passed for c in checks), checks=tuple(checks), intent=intent, ts=ts)

    def evaluate(self, intent: OrderIntent, state: AccountState) -> RiskDecision:
        """Decide, log the decision with every failed check, and pass it to the sink."""
        d = self.check(intent, state)
        if d.allowed:
            log.info("risk ALLOW %s: all %d checks passed", intent.describe(), len(d.checks))
        else:
            log.warning("risk REJECT %s: %s", intent.describe(), " | ".join(d.reasons))
        if self.sink is not None:
            self.sink(d)
        return d

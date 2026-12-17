"""Kalshi execution adapter: market data, signed requests, order submission in three modes, and reconciliation.

Environment
    KALSHI_ENV               demo (the default) or live; any other value is an error
    KALSHI_KEY_ID            API key ID (semi and auto, and reconcile against the exchange)
    KALSHI_PRIVATE_KEY_PATH  the PEM file Kalshi issued (RSA or Ed25519), stored outside the repository

Modes
    dry-run  (default) sizes and risk-checks each order, records it as intended, sends nothing and needs no key
    semi     prints a trade ticket and sends the order only after "y" is typed at a terminal
    auto     sends without asking
semi and auto send to the demo exchange freely, and to the live exchange only when KALSHI_ENV=live AND the command
line carries --live-confirm. --live-confirm with KALSHI_ENV=demo is refused too, so nobody believes they are trading
live when they are not.

Orders are limit orders only, sent immediate-or-cancel at the best price on the book: a buy of YES at the YES ask, or
a buy of NO at the NO ask (1 - YES bid), which Kalshi's single book takes as a sell of YES (book side "ask") at the YES
bid. Nothing rests on the book, because Kalshi cancels any unfilled remainder. Every order passes
``RiskGuard.evaluate`` immediately before it is sent, and the kill switch is checked once more right before the
request. A write whose outcome is unknown (timeout, dropped connection, 408 or 5xx) is never resent: it stays
"unknown" and counts as an open order until ``reconcile`` finds it. A 429 means the request was not processed, so it is
retried after a pause. If the account cannot be read, no order is sent (fail closed). Every request and answer is
appended to data/execution/http_audit.jsonl without the authentication headers.

Endpoints (docs.kalshi.com, read 2026-12-11): POST /portfolio/events/orders (Create Order V2: side bid|ask in YES-price
terms, count and price as strings, time_in_force immediate_or_cancel); GET /portfolio/orders, /portfolio/fills,
/portfolio/positions, /portfolio/settlements, /portfolio/balance; public GET /markets/{ticker}, /series/{ticker},
/exchange/status.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import requests

from ..core.sizing import RiskLimits as SizingLimits
from ..core.sizing import size_binary_position
from ..evidence.ingest import LookupUnavailable
from ..evidence.schema import parse_utc
from ..markets.contracts import KalshiFee
from ..markets.kalshi import to_float
from ..paths import REPO
from .auth import KalshiSigner, load_signer
from .risk import SIZE_CHECKS, AccountState, OpenOrder, OrderIntent, Position, RiskGuard
from .store import OPEN_STATUSES, ExecutionStore

__all__ = ["BASES", "MODES", "ORDER_PATH", "ExecConfigError", "StateUnavailable", "kalshi_env", "check_mode",
           "signer_from_env", "KalshiHTTP", "MarketData", "Quote", "plan_order", "client_order_id", "order_body",
           "Executor", "paper_state", "exchange_state", "reconcile_exchange", "reconcile_paper"]

log = logging.getLogger("pmpe.execution.kalshi")

BASES = {"demo": "https://external-api.demo.kalshi.co/trade-api/v2",
         "live": "https://external-api.kalshi.com/trade-api/v2"}
MODES = ("dry-run", "semi", "auto")
ORDER_PATH = "/portfolio/events/orders"
STANDARD_TAKER_RATE = 0.07
MAX_CLOCK_SKEW_S = 10.0
UNKNOWN_GRACE_S = 900                 # an unknown/pending order not found on Kalshi after this long -> not_found
PAPER_HOLD_AFTER_CLOSE = dt.timedelta(days=7)
USER_AGENT = "pmpe-execution/1.0"


class ExecConfigError(RuntimeError):
    """The mode, environment or credentials do not allow what was asked: nothing is sent."""


class StateUnavailable(RuntimeError):
    """The account could not be read; no order is sent until it can (fail closed)."""


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _midnight(t: dt.datetime) -> dt.datetime:
    return t.astimezone(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


# ------------------------------------------------------------------------------------------------ mode gating
def kalshi_env(environ=None) -> str:
    env = ((os.environ if environ is None else environ).get("KALSHI_ENV") or "").strip() or "demo"
    if env not in BASES:
        raise ExecConfigError(f"KALSHI_ENV must be 'demo' or 'live', got {env!r}")
    return env


def check_mode(mode: str, env: str, live_confirm: bool = False, interactive: bool | None = None) -> None:
    """Raise ExecConfigError unless ``mode`` may run against ``env`` with these flags."""
    if mode not in MODES:
        raise ExecConfigError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    if env not in BASES:
        raise ExecConfigError(f"unknown Kalshi environment {env!r}")
    if live_confirm and env != "live":
        raise ExecConfigError("--live-confirm was given but KALSHI_ENV is not 'live': refusing to start")
    if mode in ("semi", "auto") and env == "live" and not live_confirm:
        raise ExecConfigError(f"{mode} mode against the LIVE exchange needs --live-confirm on the command line")
    if mode == "semi":
        if not (sys.stdin.isatty() if interactive is None else interactive):
            raise ExecConfigError("semi mode needs an interactive terminal to confirm each order")


def signer_from_env(environ=None, repo_root=REPO) -> KalshiSigner | None:
    """A signer when KALSHI_KEY_ID or KALSHI_PRIVATE_KEY_PATH is set, else None (AuthError when only one is)."""
    e = os.environ if environ is None else environ
    kid, path = e.get("KALSHI_KEY_ID"), e.get("KALSHI_PRIVATE_KEY_PATH")
    if not kid and not path:
        return None
    return load_signer(kid, path, repo_root)


# ------------------------------------------------------------------------------------------------ HTTP
def err_code(r) -> str:
    try:
        j = r.json()
    except ValueError:
        return f"http_{r.status_code}"
    e = j.get("error") if isinstance(j, dict) and isinstance(j.get("error"), dict) else j
    if not isinstance(e, dict):
        return f"http_{r.status_code}"
    code = e.get("code") or f"http_{r.status_code}"
    msg = e.get("message") or e.get("details")
    return code + (f": {msg}" if msg else "")


class KalshiHTTP:
    """REST calls with pacing and retries that never resend a write whose outcome is unknown, plus an audit log."""

    def __init__(self, base: str, signer: KalshiSigner | None = None, session=None, audit_path: str | Path | None = None,
                 min_gap: float = 0.2, sleep: Callable[[float], None] = time.sleep, timeout: float = 20.0,
                 retries: int = 4):
        self.base = base.rstrip("/")
        self.prefix = urlparse(self.base).path
        self.signer, self.timeout, self.retries, self.min_gap = signer, timeout, retries, min_gap
        self.session = session if session is not None else requests.Session()
        self.audit_path = Path(audit_path) if audit_path else None
        self.sleep = sleep
        self._last = 0.0

    def _audit(self, **kw) -> None:
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": _iso(_utcnow()), **kw}, default=str) + "\n")

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
             write: bool = False, signed: bool = True):
        """(response, state). state: 'ok' (an answer to read), 'unknown' (a write that may or may not have been
        processed: timeout, dropped connection, 408 or 5xx; never resent), 'rate_limited' (429 after every retry:
        not processed) or 'failed' (a read that never got an answer)."""
        if signed and self.signer is None:
            raise ExecConfigError(f"{method} {path} needs KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH")
        last = None
        for attempt in range(self.retries):
            wait = self._last + self.min_gap - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
            if signed:
                headers.update(self.signer.headers(method, self.prefix + path))
            try:
                r = self.session.request(method, self.base + path, params=params, json=body, headers=headers,
                                         timeout=self.timeout)
            except requests.RequestException as e:
                self._audit(method=method, path=path, params=params, body=body, status=None, error=type(e).__name__)
                if write:
                    return None, "unknown"
                self.sleep(min(30.0, 2.0 ** attempt))
                continue
            self._audit(method=method, path=path, params=params, body=body, status=r.status_code,
                        response=(r.text or "")[:2000])
            last = r
            if r.status_code == 429:                   # refused by the rate limiter, so not processed: retry
                self.sleep(min(30.0, 2.0 ** attempt))
                continue
            if r.status_code == 408 or r.status_code >= 500:
                if write:
                    return r, "unknown"
                self.sleep(min(30.0, 2.0 ** attempt))
                continue
            return r, "ok"
        if last is not None and last.status_code == 429:
            return last, "rate_limited"
        return last, ("unknown" if write else "failed")

    def get_all(self, path: str, key: str, params: dict | None = None, signed: bool = True,
                max_pages: int = 50) -> list | None:
        """Every item of a paginated GET, or None if any page failed (callers then fail closed)."""
        out, p = [], dict(params or {})
        p.setdefault("limit", 200)
        for _ in range(max_pages):
            r, st = self.call("GET", path, params=p, signed=signed)
            if st != "ok" or r is None or r.status_code != 200:
                return None
            j = r.json()
            out += j.get(key) or []
            if not j.get("cursor"):
                return out
            p["cursor"] = j["cursor"]
        return None


# ------------------------------------------------------------------------------------------------ market data
@dataclass(frozen=True)
class Quote:
    ticker: str
    yes_bid: float | None
    yes_ask: float | None
    yes_bid_size: float | None
    yes_ask_size: float | None
    status: str | None = None
    close_time: str | None = None

    @property
    def two_sided(self) -> bool:
        return (self.yes_bid is not None and self.yes_ask is not None and 0.0 < self.yes_bid < self.yes_ask < 1.0)

    @property
    def mid(self) -> float | None:
        return (self.yes_bid + self.yes_ask) / 2 if self.two_sided else None

    @classmethod
    def from_market(cls, m: dict) -> "Quote":
        return cls(ticker=m.get("ticker"), yes_bid=to_float(m.get("yes_bid_dollars")),
                   yes_ask=to_float(m.get("yes_ask_dollars")), yes_bid_size=to_float(m.get("yes_bid_size_fp")),
                   yes_ask_size=to_float(m.get("yes_ask_size_fp")), status=m.get("status"),
                   close_time=m.get("close_time"))


class MarketData:
    """Public market data of one exchange (no key needed)."""

    def __init__(self, http: KalshiHTTP):
        self.http = http
        self._rates: dict[str, float] = {}

    @classmethod
    def public(cls, env: str, audit_path=None, session=None, sleep=time.sleep) -> "MarketData":
        return cls(KalshiHTTP(BASES[env], signer=None, session=session, audit_path=audit_path, sleep=sleep))

    def market(self, ticker: str) -> dict | None:
        """The market record, None if Kalshi does not know the ticker; LookupUnavailable if Kalshi cannot be read."""
        r, st = self.http.call("GET", f"/markets/{ticker}", signed=False)
        if st != "ok" or r is None:
            raise LookupUnavailable(f"GET /markets/{ticker} failed")
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise LookupUnavailable(f"GET /markets/{ticker} answered HTTP {r.status_code}")
        return (r.json() or {}).get("market") or None

    def fee_rate(self, market: dict) -> float:
        """Taker fee rate of the market's series: 0.07 x fee_multiplier, never below the standard 0.07."""
        series = market.get("series_ticker") or str(market.get("event_ticker") or "").split("-")[0]
        if not series:
            return STANDARD_TAKER_RATE
        if series not in self._rates:
            mult = 1.0
            r, st = self.http.call("GET", f"/series/{series}", signed=False)
            if st == "ok" and r is not None and r.status_code == 200:
                try:
                    mult = float(((r.json() or {}).get("series") or {}).get("fee_multiplier") or 1.0)
                except (TypeError, ValueError):
                    mult = 1.0
            self._rates[series] = STANDARD_TAKER_RATE * max(1.0, mult)
        return self._rates[series]

    def exchange_ready(self) -> tuple[bool, str]:
        """(True, 'ok') when trading is active and this machine's clock is within 10 s of Kalshi's."""
        r, st = self.http.call("GET", "/exchange/status", signed=False)
        if st != "ok" or r is None or r.status_code != 200:
            return False, "exchange status unreadable"
        if not (r.json() or {}).get("trading_active"):
            return False, "trading is not active on the exchange"
        try:
            skew = time.time() - parsedate_to_datetime(r.headers.get("Date")).timestamp()
        except (TypeError, ValueError):
            return False, "the exchange clock could not be read"
        if abs(skew) > MAX_CLOCK_SKEW_S:
            return False, f"this clock differs from Kalshi's by {skew:+.0f} s; fix the system clock"
        return True, "ok"


# ------------------------------------------------------------------------------------------------ sizing
def plan_order(p_yes: float, quote: Quote, guard: RiskGuard, state: AccountState, *,
               fee_rate: float = STANDARD_TAKER_RATE, forecast_hash: str | None = None) -> tuple[OrderIntent | None, str]:
    """The order to send for model probability ``p_yes`` at this quote, or (None, why not).

    For each side, fractional Kelly with costs (``core.sizing.size_binary_position``) at the price that side can be
    bought for now, capped by the risk room left, the minimum edge and the size displayed at that price; the count is
    then lowered until the guard's own size checks pass with the exact per-order fee. The side with the larger
    expected profit wins. The guard still decides; this only proposes.
    """
    L = guard.limits
    if not quote.two_sided:
        return None, "no two-sided quote"
    fee = KalshiFee(taker_rate=max(STANDARD_TAKER_RATE, fee_rate))
    committed = state.exposure()
    room = min(L.max_position_usd - state.exposure(quote.ticker), L.max_open_exposure_usd - committed,
               L.max_bankroll_usd - committed, math.inf if state.cash_usd is None else state.cash_usd)
    if room < 0.01:
        return None, f"no risk room left (${room:.2f})"
    sizing = SizingLimits(bankroll=state.bankroll(L), kelly_multiplier=L.kelly_fraction,
                          max_fraction_per_position=1.0, max_loss_per_position=room,
                          min_edge_per_contract=L.min_edge_after_fees)
    best, notes = None, []
    sides = (("yes", p_yes, quote.yes_ask, quote.yes_ask_size),
             ("no", 1.0 - p_yes, round(1.0 - quote.yes_bid, 4), quote.yes_bid_size))
    for side, q, price, depth in sides:
        if not 0.01 <= price <= 0.99:
            notes.append(f"{side}: price {price:.2f} outside 1-99 c")
            continue

        def intent(n, side=side, price=price):
            return OrderIntent(ticker=quote.ticker, side=side, count=n, limit_price=price, p_yes=p_yes,
                               fee_usd=fee.taker(price, n), forecast_hash=forecast_hash)

        n = int(size_binary_position(q, price, fee.taker, sizing, depth=depth, side=side)["contracts"])
        while n > 0 and guard.check(intent(n), state).failed & set(SIZE_CHECKS):
            n -= 1
        if n <= 0:
            notes.append(f"{side}: edge {q - price - fee.taker(price, 100) / 100:+.3f} per contract at {price:.2f}")
            continue
        ev = q * n - price * n - fee.taker(price, n)
        if best is None or ev > best[0]:
            best = (ev, intent(n))
    if best is None:
        return None, "no trade: " + "; ".join(notes)
    return best[1], f"expected profit ${best[0]:.2f}"


# ------------------------------------------------------------------------------------------------ orders
def client_order_id(forecast_hash: str | None) -> str:
    """Up to 64 characters from letters, digits and '-': 'pmpe-' + forecast hash prefix + a random part."""
    return f"pmpe-{(forecast_hash or 'manual')[:10]}-{uuid.uuid4().hex[:16]}"


def order_body(intent: OrderIntent, coid: str) -> dict:
    """Create Order (V2) body: YES-price terms, immediate-or-cancel, never a market order."""
    if intent.order_type != "limit" or intent.limit_price is None:
        raise ValueError("only limit orders are sent")
    yes_price = intent.limit_price if intent.side == "yes" else 1.0 - intent.limit_price
    return {"ticker": intent.ticker, "client_order_id": coid, "side": "bid" if intent.side == "yes" else "ask",
            "count": str(int(intent.count)), "price": f"{yes_price:.4f}", "time_in_force": "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross"}


def _api_side(x: dict) -> str:
    """yes|no exposure of an order or fill record (outcome_side, else book_side, else the legacy side/action)."""
    if x.get("outcome_side") in ("yes", "no"):
        return x["outcome_side"]
    if x.get("book_side") in ("bid", "ask"):
        return "yes" if x["book_side"] == "bid" else "no"
    return "yes" if (x.get("side"), x.get("action")) in (("yes", "buy"), ("no", "sell")) else "no"


def _side_price(x: dict, side: str) -> float | None:
    yp, np_ = to_float(x.get("yes_price_dollars")), to_float(x.get("no_price_dollars"))
    if side == "yes":
        return yp
    return np_ if np_ is not None else (None if yp is None else round(1.0 - yp, 6))


def _ask_tty(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _interpret_create(resp, state: str, intent: OrderIntent) -> dict:
    if state == "unknown" or resp is None:
        return {"status": "unknown", "note": "no definite answer: never resent; reconcile looks it up"}
    if state == "rate_limited":
        return {"status": "not_sent", "note": "rate-limited (429): not processed"}
    if resp.status_code == 201:
        try:
            j = resp.json() or {}
        except ValueError:
            return {"status": "unknown", "note": "201 without a readable body: reconcile looks it up"}
        filled, rem = to_float(j.get("fill_count")) or 0.0, to_float(j.get("remaining_count")) or 0.0
        status = ("resting" if rem > 0 else "filled" if filled >= intent.count - 1e-9 else
                  "partial" if filled > 0 else "no_fill")
        avg_yes, fee_avg = to_float(j.get("average_fill_price")), to_float(j.get("average_fee_paid"))
        avg = None if avg_yes is None else (avg_yes if intent.side == "yes" else round(1.0 - avg_yes, 6))
        return {"status": status, "order_id": j.get("order_id"), "fill_count": filled, "remaining_count": rem,
                "avg_fill_price": avg, "fees_usd": round((fee_avg or 0.0) * filled, 6)}
    code = err_code(resp)
    if resp.status_code == 409 and code.startswith("order_already_exists"):
        return {"status": "duplicate", "note": code}
    return {"status": "rejected", "note": f"HTTP {resp.status_code} {code}"}


def paper_state(store: ExecutionStore, env: str, now: dt.datetime | None = None) -> AccountState:
    """The dry-run book: each intended order counts as a filled position until its market settles on paper."""
    now = now or _utcnow()
    settled = {s["ticker"] for s in store.settlements(env=env, mode="dry-run")}
    agg: dict[tuple, list] = {}
    for r in store.orders(env=env, mode="dry-run", statuses=("dry_run",)):
        if r["ticker"] in settled:
            continue
        if r["close_time"]:
            try:
                if now > parse_utc(r["close_time"]) + PAPER_HOLD_AFTER_CLOSE:
                    continue
            except ValueError:
                pass
        a = agg.setdefault((r["ticker"], r["side"]), [0.0, 0.0])
        a[0] += float(r["count"])
        a[1] += float(r["max_risk_usd"] or 0.0)
    positions = tuple(Position(t, s, c, cost) for (t, s), (c, cost) in sorted(agg.items()))
    pnl = store.realized_pnl(env, "dry-run", since_utc=_iso(_midnight(now)))
    return AccountState(open_orders=(), positions=positions, realized_pnl_today_usd=pnl, cash_usd=None,
                        source="paper")


def _settlement_pnl(s: dict) -> tuple[float, float, float, float]:
    """(revenue, cost, fee, pnl) of a settlement record."""
    revenue = to_float(s.get("revenue_dollars"))
    if revenue is None:
        revenue = float(s.get("revenue") or 0) / 100.0
    cost = (to_float(s.get("yes_total_cost_dollars")) or 0.0) + (to_float(s.get("no_total_cost_dollars")) or 0.0)
    fee = to_float(s.get("fee_cost")) or 0.0
    return revenue, cost, fee, revenue - cost - fee


def exchange_state(http: KalshiHTTP, store: ExecutionStore, env: str, now: dt.datetime | None = None) -> AccountState:
    """Balance, resting orders, positions and today's realized P&L from Kalshi, plus local orders whose outcome is not
    known yet (counted as open at full size). Raises StateUnavailable if any read fails."""
    now = now or _utcnow()
    r, st = http.call("GET", "/portfolio/balance")
    if st != "ok" or r is None or r.status_code != 200:
        raise StateUnavailable("balance unreadable")
    b = r.json() or {}
    cash = to_float(b.get("balance_dollars"))
    if cash is None and b.get("balance") is not None:
        cash = float(b["balance"]) / 100.0
    if cash is None:
        raise StateUnavailable("balance missing from the answer")
    day0 = _midnight(now)
    resting = http.get_all("/portfolio/orders", "orders", {"status": "resting"})
    positions = http.get_all("/portfolio/positions", "market_positions")
    settles = http.get_all("/portfolio/settlements", "settlements", {"min_ts": int(day0.timestamp())})
    if resting is None or positions is None or settles is None:
        raise StateUnavailable("orders, positions or settlements unreadable")
    open_orders = []
    for o in resting:
        side = _api_side(o)
        open_orders.append(OpenOrder(ticker=o.get("ticker"), side=side, count=to_float(o.get("remaining_count_fp")) or 0.0,
                                     price=_side_price(o, side) or 0.0, status="resting",
                                     client_order_id=o.get("client_order_id")))
    on_exchange = {o.client_order_id for o in open_orders}
    for row in store.orders(env=env, real=True, statuses=OPEN_STATUSES):
        if row["client_order_id"] not in on_exchange:
            open_orders.append(OpenOrder(ticker=row["ticker"], side=row["side"], count=float(row["count"]),
                                         price=float(row["limit_price"]), status=row["status"],
                                         client_order_id=row["client_order_id"]))
    pos = []
    for p in positions:
        n = to_float(p.get("position_fp")) or 0.0
        if n == 0:
            continue
        pos.append(Position(ticker=p.get("ticker"), side="yes" if n > 0 else "no", contracts=abs(n),
                            cost_usd=abs(to_float(p.get("market_exposure_dollars")) or 0.0)))
    pnl = 0.0
    for s in settles:
        try:
            if parse_utc(s.get("settled_time")) < day0:
                continue
        except ValueError:
            pass
        pnl += _settlement_pnl(s)[3]
    return AccountState(open_orders=tuple(open_orders), positions=tuple(pos), realized_pnl_today_usd=pnl,
                        cash_usd=cash, source=f"kalshi-{env}")


class Executor:
    """Sends (or, in dry-run, records) order intents that the risk guard allows, according to the mode."""

    def __init__(self, *, mode: str, env: str, guard: RiskGuard, store: ExecutionStore, http: KalshiHTTP | None = None,
                 live_confirm: bool = False, confirm: Callable[[str], bool] | None = None,
                 out: Callable[[str], None] = print, interactive: bool | None = None):
        check_mode(mode, env, live_confirm, interactive=interactive)
        if mode != "dry-run" and (http is None or http.signer is None):
            raise ExecConfigError(f"{mode} mode needs KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH")
        self.mode, self.env, self.guard, self.store, self.http = mode, env, guard, store, http
        self.live_confirm = live_confirm
        self.confirm = confirm or _ask_tty
        self.out = out

    @property
    def paper(self) -> bool:
        return self.mode == "dry-run"

    def account_state(self, now: dt.datetime | None = None) -> AccountState:
        if self.paper:
            return paper_state(self.store, self.env, now)
        return exchange_state(self.http, self.store, self.env, now)

    def ticket(self, intent: OrderIntent, *, quote: Quote | None = None, forecast: dict | None = None,
               rule_notes: str = "") -> str:
        fee = intent.fee()
        cost = intent.cost_usd()
        yes_price = intent.limit_price if intent.side == "yes" else 1.0 - intent.limit_price
        venue = "Kalshi LIVE (real money)" if self.env == "live" else "Kalshi DEMO (mock funds)"
        book = (f"market bid {quote.yes_bid:.2f} / ask {quote.yes_ask:.2f}" if quote is not None and quote.two_sided
                else "market quote n/a")
        lines = ["-" * 78, f" TRADE TICKET   {self.mode} mode, {venue}",
                 f" ticker       {intent.ticker}",
                 f" side         BUY {intent.side.upper()}  (book side {'bid' if intent.side == 'yes' else 'ask'} at "
                 f"YES price {yes_price:.4f})",
                 f" limit price  ${intent.limit_price:.2f} per contract, immediate-or-cancel",
                 f" contracts    {intent.count}",
                 f" max $ risk   ${cost:.2f}  ({intent.count} x ${intent.limit_price:.2f} + fees ${fee:.2f})",
                 f" model        P(YES) {intent.p_yes:.4f}; {book}; edge after fees "
                 f"${intent.q - cost / intent.count:+.3f} per contract"]
        if forecast is not None:
            lines.append(f" forecast     evidence ledger seq {forecast.get('seq')}, hash {str(forecast.get('hash'))[:16]}")
        lines.append(f" rule_notes   {rule_notes or '(none)'}")
        lines.append("-" * 78)
        return "\n".join(lines)

    def submit(self, intent: OrderIntent, state: AccountState, *, forecast: dict | None = None,
               quote: Quote | None = None, rule_notes: str = "", close_time: str | None = None) -> dict:
        """Risk-check ``intent`` and act by mode. Returns {"status", ...}; "blocked" carries the guard's reasons."""
        decision = self.guard.evaluate(intent, state)
        if not decision.allowed:
            return {"status": "blocked", "reasons": decision.reasons}
        coid = client_order_id(intent.forecast_hash)
        row = {"client_order_id": coid, "env": self.env, "mode": self.mode, "ticker": intent.ticker,
               "side": intent.side, "limit_price": intent.limit_price, "count": intent.count,
               "max_risk_usd": round(intent.cost_usd(), 6), "p_model": intent.p_yes,
               "edge_per_contract": round(intent.q - intent.cost_usd() / intent.count, 6),
               "forecast_seq": (forecast or {}).get("seq"), "forecast_hash": intent.forecast_hash,
               "close_time": close_time}
        if self.mode == "dry-run":
            self.store.add_order({**row, "status": "dry_run"})
            self.out(f"[dry-run, {self.env}] would {intent.describe()}, max risk ${intent.cost_usd():.2f}: not sent")
            return {"status": "dry_run", "client_order_id": coid}
        if self.mode == "semi":
            self.out(self.ticket(intent, quote=quote, forecast=forecast, rule_notes=rule_notes))
            if not self.confirm("Send this order? [y/N] "):
                self.store.add_order({**row, "status": "declined", "note": "operator answered no"})
                self.out("declined: nothing sent")
                return {"status": "declined", "client_order_id": coid}
            decision = self.guard.evaluate(intent, self.account_state())   # time has passed: check again, fresh state
            if not decision.allowed:
                return {"status": "blocked", "reasons": decision.reasons}
        if self.guard.kill_switch_on():                                    # last look, right before the request
            return {"status": "blocked", "reasons": ["kill_switch: present at send time"]}
        self.store.add_order({**row, "status": "pending"})
        resp, st = self.http.call("POST", ORDER_PATH, body=order_body(intent, coid), write=True)
        result = _interpret_create(resp, st, intent)
        self.store.update_order(coid, **result)
        log.info("order %s %s: %s", coid, intent.describe(), result)
        self.out(f"[{self.mode}, {self.env}] {intent.describe()}: {result['status']}"
                 + (f" ({result['note']})" if result.get("note") else ""))
        return {"client_order_id": coid, **result}


# ------------------------------------------------------------------------------------------------ reconciliation
def reconcile_exchange(http: KalshiHTTP, store: ExecutionStore, env: str, now: dt.datetime | None = None,
                       since_days: float = 30.0) -> dict:
    """Sync orders, fills, settlements, positions and the balance from Kalshi into the execution log."""
    now = now or _utcnow()
    rows = store.orders(env=env, real=True)
    start = now - dt.timedelta(days=since_days)
    if rows:
        start = min(start, parse_utc(min(r["created_utc"] for r in rows)) - dt.timedelta(minutes=5))
    min_ts = int(start.timestamp())
    api_orders = http.get_all("/portfolio/orders", "orders", {"min_ts": min_ts})
    fills = http.get_all("/portfolio/fills", "fills", {"min_ts": min_ts})
    settles = http.get_all("/portfolio/settlements", "settlements", {"min_ts": min_ts})
    positions = http.get_all("/portfolio/positions", "market_positions")
    r, st = http.call("GET", "/portfolio/balance")
    if None in (api_orders, fills, settles, positions) or st != "ok" or r is None or r.status_code != 200:
        return {"ok": False, "env": env, "error": "a Kalshi read failed; nothing was changed"}
    b = r.json() or {}
    balance = to_float(b.get("balance_dollars"))
    by_coid = {o.get("client_order_id"): o for o in api_orders if o.get("client_order_id")}
    updated = 0
    for row in rows:
        o = by_coid.get(row["client_order_id"])
        if o is not None:
            filled = to_float(o.get("fill_count_fp")) or 0.0
            ex = o.get("status")
            status = ("resting" if ex == "resting" else "filled" if ex == "executed" else
                      "partial" if filled > 0 else "no_fill" if ex == "canceled" else row["status"])
            cost = (to_float(o.get("taker_fill_cost_dollars")) or 0.0) + (to_float(o.get("maker_fill_cost_dollars")) or 0.0)
            fees = (to_float(o.get("taker_fees_dollars")) or 0.0) + (to_float(o.get("maker_fees_dollars")) or 0.0)
            new = {"status": status, "order_id": o.get("order_id"), "fill_count": filled,
                   "remaining_count": to_float(o.get("remaining_count_fp")), "fees_usd": round(fees, 6),
                   "avg_fill_price": round(cost / filled, 6) if filled > 0 else None}
            if any(row.get(k) != v for k, v in new.items()):
                store.update_order(row["client_order_id"], **new)
                updated += 1
        elif row["status"] in ("pending", "unknown", "duplicate"):
            if (now - parse_utc(row["created_utc"])).total_seconds() > UNKNOWN_GRACE_S:
                store.update_order(row["client_order_id"], status="not_found",
                                   note=f"not on Kalshi {UNKNOWN_GRACE_S // 60} min after sending")
                updated += 1
    new_fills = 0
    for f in fills:
        side = _api_side(f)
        new_fills += store.add_fill({"fill_id": f.get("fill_id") or f.get("trade_id"), "env": env,
                                     "order_id": f.get("order_id"), "ticker": f.get("ticker") or f.get("market_ticker"),
                                     "side": side, "price": _side_price(f, side), "count": to_float(f.get("count_fp")),
                                     "fee_usd": to_float(f.get("fee_cost")), "is_taker": f.get("is_taker"),
                                     "created_utc": f.get("created_time"), "raw": f})
    new_settlements = 0
    for s in settles:
        revenue, cost, fee, pnl = _settlement_pnl(s)
        new_settlements += store.add_settlement({
            "env": env, "mode": "real", "ticker": s.get("ticker"), "settled_utc": s.get("settled_time") or _iso(now),
            "result": s.get("market_result"), "yes_count": to_float(s.get("yes_count_fp")),
            "no_count": to_float(s.get("no_count_fp")), "cost_usd": cost, "revenue_usd": revenue, "fee_usd": fee,
            "pnl_usd": round(pnl, 6), "raw": s})
    snap = []
    for p in positions:
        n = to_float(p.get("position_fp")) or 0.0
        snap.append({"ticker": p.get("ticker"), "side": "yes" if n > 0 else "no" if n < 0 else None,
                     "contracts": abs(n), "cost_usd": abs(to_float(p.get("market_exposure_dollars")) or 0.0),
                     "realized_pnl_usd": to_float(p.get("realized_pnl_dollars")),
                     "fees_usd": to_float(p.get("fees_paid_dollars"))})
    store.replace_positions(env, snap)
    out = {"ok": True, "env": env, "balance_usd": balance, "orders_updated": updated, "new_fills": new_fills,
           "new_settlements": new_settlements,
           "open_orders": len([o for o in api_orders if o.get("status") == "resting"]),
           "positions": len([p for p in snap if p["contracts"]]),
           "realized_pnl_today_usd": round(store.realized_pnl(env, "auto", _iso(_midnight(now))), 4),
           "realized_pnl_total_usd": round(store.realized_pnl(env, "auto"), 4),
           "by_forecast": _by_forecast(store, env, real=True)}
    store.add_run("reconcile", "real", env, out)
    return out


def reconcile_paper(market_data: MarketData, store: ExecutionStore, env: str, now: dt.datetime | None = None) -> dict:
    """Settle the dry-run book from public market results: P&L of each intended order as if it had filled."""
    now = now or _utcnow()
    rows = store.orders(env=env, mode="dry-run", statuses=("dry_run",))
    settled = {s["ticker"] for s in store.settlements(env=env, mode="dry-run")}
    new, waiting = 0, 0
    for ticker in sorted({r["ticker"] for r in rows} - settled):
        mine = [r for r in rows if r["ticker"] == ticker]
        closes = [parse_utc(r["close_time"]) for r in mine if r["close_time"]]
        if closes and max(closes) > now:
            waiting += 1
            continue
        try:
            m = market_data.market(ticker)
        except LookupUnavailable:
            waiting += 1
            continue
        res = (m or {}).get("result")
        if res not in ("yes", "no"):
            waiting += 1
            continue
        cost = sum(float(r["max_risk_usd"] or 0.0) for r in mine)
        payout = sum(float(r["count"]) for r in mine if r["side"] == res)
        fee = sum(float(r["max_risk_usd"] or 0.0) - float(r["count"]) * float(r["limit_price"]) for r in mine)
        new += store.add_settlement({
            "env": env, "mode": "dry-run", "ticker": ticker, "settled_utc": (m or {}).get("settlement_ts") or _iso(now),
            "result": res, "yes_count": sum(float(r["count"]) for r in mine if r["side"] == "yes"),
            "no_count": sum(float(r["count"]) for r in mine if r["side"] == "no"), "cost_usd": round(cost - fee, 6),
            "revenue_usd": payout, "fee_usd": round(fee, 6), "pnl_usd": round(payout - cost, 6),
            "raw": {"result": res, "status": (m or {}).get("status")}})
    out = {"ok": True, "env": env, "book": "paper (dry-run)", "intended_orders": len(rows), "new_settlements": new,
           "awaiting_settlement": waiting,
           "realized_pnl_today_usd": round(store.realized_pnl(env, "dry-run", _iso(_midnight(now))), 4),
           "realized_pnl_total_usd": round(store.realized_pnl(env, "dry-run"), 4),
           "by_forecast": _by_forecast(store, env, real=False)}
    store.add_run("reconcile", "dry-run", env, out)
    return out


def _by_forecast(store: ExecutionStore, env: str, real: bool) -> list[dict]:
    """Orders grouped by the evidence-ledger forecast that produced them, with the ticker's settled P&L."""
    book = "real" if real else "dry-run"
    pnl = {}
    for s in store.settlements(env=env, mode=book):
        pnl[s["ticker"]] = pnl.get(s["ticker"], 0.0) + float(s["pnl_usd"] or 0.0)
    groups: dict[str, dict] = {}
    for r in store.orders(env=env, real=real):
        g = groups.setdefault(r["forecast_hash"] or "-", {"forecast_seq": r["forecast_seq"],
                                                          "forecast_hash": r["forecast_hash"], "ticker": r["ticker"],
                                                          "orders": 0, "statuses": {}, "contracts_filled": 0.0,
                                                          "fees_usd": 0.0})
        g["orders"] += 1
        g["statuses"][r["status"]] = g["statuses"].get(r["status"], 0) + 1
        filled = float(r["count"]) if r["status"] == "dry_run" else float(r["fill_count"] or 0.0)
        g["contracts_filled"] += filled
        g["fees_usd"] = round(g["fees_usd"] + float(r["fees_usd"] or 0.0), 6)
    for g in groups.values():
        g["ticker_realized_pnl_usd"] = round(pnl[g["ticker"]], 6) if g["ticker"] in pnl else None
    return list(groups.values())

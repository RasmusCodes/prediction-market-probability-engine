"""Test doubles for the evidence and execution tests: a scripted HTTP session (no network), briefs and markets."""
from __future__ import annotations

import datetime as dt
import json
from email.utils import formatdate
from urllib.parse import urlparse

TICKER = "KXTEST-26DEC31-T1"


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def brief_dict(now: dt.datetime | None = None, **over) -> dict:
    now = now or utcnow()
    d = {"ticker": TICKER, "domain": "macro", "p_estimate": 0.62, "ci_low": 0.52, "ci_high": 0.71,
         "rule_audit_passed": True, "rule_notes": "Settles on the first print; checked against rules_primary.",
         "sources": [{"url": "https://example.com/release", "published_utc": iso(now - dt.timedelta(hours=2)),
                      "summary": "A source that moves the probability."}],
         "created_utc": iso(now - dt.timedelta(hours=1))}
    d.update(over)
    return d


def market_record(ticker: str = TICKER, bid: str | None = "0.38", ask: str | None = "0.40", bid_size: str = "500.00",
                  ask_size: str = "500.00", status: str = "active", close_time: str | None = None,
                  result: str = "") -> dict:
    return {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "status": status,
            "close_time": close_time or iso(utcnow() + dt.timedelta(days=2)), "yes_bid_dollars": bid,
            "yes_ask_dollars": ask, "yes_bid_size_fp": bid_size, "yes_ask_size_fp": ask_size, "title": "Test market",
            "rules_primary": "If the value is above 1, the market resolves to Yes.", "result": result}


class FakeResponse:
    def __init__(self, status: int = 200, payload=None, headers: dict | None = None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.text = "" if payload is None else json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeSession:
    """Routes (METHOD, path below /trade-api/v2) to scripted answers. An answer is a FakeResponse, an exception
    (raised), or a callable(call) returning one. A list is consumed in order; its last answer repeats."""

    def __init__(self, routes: dict | None = None):
        self.routes = {}
        self.calls = []
        for k, v in (routes or {}).items():
            self.add(k[0], k[1], *(v if isinstance(v, list) else [v]))

    def add(self, method: str, path: str, *answers) -> None:
        self.routes[(method, path)] = list(answers)

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        path = urlparse(url).path.split("/trade-api/v2", 1)[1]
        call = {"method": method, "url": url, "path": path, "params": dict(params or {}), "json": json,
                "headers": dict(headers or {})}
        self.calls.append(call)
        answers = self.routes.get((method, path))
        if not answers:
            return FakeResponse(404, {"error": {"code": "not_found", "message": f"no route {method} {path}"}})
        ans = answers.pop(0) if len(answers) > 1 else answers[0]
        if callable(ans) and not isinstance(ans, FakeResponse):
            ans = ans(call)
        if isinstance(ans, BaseException):
            raise ans
        return ans

    def count(self, method: str, path: str) -> int:
        return sum(1 for c in self.calls if c["method"] == method and c["path"] == path)


class FakeSigner:
    """Stands in for KalshiSigner where the signature itself is not under test."""
    key_id = "test-key"
    kind = "test"

    def headers(self, method, path, ts_ms=None):
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": "1700000000000",
                "KALSHI-ACCESS-SIGNATURE": "c2lnbmF0dXJl"}


def exchange_status_ok() -> FakeResponse:
    return FakeResponse(200, {"exchange_active": True, "trading_active": True}, {"Date": formatdate(usegmt=True)})


def empty_account(session: FakeSession, cash: str = "100.0000") -> None:
    """Routes for an account with cash and nothing open."""
    session.add("GET", "/portfolio/balance", FakeResponse(200, {"balance": int(float(cash) * 100),
                                                                "balance_dollars": cash}))
    session.add("GET", "/portfolio/orders", FakeResponse(200, {"orders": [], "cursor": ""}))
    session.add("GET", "/portfolio/positions", FakeResponse(200, {"market_positions": [], "event_positions": [],
                                                                  "cursor": ""}))
    session.add("GET", "/portfolio/settlements", FakeResponse(200, {"settlements": [], "cursor": ""}))
    session.add("GET", "/portfolio/fills", FakeResponse(200, {"fills": [], "cursor": ""}))

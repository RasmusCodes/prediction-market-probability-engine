"""Read-only client for Kalshi's public market-data API (no authentication, no order endpoints).

Endpoints used (``https://api.elections.kalshi.com/trade-api/v2``):
    /series/{ticker}, /series                      series metadata incl. fee_type and fee_multiplier
    /markets?series_ticker=&status=                markets in the live partition
    /historical/markets?series_ticker=             markets settled before /historical/cutoff
    /series/{s}/markets/{t}/candlesticks           OHLC of YES bid, YES ask and trade price (live partition)
    /historical/markets/{t}/candlesticks           the same for archived markets
    /markets/{t}/orderbook, /markets/{t}           current book and quote (for live forecasts)

Prices arrive as dollar strings ("0.4300"), sizes as fractional-contract strings. A token bucket keeps requests
well under the published rate limits; 429 and 5xx answers are retried with exponential backoff.
"""
from __future__ import annotations

import datetime as dt
import time

import requests

from ..data.provenance import USER_AGENT

BASE = "https://api.elections.kalshi.com/trade-api/v2"

__all__ = ["KalshiClient", "to_float", "iso_to_ts"]


def to_float(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def iso_to_ts(s: str | None) -> int | None:
    if not s:
        return None
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


class KalshiClient:
    def __init__(self, rate_per_s: float = 4.0, timeout: float = 30.0):
        self.min_interval = 1.0 / rate_per_s
        self.timeout = timeout
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self.n_requests = 0

    def get(self, path: str, params: dict | None = None, retries: int = 6) -> dict:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(BASE + path, params=params, timeout=self.timeout)
                self.n_requests += 1
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt))
                continue
            r.raise_for_status()
        raise RuntimeError(f"Kalshi request failed: {path} {params}")

    def cutoff(self) -> dict:
        return self.get("/historical/cutoff")

    def series(self, ticker: str) -> dict:
        return self.get(f"/series/{ticker}").get("series", {})

    def all_series(self, category: str | None = None) -> list[dict]:
        params = {"category": category} if category else None
        return self.get("/series", params).get("series", []) or []

    def _paginate(self, path: str, params: dict, key: str) -> list[dict]:
        out, cursor = [], None
        while True:
            p = dict(params)
            if cursor:
                p["cursor"] = cursor
            d = self.get(path, p)
            out.extend(d.get(key, []) or [])
            cursor = d.get("cursor")
            if not cursor or not d.get(key):
                return out

    def settled_markets(self, series_ticker: str) -> list[dict]:
        """All settled markets of a series from both partitions, tagged with the partition."""
        hist = self._paginate("/historical/markets", {"series_ticker": series_ticker, "limit": 1000}, "markets")
        for m in hist:
            m["_partition"] = "historical"
        live = self._paginate("/markets", {"series_ticker": series_ticker, "status": "settled", "limit": 1000},
                              "markets")
        for m in live:
            m["_partition"] = "live"
        seen, out = set(), []
        for m in hist + live:
            if m["ticker"] not in seen:
                seen.add(m["ticker"])
                out.append(m)
        return out

    def open_markets(self, series_ticker: str) -> list[dict]:
        return self._paginate("/markets", {"series_ticker": series_ticker, "status": "open", "limit": 1000},
                              "markets")

    def candles(self, ticker: str, series_ticker: str, start_ts: int, end_ts: int, period: int,
                historical: bool) -> list[dict]:
        params = {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": int(period)}
        if historical:
            d = self.get(f"/historical/markets/{ticker}/candlesticks", params)
        else:
            d = self.get(f"/series/{series_ticker}/markets/{ticker}/candlesticks", params)
        rows = []
        for c in d.get("candlesticks", []) or []:
            rows.append({"ticker": ticker, "period": period, "end_ts": int(c["end_period_ts"]),
                         "bid_close": to_float((c.get("yes_bid") or {}).get("close")),
                         "ask_close": to_float((c.get("yes_ask") or {}).get("close")),
                         "price_close": to_float((c.get("price") or {}).get("close")),
                         "price_mean": to_float((c.get("price") or {}).get("mean")),
                         "volume": to_float(c.get("volume")), "open_interest": to_float(c.get("open_interest"))})
        return rows

    def market(self, ticker: str) -> dict:
        return self.get(f"/markets/{ticker}").get("market", {})

    def orderbook(self, ticker: str, depth: int = 10) -> dict:
        return self.get(f"/markets/{ticker}/orderbook", {"depth": depth}).get("orderbook", {}) or {}

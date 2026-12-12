"""Read-only client for Polymarket's public market data, and the parsing that turns its bracket markets into
propositions comparable with Kalshi's threshold markets. No authentication, no order endpoints.

Endpoints used (public, unauthenticated):
    https://gamma-api.polymarket.com/events?series_id=<id>&limit=100&offset=<n>
        the events of a recurring series. An event is a set of mutually exclusive bracket markets ("negRisk"), each a
        Yes/No market with rules text, CLOB token ids, fee schedule, resolution status and final outcome prices.
    https://data-api.polymarket.com/v2/prices-history?token_id=<token>&start=&end=&bucket_seconds=<s>
        the price series of one outcome token (ranges of at most 15 days per request). The older CLOB endpoint
        /prices-history answers HTTP 410 "retired" since at least 2026-12-12.
    https://clob.polymarket.com/book?token_id=<token>, /midpoint?token_id=<token>
        the current order book and midpoint (live use and the price-definition check only).

Every response is stored under data/raw/polymarket/ with a provenance record (URL, UTC retrieval time, HTTP status,
bytes, SHA-256) and a line in data/raw/FETCH_LOG.jsonl.

Prices. Polymarket's documentation (read 2026-12-10) defines the displayed price as the bid-ask midpoint, or the
last trade when the spread is wider than 10 cents. ``pmpe collect polymarket --check-prices`` compares the price
history with the live book of open markets, and its three-hour points with the one-minute series (is a point stamped
t the price at t?); docs/DATA.md reports the result.

Settlement. Markets resolve through UMA's optimistic oracle: a winning token redeems for $1, a losing one for $0; an
"unknown" resolution pays $0.50 per token (50-50) and some rules settle at a last fair market price. ``settlement``
classifies the final outcome prices of a resolved market accordingly.

Brackets. Labels are free text ("≤-0.3%", "0.4%", "0.6%+", "25k to 50k", "<-150k", "1.0–1.5%", "50+ bps decrease").
``parse_brackets`` maps every bracket of an event onto the published grid (0.1 for percentages, 1 thousand jobs,
25 basis points) as an integer interval, applies the rules' "exactly between two brackets resolves to the higher
bracket" clause, and checks that the brackets partition the whole line. ``replicate`` then finds the brackets whose
union is exactly a Kalshi proposition such as "published value above K".
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from dataclasses import dataclass, field

import requests

from ..data.provenance import USER_AGENT, store_response
from .contracts import polymarket_fee_from_market

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
TERMS = ("Polymarket public market data (Gamma, CLOB and data-api, unauthenticated reads). Stored locally; only "
         "aggregates and single prices next to ledger forecasts are redistributed.")
MAX_HISTORY_WINDOW_S = 15 * 86400 - 3600

# Gamma series ids of the US macro releases compared with Kalshi (looked up 2026-12-10 from Gamma's /series records).
SERIES = {
    "10008": "us-monthly-inflation",   # headline CPI, one-month change (one early event is the 12-month change)
    "10007": "us-annual-inflation",    # headline CPI, 12-month change
    "12054": "core-cpi-mom",           # core CPI, one-month change
    "11905": "core-cpi",               # core CPI, 12-month change
    "10028": "jobs-added",             # nonfarm payrolls, monthly change (thousands)
    "10044": "unemployment",           # U-3 unemployment rate
    "10076": "gdp-quarterly",          # real GDP growth, advance estimate, annualised
    "35": "fomc",                      # FOMC decision, change in the upper bound of the target range
}
# Published grid of each family, in the units the labels use.
GRID = {"cpi_mom": 0.1, "core_mom": 0.1, "cpi_yoy": 0.1, "core_yoy": 0.1, "u3": 0.1, "gdp": 0.1,
        "payrolls": 1.0, "fed": 25.0}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}

__all__ = ["PolymarketClient", "SERIES", "GRID", "Bracket", "jl", "settlement", "classify_event", "event_period",
           "parse_brackets", "replicate", "price_at", "kalshi_proposition"]


# ----------------------------------------------------------------------------------------------- client
class PolymarketClient:
    """Rate-limited GET client; every response body is stored with provenance before it is parsed."""

    def __init__(self, rate_per_s: float = 4.0, timeout: float = 30.0, source: str = "polymarket"):
        self.min_interval = 1.0 / rate_per_s
        self.timeout = timeout
        self.source = source
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self.n_requests = 0

    def get(self, base: str, path: str, params: dict | None, name: str, retries: int = 6):
        """GET base+path; store the body as data/raw/<source>/<name>; return (parsed JSON or None, stored path)."""
        last_err = None
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(base + path, params=params, timeout=self.timeout)
                self.n_requests += 1
            except requests.RequestException as e:
                last_err = e
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(60, 2 ** attempt))
                continue
            stored = store_response(r.content, r.url, self.source, name, status=r.status_code, terms=TERMS)
            if r.status_code != 200:
                return None, stored
            try:
                return r.json(), stored
            except ValueError:
                return None, stored
        raise RuntimeError(f"Polymarket request failed: {base}{path} {params}: {last_err}")

    def series_events(self, series_id: str, page_size: int = 100) -> tuple[list[dict], list]:
        """All events of a Gamma series (open and closed); returns (events, stored page paths)."""
        out, paths, offset = [], [], 0
        while True:
            page, path = self.get(GAMMA, "/events", {"series_id": series_id, "limit": page_size, "offset": offset},
                                  f"gamma/events_series{series_id}_offset{offset}.json")
            paths.append(path)
            page = page if isinstance(page, list) else []
            out.extend(page)
            if len(page) < page_size:
                return out, paths
            offset += page_size

    def price_history(self, token_id: str, start_ts: int, end_ts: int, bucket_s: int = 10800) -> tuple[list, list]:
        """Price points [(t, p)] of one token with start_ts <= t <= end_ts, at bucket_s-second resolution.

        data-api /v2/prices-history takes absolute ranges of at most 15 days (start inclusive, end exclusive) and
        pages with a cursor. Three-hour (10800 s) and twelve-hour buckets are kept for the whole history; finer
        buckets only for recent weeks (docs read 2026-12-12).

        Only full buckets are kept (resolution_seconds equal to bucket_s). Each response also ends with a "final
        observation" (resolution_seconds 0) that carries the price at request time, stamped at the range's last
        bucket boundary: for a settled market that is the settlement price, i.e. lookahead.
        """
        pts, paths = [], []
        s, end = int(start_ts), int(end_ts) + 1
        while s < end:
            e = min(end, s + MAX_HISTORY_WINDOW_S)
            cursor, page = None, 0
            while True:
                params = {"token_id": token_id, "start": s, "end": e, "bucket_seconds": int(bucket_s)}
                if cursor:
                    params["cursor"] = cursor
                d, path = self.get(DATA_API, "/v2/prices-history", params,
                                   f"data/prices_{token_id[-16:]}_{s}_{e}_b{int(bucket_s)}_p{page}.json")
                paths.append(path)
                for x in (d or {}).get("data") or []:
                    try:
                        if int(x.get("resolution_seconds", bucket_s)) != int(bucket_s):
                            continue
                        t = int(x["timestamp"])
                        pts.append((t // 1000 if t > 10 ** 12 else t, float(x["price"])))
                    except (KeyError, TypeError, ValueError):
                        continue
                pag = (d or {}).get("pagination") or {}
                if not (pag.get("has_more") and pag.get("next_cursor")):
                    break
                cursor, page = pag["next_cursor"], page + 1
            s = e
        return sorted(set(pts)), paths

    def book(self, token_id: str, tag: str = "") -> dict:
        d, _ = self.get(CLOB, "/book", {"token_id": token_id}, f"clob/book_{token_id[-16:]}_{tag or int(time.time())}.json")
        return d or {}

    def midpoint(self, token_id: str, tag: str = "") -> float | None:
        d, _ = self.get(CLOB, "/midpoint", {"token_id": token_id},
                        f"clob/midpoint_{token_id[-16:]}_{tag or int(time.time())}.json")
        try:
            return float((d or {}).get("mid"))
        except (TypeError, ValueError):
            return None


# ----------------------------------------------------------------------------------------------- records
def jl(x):
    """Gamma encodes lists (outcomes, outcomePrices, clobTokenIds) as JSON strings."""
    if x is None or isinstance(x, list):
        return x
    try:
        v = json.loads(x)
        return v if isinstance(v, list) else None
    except (TypeError, ValueError):
        return None


def settlement(market: dict) -> dict:
    """Final settlement of a Gamma market record.

    A market counts as resolved when its UMA status (``umaResolutionStatus``, or the last entry of the
    ``umaResolutionStatuses`` history) is "resolved" and its final outcome prices sum to one; otherwise outcome
    prices are just the last quotes. Automatically resolved markets often keep a history that stops at "proposed",
    so the single status field decides. Returns {"status": yes|no|fifty_fifty|price|unresolved, "yes_value": payout
    of one YES token or None}.
    """
    outcomes = [str(o).strip().lower() for o in (jl(market.get("outcomes")) or [])]
    prices = jl(market.get("outcomePrices")) or []
    statuses = jl(market.get("umaResolutionStatuses")) or []
    resolved = (str(market.get("umaResolutionStatus") or "").lower() == "resolved"
                or (bool(statuses) and str(statuses[-1]).lower() == "resolved"))
    try:
        vals = [float(p) for p in prices]
    except (TypeError, ValueError):
        vals = []
    if not resolved or len(vals) != len(outcomes) or "yes" not in outcomes or abs(sum(vals) - 1.0) > 1e-6:
        return {"status": "unresolved", "yes_value": None}
    v = vals[outcomes.index("yes")]
    if v == 1.0:
        st = "yes"
    elif v == 0.0:
        st = "no"
    elif abs(v - 0.5) < 1e-9:
        st = "fifty_fifty"
    else:
        st = "price"
    return {"status": st, "yes_value": v}


def classify_event(event: dict, series_slug: str) -> str | None:
    """Measure of an event from its title and rules text (not from the series: series contain stray events)."""
    title = (event.get("title") or "").lower()
    text = title + " " + (event.get("description") or "").lower() + " " + " ".join(
        (m.get("description") or "").lower()[:600] for m in (event.get("markets") or [])[:1])
    if series_slug == "fomc":
        return "fed" if ("fed" in title and "dissent" not in title and "combo" not in title) else None
    if series_slug == "gdp-quarterly":
        return "gdp" if re.search(r"\bq[1-4]\b", title) and "us gdp" in title else None
    if series_slug == "jobs-added":
        return "payrolls" if "jobs" in title else None
    if series_slug == "unemployment":
        return "u3" if "unemployment rate" in title and not re.search(r"japan|canada|mexico|india|u\.k\.", title) else None
    if "core" in title or "less food and energy" in text or "ex food and energy" in text:
        if "yoy" in title or "12-month" in text or "12 month" in text:
            return "core_yoy"
        if "mom" in title or "one-month" in text or "1-month" in text:
            return "core_mom"
        return None
    if "12 month" in text or "12-month" in text or "annual" in title:
        return "cpi_yoy"
    if "monthly" in title or "one-month" in text or "month-over-month" in text:
        return "cpi_mom"
    return None


def event_period(event: dict, family: str) -> str | None:
    """Reference period: 'YYYY-MM' for monthly releases and FOMC meetings, 'YYYYQn' for GDP.

    The month comes from the title; the year from the title when it has one, else from the end date (a release
    follows its reference month within a few weeks; an FOMC event ends in its meeting month). Rules text is not used
    for the year: at least one 2024 event's text names the wrong year.
    """
    title = event.get("title") or ""
    if family == "gdp":
        m = re.search(r"Q([1-4])\s*(20\d\d)", title)
        return f"{m.group(2)}Q{m.group(1)}" if m else None
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)",
                  title.lower())
    if not m:
        return None
    month = MONTHS[m.group(1)]
    y = re.search(r"(20\d\d)", title)
    if y:
        return f"{int(y.group(1)):04d}-{month:02d}"
    if not event.get("endDate"):
        return None
    end = dt.datetime.fromisoformat(str(event["endDate"]).replace("Z", "+00:00"))
    year = end.year if (family == "fed" or month <= end.month) else end.year - 1
    return f"{year:04d}-{month:02d}"


# ----------------------------------------------------------------------------------------------- brackets
_NUM = r"(?<![\d.])-?\d+(?:\.\d+)?"


@dataclass
class Bracket:
    label: str
    a: int | None          # lowest published value in the bracket, in grid units (None = open below)
    b: int | None          # highest published value, in grid units (None = open above)
    market: dict = field(default_factory=dict, repr=False)

    @property
    def yes_token(self) -> str | None:
        t = jl(self.market.get("clobTokenIds")) or []
        outs = [str(o).strip().lower() for o in (jl(self.market.get("outcomes")) or [])]
        return str(t[outs.index("yes")]) if len(t) == 2 and "yes" in outs else None

    def contains(self, v: int) -> bool:
        return (self.a is None or v >= self.a) and (self.b is None or v <= self.b)


def _label_kind(label: str, family: str):
    """(kind, low, high) in label units: kind in lt, le, gt, ge, range, point; None if unparseable."""
    s = (label or "").strip().lower().replace("−", "-").replace("–", "-").replace("—", "-")
    if family == "fed":
        if "no change" in s:
            return ("point", 0.0, 0.0)
        m = re.match(r"^(\d+)(\+?)\s*bps\s+(decrease|increase)", s)
        if not m:
            return None
        v = float(m.group(1)) * (-1 if m.group(3) == "decrease" else 1)
        if m.group(2):
            return ("le", None, v) if v < 0 else ("ge", v, None)
        return ("point", v, v)
    nums = [float(x) for x in re.findall(_NUM, s.replace("k", "").replace("%", ""))]
    if not nums:
        return None
    if s.startswith(("≤", "<=")):
        return ("le", None, nums[0])
    if s.startswith("<"):
        return ("lt", None, nums[0])
    if s.startswith(("≥", ">=")):
        return ("ge", nums[0], None)
    if s.startswith(">"):
        return ("gt", nums[0], None)
    if s.endswith("+") or "or more" in s or "or higher" in s:
        return ("ge", nums[0], None)
    if len(nums) >= 2:
        lo, hi = sorted(nums[:2])
        return ("range", lo, hi)
    return ("point", nums[0], nums[0])


def parse_brackets(event: dict, family: str) -> tuple[list[Bracket], str | None]:
    """Brackets of an event on the published grid, sorted upward, and None if they partition the whole line, else a
    reason string. Boundary values shared by two brackets go to the higher one when the rules say so."""
    step = GRID[family]
    higher_rule = "higher range bracket" in (event.get("description") or "").lower() or any(
        "higher range bracket" in (m.get("description") or "").lower() for m in (event.get("markets") or [])[:1])
    raw = []
    for m in event.get("markets") or []:
        k = _label_kind(m.get("groupItemTitle") or "", family)
        if k is None:
            return [], f"unparseable label {m.get('groupItemTitle')!r}"
        raw.append((k, m))
    if len(raw) < 2:
        return [], "fewer than two brackets"

    def u(x):
        return None if x is None else int(round(x / step))

    # [a, b] in grid units. "<X" never holds X; ">X" holds X only under the higher-bracket rule (X is then the value
    # "exactly between two brackets"); ranges are inclusive until a shared boundary is resolved below.
    items = []
    for (kind, lo, hi), m in raw:
        if kind == "le":
            items.append([None, u(hi), kind, m])
        elif kind == "lt":
            items.append([None, u(hi) - 1, kind, m])
        elif kind == "ge":
            items.append([u(lo), None, kind, m])
        elif kind == "gt":
            items.append([u(lo) if higher_rule else u(lo) + 1, None, kind, m])
        else:
            items.append([u(lo), u(hi), kind, m])
    items.sort(key=lambda it: (-math.inf if it[0] is None else it[0], math.inf if it[1] is None else it[1]))
    for i in range(len(items) - 1):
        cur, nxt = items[i], items[i + 1]
        if cur[1] is None or nxt[0] is None:
            return [], "open-ended bracket in the middle"
        if cur[1] == nxt[0]:
            # a value claimed by two brackets: the rules' higher-bracket clause decides, unless "≤X" claims it
            if higher_rule and cur[2] != "le":
                cur[1] -= 1
            else:
                return [], (f"ambiguous boundary between {cur[3].get('groupItemTitle')!r} and "
                            f"{nxt[3].get('groupItemTitle')!r}")
    for i in range(len(items) - 1):
        if items[i][1] is None or items[i + 1][0] is None or items[i + 1][0] != items[i][1] + 1:
            return [], "brackets do not tile the published grid"
    if items[0][0] is not None or items[-1][1] is not None:
        return [], "brackets do not cover both tails"
    out = [Bracket(label=(it[3].get("groupItemTitle") or "").strip(), a=it[0], b=it[1], market=it[3]) for it in items]
    return out, None


def kalshi_proposition(family: str, strike: float | None = None, label: str | None = None):
    """A Kalshi market as an integer grid interval (a, b) of published values that pay YES.

    Threshold markets ("above K", strike_type greater) pay when the published value exceeds K: a = the first grid
    value strictly above K (K is first snapped to the grid when it differs only by float noise). FOMC markets use
    their subtitle ("Cut 25bps", "Fed maintains rate", "Hike >25bps").
    """
    step = GRID[family]
    if family == "fed":
        s = (label or "").strip().lower()
        if "maintain" in s or "no change" in s or s in ("hold", "hike 0bps"):
            return (0, 0)
        m = re.match(r"^(cut|hike)\s*(>?)\s*(\d+)\s*bps", s)
        if not m:
            return None
        sign = -1 if m.group(1) == "cut" else 1
        v = int(m.group(3)) // 25
        if m.group(2):
            return (None, sign * (v + 1)) if sign < 0 else (v + 1, None)
        return (sign * v, sign * v)
    q = strike / step
    if abs(q - round(q)) < 1e-4:
        q = round(q)
    return (math.floor(q + 1e-9) + 1, None)


def replicate(brackets: list[Bracket], prop) -> tuple[list[Bracket] | None, str]:
    """Brackets whose union is exactly the proposition interval; (None, reason) when no exact union exists.

    reason is "exact", "straddle" (a bracket holds values on both sides of a proposition boundary) or "edge1"
    (straddle by exactly one grid value: the payout sets differ only when the published value equals that boundary).
    """
    a, b = prop
    inside, straddle = [], []
    for br in brackets:
        lo_in = a is None or (br.a is not None and br.a >= a)
        hi_in = b is None or (br.b is not None and br.b <= b)
        lo_out = a is not None and (br.b is not None and br.b < a)
        hi_out = b is not None and (br.a is not None and br.a > b)
        if lo_out or hi_out:
            continue
        if lo_in and hi_in:
            inside.append(br)
        else:
            straddle.append(br)
    if not straddle:
        return (inside, "exact") if inside else (None, "empty")
    # one-off: the bracket reaches exactly one grid value past a proposition boundary and stays inside on its other
    # side (an open-ended bracket stays inside only when the proposition is open on that side too)
    one_off = all(
        (a is not None and br.a is not None and a - br.a == 1 and (b is None or (br.b is not None and br.b <= b)))
        or (b is not None and br.b is not None and br.b - b == 1 and (a is None or (br.a is not None and br.a >= a)))
        for br in straddle)
    return None, ("edge1" if one_off else "straddle")


def price_at(points: list[tuple[int, float]], ts: int, max_age_s: int) -> tuple[float | None, int | None]:
    """Last price at or before ts and no older than max_age_s; (price, age in seconds) or (None, None)."""
    best = None
    for t, p in points:
        if t <= ts and (best is None or t > best[0]):
            best = (t, p)
    if best is None or ts - best[0] > max_age_s:
        return None, None
    return best[1], ts - best[0]


def market_record(event: dict, br: Bracket, family: str, period: str | None) -> dict:
    """One flat row per bracket market for data/polymarket/brackets.parquet (no price fields)."""
    m = br.market
    st = settlement(m)
    fee = polymarket_fee_from_market(m)
    return {"event_id": str(event.get("id")), "event_slug": event.get("slug"), "event_title": event.get("title"),
            "family": family, "period": period, "market_id": str(m.get("id")), "condition_id": m.get("conditionId"),
            "label": br.label, "grid_a": br.a, "grid_b": br.b, "question": m.get("question"),
            "yes_token": br.yes_token, "end_date": m.get("endDate"), "closed_time": m.get("closedTime"),
            "uma_statuses": json.dumps(jl(m.get("umaResolutionStatuses")) or []),
            "settlement_status": st["status"], "settlement_yes_value": st["yes_value"],
            "fees_enabled": bool(m.get("feesEnabled")), "fee_type": m.get("feeType"), "fee_rate": fee.rate,
            "fee_exponent": fee.exponent, "volume": _f(m.get("volumeNum") or m.get("volume")),
            "neg_risk": bool(m.get("negRisk"))}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

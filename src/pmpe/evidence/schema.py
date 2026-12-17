"""Strict schema for external research briefs (``pmpe.evidence-brief/1``).

A brief is one JSON object about one Kalshi market:

    ticker             market ticker, e.g. "KXCPI-26JAN-T0.3" (upper-case letters, digits, '.', '-', '_')
    domain             lower-case slug: macro, earnings, politics, ...
    p_estimate         probability that the market settles YES, strictly between 0 and 1
    ci_low, ci_high    interval around the estimate: 0 <= ci_low <= p_estimate <= ci_high <= 1
    rule_audit_passed  JSON true only once the market's settlement rules were checked against the research; false is
                       rejected, because research about a slightly different event than the contract is not tradeable
    rule_notes         what the rule audit found (printed on every semi-mode trade ticket)
    sources            one or more {url, published_utc, summary}
    created_utc        when the brief was written: ISO 8601 in UTC, ending in Z or +00:00

Optional: ``schema`` (must equal "pmpe.evidence-brief/1"), ``brief_id``, ``close_time`` (the market's close in UTC;
ingestion otherwise reads it from Kalshi).

Validation collects every problem instead of stopping at the first. It rejects unknown fields (a typo such as
"p_estimat" must not pass silently), duplicate keys, NaN and Infinity, numbers given as strings or booleans, and
stale briefs: older than ``max_age_hours`` (default 24) when validated. The same rules, minus the ones JSON Schema
cannot state (interval order, age), are in schemas/evidence-brief.schema.json.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

from ..ledger import canonical_json

__all__ = ["SCHEMA_ID", "REQUIRED", "OPTIONAL", "SOURCE_FIELDS", "DEFAULT_MAX_AGE_HOURS", "BriefRejected", "Source",
           "EvidenceBrief", "parse_utc", "validate_brief", "parse_brief_json", "load_brief"]

SCHEMA_ID = "pmpe.evidence-brief/1"
REQUIRED = ("ticker", "domain", "p_estimate", "ci_low", "ci_high", "rule_audit_passed", "rule_notes", "sources",
            "created_utc")
OPTIONAL = ("schema", "brief_id", "close_time")
SOURCE_FIELDS = ("url", "published_utc", "summary")
DEFAULT_MAX_AGE_HOURS = 24.0
CLOCK_SKEW = dt.timedelta(minutes=5)       # tolerated difference between the writer's clock and this machine's
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,99}$")
DOMAIN_RE = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
BRIEF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
MAX_TEXT = 4000
MAX_SOURCES = 50
MAX_BYTES = 1_000_000


class BriefRejected(ValueError):
    """A brief failed validation; ``reasons`` lists every problem found."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


@dataclass(frozen=True)
class Source:
    url: str
    published_utc: str
    summary: str


@dataclass(frozen=True)
class EvidenceBrief:
    ticker: str
    domain: str
    p_estimate: float
    ci_low: float
    ci_high: float
    rule_audit_passed: bool
    rule_notes: str
    sources: tuple[Source, ...]
    created_utc: str
    brief_id: str | None
    close_time: str | None
    sha256: str                     # SHA-256 of the brief's canonical JSON: identifies it across files and runs

    @property
    def created(self) -> dt.datetime:
        return parse_utc(self.created_utc)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sources"] = [asdict(s) for s in self.sources]
        return d


def parse_utc(value) -> dt.datetime:
    """An ISO-8601 timestamp with an explicit zero UTC offset ('Z' or '+00:00') -> timezone-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be an ISO-8601 UTC timestamp string")
    s = value.strip()
    try:
        t = dt.datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
    except ValueError:
        raise ValueError(f"{value!r} is not an ISO-8601 timestamp") from None
    if t.tzinfo is None or t.utcoffset() != dt.timedelta(0):
        raise ValueError(f"{value!r} is not in UTC (end it with Z or +00:00)")
    return t.astimezone(dt.timezone.utc)


def _number(obj: dict, key: str, errors: list) -> float | None:
    v = obj.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        errors.append(f"{key} must be a JSON number, got {type(v).__name__}")
        return None
    v = float(v)
    if not math.isfinite(v):
        errors.append(f"{key} must be finite")
        return None
    return v


def _text(value, key: str, errors: list) -> str | None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{key} must be a non-empty string")
        return None
    if len(value) > MAX_TEXT:
        errors.append(f"{key} is longer than {MAX_TEXT} characters")
        return None
    return value.strip()


def _timestamp(value, key: str, errors: list) -> dt.datetime | None:
    try:
        return parse_utc(value)
    except ValueError as e:
        errors.append(f"{key} {e}")
        return None


def _sources(value, created: dt.datetime | None, errors: list) -> tuple[Source, ...]:
    if not isinstance(value, list) or not value:
        errors.append("sources must be a non-empty list of {url, published_utc, summary}")
        return ()
    if len(value) > MAX_SOURCES:
        errors.append(f"sources has more than {MAX_SOURCES} entries")
        return ()
    out = []
    for i, s in enumerate(value):
        key = f"sources[{i}]"
        if not isinstance(s, dict):
            errors.append(f"{key} must be an object")
            continue
        n = len(errors)
        extra = sorted(set(s) - set(SOURCE_FIELDS))
        if extra:
            errors.append(f"{key} has unknown field(s): {', '.join(extra)}")
        missing = [k for k in SOURCE_FIELDS if k not in s]
        if missing:
            errors.append(f"{key} is missing {', '.join(missing)}")
            continue
        url = s["url"]
        parsed = urlparse(url) if isinstance(url, str) else None
        if parsed is None or parsed.scheme not in ("http", "https") or not parsed.netloc or any(c.isspace() for c in url):
            errors.append(f"{key}.url must be an http(s) URL")
        pub = _timestamp(s["published_utc"], f"{key}.published_utc", errors)
        if pub is not None and created is not None and pub > created + CLOCK_SKEW:
            errors.append(f"{key}.published_utc is after the brief's created_utc")
        summary = _text(s["summary"], f"{key}.summary", errors)
        if len(errors) == n:
            out.append(Source(url=url, published_utc=s["published_utc"], summary=summary))
    return tuple(out)


def validate_brief(obj, *, now: dt.datetime | None = None,
                   max_age_hours: float = DEFAULT_MAX_AGE_HOURS) -> EvidenceBrief:
    """Validate a parsed brief. Returns an ``EvidenceBrief`` or raises ``BriefRejected`` listing every problem."""
    if not (isinstance(max_age_hours, (int, float)) and max_age_hours > 0):
        raise ValueError("max_age_hours must be positive")
    now = now or dt.datetime.now(dt.timezone.utc)
    if not isinstance(obj, dict):
        raise BriefRejected([f"a brief must be a JSON object, got {type(obj).__name__}"])
    errors: list[str] = []
    unknown = sorted(set(obj) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        errors.append(f"unknown field(s): {', '.join(unknown)}")
    missing = [k for k in REQUIRED if k not in obj]
    if missing:
        errors.append(f"missing field(s): {', '.join(missing)}")

    if "schema" in obj and obj["schema"] != SCHEMA_ID:
        errors.append(f"schema must be {SCHEMA_ID!r}")
    ticker = obj.get("ticker")
    if "ticker" in obj and not (isinstance(ticker, str) and TICKER_RE.match(ticker)):
        errors.append("ticker must be a Kalshi market ticker: upper-case letters, digits, '.', '-', '_'")
    domain = obj.get("domain")
    if "domain" in obj and not (isinstance(domain, str) and DOMAIN_RE.match(domain)):
        errors.append("domain must be a lower-case slug such as 'macro' or 'earnings'")

    p = _number(obj, "p_estimate", errors) if "p_estimate" in obj else None
    lo = _number(obj, "ci_low", errors) if "ci_low" in obj else None
    hi = _number(obj, "ci_high", errors) if "ci_high" in obj else None
    if p is not None and not 0.0 < p < 1.0:
        errors.append("p_estimate must be strictly between 0 and 1")
    for name, v in (("ci_low", lo), ("ci_high", hi)):
        if v is not None and not 0.0 <= v <= 1.0:
            errors.append(f"{name} must be between 0 and 1")
    if None not in (p, lo, hi) and not lo <= p <= hi:
        errors.append(f"need ci_low <= p_estimate <= ci_high, got {lo:g} <= {p:g} <= {hi:g}")

    audit = obj.get("rule_audit_passed")
    if "rule_audit_passed" in obj:
        if not isinstance(audit, bool):
            errors.append("rule_audit_passed must be JSON true or false")
        elif not audit:
            errors.append("rule_audit_passed is false: the settlement-rule audit failed, so the brief is not tradeable")
    notes = _text(obj["rule_notes"], "rule_notes", errors) if "rule_notes" in obj else None

    created = _timestamp(obj["created_utc"], "created_utc", errors) if "created_utc" in obj else None
    if created is not None:
        if created > now + CLOCK_SKEW:
            errors.append("created_utc is in the future")
        else:
            age_h = (now - created).total_seconds() / 3600.0
            if age_h > max_age_hours:
                errors.append(f"stale: created {age_h:.1f} h ago, more than the {max_age_hours:g} h maximum")
    sources = _sources(obj["sources"], created, errors) if "sources" in obj else ()

    brief_id = obj.get("brief_id")
    if "brief_id" in obj and not (isinstance(brief_id, str) and BRIEF_ID_RE.match(brief_id)):
        errors.append("brief_id must be 1-128 characters from letters, digits, '.', '_', ':', '-'")
    close_time = obj.get("close_time")
    if "close_time" in obj:
        _timestamp(close_time, "close_time", errors)

    if errors:
        raise BriefRejected(errors)
    return EvidenceBrief(ticker=ticker, domain=domain, p_estimate=p, ci_low=lo, ci_high=hi, rule_audit_passed=True,
                         rule_notes=notes, sources=sources, created_utc=obj["created_utc"], brief_id=brief_id,
                         close_time=close_time,
                         sha256=hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest())


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_constants(token):
    raise ValueError(f"{token} is not valid JSON")


def parse_brief_json(text: str):
    """Parse JSON strictly: duplicate keys, NaN and Infinity are errors (``json`` accepts them by default)."""
    return json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constants)


def load_brief(path: str | Path, *, now: dt.datetime | None = None,
               max_age_hours: float = DEFAULT_MAX_AGE_HOURS) -> EvidenceBrief:
    """Read, parse and validate one brief file (UTF-8, a byte-order mark is tolerated)."""
    raw = Path(path).read_bytes()
    if len(raw) > MAX_BYTES:
        raise BriefRejected([f"file is larger than {MAX_BYTES:,} bytes"])
    try:
        obj = parse_brief_json(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BriefRejected([f"not valid JSON: {e}"]) from None
    return validate_brief(obj, now=now, max_age_hours=max_age_hours)

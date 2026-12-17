"""``pmpe ingest-evidence <dir>``: validated briefs -> Bayesian aggregation -> a separate hash-chained ledger.

For each ``*.json`` file in the inbox, in name order:

1. parse and validate it against the strict schema (``schema.py``); stale briefs and failed rule audits are rejected;
2. look the market up on Kalshi (public market data of the KALSHI_ENV exchange; skipped with ``--offline``): the
   ticker must exist and be open, and its close time and quote are stored with the forecast;
3. combine it with the other fresh briefs on the same ticker by the dependence-adjusted Bayes rule
   (``core.aggregation.grouped_evidence_llr``): the briefs on one ticker form one group with within-group correlation
   rho. With rho = 1, the default, shared evidence is counted once and the combined log-odds is the briefs' average,
   whatever the prior; with rho < 1 the log-likelihood ratios are taken relative to the market mid (0.5 offline);
4. append the combined forecast to ``data/evidence/forecasts.jsonl`` with the existing ``Ledger`` (hash chain), then
   move the file to ``processed/``. Rejected files go to ``rejected/`` with a ``.reasons.json`` file beside them.

Writers should save a brief under a temporary name and rename it to ``*.json`` when complete; files changed in the
last two seconds are left for the next run. The public ledger ``ledger/forecasts.jsonl`` (written by ``pmpe live``)
is never touched: evidence forecasts go to their own chain under ``data/``, which Git ignores.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable

from .. import MODEL_VERSION
from ..core.aggregation import grouped_evidence_llr
from ..core.special import expit, logit
from ..ledger import Ledger
from ..markets.kalshi import to_float
from ..paths import PUBLIC_LEDGER, REPO, paths
from .schema import DEFAULT_MAX_AGE_HOURS, BriefRejected, EvidenceBrief, load_brief, parse_utc

__all__ = ["KIND", "LookupUnavailable", "aggregate_briefs", "evidence_forecasts", "latest_forecasts", "ingest_inbox",
           "main"]

KIND = "evidence_brief"
MarketLookup = Callable[[str], "dict | None"]


class LookupUnavailable(RuntimeError):
    """Kalshi could not be reached for a market lookup: the brief stays in the inbox for the next run."""


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@functools.lru_cache(maxsize=1)
def _code_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


class _FileLock:
    """Exclusive lock file, so two processes never append to the same hash chain at once."""

    def __init__(self, path: Path, timeout: float = 30.0, stale_after: float = 600.0):
        self.path, self.timeout, self.stale_after = Path(path), timeout, stale_after

    def __enter__(self):
        deadline = time.monotonic() + self.timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_after:
                        self.path.unlink(missing_ok=True)       # left behind by a crashed process
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.path} is held by another process") from None
                time.sleep(0.1)

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def aggregate_briefs(components: list[dict], rho: float = 1.0, prior: float = 0.5) -> dict:
    """Combine briefs on one ticker: logit p = logit(prior) + sum_j l_j / (1 + (k - 1) rho), l_j = LLR vs the prior.

    ``components``: [{"p_estimate", "ci_low", "ci_high"}, ...]. The interval applies the same weights to the bounds'
    LLRs: exact for one brief, a heuristic band (not a posterior interval) for several.
    """
    if not components:
        raise ValueError("no briefs to combine")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be between 0 and 1")
    if not 0.0 < prior < 1.0:
        raise ValueError("prior must be strictly between 0 and 1")
    lp = float(logit(prior))
    k = len(components)
    g = grouped_evidence_llr([{"llr": float(logit(c["p_estimate"])) - lp, "group": "ticker", "rho": rho}
                              for c in components])
    w = 1.0 / (1.0 + (k - 1) * rho)

    def pooled(key):
        return float(expit(lp + w * sum(float(logit(c[key])) - lp for c in components)))

    return {"p": float(expit(lp + g["total_llr"])), "p_interval": [pooled("ci_low"), pooled("ci_high")], "k": k,
            "rho": rho, "prior": prior, "weight_per_brief": w, "naive_llr": g["naive_llr"],
            "adjusted_llr": g["total_llr"]}


def evidence_forecasts(ledger_path: str | Path) -> list[dict]:
    """Forecast records made from briefs, in ledger order."""
    return [r for r in Ledger(ledger_path).records()
            if r["type"] == "forecast" and (r.get("extra") or {}).get("kind") == KIND]


def latest_forecasts(ledger_path: str | Path) -> dict[str, dict]:
    """The newest evidence forecast for each ticker (later forecasts supersede earlier ones)."""
    out = {}
    for r in evidence_forecasts(ledger_path):
        out[r["event_id"]] = r
    return out


def _move(f: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest, n = dest_dir / f.name, 1
    while dest.exists():
        dest = dest_dir / f"{f.stem}.{n}{f.suffix}"
        n += 1
    os.replace(f, dest)
    return dest


def _quote(market: dict, env: str, now: dt.datetime) -> dict:
    bid, ask = to_float(market.get("yes_bid_dollars")), to_float(market.get("yes_ask_dollars"))
    two_sided = bid is not None and ask is not None and 0.0 < bid < ask < 1.0
    return {"venue": "Kalshi", "env": env, "ticker": market.get("ticker"), "bid": bid, "ask": ask,
            "mid": round((bid + ask) / 2, 6) if two_sided else None, "ts": _iso(now)}


def ingest_inbox(inbox: str | Path, ledger_path: str | Path, *, now: dt.datetime | None = None,
                 max_age_hours: float = DEFAULT_MAX_AGE_HOURS, rho: float = 1.0,
                 market_lookup: MarketLookup | None = None, env: str = "demo", settle_seconds: float = 2.0,
                 move_files: bool = True) -> dict:
    """Ingest every complete ``*.json`` brief in ``inbox``. Returns {"accepted", "rejected", "skipped"} lists."""
    inbox, ledger_path = Path(inbox), Path(ledger_path)
    if ledger_path.resolve() == PUBLIC_LEDGER.resolve():
        raise ValueError("evidence forecasts must not go into the public ledger ledger/forecasts.jsonl")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be between 0 and 1")
    now = now or dt.datetime.now(dt.timezone.utc)
    report = {"inbox": str(inbox), "ledger": str(ledger_path), "accepted": [], "rejected": [], "skipped": []}
    if not inbox.is_dir():
        return report

    def reject(f: Path, reasons: list[str]):
        item = {"file": f.name, "reasons": reasons}
        if move_files:
            dest = _move(f, inbox / "rejected")
            Path(str(dest) + ".reasons.json").write_text(
                json.dumps({"file": f.name, "rejected_utc": _iso(now), "reasons": reasons}, indent=1),
                encoding="utf-8")
        report["rejected"].append(item)

    with _FileLock(ledger_path.with_name(ledger_path.name + ".lock")):
        led = Ledger(ledger_path)
        records = evidence_forecasts(ledger_path)
        seen = {r["extra"]["brief"]["sha256"]: r["seq"] for r in records}
        for f in sorted(p for p in inbox.glob("*.json") if p.is_file()):
            try:
                if time.time() - f.stat().st_mtime < settle_seconds:
                    report["skipped"].append({"file": f.name, "reason": "changed in the last seconds; next run"})
                    continue
                brief: EvidenceBrief = load_brief(f, now=now, max_age_hours=max_age_hours)
            except BriefRejected as e:
                reject(f, e.reasons)
                continue
            except OSError as e:                     # vanished or unreadable (another process moved it)
                report["skipped"].append({"file": f.name, "reason": f"unreadable: {e}"})
                continue
            if brief.sha256 in seen:
                reject(f, [f"duplicate of the brief already recorded at evidence-ledger seq {seen[brief.sha256]}"])
                continue
            market = None
            if market_lookup is not None:
                try:
                    market = market_lookup(brief.ticker)
                except LookupUnavailable as e:
                    report["skipped"].append({"file": f.name, "reason": f"market lookup failed ({e}); next run"})
                    continue
                if not market:
                    reject(f, [f"no market {brief.ticker} on Kalshi {env}"])
                    continue
                if market.get("status") != "active":
                    reject(f, [f"market {brief.ticker} is {market.get('status')!r}, not open for trading"])
                    continue
            close_time = (market or {}).get("close_time") or brief.close_time
            if not close_time:
                reject(f, ["close time unknown: add close_time to the brief, or ingest without --offline"])
                continue
            try:
                closes = parse_utc(close_time)
            except ValueError as e:
                reject(f, [f"market close_time {e}"])
                continue
            if closes <= now:
                reject(f, [f"market closed at {close_time}"])
                continue

            this = {"sha256": brief.sha256, "brief_id": brief.brief_id, "file": f.name, "created_utc": brief.created_utc,
                    "p_estimate": brief.p_estimate, "ci_low": brief.ci_low, "ci_high": brief.ci_high,
                    "domain": brief.domain}
            fresh = {}
            for r in records:
                b = r["extra"]["brief"]
                if r["event_id"] == brief.ticker and (now - parse_utc(b["created_utc"])).total_seconds() <= max_age_hours * 3600:
                    fresh[b["sha256"]] = b
            components = list(fresh.values()) + [this]
            quote = _quote(market, env, now) if market else None
            prior = quote["mid"] if quote and quote["mid"] is not None else 0.5
            agg = aggregate_briefs(components, rho=rho, prior=prior)
            rec = led.add_forecast(
                event_id=brief.ticker, question=(market or {}).get("title") or f"{brief.ticker} (evidence brief)",
                domain=brief.domain, p=agg["p"], close_time=close_time,
                settlement={"venue": "Kalshi", "env": env, "rule_audit_passed": True, "rule_notes": brief.rule_notes,
                            "rules_primary": (market or {}).get("rules_primary")},
                sources=[{"url": s.url, "published_utc": s.published_utc, "summary": s.summary}
                         for s in brief.sources],
                aggregator=f"dependence-adjusted Bayes over {agg['k']} brief(s) on the ticker, rho {rho:g}",
                model_version=MODEL_VERSION, market=quote, p_interval=[round(v, 6) for v in agg["p_interval"]],
                code_commit=_code_commit(), author="evidence-brief",
                extra={"kind": KIND, "brief": this, "components": [c["sha256"] for c in components],
                       "aggregation": {k: agg[k] for k in ("k", "rho", "prior", "weight_per_brief", "naive_llr",
                                                           "adjusted_llr")}})
            records.append(rec)
            seen[brief.sha256] = rec["seq"]
            if move_files:
                _move(f, inbox / "processed")
            report["accepted"].append({"file": f.name, "ticker": brief.ticker, "p_brief": brief.p_estimate,
                                       "p_combined": rec["p"], "briefs_combined": agg["k"], "seq": rec["seq"],
                                       "hash": rec["hash"]})
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pmpe ingest-evidence",
                                 description="Validate research briefs and record them in the evidence ledger.")
    ap.add_argument("inbox", nargs="?", default=None, help="directory of *.json briefs (default data/evidence_inbox)")
    ap.add_argument("--ledger", default=None, help="evidence ledger (default data/evidence/forecasts.jsonl)")
    ap.add_argument("--max-age-hours", type=float, default=DEFAULT_MAX_AGE_HOURS,
                    help="reject briefs created longer ago than this (default 24)")
    ap.add_argument("--rho", type=float, default=1.0,
                    help="correlation between briefs on the same ticker, 0..1 (default 1: count shared evidence once)")
    ap.add_argument("--offline", action="store_true",
                    help="skip the Kalshi market lookup (briefs must then carry close_time)")
    ap.add_argument("--keep-files", action="store_true", help="do not move files to processed/ or rejected/")
    a = ap.parse_args(argv)
    P = paths()
    lookup, env = None, "demo"
    if not a.offline:
        from ..execution.kalshi_exec import ExecConfigError, MarketData, kalshi_env
        try:
            env = kalshi_env()
        except ExecConfigError as e:
            raise SystemExit(str(e)) from None
        lookup = MarketData.public(env, audit_path=P.http_audit).market
    report = ingest_inbox(Path(a.inbox) if a.inbox else P.inbox, Path(a.ledger) if a.ledger else P.evidence_ledger,
                          max_age_hours=a.max_age_hours, rho=a.rho, market_lookup=lookup, env=env,
                          move_files=not a.keep_files)
    print(json.dumps(report, indent=1))
    return 0

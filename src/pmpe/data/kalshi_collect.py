"""Resumable collector of settled Kalshi markets and their price history (read-only public endpoints).

Output (all under data/kalshi/):
    series.json                 every series' metadata (fee type and multiplier, category, settlement sources)
    universe.json               domain -> series list actually collected
    markets/<SERIES>.parquet    one row per settled market: strikes, times, result, expiration value, rules, volume
    candles/<SERIES>_h.parquet  hourly YES bid/ask/trade closes for the final 8 days before close
    candles/<SERIES>_d.parquet  daily closes for the final 60 days before close
    collect_log.jsonl           one line per finished series (resume skips these)

Usage:  python -m pmpe.data.kalshi_collect [--domains macro,recession,...] [--max-minutes N]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd

from ..markets.kalshi import KalshiClient, iso_to_ts, to_float
from .provenance import data_root, utcnow
from .universe import SEED, resolve_universe

HOUR_DAYS = 8
DAY_DAYS = 60
MIN_VOLUME_FOR_CANDLES = 1.0


def _root() -> Path:
    p = data_root() / "kalshi"
    (p / "markets").mkdir(parents=True, exist_ok=True)
    (p / "candles").mkdir(parents=True, exist_ok=True)
    return p


def market_row(m: dict, series: dict, domain: str) -> dict:
    return {
        "ticker": m.get("ticker"), "event_ticker": m.get("event_ticker"), "series_ticker": series.get("ticker"),
        "domain": domain, "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"),
        "strike_type": m.get("strike_type"), "floor_strike": to_float(m.get("floor_strike")),
        "cap_strike": to_float(m.get("cap_strike")), "open_ts": iso_to_ts(m.get("open_time")),
        "close_ts": iso_to_ts(m.get("close_time")), "settlement_ts": iso_to_ts(m.get("settlement_ts")),
        "expected_expiration_ts": iso_to_ts(m.get("expected_expiration_time")),
        "occurrence_ts": iso_to_ts(m.get("occurrence_datetime")), "result": m.get("result"),
        "settlement_value": to_float(m.get("settlement_value_dollars")), "expiration_value": m.get("expiration_value"),
        "volume": to_float(m.get("volume_fp") or m.get("volume")),
        "open_interest": to_float(m.get("open_interest_fp") or m.get("open_interest")),
        "last_price": to_float(m.get("last_price_dollars")), "market_type": m.get("market_type"),
        "rules_primary": m.get("rules_primary"), "rules_secondary": m.get("rules_secondary"),
        "partition": m.get("_partition"), "fee_type": series.get("fee_type"),
        "fee_multiplier": to_float(series.get("fee_multiplier")), "category": series.get("category"),
    }


def done_series(root: Path) -> set[str]:
    log = root / "collect_log.jsonl"
    if not log.exists():
        return set()
    return {json.loads(line)["series"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()}


def collect_series(client: KalshiClient, series_ticker: str, domain: str, root: Path, cap: int | None,
                   rng: random.Random) -> dict:
    meta = client.series(series_ticker)
    if not meta:
        return {"series": series_ticker, "domain": domain, "status": "missing"}
    meta.setdefault("ticker", series_ticker)
    mkts = [m for m in client.settled_markets(series_ticker) if m.get("market_type", "binary") == "binary"
            and m.get("result") in ("yes", "no", "scalar", "void", "all_no", "all_yes", "")]
    rows = [market_row(m, meta, domain) for m in mkts]
    if cap is not None and len(rows) > cap:
        rows = rng.sample(rows, cap)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(root / "markets" / f"{series_ticker}.parquet", index=False)
    hourly, daily = [], []
    for r in rows:
        if (r["volume"] or 0) < MIN_VOLUME_FOR_CANDLES or r["close_ts"] is None:
            continue
        hist = r["partition"] == "historical"
        end = r["close_ts"]
        start_h = max(r["open_ts"] or end - HOUR_DAYS * 86400, end - HOUR_DAYS * 86400)
        start_d = max(r["open_ts"] or end - DAY_DAYS * 86400, end - DAY_DAYS * 86400)
        hourly += client.candles(r["ticker"], series_ticker, start_h, end, 60, hist)
        daily += client.candles(r["ticker"], series_ticker, start_d, end, 1440, hist)
    if hourly:
        pd.DataFrame(hourly).to_parquet(root / "candles" / f"{series_ticker}_h.parquet", index=False)
    if daily:
        pd.DataFrame(daily).to_parquet(root / "candles" / f"{series_ticker}_d.parquet", index=False)
    return {"series": series_ticker, "domain": domain, "status": "ok", "markets": len(rows),
            "hourly_rows": len(hourly), "daily_rows": len(daily)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="macro,recession,earnings,mna,regulatory,product,political")
    ap.add_argument("--max-minutes", type=float, default=600.0)
    ap.add_argument("--rate", type=float, default=4.0)
    args = ap.parse_args(argv)
    root = _root()
    client = KalshiClient(rate_per_s=args.rate)
    series_path = root / "series.json"
    if not series_path.exists():
        all_series = client.all_series()
        series_path.write_text(json.dumps({"retrieved_utc": utcnow(), "series": all_series}), encoding="utf-8")
    all_series = json.loads(series_path.read_text(encoding="utf-8"))["series"]
    universe = resolve_universe(all_series)
    (root / "universe.json").write_text(json.dumps(universe, indent=1), encoding="utf-8")
    done = done_series(root)
    t0 = time.time()
    rng = random.Random(SEED)
    for dom in args.domains.split(","):
        spec = universe[dom]
        n_series = max(len(spec["series"]), 1)
        per_series_cap = None
        if spec.get("max_markets"):
            per_series_cap = max(10, spec["max_markets"] // n_series)
        for s in spec["series"]:
            if s in done:
                continue
            if (time.time() - t0) / 60 > args.max_minutes:
                print("time budget reached; rerun to resume", flush=True)
                return
            try:
                res = collect_series(client, s, dom, root, per_series_cap, rng)
            except Exception as e:  # keep going; the series is retried on the next run
                print(f"{s}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            res["finished_utc"] = utcnow()
            res["requests_so_far"] = client.n_requests
            with (root / "collect_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps(res), flush=True)
    print("collection complete", flush=True)


if __name__ == "__main__":
    main()

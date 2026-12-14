"""Collect Polymarket US-macro events and price histories with provenance (read-only public endpoints).

Output (data/polymarket/):
    events.parquet       one row per Gamma event of the macro series: family, reference period, bracket status
    brackets.parquet     one row per bracket market: published-grid interval, YES token, settlement, fee schedule
    prices.parquet       price-history points (three-hour buckets, data-api) of the YES tokens the venue study and
                         the ledger comparison need
    price_check.json     what the series measures, checked on open markets: newest point vs the live book, and
                         three-hour points vs the one-minute series
    collect_log.jsonl    one line per stage with the SHA-256 of every page it stored

Every raw response also sits under data/raw/polymarket/ with its .prov.json record and a FETCH_LOG.jsonl line.

Usage:  pmpe collect polymarket [--events] [--prices] [--check-prices N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..markets.polymarket import (DATA_API, SERIES, PolymarketClient, classify_event, event_period, market_record,
                                  parse_brackets, price_at)
from .provenance import data_root, provenance_of, utcnow

HISTORY_LOOKBACK_H = 72
BUCKET_S = 10800          # three-hour points: the finest resolution Polymarket keeps for the whole history


def root() -> Path:
    p = data_root() / "polymarket"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _log(rec: dict) -> None:
    rec = dict(rec, finished_utc=utcnow())
    with (root() / "collect_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _sha(paths) -> dict:
    out = {}
    for p in paths:
        prov = provenance_of(p)
        if prov:
            out[prov["name"]] = prov["sha256"]
    return out


def event_rows(events: list[dict], series_slug: str) -> tuple[list[dict], list[dict]]:
    """Flatten Gamma events into event rows and bracket rows (bracket rows only for complete partitions)."""
    ev_rows, br_rows = [], []
    for e in events:
        fam = classify_event(e, series_slug)
        period = event_period(e, fam) if fam else None
        brs, reason = parse_brackets(e, fam) if fam else ([], "not a US macro release of this series")
        ev_rows.append({"event_id": str(e.get("id")), "series": series_slug, "slug": e.get("slug"),
                        "title": e.get("title"), "family": fam, "period": period, "end_date": e.get("endDate"),
                        "closed": bool(e.get("closed")), "n_markets": len(e.get("markets") or []),
                        "partition_ok": reason is None, "partition_note": reason or "",
                        "companion": "brackets)" in (e.get("title") or "").lower(),
                        "neg_risk": bool(e.get("negRisk")), "volume": e.get("volume")})
        for br in brs:
            br_rows.append(market_record(e, br, fam, period))
    return ev_rows, br_rows


def collect_events(client: PolymarketClient) -> dict:
    all_ev, all_br, paths = [], [], []
    for sid, slug in SERIES.items():
        events, p = client.series_events(sid)
        paths += p
        ev, br = event_rows(events, slug)
        all_ev += ev
        all_br += br
    ev = pd.DataFrame(all_ev)
    br = pd.DataFrame(all_br)
    ev.to_parquet(root() / "events.parquet", index=False)
    br.to_parquet(root() / "brackets.parquet", index=False)
    rec = {"stage": "events", "events": len(ev), "complete_partitions": int(ev["partition_ok"].sum()),
           "brackets": len(br), "requests": client.n_requests, "pages_sha256": _sha(paths)}
    _log(rec)
    return rec


def collect_prices(client: PolymarketClient, windows: pd.DataFrame, deadline: float | None = None) -> dict:
    """windows: rows (yes_token, T) with T in epoch seconds; fetches [T - 72 h, T] in three-hour buckets, once.
    With ``deadline`` (epoch seconds) it stops starting new windows after that time and keeps what it has; the rest
    is fetched by the next call."""
    out, paths = [], []
    pairs = windows[["yes_token", "T"]].dropna().drop_duplicates()
    have = set()
    pf = root() / "prices.parquet"
    if pf.exists():
        old = pd.read_parquet(pf)
        out = old.to_dict("records")
        have = set(zip(old["yes_token"].astype(str), old["window_T"].astype(int)))
    fetched, stopped = 0, False
    for tok, T in pairs.itertuples(index=False):
        tok, T = str(tok), int(T)
        if (tok, T) in have:
            continue
        if deadline is not None and time.time() > deadline:
            stopped = True
            break
        pts, p = client.price_history(tok, T - HISTORY_LOOKBACK_H * 3600, T, BUCKET_S)
        paths += p
        if not pts:
            out.append({"yes_token": tok, "window_T": T, "t": None, "p": None})
        for t, price in pts:
            out.append({"yes_token": tok, "window_T": T, "t": t, "p": price})
        have.add((tok, T))
        fetched += 1
    df = pd.DataFrame(out, columns=["yes_token", "window_T", "t", "p"])
    if fetched or not pf.exists():
        df.to_parquet(pf, index=False)
    rec = {"stage": "prices", "pairs": int(len(pairs)), "fetched": fetched, "stopped_early": stopped,
           "rows": int(len(df)), "requests": client.n_requests, "pages_sha256": _sha(paths)}
    _log(rec)
    return rec


def check_prices(client: PolymarketClient, n: int = 40) -> dict:
    """What the price history measures, on open macro brackets (never on the study's settled markets):
    (1) the newest full one-minute bucket against the live midpoint and spread; (2) whether a three-hour point
    stamped t carries the price at t or at the end of its bucket (checked against the one-minute series over days 1-6
    before now, where the two differ); (3) what the response's final observation (resolution_seconds 0) carries:
    the price at its stamp, or the price at request time."""
    br = pd.read_parquet(root() / "brackets.parquet")
    ev = pd.read_parquet(root() / "events.parquet")
    open_ids = set(ev.loc[~ev["closed"], "event_id"])
    cand = br[br["event_id"].isin(open_ids) & br["yes_token"].notna()].sort_values("volume", ascending=False).head(n)
    rows, sem, fin = [], [], []
    now = int(time.time())
    for _, r in cand.iterrows():
        tag = str(now)
        book = client.book(r["yes_token"], tag)
        mid = client.midpoint(r["yes_token"], tag)
        pts, _ = client.price_history(r["yes_token"], now - 6 * 3600, now, 60)
        last, age = price_at(pts, now, 6 * 3600)
        lo, hi = now - 6 * 86400, now - 86400
        minute, _ = client.price_history(r["yes_token"], lo, hi, 60)
        coarse, _ = client.price_history(r["yes_token"], lo, hi, BUCKET_S)
        for t, p in coarse:
            if t % BUCKET_S or t + BUCKET_S > hi:
                continue
            at_t, _ = price_at(minute, t, 120)
            at_end, _ = price_at(minute, t + BUCKET_S - 60, 120)
            if at_t is not None and at_end is not None and abs(at_t - at_end) > 1e-9:
                sem.append({"t": t, "p_bucket": p, "minute_at_t": at_t, "minute_at_end": at_end})
        raw, _ = client.get(DATA_API, "/v2/prices-history",
                            {"token_id": r["yes_token"], "start": lo, "end": hi + 1, "bucket_seconds": BUCKET_S},
                            f"data/check_final_{str(r['yes_token'])[-16:]}_{now}.json")
        for x in (raw or {}).get("data") or []:
            if int(x.get("resolution_seconds", BUCKET_S)) == 0:
                at_stamp, _ = price_at(minute, int(x["timestamp"]), 120)
                fin.append({"t": int(x["timestamp"]), "p_final": float(x["price"]), "minute_at_stamp": at_stamp,
                            "live_mid": mid})
        bids =[float(x["price"]) for x in (book.get("bids") or [])]
        asks = [float(x["price"]) for x in (book.get("asks") or [])]
        bb, ba = (max(bids) if bids else None), (min(asks) if asks else None)
        rows.append({"label": r["label"], "event": r["event_title"], "midpoint": mid, "best_bid": bb, "best_ask": ba,
                     "spread": (ba - bb) if bb is not None and ba is not None else None,
                     "last_trade": float(book["last_trade_price"]) if book.get("last_trade_price") else None,
                     "history_last": last, "history_age_s": age})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["midpoint", "history_last"])
    tight = ok[ok["spread"].fillna(1) <= 0.10]
    summary = {"checked_utc": utcnow(), "tokens": int(len(df)), "with_both": int(len(ok)),
               "tight_spread": int(len(tight)),
               "tight_abs_diff_history_vs_mid_max": float((tight["history_last"] - tight["midpoint"]).abs().max())
               if len(tight) else None,
               "tight_share_equal_to_mid": float(((tight["history_last"] - tight["midpoint"]).abs() < 0.0051).mean())
               if len(tight) else None,
               "bucket_points_informative": len(sem),
               "bucket_equals_minute_at_stamp": float(np.mean([abs(s["p_bucket"] - s["minute_at_t"]) < 1e-9
                                                               for s in sem])) if sem else None,
               "bucket_equals_minute_at_bucket_end": float(np.mean([abs(s["p_bucket"] - s["minute_at_end"]) < 1e-9
                                                                    for s in sem])) if sem else None,
               "final_observations": len(fin),
               "final_equals_minute_at_stamp": float(np.mean([f["minute_at_stamp"] is not None and
                                                              abs(f["p_final"] - f["minute_at_stamp"]) < 1e-9
                                                              for f in fin])) if fin else None,
               "final_equals_live_mid": float(np.mean([f["live_mid"] is not None and
                                                       abs(f["p_final"] - f["live_mid"]) < 0.0051
                                                       for f in fin])) if fin else None,
               "final_rows": fin,
               "semantics_rows": sem,
               "rows": json.loads(df.to_json(orient="records"))}
    (root() / "price_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    _log({k: v for k, v in summary.items() if k not in ("rows", "semantics_rows", "final_rows")}
         | {"stage": "check_prices"})
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmpe collect polymarket")
    ap.add_argument("--events", action="store_true", help="Gamma events of the macro series")
    ap.add_argument("--prices", action="store_true", help="price histories the venue study and the ledger need")
    ap.add_argument("--check-prices", type=int, default=0, metavar="N", help="compare history with N live books")
    ap.add_argument("--rate", type=float, default=4.0)
    a = ap.parse_args(argv)
    client = PolymarketClient(rate_per_s=a.rate)
    if not (a.events or a.prices or a.check_prices):
        a.events = True
    if a.events:
        print(json.dumps({k: v for k, v in collect_events(client).items() if k != "pages_sha256"}))
    if a.prices:
        from ..research.venues import price_windows
        print(json.dumps({k: v for k, v in collect_prices(client, price_windows()).items() if k != "pages_sha256"}))
    if a.check_prices:
        s = check_prices(client, a.check_prices)
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()

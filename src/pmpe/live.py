"""Live forecasts: open Kalshi macro markets -> model probability -> comparison -> hash-chained ledger.

Read-only: market data comes from Kalshi's public endpoints and nothing is ever traded. Every forecast is
appended to ``ledger/forecasts.jsonl`` with the market quote seen at the same moment, so the track record compares
model and market on equal terms. ``resolve`` appends Kalshi's settlement once a market has settled.

The model is the one study M selected on its training markets (the nowcast source on its own, with
training-window error scales). Study M found that this model does NOT beat the market out of sample; the live
ledger exists to keep measuring that honestly, not to trade.

Usage:
    python -m pmpe.live forecast [--series KXCPI,KXCPICORE,...]   record forecasts for open markets
    python -m pmpe.live resolve                                     add settlements for closed markets
    python -m pmpe.live verify                                      check the hash chain
    python -m pmpe.live anchor                                      append the head hash to ledger/ANCHORS.md
    python -m pmpe.live daily [--push] [--log FILE]                 the scheduled job: resolve, forecast the next
                                                                    ~36 hours, verify, anchor, commit + push ledger;
                                                                    then refresh the Polymarket comparison
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .core.sizing import RiskLimits
from .core.special import norm_cdf
from .data import macro, sources
from .ledger import Ledger
from .markets.compare import compare_model_to_market
from .markets.contracts import kalshi_fee_from_series
from .markets.implied import Quote
from .markets.kalshi import KalshiClient, iso_to_ts, to_float
from .research import macro_markets as M
from .research.common import REPO

LEDGER = REPO / "ledger" / "forecasts.jsonl"
ANCHORS = REPO / "ledger" / "ANCHORS.md"
LIVE_SERIES = ["KXCPI", "KXCPICORE", "KXCPIYOY", "KXCPICOREYOY", "KXPAYROLLS", "KXU3", "KXGDP"]
POLY_CSV = "results/venues/ledger_polymarket.csv"
GIT_ID = ["-c", "user.name=RasmusCodes", "-c", "user.email=95073323+RasmusCodes@users.noreply.github.com"]


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def model_inputs() -> dict:
    """Fresh nowcasts (re-downloaded if older than 6 hours) and the study-M error scales."""
    for key in ("cleveland_nowcast_month", "cleveland_nowcast_year", "gdpnow"):
        sources.get(key, max_age_hours=6)
    cl = M.cleveland_frames()
    gd = macro.gdpnow_history()
    scales = M.cleveland_long_error_scale(cl)
    scales["gdp"] = M.gdp_error_scale(gd)
    bls = macro.bls_series(["CES0000000001", "LNS14000000"], start_year=2006)
    nfp = bls[bls["series"] == "CES0000000001"].set_index("month")["value"].diff().dropna()
    u3 = bls[bls["series"] == "LNS14000000"].set_index("month")["value"]
    res = (nfp - nfp.rolling(3).mean().shift(1)).dropna()
    res = res[(res.index < M.SPLIT.tz_convert(None)) & (res.index >= pd.Timestamp("2021-07-01"))]
    scales.setdefault("payrolls", {"sd": M.robust_normal(res)[1]})
    return {"cl": cl, "gd": gd, "scales": scales, "nfp": nfp, "u3": u3}


def model_distribution(series: str, event_ticker: str, close: pd.Timestamp, inp: dict) -> dict | None:
    """Mean and scale of the published value, from information available now."""
    fam = M.SERIES[series]["family"]
    now = pd.Timestamp.now(tz="UTC")
    if fam in ("cpi_mom", "core_mom", "cpi_yoy", "core_yoy"):
        target = M.event_month(event_ticker)
        nc = inp["cl"]["month"] if fam.endswith("mom") else inp["cl"]["year"]
        mu = M.nowcast_at(nc, M.SERIES[series]["measure"], target, now + pd.Timedelta(days=1))
        return {"mu": mu, "sd": inp["scales"][fam]["sd"], "source": "Cleveland Fed nowcast",
                "target": str(target)} if np.isfinite(mu) else None
    if fam == "gdp":
        q = inp["gd"]["nowcasts"]
        cl = close.tz_convert(None)
        # the quarter whose ADVANCE estimate this market settles on: it ended 20-100 days before the release
        cands = q[((cl - q["quarter_end"]).dt.days >= 20) & ((cl - q["quarter_end"]).dt.days <= 100)]
        if cands.empty:
            return None  # GDPNow does not nowcast that quarter yet
        qe = cands["quarter_end"].max()
        s = q[q["quarter_end"] == qe].sort_values("date")
        if s.empty:
            return None
        return {"mu": float(s["gdp"].iloc[-1]), "sd": inp["scales"]["gdp"]["sd"], "source": "Atlanta Fed GDPNow",
                "target": str(qe.date()), "nowcast_date": str(s["date"].iloc[-1].date())}
    if fam == "payrolls":
        last3 = inp["nfp"].iloc[-3:]
        return {"mu": float(last3.mean()), "sd": inp["scales"]["payrolls"]["sd"],
                "source": "mean of the last three BLS monthly changes", "target": str(M.event_month(event_ticker))}
    if fam == "u3":
        hist = inp["u3"]
        ch = hist.diff().dropna()
        ch = ch[ch.index >= hist.index.max() - pd.DateOffset(years=10)]
        return {"mu": float(hist.iloc[-1]), "sd": M.robust_normal(ch)[1], "source": "last published rate (random walk)",
                "target": str(M.event_month(event_ticker))}
    return None


def forecast(series_list: list[str], dry_run: bool = False, max_days: float = 7.0, min_hours: float = 0.0) -> list[dict]:
    """Record forecasts for open markets closing within ``max_days``.

    The error scales were estimated 24 hours before release (study M), so forecasts made long before a release
    would be over-confident; the window keeps them close to the conditions the model was calibrated for, and each
    record stores its hours to close so the track record can be split by horizon.
    """
    client = KalshiClient(rate_per_s=3.0)
    inp = model_inputs()
    led = Ledger(LEDGER)
    existing = {(r["event_id"], r["ts"][:10]) for r in led.records() if r["type"] == "forecast"}
    commit = _commit()
    out = []
    for s in series_list:
        series_meta = client.series(s)
        fee = kalshi_fee_from_series(series_meta)
        spec = M.SERIES[s]
        for mk in client.open_markets(s):
            if mk.get("strike_type") not in (None, "greater"):
                continue
            K = M.parse_strike(pd.Series({"floor_strike": to_float(mk.get("floor_strike")), "ticker": mk["ticker"]}))
            if K is None:
                continue
            K *= spec["scale"]
            thr = M.payout_threshold(K, spec["decimals"])
            close = pd.Timestamp(mk["close_time"])
            ahead = (close - pd.Timestamp.now(tz="UTC")).total_seconds()
            if ahead > max_days * 86400 or ahead < min_hours * 3600:
                continue
            dist = model_distribution(s, mk["event_ticker"], close, inp)
            if dist is None or not np.isfinite(dist["sd"]):
                continue
            p = float(np.clip(1 - float(norm_cdf((thr - dist["mu"]) / dist["sd"])), 0.001, 0.999))
            bid, ask = to_float(mk.get("yes_bid_dollars")), to_float(mk.get("yes_ask_dollars"))
            q = Quote(bid=bid, ask=ask, bid_size=to_float(mk.get("yes_bid_size_fp")),
                      ask_size=to_float(mk.get("yes_ask_size_fp")), last=to_float(mk.get("last_price_dollars")),
                      volume_24h=to_float(mk.get("volume_24h_fp")), open_interest=to_float(mk.get("open_interest_fp")),
                      ts=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            hours = (iso_to_ts(mk["close_time"]) - dt.datetime.now(dt.timezone.utc).timestamp()) / 3600
            cmp_ = compare_model_to_market(p, q, fee, q_sd_logit=0.0, limits=RiskLimits(bankroll=1000.0),
                                           hours_to_close=hours)
            if (mk["ticker"], q.ts[:10]) in existing:
                continue
            rec = {"event_id": mk["ticker"], "question": mk.get("title") or mk["ticker"], "domain": "macro",
                   "p": round(p, 4), "close_time": mk["close_time"],
                   "settlement": {"venue": "Kalshi", "rule": mk.get("rules_primary"), "strike": K,
                                  "payout_if_unrounded_at_least": thr, "decimals": spec["decimals"]},
                   "sources": [{"name": dist["source"], "mean": dist["mu"], "sd": dist["sd"],
                                "target": dist.get("target")}],
                   "aggregator": "study-M selection: nowcast source alone (best_single)",
                   "model_version": MODEL_VERSION, "code_commit": commit,
                   "market": {"venue": "Kalshi", "ticker": mk["ticker"], "bid": bid, "ask": ask,
                              "mid": (bid + ask) / 2 if q.two_sided else None, "ts": q.ts,
                              "volume_24h": q.volume_24h, "open_interest": q.open_interest},
                   "extra": {"hours_to_close": round(hours, 1),
                             "comparison": {k: cmp_.get(k) for k in ("difference", "ev_buy_yes", "ev_buy_no",
                                                                      "best_side", "best_ev", "verdict", "warnings",
                                                                      "fee_yes_per_contract", "spread")},
                             "note": "Study M: this model did not beat the market out of sample. Recorded, never traded."}}
            out.append(rec)
            if not dry_run:
                led.add_forecast(event_id=rec["event_id"], question=rec["question"], domain=rec["domain"], p=rec["p"],
                                 close_time=rec["close_time"], settlement=rec["settlement"], sources=rec["sources"],
                                 aggregator=rec["aggregator"], model_version=rec["model_version"],
                                 market=rec["market"], code_commit=commit, extra=rec["extra"])
    return out


def resolve() -> list[dict]:
    client = KalshiClient(rate_per_s=3.0)
    led = Ledger(LEDGER)
    recs = led.records()
    done = {r["event_id"] for r in recs if r["type"] in ("resolution", "void")}
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    added = []
    for eid in sorted({r["event_id"] for r in recs if r["type"] == "forecast"} - done):
        f = next(r for r in recs if r["type"] == "forecast" and r["event_id"] == eid)
        if iso_to_ts(f["close_time"]) > now:
            continue
        m = client.market(eid)
        if not m:
            m = (client.get("/historical/markets", {"tickers": eid}).get("markets") or [{}])[0]
        res = m.get("result")
        if res in ("yes", "no"):
            added.append(led.add_resolution(event_id=eid, outcome=1.0 if res == "yes" else 0.0,
                                            source="Kalshi settlement", resolved_at=m.get("settlement_ts"),
                                            detail=f"expiration value {m.get('expiration_value')}"))
        elif res in ("void", "scalar"):
            added.append(led.add_void(event_id=eid, reason=f"Kalshi result {res}"))
    return added


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=120)


def daily(push: bool = False, max_days: float = 1.5, log=print) -> dict:
    """The scheduled job: settle what closed, forecast what closes in the next ~36 hours, verify, anchor, publish.

    Run once a day after 10:00 ET (Kalshi's macro markets expire at the first 10:00 ET after the release), so the
    day's settlements are in and the next morning's releases are about 24 hours away - the decision time study M
    calibrated the model for. With ``push``, commits ONLY ledger/forecasts.jsonl and ledger/ANCHORS.md (noreply
    identity) and pushes them, so each day's state is dated by the public repository. Only then does it refresh the
    descriptive Polymarket comparison (``_polymarket``), which can neither delay nor block the ledger.
    """
    out = {"started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    res = resolve()
    out["resolutions"] = len(res)
    # only markets 12-36 hours from close: near the 24-hour decision time the model was calibrated for, even when a
    # sleeping laptop starts the job late
    recs = forecast(LIVE_SERIES, max_days=max_days, min_hours=12.0)
    out["forecasts"] = len(recs)
    v = Ledger(LEDGER).verify()
    out["verify_ok"], out["records"] = v["ok"], v["records"]
    if not v["ok"]:
        out["error"] = f"hash chain does not verify: {v['problems'][:2]}"
        log(json.dumps(out))
        return out
    if res or recs:
        out["anchor"] = Ledger(LEDGER).anchor(ANCHORS)
        out["summary"] = Ledger(LEDGER).summary()
        if push:
            files = ["ledger/forecasts.jsonl", "ledger/ANCHORS.md"]
            _git("add", "--", *files)
            msg = (f"Ledger {dt.date.today().isoformat()}: {len(recs)} forecasts, {len(res)} resolutions\n\n"
                   f"Head {out['anchor']['hash'][:16]} at seq {out['anchor']['seq']}; recorded by `pmpe live daily`.")
            c = _git(*GIT_ID, "commit", "-m", msg, "--", *files)
            out["commit"] = (c.stdout or c.stderr).strip().splitlines()[:1]
            p = _git("push", "origin", "HEAD:main")
            out["push_ok"] = p.returncode == 0
            if p.returncode:
                out["push_error"] = p.stderr.strip()[-300:]
    log(json.dumps(out, default=str))     # the ledger's trace first: it stands even if the step below is cut short
    out["polymarket"] = _polymarket(push)
    log(json.dumps({"started_utc": out["started_utc"], "polymarket": out["polymarket"]}, default=str))
    return out


def _polymarket(push: bool) -> dict:
    """After the ledger is published: Polymarket's price for each ledger forecast's proposition (study V matching,
    read-only public endpoints; descriptive), in results/venues/ledger_polymarket.csv. Commits and pushes only that
    file, and only when it changed; any failure is reported and leaves the ledger untouched."""
    try:
        from .research.venues import refresh_ledger
        out = refresh_ledger()
    except Exception as e:  # e.g. an import failure: the ledger run is already complete
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    if push and not out.get("error"):
        st = _git("status", "--porcelain", "--", POLY_CSV)
        if st.returncode == 0 and st.stdout.strip():
            _git("add", "--", POLY_CSV)
            s = out.get("status") or {}
            msg = (f"Polymarket comparison {dt.date.today().isoformat()}: {s.get('ok', 0)} of {out.get('rows', 0)} "
                   f"ledger forecasts priced, {s.get('pending', 0)} pending\n\n"
                   "Descriptive (study V matching, read-only public data); written by `pmpe live daily`.")
            c = _git(*GIT_ID, "commit", "-m", msg, "--", POLY_CSV)
            out["commit"] = (c.stdout or c.stderr).strip().splitlines()[:1]
            p = _git("push", "origin", "HEAD:main")
            out["push_ok"] = p.returncode == 0
            if p.returncode:
                out["push_error"] = p.stderr.strip()[-300:]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["forecast", "resolve", "verify", "anchor", "summary", "daily"])
    ap.add_argument("--series", default=",".join(LIVE_SERIES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-days", type=float, default=7.0)
    ap.add_argument("--push", action="store_true", help="daily: commit and push the ledger files")
    ap.add_argument("--log", default=None, help="daily: append a JSON line per run to this file")
    a = ap.parse_args(argv)
    if a.cmd == "daily":
        def log(line):
            print(line)
            if a.log:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        try:
            daily(push=a.push, max_days=a.max_days if a.max_days != 7.0 else 1.5, log=log)
        except Exception as e:  # the scheduled run must leave a trace even when it fails
            log(json.dumps({"error": f"{type(e).__name__}: {e}",
                            "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}))
            raise
        return
    if a.cmd == "forecast":
        recs = forecast(a.series.split(","), dry_run=a.dry_run, max_days=a.max_days)
        for r in recs:
            c = r["extra"]["comparison"]
            print(f"{r['event_id']:<28} model {r['p']:.3f}  market {r['market']['mid'] if r['market']['mid'] is not None else float('nan'):.3f}  "
                  f"{c.get('verdict') or ''}")
        print(f"{len(recs)} forecasts {'(dry run)' if a.dry_run else 'appended'}")
    elif a.cmd == "resolve":
        print(f"{len(resolve())} resolutions appended")
    elif a.cmd == "verify":
        print(json.dumps(Ledger(LEDGER).verify(), indent=1))
    elif a.cmd == "anchor":
        print(json.dumps(Ledger(LEDGER).anchor(ANCHORS)))
    elif a.cmd == "summary":
        print(json.dumps(Ledger(LEDGER).summary(), indent=1))


if __name__ == "__main__":
    main()

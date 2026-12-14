"""Study V: the same macro propositions on two venues - Kalshi and Polymarket prices 24 hours before close.

Pre-registered in docs/PREREGISTRATION.md (Addendum V, 2026-12-11) and run once.

Unit: a settled Kalshi market of study M's families (KXCPI, KXCPICORE, KXCPIYOY, KXCPICOREYOY, KXPAYROLLS, KXU3,
KXGDP) or of KXFEDDECISION, whose payout set equals a union of the bracket markets of the Polymarket event for the same
release ("exact"). Payroll near-matches are added ("edge1": Kalshi "above K" against Polymarket's bracket edge at K;
the payout sets differ only when the first print is exactly K thousand). Other near-matches are not used.

Prices at the same decision time T = Kalshi close - 24 h:
    Kalshi      midpoint of the last hourly candle ending at or before T within 72 h, two-sided (study M's rule)
    Polymarket  for every bracket of the event, the last full three-hour price-history point (data-api) at or
                before T within 72 h; p = (sum over the union) / (sum over all brackets). The event-time is dropped
                when a bracket has no price or the bracket sum lies outside [0.90, 1.10].
Outcome: the Kalshi result. Polymarket's own settlement of the union is compared with it and used in a sensitivity.

Ledger comparison (descriptive, not part of the test): the same matching and pricing for each live-ledger forecast at
its recording time, in results/venues/ledger_polymarket.csv. The point used is the full bucket before the last
three-hour boundary at or before that time (the response's final observation sits on that boundary and is dropped),
so the price does not depend on when the window is downloaded. A forecast's window is downloaded once the forecast is
LEDGER_MIN_AGE_H old, when that bucket has long been final; until then its row is "pending". `pmpe live daily`
refreshes the file after publishing the ledger (refresh_ledger).

Run:  pmpe study venues            (python -m pmpe.research.venues [--dry-run | --ledger])
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from ..core.scoring import pointwise_log_loss
from ..core.special import logit
from ..core.stats import diebold_mariano, holm, logistic_irls, logit_cluster_cov, t_sf
from ..data.provenance import data_root
from ..markets.polymarket import Bracket, kalshi_proposition, price_at, replicate
from . import macro_markets as mm
from .common import REPO, RESULTS, score_table, to_jsonable, write_manifest

HOURS_BEFORE = mm.HOURS_BEFORE          # 24
MAX_AGE_H = 72
SUM_BAND = (0.90, 1.10)
CLIP = 0.001
NEAR_MATCH_FAMILIES = ("payrolls",)
DM_LAGS = 2
KALSHI_FAMILY = {s: v["family"] for s, v in mm.SERIES.items()} | {"KXFEDDECISION": "fed", "FEDDECISION": "fed"}
LEDGER = REPO / "ledger" / "forecasts.jsonl"
LEDGER_MIN_AGE_H = 6.0     # ledger forecasts younger than this stay "pending" (see the module docstring)
LEDGER_COLS = ["seq", "ticker", "match", "reason", "pm_event_id", "pm_title", "union", "poly_status", "p_poly",
               "p_poly_raw", "bracket_sum", "poly_age_h"]


# ----------------------------------------------------------------------------------------------- Kalshi side
def gdp_quarter(release: pd.Timestamp) -> str:
    """Reference quarter of an advance GDP estimate from its release date (published in the following quarter)."""
    q = (release.month - 1) // 3
    return f"{release.year - 1}Q4" if q == 0 else f"{release.year}Q{q}"


def load_kalshi() -> pd.DataFrame:
    """Settled Kalshi markets of the compared families: proposition interval on the published grid, period and T."""
    m = mm.load_markets()
    m["period"] = [gdp_quarter(c) if f == "gdp" else (str(t) if pd.notna(t) else None)
                   for f, c, t in zip(m["family"], m["close"], m["target"])]
    m["prop"] = [kalshi_proposition(f, strike=k) for f, k in zip(m["family"], m["strike"])]
    f = pd.read_parquet(data_root() / "kalshi" / "markets" / "KXFEDDECISION.parquet")
    f = f[f["result"].isin(["yes", "no"])].copy()
    f["series"] = "KXFEDDECISION"
    f["family"] = "fed"
    f["y"] = (f["result"] == "yes").astype(float)
    f["close"] = pd.to_datetime(f["close_ts"], unit="s", utc=True)
    f["T"] = f["close"] - pd.Timedelta(hours=HOURS_BEFORE)
    f["period"] = [str(p) if pd.notna(p) else None for p in f["event_ticker"].map(mm.event_month)]
    f["prop"] = [kalshi_proposition("fed", label=s) for s in f["yes_sub_title"]]
    f["strike"] = np.nan
    cols = ["ticker", "event_ticker", "series", "family", "period", "close", "T", "y", "strike", "prop"]
    out = pd.concat([m[cols], f[cols]], ignore_index=True)
    return out[out["period"].notna() & out["prop"].notna()].reset_index(drop=True)


def attach_kalshi_quotes(k: pd.DataFrame) -> pd.DataFrame:
    """Study M's quote rule for every series in k (KXFEDDECISION included)."""
    root = data_root() / "kalshi" / "candles"
    h = pd.concat([pd.read_parquet(root / f"{s}_h.parquet") for s in sorted(k["series"].unique())],
                  ignore_index=True)
    T = k.set_index("ticker")["T"].map(lambda t: int(t.timestamp()))
    h = h[h["ticker"].isin(T.index)].copy()
    h["T"] = h["ticker"].map(T)
    h = h[(h["end_ts"] <= h["T"]) & (h["end_ts"] > h["T"] - MAX_AGE_H * 3600)]
    last = h.sort_values("end_ts").groupby("ticker").tail(1).set_index("ticker")
    out = k.copy()
    out["bid"] = out["ticker"].map(last["bid_close"])
    out["ask"] = out["ticker"].map(last["ask_close"])
    out["kalshi_age_h"] = (out["T"].map(lambda t: int(t.timestamp())) - out["ticker"].map(last["end_ts"])) / 3600
    out["two_sided"] = (out["bid"] > 0) & (out["ask"] < 1) & (out["bid"] < out["ask"])
    out["p_kalshi"] = np.where(out["two_sided"], (out["bid"] + out["ask"]) / 2, np.nan)
    return out


# ----------------------------------------------------------------------------------------------- Polymarket side
def _i(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else int(x)


def load_polymarket() -> tuple[pd.DataFrame, dict]:
    """Events with a complete bracket partition, and their brackets (Bracket.market = the brackets.parquet row)."""
    root = data_root() / "polymarket"
    ev = pd.read_parquet(root / "events.parquet")
    br = pd.read_parquet(root / "brackets.parquet")
    ev = ev[ev["partition_ok"] & ev["family"].notna()].copy()
    groups = {}
    for eid, g in br.groupby("event_id"):
        groups[str(eid)] = [Bracket(label=r["label"], a=_i(r["grid_a"]), b=_i(r["grid_b"]), market=r)
                            for r in g.to_dict("records")]
    return ev, groups


def near_union(brackets: list[Bracket], prop) -> list[Bracket] | None:
    """Brackets from the one holding K = a - 1 upward: the payout set {>= K} against Kalshi's {>= K + 1}."""
    a, b = prop
    if a is None or b is not None:
        return None
    u = [br for br in brackets if br.b is None or br.b >= a]
    lows = [br.a for br in u if br.a is not None]
    return u if (u and lows and min(lows) == a - 1) else None


def match(k: pd.DataFrame, ev: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Each Kalshi market with its Polymarket union: the main event first, "(Higher/Lower Brackets)" events only for
    strikes the main event cannot replicate; an exact union before a payroll near-match."""
    cand: dict = {}
    for r in ev.sort_values(["companion", "event_id"]).to_dict("records"):
        cand.setdefault((r["family"], r["period"]), []).append(r)
    rows = []
    for r in k.to_dict("records"):
        found, near, reasons = None, None, []
        for e in cand.get((r["family"], r["period"]), []):
            brs = groups.get(str(e["event_id"]), [])
            union, why = replicate(brs, r["prop"])
            if why == "exact":
                found = (e, union, "exact")
                break
            if why == "edge1" and r["family"] in NEAR_MATCH_FAMILIES and near is None:
                u = near_union(brs, r["prop"])
                if u:
                    near = (e, u, "edge1")
            reasons.append(why)
        found = found or near
        row = {**r, "match": None, "reason": (reasons[0] if reasons else "no Polymarket event"),
               "pm_event_id": None, "pm_title": None, "pm_end": None, "union": None}
        if found:
            e, u, how = found
            row.update(match=how, reason=how, pm_event_id=str(e["event_id"]), pm_title=e["title"],
                       pm_end=e["end_date"], union=json.dumps([b.label for b in u]))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["prop"] = out["prop"].map(lambda p: json.dumps(list(p)) if p is not None else None)
    end = pd.to_datetime(out["pm_end"], utc=True, errors="coerce")
    out["end_gap_d"] = (end - out["close"]).dt.total_seconds() / 86400
    return out


# ----------------------------------------------------------------------------------------------- prices
def load_prices() -> dict:
    """{(yes_token, window_T): [(t, p), ...]} from data/polymarket/prices.parquet."""
    pf = data_root() / "polymarket" / "prices.parquet"
    if not pf.exists():
        return {}
    d = pd.read_parquet(pf).dropna(subset=["t", "p"])
    return {(str(tok), int(T)): list(zip(g["t"].astype(int), g["p"].astype(float)))
            for (tok, T), g in d.groupby(["yes_token", "window_T"])}


def fetched_windows() -> set:
    """(yes_token, window_T) pairs already downloaded, including windows that came back empty."""
    pf = data_root() / "polymarket" / "prices.parquet"
    if not pf.exists():
        return set()
    d = pd.read_parquet(pf, columns=["yes_token", "window_T"]).dropna()
    return {(str(tok), int(T)) for tok, T in zip(d["yes_token"], d["window_T"])}


def poly_prob(brackets: list[Bracket], union_labels: list[str], T: int, prices: dict) -> dict:
    """Normalised Polymarket probability of a union of brackets at T (see the module docstring)."""
    vals, ages = {}, []
    for br in brackets:
        p, age = price_at(prices.get((str(br.market.get("yes_token")), int(T)), []), int(T), MAX_AGE_H * 3600)
        if p is None:
            return {"poly_status": "missing price", "p_poly": np.nan, "p_poly_raw": np.nan, "bracket_sum": np.nan,
                    "poly_age_h": np.nan}
        vals[br.label] = p
        ages.append(age)
    s = sum(vals.values())
    u = sum(vals[x] for x in union_labels)
    ok = SUM_BAND[0] <= s <= SUM_BAND[1]
    return {"poly_status": "ok" if ok else "bracket sum outside band", "p_poly": u / s if s > 0 else np.nan,
            "p_poly_raw": u, "bracket_sum": s, "poly_age_h": max(ages) / 3600}


def union_settlement(brackets: list[Bracket], union_labels: list[str]) -> tuple[str, float | None]:
    """Polymarket's settlement of the union: sum of the YES payouts of its brackets, and a status."""
    sts = [br.market.get("settlement_status") for br in brackets]
    if any(s == "unresolved" or s is None for s in sts):
        return "unresolved", None
    v = sum(float(br.market.get("settlement_yes_value") or 0.0) for br in brackets if br.label in union_labels)
    frac = any(s in ("fifty_fifty", "price") for s in sts)
    return ("fractional" if frac else "resolved"), v


# ----------------------------------------------------------------------------------------------- ledger
def ledger_matches(ev: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Ledger forecasts on Kalshi markets with the Polymarket union for the same proposition (descriptive only)."""
    if not LEDGER.exists():
        return pd.DataFrame()
    recs = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "forecast":
            continue
        tk = str(rec.get("event_id") or "")
        series = tk.split("-")[0]
        fam = KALSHI_FAMILY.get(series)
        if fam is None:
            continue
        close = pd.Timestamp(rec.get("close_time"))
        ev_tk = tk.rsplit("-", 1)[0]
        period = gdp_quarter(close) if fam == "gdp" else (str(mm.event_month(ev_tk) or "") or None)
        st = rec.get("settlement") or {}
        prop = (kalshi_proposition("fed", label=(rec.get("market") or {}).get("subtitle") or st.get("subtitle"))
                if fam == "fed" else kalshi_proposition(fam, strike=st.get("strike")))
        recs.append({"ticker": tk, "event_ticker": ev_tk, "series": series, "family": fam, "period": period,
                     "close": close, "T": pd.Timestamp(rec["ts"]), "y": np.nan, "strike": st.get("strike"),
                     "prop": prop, "seq": rec.get("seq"), "kalshi_mid": (rec.get("market") or {}).get("mid"),
                     "p_ledger": rec.get("p")})
    if not recs:
        return pd.DataFrame()
    k = pd.DataFrame(recs)
    k = k[k["period"].notna() & k["prop"].notna()]
    return match(k, ev, groups)


def price_windows(ledger_only: bool = False, now: float | None = None) -> pd.DataFrame:
    """(yes_token, T) pairs whose price histories study V and the ledger comparison need: every bracket of each
    matched Polymarket event at each Kalshi decision time, and at each matched ledger forecast time once that
    forecast is LEDGER_MIN_AGE_H old. ``ledger_only`` skips the study's windows (and the Kalshi data)."""
    ev, groups = load_polymarket()
    lg = ledger_matches(ev, groups)
    if len(lg):
        cut = pd.Timestamp((time.time() if now is None else now) - LEDGER_MIN_AGE_H * 3600, unit="s", tz="UTC")
        lg = lg[pd.to_datetime(lg["T"], utc=True) <= cut]
    frames = [lg] if ledger_only else [match(load_kalshi(), ev, groups), lg]
    rows = []
    for d in frames:
        if not len(d):
            continue
        d = d[d["match"].notna()].drop_duplicates(["pm_event_id", "T"])
        for r in d.to_dict("records"):
            for br in groups[r["pm_event_id"]]:
                rows.append({"yes_token": str(br.market.get("yes_token")), "T": int(pd.Timestamp(r["T"]).timestamp())})
    return pd.DataFrame(rows, columns=["yes_token", "T"]).drop_duplicates().reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- study
def _sha(path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def input_hashes() -> dict:
    root = data_root()
    files = [root / "polymarket" / f for f in ("events.parquet", "brackets.parquet", "prices.parquet")]
    files += [root / "kalshi" / "markets" / f"{s}.parquet" for s in list(mm.SERIES) + ["KXFEDDECISION"]]
    files += [root / "kalshi" / "candles" / f"{s}_h.parquet" for s in list(mm.SERIES) + ["KXFEDDECISION"]]
    return {str(p.relative_to(root)).replace("\\", "/"): _sha(p) for p in files}


def addendum_commit() -> str | None:
    try:
        return subprocess.run(["git", "log", "--format=%h", "-S", "## Addendum V", "--", "docs/PREREGISTRATION.md"],
                              cwd=REPO, capture_output=True, text=True, timeout=10).stdout.split()[-1]
    except Exception:
        return None


def attach_poly(mt: pd.DataFrame, groups: dict, prices: dict) -> pd.DataFrame:
    rows = []
    for r in mt.to_dict("records"):
        brs = groups[r["pm_event_id"]]
        labels = json.loads(r["union"])
        T = int(pd.Timestamp(r["T"]).timestamp())
        pp = poly_prob(brs, labels, T, prices)
        st, v = union_settlement(brs, labels)
        rows.append({**r, **pp, "pm_settle_status": st, "pm_union_value": v})
    return pd.DataFrame(rows)


def hypothesis_tests(d: pd.DataFrame) -> list[dict]:
    """V-H1 (two-sided DM on release-level log loss), V-H2 / V-H3 (encompassing, one-sided), Holm over the three."""
    y = d["y"].to_numpy(float)
    pk, pp = d["pk"].to_numpy(float), d["pp"].to_numpy(float)
    ll = pd.DataFrame({"release": d["release"].to_numpy(), "close": d["close"].to_numpy(),
                       "a": pointwise_log_loss(pk, y), "b": pointwise_log_loss(pp, y)})
    rel = ll.groupby("release").agg(close=("close", "min"), a=("a", "mean"), b=("b", "mean")).sort_values("close")
    dm = diebold_mariano(rel["a"].to_numpy(), rel["b"].to_numpy(), lags=DM_LAGS)
    h1 = {"mean_diff_kalshi_minus_polymarket": dm["mean_diff"], "dm_stat": dm["stat"], "p_two_sided": dm["p_value"],
          "releases": dm["n"]}
    X = np.column_stack([np.ones(len(d)), logit(pk), logit(pp)])
    fit = logistic_irls(X, y)
    V = logit_cluster_cov(X, y, fit, d["release"].to_numpy())
    se = np.sqrt(np.diag(V))
    G = int(d["release"].nunique())
    z_k, z_p = fit.coef[1] / se[1], fit.coef[2] / se[2]
    common = {"coef_const_kalshi_polymarket": fit.coef.tolist(), "se_cluster": se.tolist(), "clusters": G}
    h2 = {**common, "t_polymarket": float(z_p), "p_one_sided": float(t_sf(z_p, G - 1))}
    h3 = {**common, "t_kalshi": float(z_k), "p_one_sided": float(t_sf(z_k, G - 1))}
    adj = holm(np.nan_to_num([h1["p_two_sided"], h2["p_one_sided"], h3["p_one_sided"]], nan=1.0))
    return [{"id": "V-H1", "claim": "Kalshi and Polymarket log losses differ (two-sided)", **h1, "p_holm": adj[0]},
            {"id": "V-H2", "claim": "Polymarket adds information beyond Kalshi (encompassing)", **h2, "p_holm": adj[1]},
            {"id": "V-H3", "claim": "Kalshi adds information beyond Polymarket (encompassing)", **h3, "p_holm": adj[2]}]


def describe(d: pd.DataFrame) -> pd.DataFrame:
    def one(g):
        gap = g["pk"] - g["pp"]
        return pd.Series({"pairs": len(g), "releases": g["release"].nunique(), "events": g["event_ticker"].nunique(),
                          "mean_abs_gap": float(gap.abs().mean()), "median_abs_gap": float(gap.abs().median()),
                          "share_gap_over_5c": float((gap.abs() > 0.05).mean()), "mean_gap": float(gap.mean()),
                          "corr": float(np.corrcoef(g["pk"], g["pp"])[0, 1]) if len(g) > 2 else np.nan,
                          "ll_kalshi": float(np.mean(pointwise_log_loss(g["pk"], g["y"]))),
                          "ll_polymarket": float(np.mean(pointwise_log_loss(g["pp"], g["y"]))),
                          "brier_kalshi": float(np.mean((g["pk"] - g["y"]) ** 2)),
                          "brier_polymarket": float(np.mean((g["pp"] - g["y"]) ** 2)),
                          "kalshi_spread_median": float((g["ask"] - g["bid"]).median()),
                          "bracket_sum_median": float(g["bracket_sum"].median())})
    rows = [one(g).rename(f) for f, g in d.groupby("family")] + [one(d).rename("all")]
    return pd.DataFrame(rows).reset_index(names="family")


def run(write: bool = True) -> dict:
    k = attach_kalshi_quotes(load_kalshi())
    ev, groups = load_polymarket()
    mt = match(k, ev, groups)
    prices = load_prices()
    if not prices:
        raise SystemExit("no Polymarket prices: run `pmpe collect polymarket --prices` first")
    m = attach_poly(mt[mt["match"].notna()], groups, prices)
    m["release"] = m["close"].dt.strftime("%Y-%m-%d")
    m["pk"] = np.clip(m["p_kalshi"], CLIP, 1 - CLIP)
    m["pp"] = np.clip(m["p_poly"], CLIP, 1 - CLIP)
    flow = {"kalshi_markets": int(len(k)), "kalshi_two_sided": int(k["two_sided"].sum()),
            "matched": mt["match"].value_counts().to_dict(),
            "unmatched_reasons": mt.loc[mt["match"].isna(), "reason"].value_counts().to_dict(),
            "matched_two_sided": int(m["two_sided"].sum()),
            "poly_status_two_sided": m.loc[m["two_sided"], "poly_status"].value_counts().to_dict()}
    d = m[m["two_sided"] & (m["poly_status"] == "ok")].copy()
    hyp = hypothesis_tests(d)
    scores = score_table(d, ["pk", "pp"]).replace({"forecast": {"pk": "kalshi", "pp": "polymarket"}})
    by_family = describe(d)
    agree = d["pm_settle_status"].value_counts().to_dict()
    res = d[d["pm_settle_status"] == "resolved"]
    disagree = int((res["pm_union_value"].round(6) != res["y"]).sum())
    sens = {}
    s1 = d[d["match"] == "exact"]
    sens["exact_only"] = hypothesis_tests(s1) if s1["release"].nunique() > 3 else None
    s2 = d[(d["pm_settle_status"] == "resolved") & (d["pm_union_value"].round(6) == d["y"])]
    sens["same_settlement_only"] = hypothesis_tests(s2) if s2["release"].nunique() > 3 else None
    s3 = m[m["two_sided"] & m["p_poly_raw"].notna()].copy()
    s3["pp"] = np.clip(s3["p_poly_raw"], CLIP, 1 - CLIP)
    s3["pk"] = np.clip(s3["p_kalshi"], CLIP, 1 - CLIP)
    sens["unnormalised_any_sum"] = hypothesis_tests(s3) if s3["release"].nunique() > 3 else None
    summary = {"study": "V", "question": "Kalshi vs Polymarket on the same macro propositions at T = Kalshi close - 24h",
               "pairs": int(len(d)), "releases": int(d["release"].nunique()), "events": int(d["event_ticker"].nunique()),
               "period_first": str(d["close"].min().date()) if len(d) else None,
               "period_last": str(d["close"].max().date()) if len(d) else None,
               "hypotheses": hyp, "sample_flow": flow,
               "settlement": {"polymarket_status": agree, "resolved_but_different_from_kalshi": disagree},
               "sensitivity": sens,
               "ages_h": {"kalshi_median": float(d["kalshi_age_h"].median()),
                          "polymarket_max_bracket_median": float(d["poly_age_h"].median())},
               "end_gap_days_abs_max": float(d["end_gap_d"].abs().max()) if len(d) else None,
               "deviations": []}
    if write:
        out = RESULTS / "venues"
        out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out / "scores.csv", index=False)
        by_family.to_csv(out / "by_family.csv", index=False)
        (out / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
        priv = RESULTS / "private"
        priv.mkdir(parents=True, exist_ok=True)
        m.drop(columns=["pm_end"]).to_parquet(priv / "venues_pairs.parquet", index=False)
        write_manifest(out, "V", {"hours_before_close": HOURS_BEFORE, "max_quote_age_h": MAX_AGE_H,
                                  "bracket_sum_band": list(SUM_BAND), "clip": CLIP, "dm_lags": DM_LAGS,
                                  "near_match_families": list(NEAR_MATCH_FAMILIES), "cluster": "Kalshi close date (UTC)"},
                       input_hashes(),
                       {"preregistration": f"docs/PREREGISTRATION.md, Addendum V (commit {addendum_commit()})"})
    return {"summary": summary, "scores": scores, "by_family": by_family, "pairs": m}


def ledger_compare(now: float | None = None) -> pd.DataFrame:
    """Polymarket's price for each ledger forecast's proposition at the forecast time (for the terminal). A matched
    forecast stays "pending" until it is LEDGER_MIN_AGE_H old and every bracket's window has been downloaded."""
    ev, groups = load_polymarket()
    lg = ledger_matches(ev, groups)
    if not len(lg):
        return pd.DataFrame(columns=LEDGER_COLS)
    prices, have = load_prices(), fetched_windows()
    cut = (time.time() if now is None else now) - LEDGER_MIN_AGE_H * 3600
    rows = []
    for r in lg.to_dict("records"):
        if r["match"] is None or (isinstance(r["match"], float) and np.isnan(r["match"])):
            rows.append({"seq": r["seq"], "ticker": r["ticker"], "match": None, "reason": r["reason"],
                         "pm_event_id": None, "pm_title": None, "union": None, "poly_status": "no match"})
            continue
        labels, T, brs = json.loads(r["union"]), int(pd.Timestamp(r["T"]).timestamp()), groups[r["pm_event_id"]]
        row = {"seq": r["seq"], "ticker": r["ticker"], "match": r["match"], "reason": r["reason"],
               "pm_event_id": r["pm_event_id"], "pm_title": r["pm_title"], "union": labels}
        if T > cut or any((str(br.market.get("yes_token")), T) not in have for br in brs):
            rows.append({**row, "poly_status": "pending"})
        else:
            rows.append({**row, **poly_prob(brs, labels, T, prices)})
    return pd.DataFrame(rows).reindex(columns=LEDGER_COLS)


def write_ledger_compare(now: float | None = None) -> pd.DataFrame:
    """results/venues/ledger_polymarket.csv: one row per ledger forecast on a study-V family (refreshable; not a
    test). Written to a temporary file first, so a failed run never leaves a half-written table."""
    lc = ledger_compare(now)
    out = RESULTS / "venues"
    out.mkdir(parents=True, exist_ok=True)
    if len(lc):
        lc = lc.assign(union=lc["union"].map(lambda u: json.dumps(u) if isinstance(u, list) else None))
    tmp = out / "ledger_polymarket.csv.tmp"
    lc.to_csv(tmp, index=False)
    os.replace(tmp, out / "ledger_polymarket.csv")
    return lc


def refresh_ledger(rate: float = 4.0, budget_s: float = 600.0, client=None) -> dict:
    """The daily job's Polymarket step (read-only, descriptive): refresh the Gamma events, download the windows of
    ledger forecasts that are LEDGER_MIN_AGE_H old and not yet fetched (at most ``budget_s`` seconds; the rest waits
    for the next run), rewrite results/venues/ledger_polymarket.csv. Never raises: errors come back in the result."""
    from ..data.polymarket_collect import collect_events, collect_prices
    from ..markets.polymarket import PolymarketClient
    out = {}
    try:
        client = client or PolymarketClient(rate_per_s=rate)
        out["events"] = collect_events(client)["events"]
        w = price_windows(ledger_only=True)
        p = collect_prices(client, w, deadline=time.time() + budget_s)
        out.update(windows=int(len(w)), new_windows=p["fetched"], stopped_early=p["stopped_early"],
                   requests=client.n_requests)
        lc = write_ledger_compare()
        out["rows"] = int(len(lc))
        out["status"] = {str(k): int(n) for k, n in lc["poly_status"].value_counts().items()} if len(lc) else {}
    except Exception as e:  # the ledger job must finish whatever happens here
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def dry_run() -> dict:
    """Matching on metadata only (no Polymarket prices or settlements read)."""
    k = attach_kalshi_quotes(load_kalshi())
    ev, groups = load_polymarket()
    mt = match(k, ev, groups)
    two = mt[mt["two_sided"]]
    out = {"kalshi_markets": len(mt), "two_sided": int(mt["two_sided"].sum()),
           "by_family_match": two.groupby(["family", mt["match"].fillna("none")]).size().unstack(fill_value=0).to_dict(
               orient="index"),
           "releases_with_a_match": int(two.loc[two["match"].notna(), "close"].dt.strftime("%Y-%m-%d").nunique()),
           "unmatched_reasons": two.loc[two["match"].isna(), "reason"].value_counts().to_dict(),
           "end_gap_days": two.loc[two["match"].notna(), "end_gap_d"].describe().round(2).to_dict(),
           "windows": len(price_windows())}
    lg = ledger_matches(ev, groups)
    out["ledger_forecasts_matched"] = (lg["match"].value_counts().to_dict() if len(lg) else {})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmpe study venues")
    ap.add_argument("--dry-run", action="store_true", help="matching counts from metadata only")
    ap.add_argument("--ledger", action="store_true", help="only refresh the ledger comparison (descriptive)")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(json.dumps(to_jsonable(dry_run()), indent=1, default=str))
        return
    if a.ledger:
        lc = write_ledger_compare()
        print(json.dumps({"ledger_forecasts": len(lc),
                          "matched": int(lc["match"].notna().sum()) if len(lc) else 0,
                          "priced": int((lc["poly_status"] == "ok").sum()) if len(lc) else 0}))
        return
    r = run()
    write_ledger_compare()
    print(json.dumps(to_jsonable({k: v for k, v in r["summary"].items() if k != "sensitivity"}), indent=1))


if __name__ == "__main__":
    main()

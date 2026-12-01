"""Study M: macro releases - does a model built from public nowcasts beat Kalshi, and does it pay after costs?

Pre-registered in docs/PREREGISTRATION.md. Markets: settled Kalshi KXCPI, KXCPICORE, KXCPIYOY, KXCPICOREYOY,
KXGDP, KXPAYROLLS, KXU3 ("above K" contracts). Decision time T = close - 24h.

Sources (never market prices), each turned into P(published value > K) with the contract's rounding rule:
    nowcast/model  CPI families: Cleveland Fed nowcast at T; GDP: Atlanta Fed GDPNow at T; both with normal errors
                   whose scale is estimated from nowcast errors on releases before 2024-07-01. Payrolls: mean of the
                   last three first prints. Unemployment: last first print (random walk).
    base rate      trailing distribution of first prints (10 years; 2 years for payrolls; U3 levels over 10 years)
Normal fits use the median and 1.4826 x MAD, so the 2020 outliers do not blow up the spread.
The model combines the two sources with the aggregator that has the best blocked-CV log loss on the training
markets (closing before 2024-07-01); the test markets close from 2024-07-01.

Run:  python -m pmpe.research.macro_markets
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

from ..core.scoring import pointwise_log_loss
from ..core.special import expit, logit, norm_cdf
from ..core.stats import cluster_bootstrap_ci, diebold_mariano, holm, logistic_irls, logit_cluster_cov, t_sf
from ..data import macro
from ..data.provenance import data_root
from ..markets.contracts import KalshiFee
from .common import RESULTS, aggregator_suite, score_table, to_jsonable, write_manifest

SERIES = {
    "KXCPI": {"family": "cpi_mom", "measure": "CPI Inflation", "decimals": 1, "scale": 1.0},
    "KXCPICORE": {"family": "core_mom", "measure": "Core CPI Inflation", "decimals": 1, "scale": 1.0},
    "KXCPIYOY": {"family": "cpi_yoy", "measure": "CPI Inflation", "decimals": 1, "scale": 1.0},
    "KXCPICOREYOY": {"family": "core_yoy", "measure": "Core CPI Inflation", "decimals": 1, "scale": 1.0},
    "KXGDP": {"family": "gdp", "decimals": 1, "scale": 1.0},
    "KXPAYROLLS": {"family": "payrolls", "decimals": 0, "scale": 1e-3},   # strikes in jobs -> thousands
    "KXU3": {"family": "u3", "decimals": 1, "scale": 1.0},
}
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
HOURS_BEFORE = 24
MAX_QUOTE_AGE_H = 72
THRESHOLDS = [0.0, 0.02, 0.05]
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                      "DEC"], start=1)}


# ----------------------------------------------------------------------------------------------- markets
def parse_strike(row) -> float | None:
    if pd.notna(row["floor_strike"]):
        return float(row["floor_strike"])
    m = re.search(r"-T(N?)([0-9.]+)$", str(row["ticker"]))
    if not m:
        return None
    v = float(m.group(2))
    return -v if m.group(1) else v


def event_month(event_ticker: str) -> pd.Period | None:
    """Reference month from tickers like KXCPI-26SEP, CPI-22NOV, PROLLS-23DECB or KXCPICORE-25DECT."""
    m = re.search(r"-(\d{2})([A-Z]{3})", event_ticker)
    if not m or m.group(2) not in MONTHS:
        return None
    return pd.Period(year=2000 + int(m.group(1)), month=MONTHS[m.group(2)], freq="M")


def published_step(decimals: int) -> float:
    return 10.0 ** (-decimals)


def payout_threshold(K: float, decimals: int) -> float:
    """Smallest unrounded value that publishes strictly above K: (next grid value above K) - half a step.

    Strikes are first snapped to the published grid when they differ from it only by float noise (4.099999 ->
    4.1), so "above 4.1" needs 4.15, while a payroll strike of 215.999 thousand needs a published 216, i.e. 215.5.
    """
    step = published_step(decimals)
    q = K / step
    if abs(q - round(q)) < 1e-4:
        q = round(q)
    nxt = (math.floor(q + 1e-9) + 1) * step
    return nxt - step / 2


def load_markets() -> pd.DataFrame:
    root = data_root() / "kalshi"
    parts = []
    for s, spec in SERIES.items():
        m = pd.read_parquet(root / "markets" / f"{s}.parquet")
        m = m[m["result"].isin(["yes", "no"])].copy()
        m["series"] = s
        m["family"] = spec["family"]
        m["strike"] = m.apply(parse_strike, axis=1) * spec["scale"]
        m["decimals"] = spec["decimals"]
        m["y"] = (m["result"] == "yes").astype(float)
        m["close"] = pd.to_datetime(m["close_ts"], unit="s", utc=True)
        m["T"] = m["close"] - pd.Timedelta(hours=HOURS_BEFORE)
        m["target"] = m["event_ticker"].map(event_month)
        parts.append(m)
    out = pd.concat(parts, ignore_index=True)
    out = out[out["strike"].notna() & out["strike_type"].fillna("greater").eq("greater")]
    out["threshold"] = [payout_threshold(k, d) for k, d in zip(out["strike"], out["decimals"])]
    return out


def attach_quotes(m: pd.DataFrame) -> pd.DataFrame:
    root = data_root() / "kalshi" / "candles"
    h = pd.concat([pd.read_parquet(root / f"{s}_h.parquet") for s in SERIES], ignore_index=True)
    T = m.set_index("ticker")["T"].map(lambda t: int(t.timestamp()))
    h = h[h["ticker"].isin(T.index)].copy()
    h["T"] = h["ticker"].map(T)
    h = h[(h["end_ts"] <= h["T"]) & (h["end_ts"] > h["T"] - MAX_QUOTE_AGE_H * 3600)]
    last = h.sort_values("end_ts").groupby("ticker").tail(1).set_index("ticker")
    out = m.copy()
    out["bid"] = out["ticker"].map(last["bid_close"])
    out["ask"] = out["ticker"].map(last["ask_close"])
    out["quote_age_h"] = (out["T"].map(lambda t: int(t.timestamp())) - out["ticker"].map(last["end_ts"])) / 3600
    out["two_sided"] = (out["bid"] > 0) & (out["ask"] < 1) & (out["bid"] < out["ask"])
    out["p_market"] = np.where(out["two_sided"], (out["bid"] + out["ask"]) / 2, np.nan)
    return out


# ----------------------------------------------------------------------------------------------- source data
def robust_normal(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    return med, max(mad, 1e-6)


def cleveland_frames():
    out = {}
    for kind in ("month", "year"):
        nc = macro.cleveland_nowcasts(kind)
        nc["date"] = pd.to_datetime(nc["date"])
        out[kind] = nc
    return out


def first_prints_cleveland(nc: pd.DataFrame, measure: str) -> pd.DataFrame:
    a = nc[nc["measure"] == f"Actual {measure}"][["target", "date", "value"]].rename(
        columns={"date": "released", "value": "actual"})
    return a.drop_duplicates("target", keep="last")


def nowcast_at(nc: pd.DataFrame, measure: str, target: pd.Period, T: pd.Timestamp) -> float:
    s = nc[(nc["measure"] == measure) & (nc["target"] == target) &
           (nc["date"] <= pd.Timestamp(T.tz_convert(None).date()) - pd.Timedelta(days=1))]
    return float(s.sort_values("date")["value"].iloc[-1]) if len(s) else np.nan


def build_source_inputs(m: pd.DataFrame) -> pd.DataFrame:
    """Per event: the nowcast/model mean and scale, and the base-rate mean and scale, known at T."""
    cl = cleveland_frames()
    gd = macro.gdpnow_history()
    bls = macro.bls_series(["CES0000000001", "LNS14000000"], start_year=2006)
    nfp = bls[bls["series"] == "CES0000000001"].set_index("month")["value"].diff().dropna()  # thousands
    u3 = bls[bls["series"] == "LNS14000000"].set_index("month")["value"]
    events = m.groupby("event_ticker").agg(series=("series", "first"), family=("family", "first"),
                                           target=("target", "first"), T=("T", "min"), close=("close", "min"),
                                           expiration_value=("expiration_value", "first")).reset_index()
    rows = []
    for _, e in events.iterrows():
        fam, T = e["family"], e["T"]
        Tn = T.tz_convert(None)
        rec = {"event_ticker": e["event_ticker"], "family": fam, "T": T, "close": e["close"]}
        if fam != "gdp" and (e["target"] is None or pd.isna(e["target"])):
            rows.append(rec)
            continue
        if fam in ("cpi_mom", "core_mom", "cpi_yoy", "core_yoy"):
            nc = cl["month"] if fam.endswith("mom") else cl["year"]
            measure = SERIES[e["series"]]["measure"]
            fp = first_prints_cleveland(nc, measure)
            rec["model_mu"] = nowcast_at(nc, measure, e["target"], T)
            past = fp[(fp["released"] < Tn) & (fp["released"] >= Tn - pd.DateOffset(years=10))]
            rec["base_mu"], rec["base_sd"] = robust_normal(past["actual"]) if len(past) >= 12 else (np.nan, np.nan)
        elif fam == "gdp":
            q_end = pd.Timestamp(e["close"].tz_convert(None).date())
            cands = gd["track"][(q_end - gd["track"]["quarter_end"]).dt.days.between(20, 100)]
            if len(cands):
                qe = cands["quarter_end"].max()
                s = gd["nowcasts"][(gd["nowcasts"]["quarter_end"] == qe) &
                                   (gd["nowcasts"]["date"] <= pd.Timestamp(Tn.date()) - pd.Timedelta(days=1))]
                rec["model_mu"] = float(s.sort_values("date")["gdp"].iloc[-1]) if len(s) else np.nan
                rec["quarter_end"] = qe
            past = gd["track"][(gd["track"]["quarter_end"] + pd.Timedelta(days=28) < Tn) &
                               (gd["track"]["quarter_end"] >= Tn - pd.DateOffset(years=10))]
            rec["base_mu"], rec["base_sd"] = robust_normal(past["advance"]) if len(past) >= 12 else (np.nan, np.nan)
        elif fam == "payrolls":
            hist = nfp[nfp.index < (e["target"].start_time)]
            last3 = hist.iloc[-3:]
            rec["model_mu"] = float(last3.mean()) if len(last3) == 3 else np.nan
            past = hist[hist.index >= e["target"].start_time - pd.DateOffset(years=2)]
            rec["base_mu"], rec["base_sd"] = robust_normal(past) if len(past) >= 12 else (np.nan, np.nan)
        elif fam == "u3":
            hist = u3[u3.index < e["target"].start_time]
            rec["model_mu"] = float(hist.iloc[-1]) if len(hist) else np.nan
            past = hist[hist.index >= e["target"].start_time - pd.DateOffset(years=10)]
            rec["base_mu"], rec["base_sd"] = robust_normal(past) if len(past) >= 24 else (np.nan, np.nan)
            ch = hist.diff().dropna()
            ch = ch[ch.index >= e["target"].start_time - pd.DateOffset(years=10)]
            rec["rw_sd"] = robust_normal(ch)[1] if len(ch) >= 24 else np.nan
        rows.append(rec)
    ev = pd.DataFrame(rows)
    ev["actual"] = actual_first_print(events, cl, gd)
    return ev


def actual_first_print(events: pd.DataFrame, cl, gd) -> np.ndarray:
    """Published first print for each event, used only for estimating error scales on TRAINING releases."""
    out = []
    for _, e in events.iterrows():
        v = str(e["expiration_value"] or "")
        num = re.sub(r"[^0-9.\-]", "", v.replace(",", ""))
        try:
            val = float(num) if num not in ("", "-", ".") and "Above" not in v else np.nan
        except ValueError:
            val = np.nan
        if e["family"] == "payrolls" and np.isfinite(val):
            val = val / 1000.0
        out.append(val)
    return np.array(out)


def model_scale(ev: pd.DataFrame) -> dict:
    """Error scale of each family's model mean, from training releases only (robust)."""
    scales = {}
    tr = ev[ev["close"] < SPLIT]
    for fam, g in tr.groupby("family"):
        if fam == "u3":
            continue
        err = (g["actual"] - g["model_mu"]).dropna()
        scales[fam] = {"sd": robust_normal(err)[1] if len(err) >= 8 else np.nan,
                       "bias": float(np.median(err)) if len(err) else 0.0, "n": int(len(err))}
    return scales


ERR_WINDOW_START = pd.Timestamp("2021-07-01")  # first Kalshi macro markets: the training window starts here


def cleveland_long_error_scale(cl) -> dict:
    """Nowcast errors for every monthly release in the training window [2021-07, split), as pre-registered."""
    out = {}
    for fam, kind, measure in [("cpi_mom", "month", "CPI Inflation"), ("core_mom", "month", "Core CPI Inflation"),
                               ("cpi_yoy", "year", "CPI Inflation"), ("core_yoy", "year", "Core CPI Inflation")]:
        nc = cl[kind]
        fp = first_prints_cleveland(nc, measure)
        errs = []
        win = (fp["released"] < SPLIT.tz_convert(None)) & (fp["released"] >= ERR_WINDOW_START)
        for _, r in fp[win].iterrows():
            # nowcast published at least one day before the day preceding the release (same rule as at T)
            T = pd.Timestamp(r["released"]).tz_localize("UTC") - pd.Timedelta(hours=HOURS_BEFORE)
            mu = nowcast_at(nc, measure, r["target"], T)
            if np.isfinite(mu):
                errs.append(r["actual"] - mu)
        e = np.array(errs)
        out[fam] = {"sd": robust_normal(e)[1], "bias": float(np.median(e)), "n": int(e.size)}
    return out


def gdp_error_scale(gd) -> dict:
    rel = gd["track"]["quarter_end"] + pd.Timedelta(days=30)
    tr = gd["track"][(rel < SPLIT.tz_convert(None)) & (rel >= ERR_WINDOW_START)]
    e = (tr["advance"] - tr["final_nowcast"]).dropna()
    return {"sd": robust_normal(e)[1], "bias": float(np.median(e)), "n": int(e.size)}


def source_probabilities(m: pd.DataFrame, ev: pd.DataFrame, scales: dict) -> pd.DataFrame:
    out = m.merge(ev[["event_ticker", "model_mu", "base_mu", "base_sd"] +
                     (["rw_sd"] if "rw_sd" in ev else [])], on="event_ticker", how="left")
    p_model, p_base = [], []
    for _, r in out.iterrows():
        thr = r["threshold"]
        if r["family"] == "u3":
            sd = r.get("rw_sd", np.nan)
            mu = r["model_mu"]
        else:
            sc = scales.get(r["family"], {})
            sd, mu = sc.get("sd", np.nan), r["model_mu"]
        p_model.append(1 - float(norm_cdf((thr - mu) / sd)) if np.isfinite(mu) and np.isfinite(sd) else np.nan)
        p_base.append(1 - float(norm_cdf((thr - r["base_mu"]) / r["base_sd"])) if np.isfinite(r["base_mu"]) else np.nan)
    out["src_model"] = np.clip(p_model, 1e-4, 1 - 1e-4)
    out["src_base"] = np.clip(p_base, 1e-4, 1 - 1e-4)
    return out


# ----------------------------------------------------------------------------------------------- aggregation
def choose_aggregator(tr: pd.DataFrame) -> tuple[str, dict]:
    """Blocked 5-fold CV by release (events sorted by close) on the training markets."""
    P = tr[["src_model", "src_base"]].to_numpy()
    y = tr["y"].to_numpy()
    ev_order = tr.groupby("event_ticker")["close"].min().sort_values().index.to_list()
    folds = np.array_split(np.array(ev_order), 5)
    cv = {}
    for name in aggregator_suite().keys():
        if name == "base_rate":
            continue
        loss, n = 0.0, 0
        for f in folds:
            te = tr["event_ticker"].isin(f).to_numpy()
            agg = aggregator_suite()[name]
            try:
                agg.fit(P[~te], y[~te], None)
                p = np.clip(agg.predict(P[te], None), 1e-6, 1 - 1e-6)
            except Exception:
                p = np.full(te.sum(), 0.5)
            loss += float(np.sum(pointwise_log_loss(p, y[te])))
            n += int(te.sum())
        cv[name] = loss / max(n, 1)
    best = min(cv, key=cv.get)
    return best, cv


# ----------------------------------------------------------------------------------------------- trading
def trade_rule(df: pd.DataFrame, p_col: str, theta: float) -> pd.DataFrame:
    fee = KalshiFee()
    rows = []
    for _, r in df.iterrows():
        a, b, q, y = r["ask"], r["bid"], r[p_col], r["y"]
        mult = r.get("fee_multiplier") if pd.notna(r.get("fee_multiplier")) else 1.0
        f = KalshiFee(taker_rate=0.07 * mult)
        fy, fn = f.taker(a, 1), f.taker(1 - b, 1)
        ev_yes, ev_no = q - a - fy, b - q - fn
        if max(ev_yes, ev_no) <= theta:
            continue
        if ev_yes >= ev_no:
            rows.append({"ticker": r["ticker"], "event_ticker": r["event_ticker"], "family": r["family"],
                         "side": "yes", "apparent_ev": ev_yes, "pnl": y - a - fy, "price": a, "fee": fy})
        else:
            rows.append({"ticker": r["ticker"], "event_ticker": r["event_ticker"], "family": r["family"],
                         "side": "no", "apparent_ev": ev_no, "pnl": b - y - fn, "price": 1 - b, "fee": fn})
    _ = fee
    return pd.DataFrame(rows)


def cluster_mean_test(x, groups) -> dict:
    """Mean with cluster-robust SE (sum residuals within cluster), one-sided p for mean > 0 (t with G-1 df)."""
    x = np.asarray(x, dtype=float)
    g = pd.Series(x - x.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    G, n = g.size, x.size
    se = math.sqrt(G / (G - 1) * np.sum(g ** 2)) / n if G > 1 else float("nan")
    t = x.mean() / se if se > 0 else float("nan")
    return {"n": int(n), "clusters": int(G), "mean": float(x.mean()), "se": se, "t": t,
            "p_one_sided": float(t_sf(t, G - 1)) if np.isfinite(t) else float("nan")}


def run(write: bool = True, validate_only: bool = False) -> dict:
    m = attach_quotes(load_markets())
    ev = build_source_inputs(m)
    cl = cleveland_frames()
    gd = macro.gdpnow_history()
    scales = cleveland_long_error_scale(cl)
    scales["gdp"] = gdp_error_scale(gd)
    kalshi_scales = model_scale(ev)
    for fam in ("payrolls",):
        scales[fam] = kalshi_scales.get(fam, {"sd": np.nan})
    if not np.isfinite(scales.get("payrolls", {}).get("sd", np.nan)):
        # too few Kalshi-era payroll first prints before the split: use BLS revised history residuals
        bls = macro.bls_series(["CES0000000001", "LNS14000000"], start_year=2006)
        nfp = bls[bls["series"] == "CES0000000001"].set_index("month")["value"].diff().dropna()
        res = (nfp - nfp.rolling(3).mean().shift(1)).dropna()
        res = res[(res.index < SPLIT.tz_convert(None)) & (res.index >= pd.Timestamp("2021-07-01"))]
        scales["payrolls"] = {"sd": robust_normal(res)[1], "bias": 0.0, "n": int(res.size), "source": "BLS revised"}
    df = source_probabilities(m, ev, scales)
    df = df.dropna(subset=["src_model", "src_base"])
    train = df[df["close"] < SPLIT]
    best, cv = choose_aggregator(train)
    agg = aggregator_suite()[best].fit(train[["src_model", "src_base"]].to_numpy(), train["y"].to_numpy(), None)
    df["p_model"] = np.clip(agg.predict(df[["src_model", "src_base"]].to_numpy(), None), 1e-4, 1 - 1e-4)
    diagnostics = {"n_markets": int(len(m)), "n_with_sources": int(len(df)), "train_markets": int(len(train)),
                   "scales": scales, "kalshi_era_scales": kalshi_scales, "chosen_aggregator": best, "cv_logloss": cv,
                   "aggregator": agg.describe() if hasattr(agg, "describe") else {},
                   "two_sided_share": float(df["two_sided"].mean()),
                   "quote_age_median_h": float(df.loc[df["two_sided"], "quote_age_h"].median())}
    if validate_only:
        tr2 = df[(df["close"] < SPLIT) & df["two_sided"]]
        diagnostics["train_two_sided"] = int(len(tr2))
        diagnostics["train_scores"] = score_table(tr2, ["src_model", "src_base", "p_model", "p_market"]).to_dict(
            orient="records")
        return {"diagnostics": diagnostics}
    test = df[(df["close"] >= SPLIT) & df["two_sided"]].copy()
    test["release"] = test["event_ticker"]
    scores = score_table(test, ["p_market", "p_model", "src_model", "src_base"])
    # M-H1 encompassing regression with release-clustered standard errors
    X = np.column_stack([np.ones(len(test)), logit(test["p_market"]), logit(test["p_model"])])
    fit = logistic_irls(X, test["y"].to_numpy())
    V = logit_cluster_cov(X, test["y"].to_numpy(), fit, test["release"].to_numpy())
    se = np.sqrt(np.diag(V))
    G = test["release"].nunique()
    z_model = fit.coef[2] / se[2]
    h1 = {"coef": fit.coef.tolist(), "se_cluster": se.tolist(), "t_model": float(z_model),
          "p_one_sided": float(t_sf(z_model, G - 1)), "clusters": int(G)}
    # M-H2 market vs model log loss, release-level averages in time order
    test["ll_market"] = pointwise_log_loss(test["p_market"], test["y"])
    test["ll_model"] = pointwise_log_loss(test["p_model"], test["y"])
    rel = test.groupby("release").agg(close=("close", "min"), a=("ll_market", "mean"), b=("ll_model", "mean"))
    rel = rel.sort_values("close")
    dm = diebold_mariano(rel["a"].to_numpy(), rel["b"].to_numpy(), lags=2)
    h2 = {"mean_diff_market_minus_model": dm["mean_diff"], "dm_stat": dm["stat"], "p_two_sided": dm["p_value"],
          "releases": dm["n"]}
    # M-H3 trading rule, plus sensitivity thresholds
    trades = {th: trade_rule(test, "p_model", th) for th in THRESHOLDS}
    t2 = trades[0.02]
    h3 = cluster_mean_test(t2["pnl"], t2["event_ticker"]) if len(t2) else {"n": 0}
    if len(t2):
        h3["bootstrap"] = cluster_bootstrap_ci(np.mean, t2["event_ticker"].to_numpy(), t2["pnl"].to_numpy(),
                                               n_boot=4000, seed=3)
        h3["mean_apparent_ev"] = float(t2["apparent_ev"].mean())
        h3["edge_realisation"] = float(t2["pnl"].mean() / t2["apparent_ev"].mean())
    sens = {}
    for th, tr_ in trades.items():
        sens[str(th)] = cluster_mean_test(tr_["pnl"], tr_["event_ticker"]) if len(tr_) else {"n": 0}
        if len(tr_):
            sens[str(th)]["mean_apparent_ev"] = float(tr_["apparent_ev"].mean())
            sens[str(th)]["by_family"] = tr_.groupby("family")["pnl"].agg(["size", "mean"]).round(4).to_dict(
                orient="index")
    pvals = [h1["p_one_sided"], h2["p_two_sided"], h3.get("p_one_sided", np.nan)]
    adj = holm(np.nan_to_num(pvals, nan=1.0))
    hyp = [{"id": "M-H1", "claim": "model adds information beyond the market (encompassing)", **h1, "p_holm": adj[0]},
           {"id": "M-H2", "claim": "market log loss differs from model log loss (two-sided)", **h2, "p_holm": adj[1]},
           {"id": "M-H3", "claim": "2c rule earns positive mean P&L per contract after fees", **h3, "p_holm": adj[2]}]
    by_family = test.groupby("family").apply(lambda g: pd.Series({
        "markets": len(g), "releases": g["release"].nunique(),
        "ll_market": float(np.mean(pointwise_log_loss(g["p_market"], g["y"]))),
        "ll_model": float(np.mean(pointwise_log_loss(g["p_model"], g["y"]))),
        "brier_market": float(np.mean((g["p_market"] - g["y"]) ** 2)),
        "brier_model": float(np.mean((g["p_model"] - g["y"]) ** 2))})).reset_index()
    summary = {"study": "M", "question": "Kalshi macro markets vs a model from public nowcasts (T-24h)",
               "test_window_start": str(SPLIT.date()), "test_markets": int(len(test)), "test_releases": int(G),
               "hypotheses": hyp, "trading_sensitivity": sens, "diagnostics": diagnostics,
               "deviations": ["Quotes: last hourly candle at or before T within 72 hours (the API omits some hours); "
                              "median age reported.",
                              "Normal fits use median and 1.4826 x MAD.",
                              "Payroll and U3 histories use BLS latest-vintage data (revised), not first prints.",
                              "Nowcast error scales use every release in the training window (2021-07 to the split) "
                              "from the Cleveland and GDPNow archives, not only releases that had Kalshi markets.",
                              "Validation-stage check (training markets only) before the test: the 2013-2024 archive "
                              "gave error scales about half those of 2021-2024, so the training-window rule was "
                              "kept as written."]}
    if write:
        d = RESULTS / "macro_markets"
        d.mkdir(parents=True, exist_ok=True)
        scores.to_csv(d / "scores.csv", index=False)
        by_family.to_csv(d / "by_family.csv", index=False)
        cols = ["ticker", "event_ticker", "family", "close", "strike", "threshold", "y", "bid", "ask", "p_market",
                "src_model", "src_base", "p_model", "quote_age_h"]
        priv = RESULTS / "private"
        priv.mkdir(parents=True, exist_ok=True)
        test[cols].to_parquet(priv / "macro_test_rows.parquet", index=False)
        for th, tr_ in trades.items():
            tr_.to_csv(priv / f"macro_trades_{th:.2f}.csv", index=False)
        rel_tab = []
        for c in ["p_market", "p_model"]:
            b = np.clip((test[c] * 10).astype(int), 0, 9)
            g = pd.DataFrame({"bin": b.to_numpy(), "p": test[c].to_numpy(), "y": test["y"].to_numpy()}).groupby(
                "bin").agg(n=("y", "size"), mean_p=("p", "mean"), freq=("y", "mean")).reset_index()
            g["forecast"] = c
            rel_tab.append(g)
        pd.concat(rel_tab).to_csv(d / "reliability.csv", index=False)
        (d / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
        write_manifest(d, "M", {"series": list(SERIES), "hours_before_close": HOURS_BEFORE, "split": str(SPLIT.date()),
                                "thresholds": THRESHOLDS, "max_quote_age_h": MAX_QUOTE_AGE_H},
                       macro.input_hashes())
    return {"summary": summary, "scores": scores, "by_family": by_family}


_ = expit
if __name__ == "__main__":
    import sys
    if "--validate" in sys.argv:
        print(json.dumps(to_jsonable(run(write=False, validate_only=True)["diagnostics"]), indent=1))
    else:
        res = run()
        print(res["scores"].to_string())
        print(res["by_family"].to_string())
        print(json.dumps(to_jsonable(res["summary"]["hypotheses"]), indent=1))

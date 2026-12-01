"""Study I: how much information do market prices already hold, by domain and time to resolution? (descriptive)

For settled Kalshi binary markets grouped into the seven forecasting domains, the market mid at 30 days, 7 days,
1 day and 1 hour before close is scored against the domain's base rate (YES frequency among the domain's markets in
the earlier half of its sample, by close date; scoring uses the later half). Reported per domain and horizon:
log loss of the price and of the base rate, skill = 1 - LL_price / LL_base, information in bits per market
(average log-loss gain / ln 2), Murphy reliability and resolution, calibration slope and a cluster-bootstrap
interval by event (markets of one event share an outcome draw).

Run:  python -m pmpe.research.market_info
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..core.calibration import calibration_slope_intercept
from ..core.scoring import murphy_decomposition, pointwise_log_loss
from ..core.stats import cluster_bootstrap_ci
from ..data.provenance import data_root
from ..data.universe import DOMAINS
from .common import RESULTS, to_jsonable, write_manifest

HORIZONS = {"30d": (30 * 24, "d", 72), "7d": (7 * 24, "h", 24), "1d": (24, "h", 12), "1h": (1, "h", 3)}


def load_all():
    root = data_root() / "kalshi"
    universe = json.loads((root / "universe.json").read_text(encoding="utf-8"))
    dom_of = {s: d for d, spec in universe.items() for s in spec["series"]}
    mk, hh, dd = [], [], []
    for p in sorted((root / "markets").glob("*.parquet")):
        s = p.stem
        m = pd.read_parquet(p)
        m["domain"] = dom_of.get(s, m["domain"].iloc[0] if len(m) else None)
        mk.append(m)
        for suffix, bucket in (("_h", hh), ("_d", dd)):
            c = root / "candles" / f"{s}{suffix}.parquet"
            if c.exists():
                bucket.append(pd.read_parquet(c))
    m = pd.concat(mk, ignore_index=True)
    m = m[m["result"].isin(["yes", "no"]) & m["close_ts"].notna()].copy()
    m["y"] = (m["result"] == "yes").astype(float)
    return m, pd.concat(hh, ignore_index=True), pd.concat(dd, ignore_index=True)


def price_at(m: pd.DataFrame, candles: pd.DataFrame, hours_before: float, max_age_h: float) -> pd.DataFrame:
    T = (m.set_index("ticker")["close_ts"] - hours_before * 3600).astype("int64")
    c = candles[candles["ticker"].isin(T.index)].copy()
    c["T"] = c["ticker"].map(T)
    c = c[(c["end_ts"] <= c["T"]) & (c["end_ts"] > c["T"] - max_age_h * 3600)]
    last = c.sort_values("end_ts").groupby("ticker").tail(1).set_index("ticker")
    ok = (last["bid_close"] > 0) & (last["ask_close"] < 1) & (last["bid_close"] < last["ask_close"])
    last = last[ok]
    return pd.DataFrame({"mid": (last["bid_close"] + last["ask_close"]) / 2,
                         "spread": last["ask_close"] - last["bid_close"]})


def run(write: bool = True) -> dict:
    m, hh, dd = load_all()
    rows, counts = [], {}
    for dom in DOMAINS:
        md = m[m["domain"] == dom].sort_values("close_ts")
        if len(md) < 20:
            continue
        cut = md["close_ts"].median()
        train, test = md[md["close_ts"] < cut], md[md["close_ts"] >= cut]
        base = float(np.clip(train["y"].mean(), 0.01, 0.99))
        counts[dom] = {"markets": int(len(md)), "train": int(len(train)), "test": int(len(test)), "base_rate": base,
                       "series": int(md["series_ticker"].nunique())}
        for hname, (hours, kind, age) in HORIZONS.items():
            q = price_at(test, hh if kind == "h" else dd, hours, age)
            t = test.set_index("ticker").join(q, how="inner")
            if len(t) < 20 or t["y"].nunique() < 2:
                rows.append({"domain": dom, "horizon": hname, "n": int(len(t))})
                continue
            p = np.clip(t["mid"].to_numpy(), 0.005, 0.995)
            y = t["y"].to_numpy()
            ll_m = pointwise_log_loss(p, y)
            ll_b = pointwise_log_loss(np.full_like(p, base), y)
            d = murphy_decomposition(p, y, n_bins=10)
            try:
                cs = calibration_slope_intercept(p, y)
            except Exception:
                cs = {"slope": np.nan, "intercept": np.nan}
            skill = lambda a, b: 1.0 - float(np.mean(a)) / float(np.mean(b))
            ci = cluster_bootstrap_ci(skill, t["event_ticker"].to_numpy(), ll_m, ll_b, n_boot=1000, seed=5)
            rows.append({"domain": dom, "horizon": hname, "n": int(len(t)), "events": int(t["event_ticker"].nunique()),
                         "base_rate": base, "yes_rate": float(y.mean()), "ll_market": float(ll_m.mean()),
                         "ll_base": float(ll_b.mean()), "skill": 1 - float(ll_m.mean()) / float(ll_b.mean()),
                         "skill_lo": ci["lo"], "skill_hi": ci["hi"],
                         "bits_per_market": float((ll_b - ll_m).mean()) / math.log(2),
                         "reliability": d["reliability"], "resolution": d["resolution"],
                         "cal_slope": cs["slope"], "cal_intercept": cs["intercept"],
                         "median_spread": float(t["spread"].median())})
    res = pd.DataFrame(rows)
    # balanced panel: the same markets at 7 days, 1 day and 1 hour, so the horizons are directly comparable
    bal_rows = []
    for dom in DOMAINS:
        md = m[m["domain"] == dom].sort_values("close_ts")
        if len(md) < 20:
            continue
        cut = md["close_ts"].median()
        train, test = md[md["close_ts"] < cut], md[md["close_ts"] >= cut]
        base = float(np.clip(train["y"].mean(), 0.01, 0.99))
        qs = {h: price_at(test, hh, HORIZONS[h][0], HORIZONS[h][2]) for h in ("7d", "1d", "1h")}
        common = set(qs["7d"].index) & set(qs["1d"].index) & set(qs["1h"].index)
        t = test[test["ticker"].isin(common)].set_index("ticker")
        if len(t) < 20 or t["y"].nunique() < 2:
            continue
        y = t["y"].to_numpy()
        ll_b = pointwise_log_loss(np.full(len(t), base), y)
        for h, q in qs.items():
            p = np.clip(q.loc[t.index, "mid"].to_numpy(), 0.005, 0.995)
            ll_m = pointwise_log_loss(p, y)
            bal_rows.append({"domain": dom, "horizon": h, "n": int(len(t)), "events": int(t["event_ticker"].nunique()),
                             "ll_market": float(ll_m.mean()), "ll_base": float(ll_b.mean()),
                             "skill": 1 - float(ll_m.mean()) / float(ll_b.mean()),
                             "bits_per_market": float((ll_b - ll_m).mean()) / math.log(2)})
    bal = pd.DataFrame(bal_rows)
    summary = {"study": "I", "kind": "descriptive", "domains": counts,
               "balanced_skill": bal.pivot_table(index="domain", columns="horizon", values="skill").round(3)
               .to_dict(orient="index") if len(bal) else {},
               "skill_by_domain_horizon": res.pivot_table(index="domain", columns="horizon", values="skill").round(3)
               .to_dict(orient="index") if "skill" in res else {},
               "note": "Base rate from the earlier half of each domain's markets (by close date); scores on the later half."}
    if write:
        d = RESULTS / "market_info"
        d.mkdir(parents=True, exist_ok=True)
        res.to_csv(d / "info_flow.csv", index=False)
        bal.to_csv(d / "info_flow_balanced.csv", index=False)
        (d / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
        write_manifest(d, "I", {"horizons": list(HORIZONS), "domains": list(DOMAINS)}, {})
    return {"summary": summary, "table": res}


if __name__ == "__main__":
    out = run()
    print(out["table"].round(3).to_string())

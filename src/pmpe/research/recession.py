"""Study R: will the US be in recession next quarter? Four correlated public sources, aggregated walk-forward.

Pre-registered in docs/PREREGISTRATION.md. Target Y_t = 1 if any month of quarter t+1 is an NBER recession month.
Sources known at the SPF release date of quarter t:
    anxious   SPF mean probability of a decline in real GDP in quarter t+1 (expert survey)
    spread    10-year minus 3-month Treasury spread, average over quarter t-3 (market-based leading indicator)
    sahm      real-time Sahm rule indicator for the first month of quarter t (labour market)
    claims    log change of the 4-week average of unadjusted initial claims vs the same weeks a year earlier
Labels enter training only once known: a pair (t', Y_t') is usable at origin t if t' <= t - 7.

Run:  python -m pmpe.research.recession
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core.scoring import pointwise_log_loss
from ..core.special import logit
from ..core.stats import bootstrap_ci
from ..data import macro
from .common import (RESULTS, SourceMap, aggregator_suite, dm_table, fit_predict_aggregators, score_table,
                     to_jsonable, write_manifest)

FIRST_ORIGIN = pd.Period("1968Q4", "Q")
OOS_START = pd.Period("1990Q1", "Q")
OOS_END = pd.Period("2024Q4", "Q")
LABEL_LAG = 7          # usable training pairs at origin t: t' <= t - 7  (i.e. t' + 1 <= t - 6)
MIN_SOURCE_ROWS = 24
MIN_SOURCE_POS = 4
SOURCES = ["anxious", "spread", "sahm", "claims"]


def source_maps() -> dict[str, SourceMap]:
    return {
        "anxious": SourceMap("anxious", transform=lambda x: logit(np.clip(x, 0.005, 0.995))),
        "spread": SourceMap("spread"),
        "sahm": SourceMap("sahm", transform=lambda x: np.clip(x, -1.0, 4.0)),
        "claims": SourceMap("claims", transform=lambda x: np.clip(x, -1.0, 1.5)),
    }


def build_panel() -> pd.DataFrame:
    nber = macro.nber_quarterly().set_index("quarter")["rec_any"]
    anx = macro.spf_anxious().set_index("survey_q")["anxious"]
    rel = macro.spf_release_dates().set_index("survey_q")
    spread = macro.nyfed_spread()
    spread["quarter"] = spread["month"].dt.to_period("Q")
    spread_q = spread.groupby("quarter")["spread"].mean()
    sahm = macro.sahm_realtime().set_index("month")["sahm"]
    claims = macro.claims_icnsa().set_index("week_end")["claims"]
    last_q = min(anx.index.max(), pd.Timestamp.today().to_period("Q"))
    rows = []
    for t in pd.period_range(FIRST_ORIGIN, last_q, freq="Q"):
        r = rel.loc[t, "release"] if t in rel.index else pd.Timestamp(t.start_time) + pd.Timedelta(days=45)
        row = {"origin": t, "release": r, "release_approx": bool(rel.loc[t, "approx"]) if t in rel.index else True,
               "anxious": anx.get(t, np.nan), "spread": spread_q.get(t - 3, np.nan),
               "sahm": sahm.get(t.start_time, np.nan)}
        avail = claims[claims.index <= r - pd.Timedelta(days=5)]
        if len(avail) >= 4:
            last4 = avail.iloc[-4:]
            prev = claims.reindex(last4.index - pd.Timedelta(days=364))
            row["claims"] = float(np.log(last4.mean()) - np.log(prev.mean())) if prev.notna().all() else np.nan
        else:
            row["claims"] = np.nan
        tgt = t + 1
        row["target_q"] = tgt
        row["y"] = float(nber.get(tgt, np.nan)) if tgt <= OOS_END + 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def walk_forward(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Out-of-fold source probabilities and prior for every origin."""
    out = panel.copy()
    for s in SOURCES:
        out[f"p_{s}"] = np.nan
    out["prior"] = np.nan
    coef_log = []
    idx = {t: i for i, t in enumerate(out["origin"])}
    for t in out["origin"]:
        i = idx[t]
        train = out[(out["origin"] <= t - LABEL_LAG) & out["y"].notna()]
        if len(train) >= 8:
            out.loc[i, "prior"] = float(np.clip(train["y"].mean(), 0.01, 0.99))
        maps = source_maps()
        for s in SOURCES:
            tr = train[train[s].notna()]
            if len(tr) < MIN_SOURCE_ROWS or tr["y"].sum() < MIN_SOURCE_POS or not np.isfinite(out.loc[i, s]):
                continue
            m = maps[s].fit(tr[s].to_numpy(), tr["y"].to_numpy())
            out.loc[i, f"p_{s}"] = float(m.predict(np.array([out.loc[i, s]]))[0])
            coef_log.append({"origin": str(t), "source": s, "a": m.coef[0], "b": m.coef[1], "n": len(tr),
                             "events": int(tr["y"].sum())})
    return out, coef_log


def run(write: bool = True) -> dict:
    panel = build_panel()
    oof, coef_log = walk_forward(panel)
    pcols = [f"p_{s}" for s in SOURCES]
    complete = oof.dropna(subset=pcols + ["prior"]).copy()
    preds_rows, agg_info = [], []
    suite_names = list(aggregator_suite().keys())
    for t in pd.period_range(OOS_START, OOS_END, freq="Q"):
        row = complete[complete["origin"] == t]
        if row.empty:
            continue
        train = complete[(complete["origin"] <= t - LABEL_LAG) & complete["y"].notna()]
        preds, info = fit_predict_aggregators(train[pcols].to_numpy(), train["y"].to_numpy(),
                                              train["prior"].to_numpy(), row[pcols].to_numpy(),
                                              row["prior"].to_numpy())
        rec = {"origin": str(t), "target_q": str(t + 1), "y": float(row["y"].iloc[0]),
               "prior": float(row["prior"].iloc[0]), "n_train_agg": len(train),
               "train_events": int(train["y"].sum())}
        for s in SOURCES:
            rec[f"src_{s}"] = float(row[f"p_{s}"].iloc[0])
            rec[f"raw_{s}"] = float(row[s].iloc[0])
        for name in suite_names:
            rec[name] = float(preds[name][0])
        preds_rows.append(rec)
        dab = info.get("dependence_adjusted_bayes", {})
        agg_info.append({"origin": str(t), "dab_weights": dab.get("weights"), "dab_shrinkage": dab.get("shrinkage"),
                         "effective_sources": dab.get("effective_sources"), "llr_corr": dab.get("llr_corr"),
                         "best_single": info.get("best_single", {}).get("source_index"),
                         "extremized_d": info.get("extremized", {}).get("d"),
                         "fallbacks": [k for k, v in info.items() if v.get("fallback")]})
    fc = pd.DataFrame(preds_rows)
    cols = ["prior"] + [f"src_{s}" for s in SOURCES] + suite_names
    scores = score_table(fc, cols)
    tests = dm_table(fc, [("dependence_adjusted_bayes", "naive_bayes"), ("dependence_adjusted_bayes", "linear_pool")],
                     lags=4, one_sided=True)
    exploratory = dm_table(fc, [(a, "linear_pool") for a in suite_names if a != "linear_pool"], lags=4,
                           one_sided=False)
    boot = {}
    for a, b in [("dependence_adjusted_bayes", "naive_bayes"), ("dependence_adjusted_bayes", "linear_pool"),
                 ("naive_bayes", "linear_pool"), ("log_pool", "linear_pool")]:
        d = pointwise_log_loss(fc[a], fc["y"]) - pointwise_log_loss(fc[b], fc["y"])
        boot[f"{a}-{b}"] = bootstrap_ci(np.mean, d, n_boot=4000, block=8, seed=11)
    last = agg_info[-1] if agg_info else {}
    summary = {
        "study": "R", "question": "P(NBER recession in quarter t+1) from four correlated public sources",
        "oos_window": [str(OOS_START), str(OOS_END)], "n_oos": int(len(fc)), "oos_events": int(fc["y"].sum()),
        "recession_targets_in_window": fc.loc[fc["y"] == 1, "target_q"].tolist(),
        "best_by_log_loss": scores.iloc[0]["forecast"],
        "hypotheses": tests.to_dict(orient="records"),
        "bootstrap_logloss_diff": boot,
        "last_origin_dab": last,
        "fallback_origins": int(sum(bool(a["fallbacks"]) for a in agg_info)),
        "deviations": ["Claims from FRED ICNSA (national DOL series, weekly from 1967) because the DOL ar539.csv "
                       "file starts in 1986; same underlying DOL data.",
                       "SPF release dates before 1990Q2 are unknown; the 15th of each quarter's second month is used.",
                       "Learned aggregators fall back to the equal-weight log pool when their out-of-fold training "
                       "set has fewer than 16 rows or 3 events."],
    }
    if write:
        d = RESULTS / "recession"
        d.mkdir(parents=True, exist_ok=True)
        fc.to_csv(d / "forecasts.csv", index=False)
        scores.to_csv(d / "scores.csv", index=False)
        pd.concat([tests.assign(kind="preregistered"), exploratory.assign(kind="exploratory")]).to_csv(
            d / "tests.csv", index=False)
        (d / "aggregator_diagnostics.json").write_text(json.dumps(to_jsonable(agg_info), indent=1), encoding="utf-8")
        (d / "source_maps.json").write_text(json.dumps(to_jsonable(coef_log)), encoding="utf-8")
        oof.assign(origin=oof["origin"].astype(str), target_q=oof["target_q"].astype(str)).to_csv(
            d / "panel_oof.csv", index=False)
        (d / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
        write_manifest(d, "R", {"oos": [str(OOS_START), str(OOS_END)], "label_lag_quarters": LABEL_LAG,
                                "min_source_rows": MIN_SOURCE_ROWS, "min_source_events": MIN_SOURCE_POS,
                                "sources": SOURCES, "aggregators": suite_names}, macro.input_hashes())
    return {"summary": summary, "scores": scores, "tests": tests, "forecasts": fc}


if __name__ == "__main__":
    res = run()
    print(res["scores"].to_string())
    print(res["tests"].to_string())
    print(json.dumps(to_jsonable(res["summary"]["bootstrap_logloss_diff"]), indent=1))

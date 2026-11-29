"""Study E: will a company beat the analyst consensus? Base rates, Bayesian updating and correlated sources.

Pre-registered in docs/PREREGISTRATION.md. Data: I/B/E/S (S&P 500 ever-members), see pmpe.data.ibes.

Sources at the decision time (one day before the announcement):
    firm_eb    the firm's beats in its previous up-to-12 announcements, shrunk toward the population by an
               empirical-Bayes beta-binomial prior refitted every January (Bayesian updating of a beat rate)
    revisions  (numup - numdown) / numest in the consensus record
    dispersion log(1 + stdev / max(|consensus|, 0.05))
    season     beat rate of all announcements in the previous 30 days (>= 20, else the prior)
    prior      rolling base rate: all announcements in the previous two years
Annual walk-forward: source maps for year Y are fitted on 1993..Y-1; aggregators for a test year are fitted on the
out-of-fold source probabilities of 1998..Y-1. Test = announcements from 2012-01-01.

Run (needs PMPE_IBES_DIR):  python -m pmpe.research.earnings
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core.bayes import empirical_bayes_beta
from ..core.scoring import pointwise_log_loss
from ..core.special import logit
from ..core.stats import cluster_bootstrap_ci
from ..data.ibes import IBES_INPUTS, load_beat_panel
from .common import (RESULTS, SourceMap, aggregator_suite, dm_table, fit_predict_aggregators, score_table,
                     to_jsonable, write_manifest)

TRAIN_START = pd.Timestamp("1993-01-01")
OOF_START_YEAR = 1998
TEST_START = pd.Timestamp("2012-01-01")
HIST = 12
SOURCES = ["firm_eb", "revisions", "dispersion", "season"]


def _window_rate(dates: pd.Series, beats: pd.Series, lo_days: int | None, hi_days: int, min_n: int = 1):
    """Beat rate of announcements dated in [date_i - lo_days, date_i - hi_days] (lo None = since the start)."""
    day = dates.dt.normalize()
    daily = pd.DataFrame({"d": day, "b": beats}).groupby("d")["b"].agg(["sum", "count"])
    full = pd.date_range(daily.index.min() - pd.Timedelta(days=800), daily.index.max(), freq="D")
    daily = daily.reindex(full, fill_value=0)
    cs = daily.cumsum()
    def at(ts):
        ts = ts.clip(lower=full[0], upper=full[-1])
        return cs.reindex(ts)
    hi = at(day - pd.Timedelta(days=hi_days))
    lo = at(day - pd.Timedelta(days=lo_days + 1)) if lo_days is not None else None
    s = hi["sum"].to_numpy() - (lo["sum"].to_numpy() if lo is not None else 0)
    n = hi["count"].to_numpy() - (lo["count"].to_numpy() if lo is not None else 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n >= min_n, s / np.maximum(n, 1), np.nan)
    return rate, n


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.drop_duplicates(["ticker", "anndats"], keep="last").sort_values(["ticker", "anndats"]).copy()
    g = df.groupby("ticker")["beat"]
    df["hist_k"] = g.transform(lambda s: s.shift(1).rolling(HIST, min_periods=1).sum()).fillna(0.0)
    df["hist_n"] = g.transform(lambda s: s.shift(1).rolling(HIST, min_periods=1).count()).fillna(0.0)
    df = df.sort_values(["anndats", "ticker"]).reset_index(drop=True)
    df["prior_rolling"], df["prior_rolling_n"] = _window_rate(df["anndats"], df["beat"], 730, 2, min_n=50)
    df["prior_expanding"], _ = _window_rate(df["anndats"], df["beat"], None, 2, min_n=50)
    df["season"], df["season_n"] = _window_rate(df["anndats"], df["beat"], 30, 2, min_n=20)
    df["season"] = df["season"].fillna(df["prior_rolling"])
    df["year"] = df["anndats"].dt.year
    df["quarter"] = df["anndats"].dt.to_period("Q").astype(str)
    # empirical-Bayes prior refitted each January on every firm's last HIST outcomes before that January
    df["firm_eb"] = np.nan
    eb_log = []
    for y in sorted(df["year"].unique()):
        cutoff = pd.Timestamp(f"{y}-01-01")
        past = df[df["anndats"] < cutoff].sort_values("anndats").groupby("ticker").tail(HIST)
        kn = past.groupby("ticker")["beat"].agg(["sum", "count"])
        kn = kn[kn["count"] >= 1]
        if len(kn) < 30:
            continue
        fit = empirical_bayes_beta(kn["sum"].to_numpy(), kn["count"].to_numpy())
        rows = df["year"] == y
        df.loc[rows, "firm_eb"] = (fit["a"] + df.loc[rows, "hist_k"]) / (fit["a"] + fit["b"] + df.loc[rows, "hist_n"])
        eb_log.append({"year": int(y), "a": fit["a"], "b": fit["b"], "mean": fit["mean"], "strength": fit["strength"],
                       "firms": int(len(kn))})
    with np.errstate(invalid="ignore", divide="ignore"):
        df["firm_raw"] = np.where(df["hist_n"] > 0, df["hist_k"] / df["hist_n"], np.nan)
    df["firm_raw"] = df["firm_raw"].fillna(df["prior_rolling"])
    df.attrs["eb_log"] = eb_log
    return df


RELATIVE = {"firm_eb", "season", "firm_raw"}  # rate-type features enter relative to the prior's log-odds


def source_maps() -> dict[str, SourceMap]:
    return {"firm_eb": SourceMap("firm_eb"), "revisions": SourceMap("revisions"),
            "dispersion": SourceMap("dispersion", lambda x: np.clip(x, 0.0, 3.0)),
            "season": SourceMap("season"), "firm_raw": SourceMap("firm_raw")}


def source_feature(df: pd.DataFrame, s: str) -> np.ndarray:
    """Feature fed to source s's map. Rate-type sources are expressed as log-odds relative to the rolling prior,
    so that each map is a log-likelihood ratio on top of the base rate (validation-stage design, see RESULTS)."""
    x = df[s].to_numpy(dtype=float)
    if s in RELATIVE:
        return logit(np.clip(x, 0.02, 0.98)) - logit(np.clip(df["prior_rolling"].to_numpy(float), 0.02, 0.98))
    return x


def annual_oof(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    names = SOURCES + ["firm_raw"]
    for s in names:
        out[f"p_{s}"] = np.nan
    model = df[(df["anndats"] >= TRAIN_START) & df["prior_rolling"].notna()]
    for y in range(OOF_START_YEAR, int(df["year"].max()) + 1):
        tr = model[(model["anndats"] < pd.Timestamp(f"{y}-01-01")) & model["firm_eb"].notna()]
        te_idx = out.index[(out["year"] == y) & out["firm_eb"].notna() & out["prior_rolling"].notna()]
        if len(tr) < 1000 or len(te_idx) == 0:
            continue
        te = out.loc[te_idx]
        off_tr = logit(np.clip(tr["prior_rolling"].to_numpy(float), 0.01, 0.99))
        off_te = logit(np.clip(te["prior_rolling"].to_numpy(float), 0.01, 0.99))
        maps = source_maps()
        for s in names:
            m = maps[s].fit(source_feature(tr, s), tr["beat"].to_numpy(), offset=off_tr)
            out.loc[te_idx, f"p_{s}"] = m.predict(source_feature(te, s), offset=off_te)
    return out


def run(write: bool = True, validation: bool = False) -> dict:
    """validation=True evaluates 2006-2011 only (pipeline check, pre-registered) and writes earnings_validation/."""
    panel, stats = load_beat_panel()
    df = build_features(panel)
    eb_log = df.attrs.get("eb_log", [])
    oof = annual_oof(df)
    pcols = [f"p_{s}" for s in SOURCES]
    oof = oof.dropna(subset=pcols + ["prior_rolling"]).copy()
    oof["prior"] = oof["prior_rolling"].clip(0.01, 0.99)
    if validation:
        oof = oof[oof["year"] <= 2011]
    first_test_year = 2006 if validation else TEST_START.year
    suite_names = list(aggregator_suite().keys())
    test_parts, info_log = [], []
    for y in range(first_test_year, int(oof["year"].max()) + 1):
        tr = oof[(oof["year"] >= OOF_START_YEAR) & (oof["year"] < y)]
        te = oof[oof["year"] == y]
        if te.empty:
            continue
        preds, info = fit_predict_aggregators(tr[pcols].to_numpy(), tr["beat"].to_numpy(), tr["prior"].to_numpy(),
                                              te[pcols].to_numpy(), te["prior"].to_numpy())
        part = te[["ticker", "anndats", "quarter", "year", "beat", "prior", "prior_rolling", "prior_expanding"] +
                  pcols + ["p_firm_raw"]].copy()
        for k, v in preds.items():
            part[k] = v
        test_parts.append(part)
        dab = info.get("dependence_adjusted_bayes", {})
        info_log.append({"year": y, "n_train": int(len(tr)), "dab_weights": dab.get("weights"),
                         "dab_shrinkage": dab.get("shrinkage"), "effective_sources": dab.get("effective_sources"),
                         "llr_corr": dab.get("llr_corr"), "stacking": info.get("stacking", {}).get("coef"),
                         "extremized_d": info.get("extremized", {}).get("d"),
                         "best_single": info.get("best_single", {}).get("source_index")})
    test = pd.concat(test_parts, ignore_index=True).rename(columns={"beat": "y"})
    test["prior_expanding"] = test["prior_expanding"].clip(0.01, 0.99)
    cols = ["prior_rolling", "prior_expanding", "p_firm_raw"] + pcols + suite_names
    scores = score_table(test, cols)
    tests = dm_table(test, [("dependence_adjusted_bayes", "linear_pool"), ("dependence_adjusted_bayes", "naive_bayes"),
                            ("p_firm_eb", "p_firm_raw"), ("prior_rolling", "prior_expanding")],
                     time_col="quarter", lags=4, one_sided=True)
    exploratory = dm_table(test, [(a, "linear_pool") for a in suite_names if a != "linear_pool"],
                           time_col="quarter", lags=4, one_sided=False)
    boot = {}
    for a, b in [("dependence_adjusted_bayes", "linear_pool"), ("dependence_adjusted_bayes", "naive_bayes"),
                 ("p_firm_eb", "p_firm_raw"), ("prior_rolling", "prior_expanding"), ("stacking", "linear_pool")]:
        d = pointwise_log_loss(test[a], test["y"]) - pointwise_log_loss(test[b], test["y"])
        boot[f"{a}-{b}"] = cluster_bootstrap_ci(np.mean, test["quarter"].to_numpy(), d, n_boot=2000, seed=7)
    beat_rate_by_year = test.groupby("year")["y"].mean().round(4).to_dict()
    summary = {"study": "E", "question": "P(quarterly EPS beats the consensus mean), S&P 500 ever-members",
               "data_stats": stats, "test_window": [str(TEST_START.date()), str(test["anndats"].max().date())],
               "n_test": int(len(test)), "test_quarters": int(test["quarter"].nunique()),
               "test_beat_rate": float(test["y"].mean()), "beat_rate_by_year": beat_rate_by_year,
               "best_by_log_loss": scores.iloc[0]["forecast"], "hypotheses": tests.to_dict(orient="records"),
               "bootstrap_logloss_diff": boot, "eb_priors": eb_log[-5:], "aggregator_last_year": info_log[-1],
               "deviations": [
                   "Source maps take the rolling prior's log-odds as an offset, and the rate-type sources (firm "
                   "history, season) enter as log-odds relative to that prior. Adopted after the pre-registered "
                   "2006-2011 validation check (results/earnings_validation) showed that maps fitted without the "
                   "offset inherit the lower beat rate of earlier training years: every pool's mean forecast was "
                   "0.56-0.60 against an observed 0.655. Decided before any test-period announcement was scored."]}
    if validation:
        summary["study"] = "E-validation"
        summary["note"] = "pipeline check on 2006-2011 (pre-registered validation window); not a test result"
    if write:
        d = RESULTS / ("earnings_validation" if validation else "earnings")
        d.mkdir(parents=True, exist_ok=True)
        scores.to_csv(d / "scores.csv", index=False)
        pd.concat([tests.assign(kind="preregistered"), exploratory.assign(kind="exploratory")]).to_csv(
            d / "tests.csv", index=False)
        # aggregated outputs only: the row-level panel is licensed data and stays in results/private/
        rel = []
        for c in ["linear_pool", "naive_bayes", "dependence_adjusted_bayes", "stacking", "p_firm_eb", "p_firm_raw",
                  "prior_rolling"]:
            b = pd.Series(np.clip((test[c] * 20).astype(int), 0, 19).to_numpy(), name="bin")
            g = pd.DataFrame({"bin": b, "p": test[c].to_numpy(), "y": test["y"].to_numpy()}).groupby("bin").agg(
                n=("y", "size"), mean_p=("p", "mean"), freq=("y", "mean")).reset_index()
            g["forecast"] = c
            rel.append(g)
        pd.concat(rel).to_csv(d / "reliability.csv", index=False)
        by_q = test.groupby("quarter").agg(n=("y", "size"), beat_rate=("y", "mean"))
        for c in ["linear_pool", "naive_bayes", "dependence_adjusted_bayes", "stacking", "prior_rolling"]:
            by_q[f"logloss_{c}"] = test.assign(_l=pointwise_log_loss(test[c], test["y"])).groupby("quarter")["_l"].mean()
        by_q.reset_index().to_csv(d / "by_quarter.csv", index=False)
        (d / "aggregator_diagnostics.json").write_text(json.dumps(to_jsonable(info_log), indent=1), encoding="utf-8")
        (d / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
        priv = RESULTS / "private"
        priv.mkdir(parents=True, exist_ok=True)
        test.to_parquet(priv / ("earnings_validation_rows.parquet" if validation else "earnings_test_rows.parquet"),
                        index=False)
        write_manifest(d, summary["study"], {"train_start": str(TRAIN_START.date()), "oof_start_year": OOF_START_YEAR,
                                "test_start": str(TEST_START.date()), "history": HIST, "sources": SOURCES,
                                "aggregators": suite_names}, dict(IBES_INPUTS),
                       extra={"licence_note": "I/B/E/S via WRDS: only aggregated results are published"})
    return {"summary": summary, "scores": scores, "tests": tests}


if __name__ == "__main__":
    import sys
    res = run(validation="--validate" in sys.argv)
    print(res["scores"].to_string())
    print(res["tests"].to_string())
    print(json.dumps(to_jsonable(res["summary"]["bootstrap_logloss_diff"]), indent=1))

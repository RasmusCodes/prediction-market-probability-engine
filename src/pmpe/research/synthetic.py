"""Synthetic studies with a known truth (pre-registered S1-S3). Simulation results, not evidence about markets.

S1 aggregation regimes: k sources whose LLRs are jointly Gaussian given the outcome (each source individually
   calibrated: means +-s2/2, variance s2). The exact posterior is known, so every aggregator's log-loss REGRET
   against it can be measured. Grid: k, LLR correlation rho, equal/unequal strengths, training size n.
S2 base-rate shrinkage: groups with true rates theta_g ~ Beta(a, b); predict each group's next outcome from n past
   outcomes by the raw frequency, the pooled base rate, or empirical-Bayes shrinkage. Scored by the exact expected
   log loss given theta_g.
S3 edge realisation: true probability p*; market and model see p* through logit noise (sd sigma_m, sigma_q, error
   correlation rho); trades are taken at the ask/bid of a 2-cent spread with Kalshi taker fees whenever the model's
   EV after costs is positive. Realised EV (using p*) vs apparent EV, raw model vs a model shrunk toward the market
   by precision weighting.

Run:  python -m pmpe.research.synthetic [--reps 50] [--workers 4]
"""
from __future__ import annotations

import itertools
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..core.bayes import empirical_bayes_beta
from ..core.scoring import pointwise_log_loss
from ..core.special import expit, logit
from ..markets.contracts import KalshiFee
from .common import RESULTS, aggregator_suite, to_jsonable, write_manifest

PRIOR = 0.3
TEST_N = 20000


def llr_world(n, s2, rho, rng, prior=PRIOR):
    s2 = np.asarray(s2, dtype=float)
    k = s2.size
    sd = np.sqrt(s2)
    C = (np.full((k, k), rho) + (1 - rho) * np.eye(k)) * np.outer(sd, sd)
    y = (rng.random(n) < prior).astype(float)
    mean = np.where(y[:, None] == 1, s2 / 2, -s2 / 2)
    L = mean + rng.multivariate_normal(np.zeros(k), C, n, method="cholesky")
    P = expit(logit(prior) + L)
    exact = expit(logit(prior) + L @ np.linalg.solve(C, s2))
    return P, y, exact


def s1_cell(args):
    k, rho, strengths, n_train, rep = args
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # deterministic across processes (Python's hash() of strings is salted per process)
    seed = zlib.crc32(f"S1|{k}|{rho}|{strengths}|{n_train}|{rep}".encode())
    rng = np.random.default_rng(seed)
    s2 = np.full(k, 1.0) if strengths == "equal" else np.linspace(0.3, 2.0, k)
    Ptr, ytr, _ = llr_world(n_train, s2, rho, rng)
    Pte, yte, exact = llr_world(TEST_N, s2, rho, rng)
    ll_exact = float(np.mean(pointwise_log_loss(exact, yte)))
    out = {"k": k, "rho": rho, "strengths": strengths, "n_train": n_train, "rep": rep, "ll_exact": ll_exact}
    prior_tr = np.full(n_train, PRIOR)
    prior_te = np.full(TEST_N, PRIOR)
    for name, agg in aggregator_suite().items():
        try:
            if ytr.sum() < 3 or (1 - ytr).sum() < 3:
                raise ValueError("degenerate training sample")
            agg.fit(Ptr, ytr, prior_tr)
            p = np.clip(agg.predict(Pte, prior_te), 1e-9, 1 - 1e-9)
        except Exception:
            p = np.clip(expit(logit(Pte).mean(axis=1)), 1e-9, 1 - 1e-9)
        out[name] = float(np.mean(pointwise_log_loss(p, yte))) - ll_exact
    return out


def run_s1(reps: int, workers: int) -> pd.DataFrame:
    grid = list(itertools.product([2, 4, 8], [0.0, 0.3, 0.6, 0.9], ["equal", "unequal"], [50, 200, 1000, 5000],
                                  range(reps)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(s1_cell, grid, chunksize=8))
    return pd.DataFrame(rows)


def run_s2(reps: int) -> pd.DataFrame:
    rows = []
    for strength, n, rep in itertools.product([2.0, 10.0, 50.0], [2, 5, 20, 100], range(reps)):
        rng = np.random.default_rng(1000 * rep + int(strength) * 7 + n)
        a, b = 0.6 * strength, 0.4 * strength
        theta = rng.beta(a, b, 400)
        k = rng.binomial(n, theta)
        raw = np.clip(k / n, 0.01, 0.99)
        pooled = np.full_like(raw, np.clip(k.sum() / (n * theta.size), 0.01, 0.99))
        eb = empirical_bayes_beta(k, np.full(theta.size, n))["shrunk"]
        def exp_ll(p):
            return float(np.mean(-(theta * np.log(p) + (1 - theta) * np.log1p(-p))))
        truth = exp_ll(np.clip(theta, 1e-9, 1 - 1e-9))
        rows.append({"strength": strength, "n": n, "rep": rep, "raw": exp_ll(raw) - truth,
                     "pooled": exp_ll(pooled) - truth, "empirical_bayes": exp_ll(eb) - truth})
    return pd.DataFrame(rows)


def run_s3(reps: int) -> pd.DataFrame:
    fee = KalshiFee()
    rows = []
    for sm, sq, rho, rep in itertools.product([0.2, 0.4], [0.1, 0.2, 0.4, 0.8], [0.0, 0.5], range(reps)):
        rng = np.random.default_rng(int(1e6 * sm + 1e4 * sq + 100 * rho + rep))
        z = rng.normal(0, 1.5, 20000)
        p_true = expit(z)
        e = rng.multivariate_normal([0, 0], [[sm ** 2, rho * sm * sq], [rho * sm * sq, sq ** 2]], z.size)
        mid = np.clip(np.round(expit(z + e[:, 0]) * 100) / 100, 0.02, 0.98)
        bid, ask = mid - 0.01, mid + 0.01
        q_raw = expit(z + e[:, 1])
        w = sm ** 2 / (sm ** 2 + sq ** 2)  # precision weight on the model when errors are independent
        q_shrunk = expit(w * logit(q_raw) + (1 - w) * logit(mid))
        fy = np.array([fee.taker(a, 1) for a in ask])
        fn = np.array([fee.taker(1 - b, 1) for b in bid])
        for label, q in (("raw", q_raw), ("shrunk", q_shrunk)):
            ev_yes, ev_no = q - ask - fy, bid - q - fn
            buy_yes = (ev_yes > 0) & (ev_yes >= ev_no)
            buy_no = (ev_no > 0) & ~buy_yes
            app = np.concatenate([ev_yes[buy_yes], ev_no[buy_no]])
            real = np.concatenate([(p_true - ask - fy)[buy_yes], (bid - p_true - fn)[buy_no]])
            rows.append({"sigma_market": sm, "sigma_model": sq, "rho": rho, "rep": rep, "model": label,
                         "trades": int(app.size), "apparent_ev": float(app.mean()) if app.size else np.nan,
                         "realised_ev": float(real.mean()) if real.size else np.nan,
                         "share_positive": float((real > 0).mean()) if real.size else np.nan})
    return pd.DataFrame(rows)


def main(reps: int = 50, workers: int = 4):
    t0 = time.time()
    d = RESULTS / "synthetic"
    d.mkdir(parents=True, exist_ok=True)
    s1 = run_s1(reps, workers)
    agg_cols = [c for c in s1.columns if c not in ("k", "rho", "strengths", "n_train", "rep", "ll_exact")]
    s1_summary = s1.groupby(["k", "rho", "strengths", "n_train"])[agg_cols].mean().reset_index()
    s1_summary.to_csv(d / "s1_regret_by_cell.csv", index=False)
    winners = s1_summary.assign(best=s1_summary[agg_cols].idxmin(axis=1))[["k", "rho", "strengths", "n_train", "best"]]
    winners.to_csv(d / "s1_best_by_cell.csv", index=False)
    s2 = run_s2(reps)
    s2.groupby(["strength", "n"])[["raw", "pooled", "empirical_bayes"]].mean().reset_index().to_csv(
        d / "s2_regret.csv", index=False)
    s3 = run_s3(max(10, reps // 5))
    s3.groupby(["sigma_market", "sigma_model", "rho", "model"])[["trades", "apparent_ev", "realised_ev",
                                                                  "share_positive"]].mean().reset_index().to_csv(
        d / "s3_edge_realisation.csv", index=False)
    headline = {
        "s1_mean_regret_by_rho": s1.groupby("rho")[["naive_bayes", "dependence_adjusted_bayes", "linear_pool",
                                                    "log_pool", "stacking"]].mean().round(5).to_dict(orient="index"),
        "s1_mean_regret_by_n": s1.groupby("n_train")[["naive_bayes", "dependence_adjusted_bayes", "linear_pool",
                                                      "log_pool", "stacking"]].mean().round(5).to_dict(orient="index"),
        "s1_best_counts": winners["best"].value_counts().to_dict(),
        "s2_regret": s2.groupby("n")[["raw", "pooled", "empirical_bayes"]].mean().round(5).to_dict(orient="index"),
        "s3": s3.groupby(["sigma_model", "model"])[["apparent_ev", "realised_ev"]].mean().round(4).reset_index().to_dict(
            orient="records"),
        "seconds": round(time.time() - t0, 1)}
    (d / "summary.json").write_text(json.dumps(to_jsonable(headline), indent=1), encoding="utf-8")
    write_manifest(d, "S", {"reps": reps, "test_n": TEST_N, "prior": PRIOR, "kind": "synthetic simulation"}, {})
    return headline


if __name__ == "__main__":
    import sys
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 50
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    print(json.dumps(to_jsonable(main(reps, workers)), indent=1))

"""Write web/test/golden.json: reference values from the Python engine that the JavaScript port must reproduce.

Run:  python scripts/make_golden.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pmpe.core import aggregation as ag
from pmpe.core import bayes, scoring, special
from pmpe.core.bayesnet import BayesianNetwork
from pmpe.core.markov import MarkovChain
from pmpe.core.probability import posterior_path
from pmpe.core.sizing import RiskLimits, size_binary_position
from pmpe.markets.compare import compare_model_to_market
from pmpe.markets.contracts import KalshiFee, SettlementRule, threshold_probability
from pmpe.markets.implied import Quote, devig

OUT = Path(__file__).resolve().parents[1] / "web" / "test" / "golden.json"


def deal_network() -> BayesianNetwork:
    bn = BayesianNetwork()
    bn.add_node("hostile_regulator", ["no", "yes"], cpt=[0.7, 0.3])
    bn.add_node("second_request", ["no", "yes"], ["hostile_regulator"], [[0.8, 0.2], [0.25, 0.75]])
    bn.add_node("financing_ok", ["no", "yes"], cpt=[0.05, 0.95])
    bn.add_node("closes", ["no", "yes"], ["hostile_regulator", "financing_ok"],
                [[[0.9, 0.1], [0.05, 0.95]], [[0.97, 0.03], [0.55, 0.45]]])
    bn.add_node("spread_wide", ["no", "yes"], ["second_request"], [[0.7, 0.3], [0.2, 0.8]])
    return bn


def main():
    cases = []

    def add(name, fn, args, expected, tol=1e-10):
        cases.append({"name": name, "fn": fn, "args": args, "expected": expected, "tol": tol})

    for x in [-30.0, -8.5, -3.2, -1.0, 0.0, 0.7, 2.99, 3.01, 6.0]:
        add(f"normCdf({x})", "normCdf", [x], float(special.norm_cdf(x)), 1e-15)
    for p in [1e-12, 1e-5, 0.01, 0.3, 0.5, 0.9, 0.999, 1 - 1e-9]:
        add(f"normPpf({p})", "normPpf", [p], float(special.norm_ppf(p)), 1e-12)
    for x in [0.3, 1.0, 4.5, 30.0]:
        add(f"lgamma({x})", "lgamma", [x], special.lgamma(x), 1e-13)
    for a, b, x in [(2, 3, 0.4), (0.5, 0.5, 0.9), (30, 70, 0.31), (9, 18, 0.25)]:
        add(f"betainc({a},{b},{x})", "betainc", [a, b, x], special.betainc(a, b, x), 1e-13)
        add(f"betaincinv({a},{b},{x})", "betaincinv", [a, b, x], special.betaincinv(a, b, x), 1e-12)
    post = bayes.BetaBinomial(2, 5).update(7, 20)
    lo, hi = post.interval(0.9)
    add("betaPosterior(2,5,7,20)", "betaPosterior", [2, 5, 7, 20], {"mean": post.mean, "lo90": lo, "hi90": hi}, 1e-12)
    ev = [("analyst upgrade", 0.6), ("guidance cut", -1.1), ("channel check", 0.4)]
    add("posteriorPath", "posteriorPath", [0.35, [{"label": l, "llr": v} for l, v in ev]],
        [s.posterior for s in posterior_path(0.35, ev)], 1e-14)

    rng = np.random.default_rng(42)
    q = rng.beta(2, 3, 300)
    y = (rng.random(300) < q).astype(float)
    p = np.clip(q + rng.normal(0, 0.1, 300), 0.01, 0.99)
    add("brier", "brier", [p.tolist(), y.tolist()], scoring.brier(p, y), 1e-14)
    add("logLoss", "logLoss", [p.tolist(), y.tolist()], scoring.log_loss(p, y), 1e-13)
    m = scoring.murphy_decomposition(p, y, n_bins=10)
    add("murphy", "murphy", [p.tolist(), y.tolist(), 10],
        {k: m[k] for k in ("brier", "reliability", "resolution", "uncertainty", "wbv", "wbc")}, 1e-13)

    P = [0.62, 0.71, 0.55]
    Cm = [[1.0, 0.5, 0.3], [0.5, 1.5, 0.4], [0.3, 0.4, 0.8]]
    add("linearPool", "linearPool", [P], float(ag.linear_pool(np.array([P]))[0]))
    add("logPool", "logPool", [P], float(ag.log_pool(np.array([P]))[0]))
    add("naiveBayes", "naiveBayes", [P, 0.4], float(ag.naive_bayes_pool(np.array([P]), 0.4)[0]))
    w = ag.dependence_adjusted_weights(np.array(Cm))
    L = ag.llrs(np.array([P]), 0.4)[0]
    add("dependenceAdjusted", "dependenceAdjusted", [P, 0.4, Cm], float(special.expit(special.logit(0.4) + L @ w)))
    add("dependenceWeights", "dependenceWeights", [Cm], w.tolist())
    add("effectiveSources", "effectiveSources", [Cm], ag.effective_number_of_sources(np.array(Cm)))
    items = [{"llr": 0.9, "group": "labour", "rho": 0.6}, {"llr": 0.7, "group": "labour", "rho": 0.6},
             {"llr": -0.3, "group": None}]
    g = ag.grouped_evidence_llr(items)
    add("groupedEvidence", "groupedEvidence", [items], {"totalLlr": g["total_llr"], "naiveLlr": g["naive_llr"]})
    from pmpe import news
    headlines = [{"title": "Fed holds rates steady, signals two cuts in 2027", "llr": 0.4},
                 {"title": "Fed holds rates steady, signals two cuts in 2027 - Reuters", "llr": 0.4},
                 {"title": "Fed holds rates steady and signals two cuts in 2027", "lr": 1.5},
                 {"title": "Retail sales fall for a second month", "p_e_yes": 0.3, "p_e_no": 0.5},
                 {"title": "Oil prices jump on supply worries"}]
    story = news.cluster_stories(headlines, 0.6)
    ne = news.news_evidence(headlines, rho_story=0.8, rho_between=0.2, already_priced=0.9)
    add("newsEvidence", "newsEvidence",
        [[{"story": s, "llr": news.item_llr(h)} for h, s in zip(headlines, story)], 0.8, 0.2, 0.9],
        {"naiveLlr": ne["naive_llr"], "storyLlr": ne["story_llr"], "newsLlr": ne["news_llr"],
         "incrementalLlr": ne["incremental_llr"]})

    fee = KalshiFee()
    for price, n in [(0.5, 1), (0.5, 100), (0.1, 1), (0.97, 10), (0.33, 7)]:
        add(f"kalshiFee({price},{n})", "kalshiFee", [price, n, 0.07], fee.taker(price, n), 1e-12)
    lim = RiskLimits(bankroll=10000, kelly_multiplier=0.25, max_fraction_per_position=0.02, min_edge_per_contract=0.01)
    sz = size_binary_position(0.62, 0.5, fee.taker, lim, depth=5000)
    add("sizePosition", "sizePosition", [0.62, 0.5, 0.07, {"bankroll": 10000, "kellyMultiplier": 0.25, "maxFraction": 0.02,
                                                            "minEdge": 0.01, "maxLoss": None}, 5000],
        {"contracts": sz["contracts"], "binding": sz["binding"], "expectedProfit": sz["expected_profit"]}, 1e-10)
    cmp_ = compare_model_to_market(0.55, Quote(bid=0.40, ask=0.44, bid_size=500, ask_size=500), fee)
    add("compareToMarket", "compareToMarket", [0.55, 0.40, 0.44, 0.07, {"bankroll": 1000, "kellyMultiplier": 0.25,
                                                                         "maxFraction": 0.05, "minEdge": 0.01, "maxLoss": None}, 500, 500],
        {"evYes": cmp_["ev_buy_yes"], "evNo": cmp_["ev_buy_no"], "breakevenYes": cmp_["breakeven_yes"]}, 1e-12)
    for mu, sd, K, dec in [(0.24, 0.1, 0.2, 1), (4.12, 0.12, 4.099999, 1), (180.0, 90.0, 215.999, 0)]:
        rule = SettlementRule("x", "x", "gt", strike=K, decimals=dec)
        from pmpe.research.macro_markets import payout_threshold
        thr = payout_threshold(K, dec)
        add(f"thresholdProb({mu},{sd},{K},{dec})", "thresholdProb", [mu, sd, K, dec],
            1 - float(special.norm_cdf((thr - mu) / sd)), 1e-12)
    _ = rule, threshold_probability
    prices = [0.6, 0.3, 0.15]
    for meth in ["multiplicative", "additive", "power"]:
        add(f"devig({meth})", "devig", [prices, meth], devig(prices, meth).tolist(), 1e-9)

    P3 = [[0.9, 0.08, 0.02], [0.15, 0.8, 0.05], [0.25, 0.25, 0.5]]
    mc = MarkovChain(np.array(P3))
    add("matPow", "matPow", [P3, 12], mc.n_step(12).tolist(), 1e-13)
    add("stationary", "stationary", [P3], mc.stationary().tolist(), 1e-13)
    add("hittingProb", "hittingProb", [P3, 0, 2, 8], mc.hitting_probability(0, 2, 8), 1e-13)
    N = 6
    G = np.zeros((N + 1, N + 1))
    G[0, 0] = G[N, N] = 1
    for i in range(1, N):
        G[i, i - 1] = G[i, i + 1] = 0.5
    ab = MarkovChain(G).absorbing_analysis([0, N])
    add("absorbing", "absorbing", [G.tolist(), [0, N]], {"B": ab["B"].tolist(), "expectedSteps": ab["expected_steps"].tolist()},
        1e-12)

    bn = deal_network()
    net = bn.to_dict()
    for evid in [{}, {"second_request": 1}, {"spread_wide": 1, "financing_ok": 1}]:
        add(f"bnQuery(closes|{evid})", "bnQuery", [net, "closes", evid], bn.query_ve("closes", evid).values.tolist(), 1e-13)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_by": "scripts/make_golden.py", "cases": cases}
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    # the browser page cannot fetch() from file://, so the same data also ships as a script
    OUT.with_suffix(".js").write_text("window.GOLDEN = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"{len(cases)} cases -> {OUT}")
    _ = math


if __name__ == "__main__":
    main()

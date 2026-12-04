"""Figures for docs/tutorial/figures (SVG), drawn from the package's own code and the committed results.

Palette: the validated reference categorical palette (slots 1-4, light surface; validator: all checks pass, slots 3
and 4 below 3:1 contrast -> every multi-series chart is direct-labelled). Static figures keep a light card so they
stay readable on GitHub's dark theme; the interactive versions live in the browser terminal.

Run:  python scripts/make_figures.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pmpe.core import scoring  # noqa: E402
from pmpe.core.bayes import BetaBinomial  # noqa: E402
from pmpe.core.markov import MarkovChain  # noqa: E402
from pmpe.core.montecarlo import running_estimate  # noqa: E402
from pmpe.core.sizing import kelly_fraction, kelly_growth  # noqa: E402
from pmpe.core.stats import wilson_interval  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "tutorial" / "figures"
RES = REPO / "results"

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8f8c84", "#e6e4dc", "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False, "svg.fonttype": "none",
    "text.parse_math": False, "lines.linewidth": 1.6, "lines.markersize": 6,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / name)


def label_end(ax, x, y, text, color, dx=0.0, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4 + dx, dy), textcoords="offset points", color=INK2, fontsize=9,
                va="center", ha="left")
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)


def spread_labels(ax, items, min_gap_pt: float = 12.0, dx: float = 6.0):
    """Direct end labels that never overlap: sort by height and push neighbours apart by at least min_gap_pt.

    items: list of (x, y, text, color). Limits must be final before calling (positions use the data transform).
    """
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    pts = [(ax.transData.transform((x, y))[1] * to_pt, i) for i, (x, y, _, _) in enumerate(items)]
    pts.sort()
    placed = []
    for ypt, i in pts:
        if placed and ypt - placed[-1][0] < min_gap_pt:
            ypt = placed[-1][0] + min_gap_pt
        placed.append((ypt, i))
    for ypt, i in placed:
        x, y, text, color = items[i]
        orig = ax.transData.transform((x, y))[1] * to_pt
        ax.annotate(text, (x, y), xytext=(dx, ypt - orig), textcoords="offset points", color=INK2, fontsize=9,
                    va="center", ha="left")
        ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5)


def fig_properness():
    q = 0.7
    ps = np.linspace(0.001, 0.999, 999)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharex=True)
    for ax, rule, title in zip(axes, ["brier", "log", "absolute"], ["Brier (proper)", "Log (proper)", "Absolute (improper)"]):
        e = scoring.expected_score(rule, ps, q)
        ax.plot(ps, e, color=S[0])
        best = ps[np.argmin(e)]
        ax.axvline(q, color=MUTED, lw=1, ls=":")
        ax.plot([best], [e.min()], "o", color=S[1], markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"best report {best:.2f}", (best, e.min()), xytext=(-6, 12), textcoords="offset points",
                    ha="right" if best > 0.5 else "left", fontsize=9, color=INK2)
        ax.set_title(title)
        ax.set_xlabel("reported probability p")
    axes[0].set_ylabel("expected loss when the truth is 0.7")
    fig.suptitle("Proper rules are minimised by reporting your belief (dotted line); the absolute rule pays you to exaggerate",
                 x=0.01, ha="left", fontsize=10, color=INK2, y=1.04)
    save(fig, "properness.svg")


def fig_beta_update():
    prior = BetaBinomial(6.0, 4.0)
    post = BetaBinomial(6.0, 4.0).update(3, 3)
    x, prior_d = prior.pdf_grid(400)
    _, post_d = post.pdf_grid(400)
    lik = x ** 3
    lik = lik / np.trapezoid(lik, x)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels = [(prior_d, S[0], "prior Beta(6, 4): base rate 0.60", 0.44, (-10, 10), "right"),
              (lik, S[1], "likelihood of 3 beats in 3 (scaled)", 0.93, (-8, 6), "right"),
              (post_d, S[2], f"posterior Beta(9, 4): mean {post.mean:.3f}", 0.80, (8, 4), "left")]
    for d, c, name, xa, off, ha in labels:
        ax.plot(x, d, color=c)
        i = int(np.argmin(np.abs(x - xa)))
        ax.annotate(name, (x[i], d[i]), xytext=off, textcoords="offset points", fontsize=9, color=INK2, ha=ha)
    lo, hi = post.interval(0.9)
    ax.axvspan(lo, hi, color=S[2], alpha=0.10, lw=0)
    ax.text(lo, 0.15, f" 90% interval {lo:.2f}-{hi:.2f}", fontsize=9, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("beat rate")
    ax.set_ylabel("density")
    ax.set_title("Bayesian updating: three straight beats move a 60% prior to 69%, not to 100%")
    save(fig, "beta_update.svg")


def fig_s1_regret():
    s1 = pd.read_csv(RES / "synthetic" / "s1_regret_by_cell.csv")
    g = s1.groupby("rho")[["naive_bayes", "dependence_adjusted_bayes", "log_pool", "stacking"]].mean()
    names = {"naive_bayes": "naive Bayes", "dependence_adjusted_bayes": "dependence-adjusted Bayes",
             "log_pool": "log pool (average of log-odds)", "stacking": "stacking (learned weights)"}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for c, col in zip(S, g.columns):
        ax.plot(g.index, g[col], "o-", color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xlim(-0.03, 1.4)
    ax.set_xticks([0, 0.3, 0.6, 0.9])
    spread_labels(ax, [(g.index[-1], g[col].iloc[-1], names[col], c) for c, col in zip(S, g.columns)])
    ax.set_xlabel("correlation between the sources' log-likelihood ratios")
    ax.set_ylabel("excess log loss vs the exact posterior")
    ax.set_title("Simulation S1: naive Bayes double-counts as sources correlate; the adjustment does not")
    save(fig, "s1_regret.svg")


def fig_murphy_recession():
    sc = pd.read_csv(RES / "recession" / "scores.csv").set_index("forecast")
    rows = ["src_anxious", "linear_pool", "log_pool", "dependence_adjusted_bayes", "stacking", "naive_bayes", "base_rate"]
    names = {"src_anxious": "SPF survey alone", "linear_pool": "linear pool", "log_pool": "log pool",
             "dependence_adjusted_bayes": "dependence-adjusted Bayes", "stacking": "stacking", "naive_bayes": "naive Bayes",
             "base_rate": "base rate"}
    sc = sc.loc[rows]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(y + 0.19, sc["reliability"], height=0.34, color=S[1], label="reliability (calibration error, lower is better)")
    ax.barh(y - 0.19, sc["resolution"], height=0.34, color=S[0], label="resolution (separation, higher is better)")
    ax.set_yticks(y, [names[r] for r in rows])
    ax.set_xlabel("Brier score component")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1, fontsize=9)
    ax.set_title("Study R, 1990-2024: where each recession forecast gains and loses (Murphy decomposition)")
    save(fig, "murphy_recession.svg")


def fig_kelly():
    q, c = 0.60, 0.48
    s = np.linspace(0, 0.6, 601)
    g = np.array([kelly_growth(q, c, v) for v in s])
    s_star = kelly_fraction(q, c)
    kl = q * math.log(q / c) + (1 - q) * math.log((1 - q) / (1 - c))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(s, g, color=S[0])
    ax.axhline(0, color=AXIS, lw=1)
    ax.plot([s_star], [kelly_growth(q, c, s_star)], "o", color=S[1], markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.annotate(f"full Kelly s* = (q - c)/(1 - c) = {s_star:.3f}\ngrowth = KL(q || c) = {kl:.4f} per bet", (s_star, kl),
                xytext=(0.005, -0.045), textcoords="data", fontsize=9, color=INK2, ha="left",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax.plot([2 * s_star], [kelly_growth(q, c, 2 * s_star)], "o", color=S[3], markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.annotate("double Kelly: growth about zero", (2 * s_star, kelly_growth(q, c, 2 * s_star)), xytext=(14, 10),
                textcoords="offset points", fontsize=9, color=INK2, ha="left")
    ax.set_xlabel("fraction of wealth spent on YES at all-in cost c = 0.48 (belief q = 0.60)")
    ax.set_ylabel("expected log growth per bet")
    ax.set_title("Kelly sizing: growth peaks at s* and falls to zero near twice it")
    save(fig, "kelly_growth.svg")


def fig_markov():
    P = np.array([[0.90, 0.08, 0.02], [0.15, 0.80, 0.05], [0.25, 0.25, 0.50]])
    mc = MarkovChain(P, ["expansion", "slowdown", "recession"])
    path = mc.path_distributions([1, 0, 0], 16)
    st = mc.stationary()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for j, (name, c) in enumerate(zip(mc.states, S)):
        ax.plot(range(17), path[:, j], "-", color=c)
        ax.axhline(st[j], color=c, lw=1, ls=":")
    ax.set_xlim(-0.3, 23.5)
    spread_labels(ax, [(16, path[-1, j], f"{name} (long run {st[j]:.1%})", c) for j, (name, c) in
                       enumerate(zip(mc.states, S))])
    ax.set_xlabel("quarters ahead, starting in expansion")
    ax.set_ylabel("probability of the state")
    ax.set_title("Markov chain: n-step probabilities pi0 P^n converge to the stationary law (dotted)")
    save(fig, "markov_flow.svg")


def fig_mc():
    rng = np.random.default_rng(7)
    z = rng.standard_normal(20000)
    r = running_estimate(np.exp(0.5 * z), every=20)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.fill_between(r["n"], r["lo"], r["hi"], color=S[0], alpha=0.15, lw=0)
    ax.plot(r["n"], r["mean"], color=S[0])
    ax.axhline(math.exp(0.125), color=S[1], lw=1.2, ls="--")
    ax.annotate("true value e^(1/8) = 1.1331", (20000, math.exp(0.125)), xytext=(-8, 26), textcoords="offset points",
                fontsize=9, color=INK2, ha="right")
    ax.text(25, 1.36, "running mean (line) with +-2 standard errors (band)", fontsize=9, color=INK2, va="top")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.75, 1.4)
    ax.set_xlabel("number of draws (log scale)")
    ax.set_ylabel("estimate of E[exp(Z/2)]")
    ax.set_title("Monte Carlo: the error band narrows like 1 / sqrt(n)")
    save(fig, "mc_convergence.svg")


def fig_reliability_macro():
    rel = pd.read_csv(RES / "macro_markets" / "reliability.csv")
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    names = {"p_market": "Kalshi mid, 24h before close", "p_model": "nowcast model"}
    for c, (f, g) in zip(S, rel.groupby("forecast", sort=False)):
        lo, hi = wilson_interval(g["freq"] * g["n"], g["n"])
        ax.errorbar(g["mean_p"], g["freq"], yerr=[g["freq"] - lo, hi - g["freq"]], fmt="o-", color=c, ms=5,
                    elinewidth=1, capsize=0, markeredgecolor=SURFACE, markeredgewidth=1.2, label=names.get(f, f))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("forecast probability (bin mean)")
    ax.set_ylabel("observed frequency (Wilson 95%)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Study M test: reliability of market vs model")
    save(fig, "reliability_macro.svg")


def fig_s3():
    s3 = pd.read_csv(RES / "synthetic" / "s3_edge_realisation.csv")
    g = s3.groupby(["sigma_model", "model"])[["apparent_ev", "realised_ev"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    items = []
    for c, model, label in [(S[0], "raw", "raw model"), (S[2], "shrunk", "shrunk toward market")]:
        d = g[g["model"] == model]
        ax.plot(d["sigma_model"], 100 * d["apparent_ev"], "o--", color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.plot(d["sigma_model"], 100 * d["realised_ev"], "o-", color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
        items += [(d["sigma_model"].iloc[-1], 100 * d["apparent_ev"].iloc[-1], f"{label}: apparent (dashed)", c),
                  (d["sigma_model"].iloc[-1], 100 * d["realised_ev"].iloc[-1], f"{label}: realised (solid)", c)]
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlim(0.05, 1.45)
    spread_labels(ax, items)
    ax.set_xticks([0.1, 0.2, 0.4, 0.8])
    ax.set_xlabel("model noise (sd of its log-odds error)")
    ax.set_ylabel("EV per contract traded (cents)")
    ax.set_title("Simulation S3: apparent edges (dashed) overstate realised ones (solid) as model noise grows")
    save(fig, "s3_edge.svg")


def fig_info_flow():
    b = pd.read_csv(RES / "market_info" / "info_flow_balanced.csv")
    order = {"7d": 0, "1d": 1, "1h": 2}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names = {"macro": "macro releases", "earnings": "earnings and KPIs", "regulatory": "regulatory"}
    items = []
    for c, (dom, d) in zip(S, b.groupby("domain", sort=False)):
        d = d.assign(o=d["horizon"].map(order)).sort_values("o")
        ax.plot(d["o"], d["skill"], "o-", color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
        items.append((2, d["skill"].iloc[-1], f"{names.get(dom, dom)}, {int(d['n'].iloc[0])} markets", c))
    ax.set_xticks([0, 1, 2], ["7 days", "1 day", "1 hour"])
    ax.set_xlim(-0.2, 3.3)
    spread_labels(ax, items)
    ax.set_xlabel("time before the market closes (same markets at every horizon)")
    ax.set_ylabel("log-loss skill over the base rate")
    ax.set_title("Study I: how much of the outcome uncertainty prices have resolved")
    save(fig, "info_flow.svg")


def fig_cover():
    """Two-panel cover for the project page (PNG, 1200 x 630): S1 regret and study M reliability."""
    s1 = pd.read_csv(RES / "synthetic" / "s1_regret_by_cell.csv")
    g = s1.groupby("rho")[["naive_bayes", "dependence_adjusted_bayes", "log_pool"]].mean()
    rel = pd.read_csv(RES / "macro_markets" / "reliability.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.3), dpi=100, gridspec_kw={"width_ratios": [1.25, 1]})
    names = {"naive_bayes": "naive Bayes", "dependence_adjusted_bayes": "dependence-adjusted Bayes",
             "log_pool": "average of log-odds"}
    for c, col in zip(S, g.columns):
        a1.plot(g.index, g[col], "o-", color=c, lw=2.2, ms=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a1.set_xlim(-0.03, 1.45)
    a1.set_xticks([0, 0.3, 0.6, 0.9])
    spread_labels(a1, [(g.index[-1], g[col].iloc[-1], names[col], c) for c, col in zip(S, g.columns)], min_gap_pt=14)
    a1.set_xlabel("correlation between sources")
    a1.set_ylabel("excess log loss vs the true probability")
    a1.set_title("Combining correlated sources (simulation)")
    a2.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    labels = {"p_market": "Kalshi price", "p_model": "nowcast model"}
    for c, (f, d) in zip(S, rel.groupby("forecast", sort=False)):
        a2.plot(d["mean_p"], d["freq"], "o-", color=c, lw=2.2, ms=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=labels.get(f, f))
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1)
    a2.legend(loc="upper left")
    a2.set_xlabel("forecast probability")
    a2.set_ylabel("observed frequency")
    a2.set_title("948 Kalshi macro markets: price vs model")
    fig.tight_layout()
    out = REPO / "docs" / "cover.png"
    fig.savefig(out, dpi=100, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    for f in [fig_properness, fig_beta_update, fig_s1_regret, fig_murphy_recession, fig_kelly, fig_markov, fig_mc,
              fig_reliability_macro, fig_s3, fig_info_flow, fig_cover]:
        f()

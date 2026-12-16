# Interfaces

Four ways in: the Python package, the `pmpe` command, an HTTP API and the browser engine. None of them can trade.

## Python

```python
import numpy as np
from pmpe.core.aggregation import DependenceAdjustedBayes, naive_bayes_pool, grouped_evidence_llr
from pmpe.core.bayes import BetaBinomial
from pmpe.markets.compare import compare_model_to_market
from pmpe.markets.contracts import KalshiFee
from pmpe.markets.implied import Quote
from pmpe.ledger import Ledger
from pmpe import news

BetaBinomial(6, 4).update(3, 3).mean                       # 0.692: three beats move a 60% prior to 69%
naive_bayes_pool(np.array([[0.62, 0.71]]), prior=0.4)      # adds the two log-likelihood ratios
DependenceAdjustedBayes(shrinkage="cv").fit(P_train, y_train, prior_train).predict(P_test, prior_test)
grouped_evidence_llr([{"llr": 0.9, "group": "rates", "rho": 0.6}, {"llr": 0.5, "group": "rates", "rho": 0.6}])
compare_model_to_market(0.55, Quote(bid=0.40, ask=0.44, bid_size=500, ask_size=500), KalshiFee())
Ledger("ledger/forecasts.jsonl").verify()
news.combine(news.load_items("news.json")["items"], as_of="2026-12-09T15:30Z", market_mid=0.705)  # point in time,
                                                           # stories, discounts for copies, stories and the market
```

## Command line

| Command | What it does |
|---|---|
| `pmpe collect kalshi [--domains macro,...] [--max-minutes N]` | settled Kalshi markets and candles into `data/kalshi/` |
| `pmpe collect macro` | public macro files with provenance into `data/raw/` |
| `pmpe collect polymarket [--events] [--prices] [--check-prices N]` | Polymarket macro events and settlements, and three-hour price history for the Kalshi markets they match, into `data/polymarket/` (read-only, no key); `--check-prices N` compares history with N live books |
| `pmpe study recession\|earnings\|macro\|info\|synthetic [--validate]` | run a study, write `results/<study>/` |
| `pmpe study venues [--dry-run \| --ledger]` | study V, Kalshi vs Polymarket on the same propositions, into `results/venues/`; `--dry-run` counts matches from metadata only, `--ledger` refreshes only the ledger comparison |
| `pmpe live forecast [--series ...] [--max-days 7] [--dry-run]` | record forecasts for open Kalshi macro markets |
| `pmpe live resolve \| verify \| anchor \| summary` | settle, check the chain, anchor the head hash, score |
| `pmpe live daily [--push] [--log FILE]` | the scheduled job: resolve, record forecasts for markets 12-36 hours from close, verify, anchor, and (with `--push`) commit and push only the two ledger files; then refresh Polymarket's price for each ledger forecast (`results/venues/ledger_polymarket.csv`, its own commit, only when it changed; a failure there never touches the ledger) |
| `pmpe export web \| platform` | terminal data bundle; project metadata for the research platform |
| `pmpe serve [--port 8823]` | start the HTTP API (install the `api` extra) |
| `python -m pmpe.news fetch gdelt --query Q --start T0 --end T1 --out FILE`, `... fetch rss --url URL --out FILE` | news headlines (title, link, publisher, time) with provenance into an items file (no key) |
| `python -m pmpe.news combine FILE --as-of T (--market-mid M \| --prior P) [--already-priced φ] [--rho-story ρ] [--rho-between ρ] [--threshold J]` | point-in-time filter, stories, the three discounts and the posterior, as JSON |

## HTTP API

`pmpe serve` starts FastAPI on `127.0.0.1:8823`; interactive documentation at `/docs`.

| Method and path | Body / query | Returns |
|---|---|---|
| `GET /health` | | status, package and model version |
| `GET /studies` | | each study's experiment id, creation time and code commit |
| `GET /studies/{R,E,M,V,I,S}` | | `summary.json` and `manifest.json` of the study |
| `GET /ledger` | | all ledger records, verification, scores |
| `GET /ledger/verify` | | `{ok, records, head, problems}` |
| `POST /aggregate` | `{probabilities, prior, method: linear_pool\|log_pool\|naive_bayes\|dependence_adjusted\|extremized, covariance?, rho?, d?}` | combined probability, LLRs, weights and effective sources for the dependence-adjusted method |
| `POST /evidence` | `{prior, items: [{llr, group?, rho?}]}` | group-level LLRs, naive and dependence-adjusted posteriors |
| `POST /news/combine` | `{items: [{title, published_utc, lr? \| llr? \| p_e_yes? + p_e_no?}], as_of?, prior? \| market_mid?, already_priced?, rho_story?, rho_between?, threshold?}` | point-in-time counts, stories, naive / story / news / incremental LLRs and the posteriors |
| `POST /bayes/beta` | `{a, b, successes, trials}` | posterior parameters, mean, sd, 90% interval, weight on the prior mean |
| `GET /threshold` | `mu, sd, strike, decimals` | payout threshold of the rounded contract and its probability under a normal forecast |
| `POST /compare` | `{q, bid, ask, bid_size?, ask_size?, q_sd_logit?, taker_rate?, bankroll?, kelly_multiplier?, max_fraction?, min_edge?, max_loss?}` | EV of each side after fees, breakevens, no-trade band, P(edge > 0), constrained size and the binding limit, warnings |

Example:

```
curl -s -X POST 127.0.0.1:8823/aggregate -H "content-type: application/json" \
  -d '{"probabilities":[0.62,0.71,0.55],"prior":0.4,"method":"dependence_adjusted","rho":0.5}'
```

## Browser engine

`web/pmpe.js` exposes `window.PMPE` (and `module.exports` under Node): special functions, Bayes and beta updating,
scoring and Murphy decomposition, pools and dependence-adjusted weights, grouped evidence, news evidence (copies,
stories and the market overlap), Kalshi fees, Kelly and
constrained sizing, model-vs-market comparison, rounding-aware thresholds, de-vigging, Markov chains, Bayesian-network
queries by enumeration and seeded Monte Carlo. `web/test/parity.mjs` (Node) and `web/test/parity.html` (browser)
check it against `web/test/golden.json`, written by `scripts/make_golden.py` from the Python engine.

The terminal (`web/index.html`) loads `pmpe.js`, `data/terminal_data.js`, Plotly and KaTeX and opens on
`#tab=overview|dashboard|explorer|bayes|evidence|market|calibration|scenarios|experiments|math`
(`&event=<ticker>` prefills the calculator, `&q=2008Q4` selects a recession quarter).

At load the terminal fetches `ledger/forecasts.jsonl` and `ledger/ANCHORS.md` from this repository (raw.githubusercontent.com),
recomputes every record's SHA-256 from its raw line, checks the chain links and the anchored heads, and requires the
bundled snapshot to be an unchanged prefix. Only then does it show the live copy; otherwise (offline, `file://` without
network, any check failing) it shows the snapshot in `data/terminal_data.js` and says why.

Downloads carry provenance: JSON files are `{"provenance": {...}, "rows": [...]}`, CSV files end with `_`-prefixed
columns holding the same fields: dataset, download time, model version, bundle time, and for study tables the
experiment id, study, run time, git commit, source hash and pre-registration; for the ledger, its source URL, fetch time,
head hash and verification result. The whole-bundle download is `terminal_data.json` as exported. The news card's JSON
download is an items file for `python -m pmpe.news combine`, with the scores you set, the GDELT provenance and the
command that reproduces its numbers.

# Architecture

```
       public data (Kalshi, Polymarket, Fed, BLS, NBER, SPF)  licensed data (I/B/E/S, local only)
                                  |                                      |
                         pmpe.data (provenance: URL, time, SHA-256)  pmpe.data.ibes (PMPE_IBES_DIR)
                                  |                                      |
   pmpe.core  (from-scratch maths) +--> pmpe.research  (pre-registered studies R, E, M, V, I, S)
   probability, bayes, scoring,    |        walk-forward source maps -> out-of-fold aggregation -> scores, tests,
   calibration, information,       |        manifests  -> results/<study>/
   aggregation, bayesnet, markov,  |
   montecarlo, sizing, special,    +--> pmpe.markets  (contracts & fees, implied probabilities, model vs market,
   stats                           |        read-only Kalshi and Polymarket clients)
                                   +--> pmpe.ledger   (append-only hash chain)  <-- pmpe.live (forecast / resolve)
                                   |        ^-- pmpe.evidence (research briefs -> data/evidence/forecasts.jsonl)
                                   |              --> pmpe.execution (risk guard, capped Kalshi orders, reconcile,
                                   |                  daemon; opt-in, dry-run and the demo exchange by default)
                                   +--> pmpe.export   (web bundle, platform metadata) --> web/, project.json, rts.yaml
                                   +--> pmpe.api      (FastAPI)       pmpe.cli (`pmpe ...`)
   web/pmpe.js (JS port of the core, 62 parity checks) + web/terminal.js (ten-tab research terminal)
```

## Principles

* **From first principles.** Every algorithm in `pmpe.core` is written with NumPy (and SciPy only for generic
  optimisation or distribution tails); the special functions (normal CDF and quantile, log-gamma, incomplete beta) are
  our own. Each is tested against a trusted library and against synthetic cases with known answers.
* **Read-only research.** The studies, the live ledger and the clients in `pmpe.markets` call public market-data
  endpoints only; the comparison layer computes expected value and sizes, it never trades. Orders exist only in the
  opt-in `pmpe.execution` layer, behind a deterministic risk guard with hard limits that configuration can only
  tighten, in dry-run mode and against Kalshi's demo exchange unless told otherwise ([EXECUTION.md](EXECUTION.md)).
* **Point-in-time discipline.** Every input carries the date it became knowable; studies join only what was published
  before the decision time and refit models walk-forward.
* **Results are append-only.** Each study writes a manifest with code commit, source hash and input hashes; the live
  forecast ledger is a hash chain anchored in the public Git history.
* **One maths engine, two languages.** `web/pmpe.js` reproduces the Python numbers (62 golden values, tolerance down to
  1e-15), so the browser terminal is a faithful view of the engine, not a separate model.

## Package map

| Module | Contents |
|---|---|
| `core/special.py` | logistic helpers, normal CDF/PDF/quantile, log-gamma (Lanczos), incomplete beta (continued fraction) |
| `core/probability.py` | conditional probability, Bayes' theorem in three forms, sequential updating |
| `core/bayes.py` | conjugate updating (beta-binomial, normal, normal-inverse-gamma, gamma-Poisson, Dirichlet), empirical Bayes, grid posteriors |
| `core/scoring.py` | Brier, log, spherical, absolute (improper), RPS, CRPS, exact Murphy decomposition, properness |
| `core/calibration.py` | reliability tables, consistency bands, ECE, Spiegelhalter, Hosmer-Lemeshow, PAVA isotonic, Platt, beta calibration |
| `core/information.py` | entropy, KL, cross-entropy, mutual information, information gain, Kelly growth identity |
| `core/aggregation.py` | pools, extremizing, naive Bayes, dependence-adjusted Bayes, LDA pool, stacking, BMA, optimal linear, evidence groups |
| `core/bayesnet.py` | factors, variable elimination with trace, enumeration, likelihood weighting, d-separation |
| `core/markov.py` | n-step, stationary, absorbing chains, hitting probabilities, estimation |
| `core/montecarlo.py` | estimators with standard errors, antithetic, control variates, importance sampling, Gaussian copula, P&L distributions |
| `core/sizing.py` | Kelly with fees, fractional Kelly, risk limits, book walking, correlated portfolio Kelly |
| `core/stats.py` | IRLS logistic regression (ridge, offsets), cluster-robust covariance, Newey-West, Diebold-Mariano, bootstraps, Holm, Wilson |
| `markets/contracts.py` | Kalshi, Polymarket and proportional fee models, settlement rules with rounding, contracts |
| `markets/implied.py` | quotes, mid, microprice, no-trade band, de-vig (multiplicative, additive, power, Shin), market calibration |
| `markets/compare.py` | model vs market: differences, EV after fees, breakevens, P(edge > 0), constrained sizing, warnings |
| `markets/kalshi.py` | read-only Kalshi client (rate limited, retries, both partitions) |
| `markets/polymarket.py` | read-only Polymarket client: Gamma events and settlement, data-api price history (full three-hour buckets only), bracket parsing, matching brackets to Kalshi propositions |
| `data/` | provenance fetch, dataset registry, macro loaders, Kalshi and Polymarket collectors, domain universe, I/B/E/S panel |
| `research/` | `common` (source maps, out-of-fold aggregation, scores, DM tables, manifests), studies `recession`, `earnings`, `macro_markets`, `venues`, `market_info`, `synthetic` |
| `ledger/` | append-only hash-chained ledger: forecasts, resolutions, voids, notes; verify, score, anchor |
| `live.py` | live forecasts for open Kalshi macro markets and their resolution |
| `news.py` | public news as evidence: GDELT and RSS headlines with provenance, point-in-time filter, stories by title words, discounts for copies, related stories and the market price |
| `export/` | `web` (terminal data bundle), `platform` (project.json, rts.yaml, rts_experiments.json, qros manifests) |
| `api/app.py`, `cli.py` | HTTP API and command line |
| `evidence/schema.py`, `evidence/ingest.py` | strict research-brief schema; ingestion: validation, market lookup, per-ticker dependence-adjusted Bayes, evidence ledger |
| `execution/risk.py` | deterministic pre-trade risk guard: hard limits, kill switch, duplicate and opposing orders |
| `execution/auth.py`, `execution/kalshi_exec.py` | Kalshi request signing (RSA-PSS, Ed25519); market data, order sizing, dry-run/semi/auto submission, account state, reconciliation |
| `execution/store.py`, `execution/daemon.py` | SQLite execution log linked to the evidence ledger; `pmpe daemon` and `pmpe reconcile` |
| `paths.py` | where the evidence and execution layers keep their files (`PMPE_HOME`, default the repository root) |

## Forecasting domains

The engine is domain-agnostic: an event is a well-defined binary outcome with a settlement rule, sources are
probabilities (or features mapped to probabilities) with publication dates, and the market is one more source with
known costs. `data/universe.py` maps Kalshi series to the seven domains - corporate earnings and KPIs, M&A,
regulatory and legal decisions, macro releases, recessions, product launches and IPOs, political events - and the
terminal's event explorer documents each domain's event definitions, typical sources and settlement traps. Political
markets are covered only through public market data and base rates.

## Extending

* **A new source**: give it a publication date, map it to the target event with a `SourceMap` on training data, and add
  it to the study's source list; the aggregators pick it up unchanged.
* **A new aggregator**: subclass `core.aggregation.Aggregator` (`fit(P, y, prior)`, `predict(P, prior)`), register it
  in `AGGREGATORS` and in `research.common.aggregator_suite`.
* **A new venue**: add a read-only client next to `markets/kalshi.py` and a fee model in `markets/contracts.py`; the
  comparison layer only needs a `Quote` and a `FeeModel`.

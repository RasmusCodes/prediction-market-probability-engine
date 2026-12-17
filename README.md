# Prediction-market probability engine

Estimates the probability of well-defined events from several sources, combines them with Bayes' rule without counting
the same evidence twice, compares the result with prediction-market prices after spreads and fees, sizes positions under
explicit risk limits, and keeps score of its own calibration in a tamper-evident forecast ledger. Every algorithm is
written from first principles with NumPy, derived step by step in a twelve-chapter tutorial, and checked against a
production library.

**Project page:** [rasmuscodes.github.io/projects/probability-engine](https://rasmuscodes.github.io/projects/probability-engine/) ·
**Terminal:** `web/index.html` (also embedded on the project page) · **Tutorial:** [docs/tutorial](docs/tutorial/README.md) ·
**Results:** [docs/RESULTS.md](docs/RESULTS.md)

The studies and the live ledger never trade: their market access is read-only, and no strategy tested showed an edge
after costs out of sample. A separate, opt-in layer ([below](#evidence-briefs-and-capped-execution)) turns research
briefs into capped Kalshi limit orders; it starts in dry-run mode against Kalshi's demo exchange.

## What it does

* **Mathematical engine** (`src/pmpe/core`): conditional probability and Bayes' theorem, conjugate Bayesian updating and
  empirical Bayes, discrete Bayesian networks (variable elimination, d-separation, likelihood weighting), Markov chains
  (absorbing chains, hitting probabilities), Monte Carlo with variance reduction and Gaussian-copula correlated events,
  proper scoring rules and the exact Murphy decomposition, calibration (PAVA isotonic, Platt, beta calibration,
  Spiegelhalter), information theory (entropy, KL, mutual information, the Kelly growth identity), and probability
  aggregation including **dependence-adjusted Bayes**, which weights correlated sources by $C^{-1}\operatorname{diag}(C)$.
* **Market comparison** (`src/pmpe/markets`): contract terms with rounding-aware settlement (Kalshi's "CPI above 0.2%"
  needs an unrounded 0.25%), Kalshi's fee schedule with per-fill rounding, implied probabilities (mid, microprice,
  no-trade band, de-vigging, calibration maps), expected value after costs, P(edge > 0), and Kelly sizing under hard risk
  limits.
* **Calibration engine** (`src/pmpe/ledger`): append-only, hash-chained forecast ledger; forecasts recorded after an
  event closes are excluded; the head hash is anchored in the public Git history.
* **Public news as evidence** (`src/pmpe/news.py`): headlines from the GDELT article list or any RSS/Atom feed, kept
  only if published before the forecast, syndicated copies merged into one story, and each story's likelihood ratio
  discounted for correlated copies, related stories and what the market price already reflects.
* **Seven forecasting domains** (corporate earnings, M&A, regulatory decisions, macro releases, recessions, product
  launches, political events), mapped to Kalshi series and documented in the terminal's event explorer.
* **Research terminal** (`web/`): ten tabs - overview, live probability dashboard, event explorer, Bayesian updating
  visualiser, evidence tree with a Bayesian network, market-vs-model calculator, calibration dashboards, scenario
  simulator, experiment comparison with downloads, and the mathematics - all computed in the browser by `pmpe.js`, a
  port of the core that matches the Python engine on 62 of 62 reference values.

## What the pre-registered studies found

| Study | Data | Finding |
|---|---|---|
| R - recession next quarter | NBER, SPF, NY Fed, FRED; 1990-2024 (14 events) | Naive Bayes worst (log loss 0.497 vs 0.356 for the base rate); dependence adjustment recovers most of it (0.293) but does not beat the linear pool (0.266); the SPF survey alone is best (0.239). |
| E - EPS beats the consensus | I/B/E/S, S&P 500 ever-members, 2012-2026 (41,814 announcements) | All four hypotheses supported: dependence-adjusted Bayes beats the linear pool (-0.023 nats, Holm p 8e-17) and naive Bayes (-0.002, p 0.002); shrinking firm histories helps; a rolling base rate beats an all-history one. |
| M - Kalshi macro markets | 948 markets, 171 releases, 2024-2026 | The market beats a model built from the Cleveland Fed and Atlanta Fed nowcasts (0.409 vs 0.510) and the model adds nothing beyond the price (t 0.46). Trading its apparent edges lost 4.6 cents per contract after fees. |
| V - Kalshi vs Polymarket | 281 matched propositions, 50 release dates, 2024-2026 | The two venues price CPI, unemployment, FOMC and payroll propositions alike (correlation 0.989; log loss 0.366 vs 0.377, difference not significant). Kalshi's significant extra information comes from 10 pairs whose settlement differed between the venues, nine of them releases disrupted by the 2025 shutdown; without them it vanishes (t 0.14). |
| I - information in prices | Kalshi, five domains | Macro prices resolve most uncertainty a week before close (skill 0.32 to 0.36); corporate KPI markets learn late (0.17 to 0.35). |
| S - simulations | known truth | Naive Bayes' excess loss climbs to 0.53 as sources correlate; dependence-adjusted Bayes stays within 0.006 of the truth and wins 58 of 96 settings; apparent edges overstate realised ones whenever a model is noisier than the market. |

**Live ledger.** 90 forecasts have resolved over two releases: 33 for the November payrolls and unemployment-rate
markets (settled 2026-12-04) and 57 for the November CPI markets (settled 2026-12-10). On the 42 with a two-sided quote
the market scored better (Brier 0.189 vs 0.219; better on 34 of 42), as in study M. Two release days are two
observations, not a test; `pmpe live daily` keeps adding forecasts and resolutions.

Full tables, deviations from the pre-registration and limitations: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Python 3.10+:

```
pip install -e ".[dev,api,research,exec]"
pytest                                  # maths vs SciPy/scikit-learn/statsmodels/pgmpy/quantecon, ledger, API, execution
node web/test/parity.mjs                # 62 JavaScript-vs-Python parity checks (or open web/test/parity.html)
```

Open `web/index.html` in a browser for the terminal (no server needed). Other entry points:

```
pmpe serve                              # HTTP API on 127.0.0.1:8823 (docs at /docs)
pmpe live forecast --dry-run            # model vs Kalshi for open macro markets closing within 7 days
pmpe live verify                        # check the ledger's hash chain
```

Install `pgmpy` and `quantecon` as well to run the two library-comparison tests that otherwise skip. The signing and
risk-config tests need the `exec` extra (`cryptography`, `PyYAML`) and skip without it.

## Evidence briefs and capped execution

Opt-in, and separate from the studies and the public ledger. Research briefs (JSON; schema
[`schemas/evidence-brief.schema.json`](schemas/evidence-brief.schema.json), example in `examples/`) dropped into
`data/evidence_inbox/` are validated strictly: a brief older than 24 hours, or with `rule_audit_passed: false`, is
rejected with its reasons. Accepted briefs are combined per ticker by dependence-adjusted Bayes and appended to their
own hash chain, `data/evidence/forecasts.jsonl`; `ledger/forecasts.jsonl` is never written. `pmpe daemon` sizes each
fresh forecast by fractional Kelly and passes it through a deterministic risk guard whose limits
(`config/risk_limits.yaml`) can be tightened but never loosened: $100 bankroll, $10 per ticker, $80 open, $15 daily
loss, 4 cents of edge per contract after fees, quarter Kelly, limit orders only, no duplicate or opposing orders. While a
file named `STOP_TRADING` exists in the repository root, no new order is placed.

```
pip install -e ".[exec]"
pmpe ingest-evidence data/evidence_inbox   # validate briefs, record them (reads public Kalshi market data)
pmpe daemon --mode dry-run --once          # size and risk-check, record intended orders, send nothing
pmpe reconcile                             # orders, fills and P&L into data/execution/execution.sqlite
```

Modes: `dry-run` (the default; needs no key), `semi` (prints a trade ticket and sends only after `y`) and `auto`. Both
sending modes go to the demo exchange unless `KALSHI_ENV=live` and `--live-confirm` are both given. Orders are
immediate-or-cancel limit orders at the best price on the book, and a request whose outcome is unknown is never resent.
Keys come from `KALSHI_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH`, set in the environment or in `.env` (copy
`.env.example`; both commands read it at start, and the key file must sit outside the repository). Details, the
systemd unit and what the tests do not cover: [docs/EXECUTION.md](docs/EXECUTION.md).

## Learn the mathematics

Twelve chapters in [docs/tutorial](docs/tutorial/README.md): intuition, step-by-step derivation, the from-scratch code,
the library check, a synthetic example with a known answer, limitations and numerical stability, and where the terminal
draws the intermediate calculations. Highlights: why calibrated Gaussian log-likelihood ratios have class means
$\pm s^2/2$ and what that implies for combining correlated sources (chapter 7); why the Kelly growth rate is a difference
of KL divergences (chapters 5 and 11); the exact five-term Brier decomposition (chapter 3).

## Repository map

| Path | Contents |
|---|---|
| `src/pmpe/core/` | the mathematics (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| `src/pmpe/markets/` | contracts, fees, implied probabilities, model vs market, read-only Kalshi and Polymarket clients |
| `src/pmpe/data/` | provenance-tracked downloads, macro loaders, Kalshi and Polymarket collectors, domain universe, I/B/E/S panel |
| `src/pmpe/research/` | the pre-registered studies R, E, M, V, I and S |
| `src/pmpe/ledger/`, `src/pmpe/live.py` | forecast ledger; live forecasts and resolution |
| `src/pmpe/news.py` | public news as evidence: GDELT and RSS headlines, point-in-time filter, stories, discounts |
| `src/pmpe/api/`, `src/pmpe/cli.py`, `src/pmpe/export/` | HTTP API, `pmpe` command, terminal bundle and platform metadata |
| `src/pmpe/evidence/`, `src/pmpe/execution/` | research-brief schema and ingestion; risk guard, Kalshi order adapter, daemon, reconciliation |
| `config/`, `deploy/`, `examples/` | risk limits, sample systemd unit, sample research brief |
| `web/` | `pmpe.js` engine, `terminal.js` interface, data bundle, parity tests |
| `docs/` | pre-registration, results, tutorial, architecture, data, interfaces, schemas, execution |
| `results/` | aggregated outputs and manifests of every study |
| `ledger/` | `forecasts.jsonl` (live, hash-chained) and `ANCHORS.md` |
| `schemas/` | JSON schemas for ledger records and experiment manifests |
| `scripts/` | figure, golden-value and export helpers |

## Data

Raw data are not committed. Public sources are rebuilt with `pmpe collect macro`, `pmpe collect kalshi` and
`pmpe collect polymarket`, news headlines with `python -m pmpe.news fetch`; the
I/B/E/S study needs your own WRDS extract in a folder named by `PMPE_IBES_DIR`. The repository holds only aggregated
results, the recession panel built from public sources, the live ledger (each forecast with the one quote it was
compared with), and one news example (titles, links and times only). Every download is stored with its URL, time and SHA-256, and every result manifest lists the hashes of
its inputs. Sources, terms, traps and the rebuild chain: [docs/DATA.md](docs/DATA.md).

## Integration

The project describes itself for other tools without needing to be run: `project.json` (entry points, APIs, outputs,
schemas, data sources), `rts.yaml` and `results/rts_experiments.json` for the RTS quant terminal, and one
`results/<study>/qros-run.json` per study for quant-research-os. Interfaces: [docs/API.md](docs/API.md); output formats:
[docs/SCHEMAS.md](docs/SCHEMAS.md).

## Licence

MIT, see `LICENSE`. The licence covers the code and documents in this repository, not data you collect with it.
Nothing here is investment advice.

# Evidence briefs and capped execution

An opt-in layer on top of the engine: research briefs go in, are validated and combined into forecasts on their own
hash chain, and a daemon turns fresh forecasts into small Kalshi limit orders behind a deterministic risk guard. It
starts in dry-run mode against Kalshi's demo exchange. The studies, `pmpe live` and the public ledger
`ledger/forecasts.jsonl` do not use it and are unchanged.

```
data/evidence_inbox/*.json --> evidence.schema (strict validation; stale or failed rule audit -> rejected/)
        --> Kalshi market lookup (public; market must be open) --> dependence-adjusted Bayes per ticker
        --> data/evidence/forecasts.jsonl (hash chain, pmpe.ledger.Ledger)
        --> pmpe daemon: quote -> fractional-Kelly size -> RiskGuard -> dry-run | semi | auto
        --> pmpe reconcile: orders, fills, settlements, positions -> data/execution/execution.sqlite
```

Everything at run time lives under `PMPE_HOME` (default: the repository root). `data/` is ignored by Git, so briefs,
forecasts, orders and fills never reach the public repository.

| Path | Contents |
|---|---|
| `data/evidence_inbox/` | briefs waiting to be ingested; `processed/` and `rejected/` (with `<file>.reasons.json`) below it |
| `data/evidence/forecasts.jsonl` | hash-chained evidence forecasts (verify with `pmpe.ledger.Ledger(path).verify()`) |
| `data/execution/execution.sqlite` | orders, fills, settlements, positions, every risk decision, evaluations, runs |
| `data/execution/http_audit.jsonl` | every Kalshi request and answer, without the authentication headers |
| `config/risk_limits.yaml` | the risk limits (committed; may only tighten the built-in ceilings) |
| `STOP_TRADING` | kill switch: while this file exists, no new order is placed |

## Research briefs

One JSON object per file, schema [`schemas/evidence-brief.schema.json`](../schemas/evidence-brief.schema.json),
example [`examples/evidence_brief.example.json`](../examples/evidence_brief.example.json).

| Field | Rule |
|---|---|
| `ticker` | Kalshi market ticker, upper case |
| `domain` | lower-case label, for example `macro` |
| `p_estimate`, `ci_low`, `ci_high` | numbers with 0 < `p_estimate` < 1 and 0 <= `ci_low` <= `p_estimate` <= `ci_high` <= 1 |
| `rule_audit_passed` | must be `true`: a brief whose settlement-rule audit failed is rejected |
| `rule_notes` | how the settlement rules were checked (shown on the semi-mode trade ticket) |
| `sources` | 1 to 50 objects `{url (http/https), published_utc, summary}`; no source published after `created_utc` |
| `created_utc` | UTC time (`Z` or `+00:00`); not in the future; older than `--max-age-hours` (default 24) is stale |
| `schema`, `brief_id`, `close_time` | optional; `close_time` is required only with `--offline` |

Unknown fields, duplicate keys, `NaN`, booleans in number fields and files over 1 MB are rejected; every problem in a
brief is listed, not just the first. A brief identical to one already recorded is rejected as a duplicate. Writers
should save under a temporary name and rename to `*.json` when complete; files changed in the last two seconds wait for
the next run.

Briefs on the same ticker that are still fresh are combined: logit p = logit(prior) + sum of l_j / (1 + (k - 1) rho),
with l_j each brief's log-likelihood ratio against the prior (`core.aggregation.grouped_evidence_llr`). With the
default rho = 1 the result is the average log-odds of the briefs, whatever the prior, so shared evidence is counted
once. With rho < 1 (`--rho`) the prior is the market mid.

## Risk guard

`execution/risk.py`. Every check is evaluated for every order, logged, and stored in `risk_decisions`. An order is sent
only when all pass.

| Check | Default (hard ceiling) | Rule |
|---|---|---|
| `kill_switch` | | `STOP_TRADING` absent (checked again immediately before each request) |
| `limit_order_only` | `limit_orders_only: true` | a limit price is required; market orders are rejected |
| `valid_order` | | side yes/no, price 1-99 cents, whole contracts >= 1, probability inside (0, 1) |
| `min_edge_after_fees` | 0.04 | p(side) - price - fee per contract >= $0.04 |
| `kelly_fraction` | 0.25 | cost <= 0.25 x full Kelly x bankroll |
| `max_position_usd` | 10.0 | positions at cost + open orders + this order on the ticker <= $10 |
| `max_open_exposure_usd` | 80.0 | all positions + open orders + this order <= $80 |
| `max_bankroll_usd` | 100.0 | committed capital <= $100, and the order <= the cash balance |
| `max_daily_loss_usd` | 15.0 | realized P&L since 00:00 UTC > -$15 |
| `duplicate_order` | | no open order on the same ticker and side |
| `opposing_order` | | no open order or position on the other side |

The cost of an order is its maximum loss, price x contracts + fee, with the fee never below Kalshi's standard taker
schedule (0.07 x C x P x (1 - P), rounded up to the cent per order). `config/risk_limits.yaml` may tighten any limit
(and raise the edge floor); a looser value, an unknown key or `limit_orders_only: false` stops the daemon from starting.
No flag or environment variable changes a limit.

## Modes and environments

| | `KALSHI_ENV=demo` (default) | `KALSHI_ENV=live` |
|---|---|---|
| `--mode dry-run` (default) | records intended orders in a paper book; no key, nothing sent | same, against live market data |
| `--mode semi` | trade ticket, sends after `y` at a terminal | only with `--live-confirm` |
| `--mode auto` | sends without asking | only with `--live-confirm` |

`--live-confirm` with `KALSHI_ENV=demo` is refused, as is any `KALSHI_ENV` other than `demo` or `live`. The semi ticket
shows the ticker, side, limit price, contracts, maximum dollar risk, model probability and edge, the forecast's ledger
seq and hash, and the brief's `rule_notes`. After `y` the guard runs again on fresh account state.

Orders use Kalshi's Create Order V2 (`POST /portfolio/events/orders`, docs read 2026-12-11): immediate-or-cancel limit
orders at the best price on the book, so nothing rests. Buying YES is book side `bid` at the YES ask; buying NO is book
side `ask` at the YES bid (NO price 1 - bid). Each order carries a `client_order_id` built from the forecast hash. A
request whose outcome is unknown (timeout, dropped connection, 408 or 5xx) is never resent: the order stays `unknown`,
counts as open, and blocks a duplicate until `reconcile` finds it (or marks it `not_found` after 15 minutes). A 429 was
not processed and is retried with the same `client_order_id`. If the balance, orders, positions or settlements cannot be
read, nothing is sent. Before sending, the daemon checks that trading is active and that the local clock is within
10 seconds of Kalshi's. Each forecast gets at most one order per book (paper or real); one that showed no edge, or that
the guard blocked, is looked at again on later polls while its brief is fresh.

## Running it

```
pmpe ingest-evidence data/evidence_inbox                # or let the daemon ingest
pmpe daemon --mode dry-run --once                       # one iteration: ingest, size, record, reconcile
pmpe daemon --mode dry-run --interval-seconds 300       # poll every 5 minutes; SIGTERM or Ctrl-C to stop
pmpe reconcile                                          # exchange book when keys are set, else the paper book
pmpe reconcile --paper                                  # settle the paper book from public market results
```

Demo trading needs a key from Kalshi's demo site. Copy `.env.example` to `.env` (ignored by Git), set `KALSHI_KEY_ID`
and `KALSHI_PRIVATE_KEY_PATH`, and keep the PEM file outside the repository (a key inside it is refused); on Linux,
`chmod 600` both files. Then `pmpe daemon --mode semi` at a terminal, or `--mode auto`. `pmpe daemon` and
`pmpe reconcile` read the `KALSHI_*` lines of `.env` themselves when they start (Windows included) and log the names
they read, never the values. A variable already set in the environment wins; under systemd, `EnvironmentFile` loads
the same file.

**On a Raspberry Pi or a spare laptop** (any Linux with systemd and Python 3.10+): create a `pmpe` user, clone the
repository into its home, `python3 -m venv .venv && .venv/bin/pip install -e ".[exec]"`, write `.env`, then install
[`deploy/pmpe.service`](../deploy/pmpe.service) as its header describes. The unit starts in dry-run, restarts on
failure, may write only under `data/`, and stops with SIGTERM: a request in flight is never cut off, no further order
is placed, and the daemon finishes the round's reconciliation and exits. Keep the clock synchronised (`timedatectl`). Follow the log with `journalctl -u pmpe -f`.

**A live pilot** should come after days of dry-run and demo runs whose `reconcile` output looks right. Use a separate
live key, fund the account with no more than the bankroll limit, set `KALSHI_ENV=live` in `.env`, and add
`--live-confirm` to `ExecStart`. The limits stay those in `config/risk_limits.yaml`.

## What the tests do not cover

* One order has been sent, to the demo exchange: a one-contract plumbing test on 2026-12-16 from a brief labelled as a
  test (`semi` mode, approved at the ticket). Create Order V2 answered 201; the immediate-or-cancel limit buy filled at
  $0.58 with a $0.0171 fee, and `pmpe reconcile` matched the fill, the position and the balance. Recording a settlement
  waits for that market to settle (expected 2026-12-21). Nothing has been sent to the live exchange. The tests run the
  adapter against a scripted HTTP session built from Kalshi's documented requests and responses (read 2026-12-11);
  signatures are checked against RFC 8032 test vectors (Ed25519) and RSA-PSS verification.
* The systemd unit has not been run on a Raspberry Pi; SIGTERM handling is tested in-process.
* Fees: the standard taker rate times the series' fee multiplier (never below 0.07), rounded up to the cent per order,
  is conservative; maker fees and rebates are not modelled because every order takes liquidity. The demo fill above
  was charged $0.0171 where the guard assumed $0.02 (0.07 x 0.58 x 0.42 = $0.01705, rounded up to $0.0001), so for
  small orders the estimate can overstate the fee by up to a cent.
* The daily-loss check counts settled P&L, not open positions marked to market.
* `STOP_TRADING` stops new orders but does not cancel resting ones (immediate-or-cancel orders should never rest).
* There is no exit logic: positions are held to settlement.

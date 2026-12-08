# 12. Honest evaluation: ledgers, pre-registration and tests

## Intuition

A forecasting edge is easy to find in hindsight and hard to find in advance. Everything in this chapter exists to make
the engine's claims checkable by someone who does not trust the author: forecasts that cannot be edited after the fact,
analyses fixed before the data were seen, out-of-sample tests that are run once, and significance measured with the
right unit of independence.

## The tamper-evident ledger

Each record stores the hash of the record before it, and its own hash covers its content plus that link:

$$h_n = \operatorname{SHA256}\big(\operatorname{canonical\_json}(\text{record}_n \setminus \{h_n\})\big),
\qquad \text{record}_n.\text{prev} = h_{n-1}.$$

Canonical JSON (sorted keys, no whitespace) makes the bytes - and therefore the hash - identical on every machine.
Changing any byte of an old record changes its hash, which no longer matches the `prev` stored in the next record, so
`verify()` reports the first altered record; deleting or reordering records breaks the chain the same way. Finding a
different record with the same SHA-256 hash is computationally infeasible (collision resistance).

A chain alone cannot stop someone from rewriting the *whole* file consistently. For that the head hash is anchored
outside it: every commit of `ledger/forecasts.jsonl` to the public repository is a dated copy held by a third party,
and `ledger/ANCHORS.md` lists the head hash at each anchoring. A test (`tests/test_committed_ledger.py`) fails if the
committed chain does not verify.

Scoring rules for the ledger: a forecast counts only if it was recorded before its event's close; later records are
flagged `late` and excluded. Outcomes are the venue's settlement, appended as separate resolution records (never by
editing the forecast). Every forecast stores the market quote seen at the same moment, so the model and the market are
compared on equal terms.

## Pre-registration

`docs/PREREGISTRATION.md` was the first file pushed to the public repository (commit `aa789fc`, 2026-11-28 04:22 UTC),
before any outcome data were loaded. It fixes the questions, targets, sources, aggregators, splits, test windows,
hypotheses and the multiple-testing families. Two kinds of later change are allowed and disclosed in each study's
`deviations`: substitutions where data could not be obtained as described (e.g. claims from FRED's ICNSA because the
DOL file starts in 1986), and fixes found in the pre-registered validation step before a test window was scored
(the drifting-base-rate fix in study E; the training-window error scales in study M). Each test window was then
scored once; result manifests record the code commit, a hash of the source files and the input file hashes.

## Avoiding look-ahead

* **Information sets.** Every source carries the date it was published; a value enters a forecast only if it was
  published before the forecast's decision time (SPF release dates, Cleveland nowcasts dated at least one day before,
  I/B/E/S consensus at least two days before the announcement).
* **Label delay.** Recession labels enter training only six quarters later, because the NBER announces turning points
  long after the fact.
* **Out-of-fold stacking.** Aggregators that learn weights are fitted on source probabilities that were themselves
  produced out of sample, so they never see in-sample (over-confident) source fits.
* **Walk-forward refits.** Models are refitted at each origin (quarterly for R, yearly for E) on data before it.

## Significance with the right unit

* **Diebold-Mariano with HAC variance** for loss differences that are autocorrelated (recession quarters).
* **Aggregate before testing** when many outcomes share a shock: earnings losses are averaged per calendar quarter
  (59 test quarters, not 41,814 independent cases); Kalshi strikes are grouped by data release (171 releases, not 948
  markets), with release-clustered sandwich standard errors and a cluster bootstrap.
* **Holm's step-down adjustment** controls the family-wise error within each study's family of hypotheses: sort the
  $m$ p-values, compare the $k$-th smallest with $\alpha/(m - k + 1)$, and stop at the first failure.
* **Power.** With 14 recession quarters out of sample, differences of 0.03 nats are noise; the recession results are
  reported as weak evidence either way.

## What would count as an edge

A positive mean P&L after fees on a pre-registered rule, out of sample, with a confidence interval that excludes
zero at the release level, that survives the alternative thresholds, and that keeps working on the live ledger. Study
M's rule failed the first condition; the live ledger will keep measuring the model against the market regardless.

## Implementation

`src/pmpe/ledger/ledger.py` (append-only writer, `verify`, `scored`, `summary`, `anchor`), `src/pmpe/live.py`
(record and resolve live forecasts), `src/pmpe/research/common.py` (source maps, out-of-fold aggregation, score and
DM tables, manifests), `src/pmpe/core/stats.py` (DM, HAC, bootstraps, Holm, cluster-robust covariance).

## Checks

`tests/test_markets_ledger.py`: the chain verifies; editing a past probability or deleting a record is detected at the
right sequence number; double resolution and back-dated records are refused; late forecasts are excluded from scores.

## In the terminal

*Probability dashboard*: the ledger with its verification status and head hash. The terminal fetches the current
ledger from the repository and recomputes every record's hash in your browser, so you can check the chain without
installing anything. *Calibration*: the resolved forecasts' Brier score and log loss, next to the market's on the same
markets. *Experiments*: every study's experiment id, creation time, metric, result and verdict, with downloads.

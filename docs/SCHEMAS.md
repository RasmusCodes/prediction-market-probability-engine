# Output schemas

All outputs carry timestamps, the model version (`pmpe-1.0.0`), experiment identifiers and input hashes, so another
system can tell which code and which data produced a number.

## results/&lt;study&gt;/manifest.json

Schema: `schemas/experiment-manifest.schema.json`. Keys: `schema` (`pmpe.experiment-manifest/1`), `experiment_id`
(`<study>-<date>-<hash8>`), `study`, `created_utc`, `model_version`, `code` (`source_sha256` over `src/pmpe/**/*.py`,
`git_commit`, `git_dirty_src`), `params`, `data_inputs` (input name -> SHA-256), `preregistration`.

## results/&lt;study&gt;/scores.csv {#scores}

One row per forecast (source or aggregator) on the study's test set:

| Column | Meaning |
|---|---|
| `forecast` | source (`src_*`, `p_*`), base rate or aggregator name |
| `n`, `events` | cases and events scored |
| `log_loss`, `brier` | mean losses (natural log) |
| `reliability`, `resolution`, `uncertainty` | Murphy decomposition, 10 equal-width bins |
| `cal_slope`, `cal_intercept` | logistic recalibration of the forecast on the outcome |
| `mean_p`, `base_rate` | average forecast and observed frequency |

## results/&lt;study&gt;/tests.csv

Diebold-Mariano comparisons of log loss: `a`, `b`, `units` (time units after aggregation), `mean_diff` (A - B, negative
= A better), `dm_stat`, `p_value`, `one_sided`, `p_holm`, `kind` (`preregistered` or `exploratory`).

## results/&lt;study&gt;/summary.json

* **recession**: `oos_window`, `n_oos`, `oos_events`, `recession_targets_in_window`, `hypotheses` (rows of tests.csv),
  `bootstrap_logloss_diff`, `last_origin_dab` (weights, shrinkage, effective sources, LLR correlations), `deviations`.
  Also `forecasts.csv` (every out-of-sample origin: sources, raw inputs, prior and every aggregator) and
  `panel_oof.csv`.
* **earnings**: `data_stats`, `test_window`, `n_test`, `test_quarters`, `test_beat_rate`, `beat_rate_by_year`,
  `hypotheses`, `bootstrap_logloss_diff`, `eb_priors`, `aggregator_last_year`, `deviations`; plus `reliability.csv`
  (20 bins per forecast) and `by_quarter.csv`.
* **macro_markets**: `test_window_start`, `test_markets`, `test_releases`, `hypotheses` (M-H1 encompassing regression,
  M-H2 DM test, M-H3 trading rule with cluster bootstrap), `trading_sensitivity` (thresholds 0, 2, 5 cents, by family),
  `diagnostics` (error scales, aggregator choice, quote coverage), `deviations`; plus `by_family.csv` and
  `reliability.csv`.
* **market_info**: `domains` (markets, series, base rate), `balanced_skill`, `skill_by_domain_horizon`; plus
  `info_flow.csv` and `info_flow_balanced.csv` (n, events, log losses, skill and interval, bits per market, Murphy
  terms, calibration slope, median spread).
* **synthetic**: mean regret by correlation and training size, best aggregator counts, S2 regret, S3 summaries; plus
  `s1_regret_by_cell.csv`, `s1_best_by_cell.csv`, `s2_regret.csv`, `s3_edge_realisation.csv`.

## ledger/forecasts.jsonl

Schema: `schemas/ledger-record.schema.json`. One JSON object per line, hash-chained. `ledger/ANCHORS.md` lists head
hashes with their anchoring time.

## Research briefs and the evidence ledger (local only)

`data/evidence_inbox/*.json`: schema `schemas/evidence-brief.schema.json` (`pmpe.evidence-brief/1`); required
`ticker`, `domain`, `p_estimate`, `ci_low`, `ci_high`, `rule_audit_passed` (must be `true`), `rule_notes`, `sources`
(`url`, `published_utc`, `summary`) and `created_utc`; optional `schema`, `brief_id`, `close_time`. Ingestion writes
`data/evidence/forecasts.jsonl`, the same ledger-record format as above with `author` `evidence-brief` and
`extra.kind` `evidence_brief` (the brief's hash and fields, the briefs combined, the aggregation). Orders, fills and
settlements go to `data/execution/execution.sqlite`; see [EXECUTION.md](EXECUTION.md). Nothing under `data/` is
committed.

## web/data/terminal_data.json {#terminal-data}

Top-level keys `generated_utc`, `model_version`, `recession`, `earnings`, `macro`, `info`, `synthetic` (each with the
tables above, `summary` and `manifest`), `ledger` (`records`, `verify`, `summary`), `venues` (study V tables and the ledger comparison), `news` (the
news example below) and `bayesnet` (the illustrative network and its variable-elimination trace). `terminal_data.js` holds the same object as `window.PMPE_DATA`.

## News items (`pmpe.news-items/1`) {#news-items}

Written by `python -m pmpe.news fetch`: `source` (`gdelt`, `rss`, or `file` for a bare JSON list of items), `query`,
`window`, `fetched` (URL, retrieval time, SHA-256, bytes, terms), `n_fetched` and `items`, each with `id` (the first
12 hex digits of the SHA-1 of URL and title), `title`, `url`, `publisher`, `published_utc` (for GDELT, when it first
saw the article), `source`, `query`, `raw_sha256`, and optionally a reader's score as `lr`, `llr` or `p_e_yes` with
`p_e_no`. `results/news/example.json`, the terminal's example, holds `event` (the ledger forecast), `source`,
`query`, `window`, `fetched`, `point_in_time` (kept and dropped counts), `dropped_examples`, `threshold`,
`already_priced_default`, `items` (id, title, url, publisher, published_utc, story) and `stories`.

## Platform files

* `project.json` (`pmpe.project/1`): entry points (CLI, Python, HTTP, browser), outputs and their schemas, studies,
  data sources and what is redistributed, pre-registration commit.
* `rts.yaml` and `results/rts_experiments.json`: read by the RTS quant terminal (one entry per pre-registered
  hypothesis plus the descriptive and synthetic studies, with metrics, period, out-of-sample flag, costs and verdict).
* `results/<study>/qros-run.json`: quant-research-os run manifests (`qros.run-manifest/1`) with scalar metrics, code
  commit and source hash, and input hashes (`qros ingest results/recession/qros-run.json`).

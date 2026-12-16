# Data

Raw data are **not** in the repository. They are rebuilt locally by the collectors into `data/` (ignored by Git);
every downloaded file is stored with a `.prov.json` record (URL, UTC retrieval time, HTTP status, bytes, SHA-256,
terms note), and `data/raw/FETCH_LOG.jsonl` lists every download. Each study's `manifest.json` records the SHA-256 of
every input it read. What the repository does contain: aggregated results, the recession panel built from public
sources (`results/recession/`), and the live ledger (each forecast with the single market quote it was compared with;
`results/venues/ledger_polymarket.csv` adds Polymarket's price for the same proposition where one matches, refreshed
by the daily ledger job), and one news example (`results/news/example.json`: titles, links, publishers and times of
the headlines before one ledger forecast, never article text).

## Sources

| Dataset | Source | Used for | How to get it | Redistributed here |
|---|---|---|---|---|
| Settled Kalshi markets and hourly/daily candles | Kalshi public API (`api.elections.kalshi.com/trade-api/v2`) | studies M and I, live ledger | `pmpe collect kalshi` (about 16,000 requests at 4/s; resumable per series) | aggregates only; ledger quotes |
| Polymarket US-macro events (CPI, core CPI, payrolls, unemployment, GDP, FOMC) and price history | Gamma API (`gamma-api.polymarket.com/events?series_id=`), data-api (`data-api.polymarket.com/v2/prices-history`, three-hour buckets); CLOB `/book` and `/midpoint` for the price check only | study V, ledger comparison | `pmpe collect polymarket --events --prices` (read-only, no key; about 800 requests at 4/s; resumable) and `--check-prices 30`; `pmpe live daily` refreshes the events and the new ledger windows every day (about 10-60 requests) | aggregates only; one price per matched ledger forecast |
| News headlines (title, link, publisher, time) | GDELT DOC 2.0 API (`api.gdeltproject.org/api/v2/doc/doc`, `mode=artlist`); any RSS 2.0 or Atom feed (agency press releases, publishers' feeds) | public-news evidence (`pmpe.news`), the terminal's news example | `python -m pmpe.news fetch gdelt --query ... --start ... --end ...` or `fetch rss --url ...` (no key; GDELT asks for at most one request every five seconds and answers HTTP 429 when asked faster) | titles, links and times for one example; never article text |
| NBER business-cycle dates | `data.nber.org/data/cycles/business_cycle_dates.json` | study R target | `pmpe collect macro` | derived quarterly target |
| SPF anxious index | Philadelphia Fed `anxious_index_chart.xlsx` | study R source | `pmpe collect macro` | derived panel |
| SPF release dates | Philadelphia Fed `spf-release-dates.txt` | study R information set | `pmpe collect macro` | no |
| 10y - 3m Treasury spread | NY Fed `allmonth.xls` (recession-model data) | study R source | `pmpe collect macro` | derived panel |
| Real-time Sahm rule | FRED `SAHMREALTIME` | study R source | `pmpe collect macro` | derived panel |
| Initial claims (NSA) | FRED `ICNSA` (DOL data) | study R source | fetched by the loader | derived panel |
| Cleveland Fed inflation nowcasts | `clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_{month,year}.json` | study M, live forecasts | `pmpe collect macro` | no |
| GDPNow | Atlanta Fed `GDPTrackingModelDataAndForecasts.xlsx` | study M, live forecasts | `pmpe collect macro` | no |
| Payrolls, unemployment rate | BLS public API v1 (`CES0000000001`, `LNS14000000`) | study M, live forecasts | fetched by the loader | no |
| Gasoline prices, DOL ETA 539 | EIA, DOL | registered, not used in the final studies | `pmpe collect macro` | no |
| I/B/E/S summary and actuals | WRDS (licensed): `ibes.statsumu_epsus`, `ibes.actu_epsus` for S&P 500 ever-members | study E | your own WRDS pull into a folder named by `PMPE_IBES_DIR` (queries below) | aggregates only |

WRDS queries used (run with your own credentials):

```sql
select ticker, statpers, fpi, fiscalp, numest, numup, numdown, medest, meanest, stdev, highest, lowest, fpedats, curcode, usfirm
from ibes.statsumu_epsus where measure = 'EPS' and fpi in ('1','2','6')
  and ticker in (select distinct ticker from wrdsapps.ibcrsphist
                 where permno in (select distinct permno from crsp.msp500list) and score <= 3);
select ticker, pends, pdicity, anndats, value, curr_act, usfirm from ibes.actu_epsus
where measure = 'EPS' and pdicity = 'QTR' and ticker in (...same list...);
```

Save them as `ibes_statsumu.parquet` and `ibes_actu.parquet`. Panel built for study E: 120,643 quarterly actuals,
115,262 matched with a consensus 2-45 days before the announcement, 1,230 screened out as split mismatches or errors,
114,032 kept.

## Known data traps (all handled in code)

* **Kalshi partitions.** Markets settled before `/historical/cutoff` (2026-09-27 when collected) exist only under
  `/historical/markets` and `/historical/markets/{t}/candlesticks`; later ones under the live endpoints.
* **Kalshi legacy markets** have no `strike_type` or `floor_strike`; the strike is in the ticker (`-T0.1`, `-TN0.4` for
  negative values, `-T256000`). A few event tickers carry suffixes (`KXCPICORE-25DECT`, `PROLLS-23DECB`).
* **Kalshi `expiration_value`** (the settled first print) comes in mixed formats: `0.4`, `3.5%`, `236,000`,
  occasionally a bucket label (`Above 0.2%`), which is treated as missing.
* **Float noise in strikes**: 4.099999 means 4.1; payroll strikes such as 215,999 jobs mean 216,000 or more. See
  `payout_threshold`.
* **Hourly candles skip hours**; quotes are taken from the last candle at or before the decision time within 72 hours
  (median age 7 hours at T-24h in study M), and only two-sided quotes (0 < bid < ask < 1) are used.
* **Cleveland Fed chart JSON** contains vertical-line category entries (e.g. "PCE Jul") that own no data slot; they must
  be dropped before pairing dates with values, or every later value shifts by a day.
* **SPF anxious index** rows are labelled by the quarter being forecast, not the survey quarter; the loader shifts them
  back one quarter.
* **SPF release dates** are unknown before 1990Q2; the 15th of each quarter's second month is used.
* **DOL `ar539.csv`** starts in 1986; claims therefore come from FRED's `ICNSA` (weekly from 1967).
* **BLS** reports `-` for months not collected (October 2025, government shutdown); those rows are skipped.
* **I/B/E/S unadjusted data**: actuals and estimates can sit on different share bases around splits; extreme
  surprises (above ten times the larger of the dispersion, 2 cents or 10% of the consensus) are screened out.
* **Polymarket price history moved.** The CLOB `/prices-history` endpoint answers HTTP 410 ("retired"); data-api
  `/v2/prices-history` replaces it (ranges of at most 15 days, start inclusive, end exclusive). For settled markets it
  keeps only three-hour and twelve-hour buckets; finer buckets exist for recent weeks.
* **Polymarket's final observation is lookahead.** Every price-history response ends with a point whose
  `resolution_seconds` is 0. For a settled market it carries the settlement price, stamped at the range's last bucket
  boundary: 781 of 812 such points in study V's windows were exactly 0 or 1. Only full buckets are used. The first
  study V run fell into this trap and is reported as invalid.
* **What a Polymarket history point is.** Checked on open markets (2026-12-12; `data/polymarket/price_check.json`):
  the newest full one-minute bucket equals the live bid-ask midpoint (27 of 27 books with spreads of 10 cents or less),
  and a full three-hour bucket stamped t equals the one-minute price at t, not at the end of its bucket (601 of 601).
* **Polymarket brackets are free text** (`≤-0.1%`, `0.6%+`, `<-150k`, `25k to 50k`, `1.0–1.5%`, `-1% - (-2%)`,
  `50+ bps decrease`). The rules clause "exactly between two brackets resolves to the higher range bracket" decides
  shared edges. Four early payroll events lack it and are dropped as ambiguous; 138 of 162 events partition the line.
* **Polymarket titles name the reference month without a year.** The year comes from the title or the end date,
  never the rules text: one 2024 payroll event's rules name 2025. Series also hold stray events (a 12-month CPI event in
  the one-month series, annual GDP events in the quarterly one), so the measure is read from the title and rules.
* **Polymarket settlement status.** Automatically resolved markets keep a `umaResolutionStatuses` history that stops
  at "proposed"; the single `umaResolutionStatus` field says "resolved".
* **Venues settle disrupted releases differently.** For the September 2025 jobs report (published 2025-11-20) and
  October and November 2025 CPI, Kalshi's and Polymarket's settlements differ on the same proposition (9 of 281 study V
  pairs).
* **Which Polymarket point a ledger forecast gets.** A window ending at the forecast time returns the bucket on the
  last three-hour boundary at or before it as the final observation, which is dropped. So the price used is the full
  bucket before that boundary (3.5 hours old for a 15:30 UTC forecast, 5.7 hours for 14:42 UTC) whenever the window is
  downloaded. The daily job downloads a forecast's window once the forecast is 6 hours old, when that bucket is
  certainly final; until then its row in `results/venues/ledger_polymarket.csv` is `pending`.
* **GDELT does not keep to the requested window.** Asked for English articles matching `"consumer price index"` up to
  the time of ledger forecast 67 (2026-12-09 15:30 UTC), it returned 57 articles, 28 of them first seen at or after that
  time, some reporting the November CPI result. `pmpe.news.point_in_time` keeps only items published strictly before
  the forecast time and drops undated ones; every news input goes through it after the download.
* **GDELT times and titles.** An article's time is `seendate`, when GDELT first saw it (GDELT updates every 15
  minutes), not the publisher's own time stamp. Titles are stored tokenized (`2 . 7 pct`, `6 %,`); they are kept as
  given, and the terminal closes the gaps only for display.
* **Syndicated copies.** One report appears on several sites under the same title (three copies of one Reserve Bank of
  India story in the example). Titles reduced to their content words join one story when their Jaccard similarity is
  at least 0.6, and the copies are discounted as correlated evidence. Different reports of one event stay separate
  stories; the correlation between stories covers that overlap.

## Rebuilding everything

```
pmpe collect macro                     # public macro files with provenance
pmpe collect kalshi                    # settled Kalshi markets + candles (resumable)
pmpe study recession                   # results/recession
PMPE_IBES_DIR=... pmpe study earnings  # results/earnings (needs your WRDS files)
pmpe study macro                       # results/macro_markets
pmpe collect polymarket --events --prices   # Polymarket macro events + price windows (resumable)
pmpe study venues                      # results/venues (study V) + the ledger comparison
pmpe study info                        # results/market_info
pmpe study synthetic --reps 50         # results/synthetic (long: hours on 4 workers)
python scripts/make_news_example.py   # results/news/example.json (GDELT; cached after the first download)
pmpe export web && pmpe export platform
python scripts/make_figures.py && python scripts/make_golden.py
```

The test windows were evaluated once (see `docs/PREREGISTRATION.md`); rerunning reproduces the numbers but is no
longer an out-of-sample test.

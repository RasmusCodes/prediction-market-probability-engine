# Data

Raw data are **not** in the repository. They are rebuilt locally by the collectors into `data/` (ignored by Git);
every downloaded file is stored with a `.prov.json` record (URL, UTC retrieval time, HTTP status, bytes, SHA-256,
terms note), and `data/raw/FETCH_LOG.jsonl` lists every download. Each study's `manifest.json` records the SHA-256 of
every input it read. What the repository does contain: aggregated results, the recession panel built from public
sources (`results/recession/`), and the live ledger (each forecast with the single market quote it was compared with).

## Sources

| Dataset | Source | Used for | How to get it | Redistributed here |
|---|---|---|---|---|
| Settled Kalshi markets and hourly/daily candles | Kalshi public API (`api.elections.kalshi.com/trade-api/v2`) | studies M and I, live ledger | `pmpe collect kalshi` (about 16,000 requests at 4/s; resumable per series) | aggregates only; ledger quotes |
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

## Rebuilding everything

```
pmpe collect macro                     # public macro files with provenance
pmpe collect kalshi                    # settled Kalshi markets + candles (resumable)
pmpe study recession                   # results/recession
PMPE_IBES_DIR=... pmpe study earnings  # results/earnings (needs your WRDS files)
pmpe study macro                       # results/macro_markets
pmpe study info                        # results/market_info
pmpe study synthetic --reps 50         # results/synthetic (long: hours on 4 workers)
pmpe export web && pmpe export platform
python scripts/make_figures.py && python scripts/make_golden.py
```

The test windows were evaluated once (see `docs/PREREGISTRATION.md`); rerunning reproduces the numbers but is no
longer an out-of-sample test.

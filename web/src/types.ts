// The results bundle (window.PMPE_DATA), written by scripts/export_web.py from the Python package's results. Fields
// are optional where the terminal copes with their absence; every panel says so when its data is missing.
import type { BayesNet } from "./engine";

export type Row = Record<string, unknown>;

export interface Manifest {
  experiment_id?: string; study?: string; created_utc?: string; preregistration?: string; model_version?: string;
  code?: { git_commit?: string; source_sha256?: string; git_dirty_src?: boolean };
  params?: { [key: string]: unknown; history?: number; label_lag_quarters?: number; hours_before_close?: number };
}

export interface Score {
  forecast: string; n?: number; events?: number; log_loss?: number; brier?: number; reliability?: number; resolution?: number;
  uncertainty?: number; cal_slope?: number; cal_intercept?: number; mean_p?: number; base_rate?: number;
}

export interface RelRow { bin: number; n: number; mean_p: number; freq: number; forecast: string }

/** A pre-registered hypothesis or test row; each study fills the fields its test reports. */
export interface Hyp {
  id?: string; claim?: string; kind?: string; a?: string; b?: string; units?: number;
  mean_diff?: number; dm_stat?: number; p_value?: number; one_sided?: boolean; p_holm?: number;
  p_one_sided?: number; p_two_sided?: number; clusters?: number; releases?: number;
  coef?: number[]; se_cluster?: number[]; t_model?: number;
  mean_diff_market_minus_model?: number;
  n?: number; mean?: number; se?: number; t?: number; mean_apparent_ev?: number; bootstrap?: { lo?: number; hi?: number };
  mean_diff_kalshi_minus_polymarket?: number; coef_const_kalshi_polymarket?: number[]; t_polymarket?: number; t_kalshi?: number;
}

export interface RecForecast {
  [key: string]: number | string;
  origin: string; target_q: string; y: number; prior: number; n_train_agg: number; train_events: number;
}

export interface Recession {
  forecasts?: RecForecast[]; scores?: Score[]; tests?: Hyp[]; manifest?: Manifest;
  summary?: {
    question?: string; oos_window?: string[]; n_oos?: number; oos_events?: number; hypotheses?: Hyp[];
    last_origin_dab?: { llr_corr?: number[][]; effective_sources?: number };
  };
}

export interface EbPrior { year: number; a: number; b: number; mean?: number; strength?: number; firms?: number }

export interface Earnings {
  scores?: Score[]; tests?: Hyp[]; reliability?: RelRow[]; by_quarter?: Row[]; manifest?: Manifest;
  summary?: {
    question?: string; test_window?: string[]; n_test?: number; test_quarters?: number; test_beat_rate?: number;
    beat_rate_by_year?: Record<string, number>; hypotheses?: Hyp[]; eb_priors?: EbPrior[];
    aggregator_last_year?: { effective_sources?: number };
  };
}

export interface MacroFamily {
  family: string; markets?: number; releases?: number; ll_market: number; ll_model: number; brier_market?: number; brier_model?: number;
}

export interface TradeSensitivity {
  n?: number; clusters?: number; mean: number; se?: number; t?: number; p_one_sided?: number; mean_apparent_ev: number;
}

export interface Macro {
  scores?: Score[]; by_family?: MacroFamily[]; reliability?: RelRow[]; manifest?: Manifest;
  summary?: {
    question?: string; test_window_start?: string; test_markets?: number; test_releases?: number; hypotheses?: Hyp[];
    trading_sensitivity?: Record<string, TradeSensitivity>;
  };
}

export interface InfoRow { [key: string]: unknown; domain: string; horizon: string; skill: number }

export interface Info {
  table?: InfoRow[]; balanced?: InfoRow[]; manifest?: Manifest;
  summary?: {
    domains?: Record<string, { markets?: number; series?: number; base_rate?: number }>;
    skill_by_domain_horizon?: Record<string, Record<string, number>>;
    note?: string;
  };
}

export interface S1Row { [key: string]: unknown; k: number; rho: number; n_train: number }
export interface S3Row {
  [key: string]: unknown;
  sigma_market?: number; sigma_model: number; rho?: number; model: string; trades?: number;
  apparent_ev: number; realised_ev: number; share_positive?: number;
}

export interface Synthetic {
  s1?: S1Row[]; s2?: Row[]; s3?: S3Row[]; manifest?: Manifest;
  summary?: {
    s1_best_counts?: Record<string, number>;
    s1_mean_regret_by_rho?: Record<string, Record<string, number>>;
    s2_regret?: Record<string, { raw?: number; pooled?: number; empirical_bayes?: number }>;
    s3?: S3Row[];
  };
}

export interface LedgerComparison {
  best_ev?: number; best_side?: string | null; difference?: number; verdict?: string; warnings?: string[];
}

export interface LedgerRecord {
  seq: number; type: string; ts: string; hash: string; prev_hash: string; event_id: string; schema?: string;
  p: number; question?: string; close_time: string; aggregator?: string; model_version?: string; code_commit?: string;
  market?: { bid: number; ask: number; mid?: number | null; volume_24h?: number; open_interest?: number };
  settlement?: { venue?: string; strike: number; decimals: number; payout_if_unrounded_at_least: number; rule?: string };
  sources?: { name?: string; mean: number; sd: number }[];
  extra?: { comparison?: LedgerComparison | null; hours_to_close?: number; note?: string };
  outcome?: number;
}

export interface Ledger {
  records?: LedgerRecord[];
  verify?: { ok?: boolean; records?: number; head?: string; problems?: unknown[] };
  summary?: { resolved_scored?: number } | null;
}

export interface VenueFamily {
  [key: string]: unknown;
  family: string; pairs?: number; releases?: number; mean_abs_gap: number; corr?: number;
  ll_kalshi: number; ll_polymarket: number; brier_kalshi?: number; brier_polymarket?: number;
}

/** One ledger forecast's Polymarket comparison (results/venues/ledger_polymarket.csv). */
export interface VenueRow {
  [key: string]: unknown;
  seq: number; match?: string | null; reason?: string | null; pm_title?: string | null; union?: string | null;
  poly_status?: string | null; p_poly?: number | null; poly_age_h?: number | null;
}

export interface Venues {
  scores?: Score[]; by_family?: VenueFamily[]; manifest?: Manifest; ledger?: VenueRow[];
  summary?: {
    question?: string; pairs?: number; releases?: number; period_first?: string; period_last?: string; hypotheses?: Hyp[];
    settlement?: { polymarket_status?: { resolved?: number; fractional?: number }; resolved_but_different_from_kalshi?: number };
    sensitivity?: { same_settlement_only?: Hyp[] };
  };
}

export interface NewsHeadline { [key: string]: unknown; title?: string; url?: string; publisher?: string; published_utc?: string; id?: string; story: number }

export interface News {
  event?: {
    ticker?: string; question?: string; close_time?: string; as_of?: string; seq?: number; model_p?: number; market_mid?: number;
    bid?: number; ask?: number; outcome?: number; settlement?: string;
  };
  source?: string; query?: string; window?: string[];
  fetched?: { url?: string; retrieved_utc?: string; sha256?: string; bytes?: number; terms?: string };
  point_in_time?: { as_of?: string; kept?: number; dropped_published_at_or_after?: number; dropped_undated?: number; n_fetched?: number };
  dropped_examples?: Omit<NewsHeadline, "story">[];
  threshold?: number; already_priced_default?: number;
  items: NewsHeadline[];
}

export interface TraceStep { eliminate?: string; multiplied?: string[]; product_size?: number; new_factor?: { label?: string; values?: unknown } }

export interface BayesNetBundle {
  network?: BayesNet; label?: string;
  example_trace?: { query?: string; evidence?: Record<string, string>; steps?: TraceStep[]; p_evidence?: number; result?: number[] };
}

export interface Bundle {
  generated_utc?: string; model_version?: string;
  recession?: Recession; earnings?: Earnings; macro?: Macro; info?: Info; synthetic?: Synthetic;
  ledger?: Ledger; venues?: Venues; news?: News; bayesnet?: BayesNetBundle;
}

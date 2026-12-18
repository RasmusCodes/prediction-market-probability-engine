// Everything the panels read, derived once from the results bundle, the live ledger and the live Polymarket comparison.
import React from "react";
import type { Pmpe } from "./engine";
import { fx, get, isNum, pct, sgn, uniq, utc } from "./format";
import type { LiveLedger, LiveVenues } from "./live";
import type {
  Bundle, EbPrior, Earnings, Hyp, Info, Ledger, LedgerRecord, Macro, Recession, Score, Synthetic, VenueRow, Venues, BayesNetBundle,
} from "./types";

export const REPO = "https://github.com/RasmusCodes/prediction-market-probability-engine";
export const TUTORIAL = REPO + "/tree/main/docs/tutorial";

export interface Chain { ok: number; bad: number[]; n: number; head: string; headMatches: boolean; live: boolean; verified: boolean }

export interface Model {
  P: Pmpe; D: Bundle; base: string; LIVE: LiveLedger; VLIVE: LiveVenues;
  R: Recession; E: Earnings; M: Macro; I: Info; SY: Synthetic; BN: BayesNetBundle; V: Venues; L: Ledger;
  RS: NonNullable<Recession["summary"]>; ES: NonNullable<Earnings["summary"]>; MS: NonNullable<Macro["summary"]>;
  IS: NonNullable<Info["summary"]>; SS: NonNullable<Synthetic["summary"]>; VS: NonNullable<Venues["summary"]>;
  LREC: LedgerRecord[]; FC: LedgerRecord[]; RESOLVED: Map<string, LedgerRecord>; VOID: Set<string>;
  RH: Hyp[]; EH: Hyp[]; MH: Record<string, Hyp>; VH: Record<string, Hyp>;
  VLIVE_OK: boolean; VLED: Map<number, VenueRow>; VWHERE: string; VSRC: string;
  CHAIN: Chain; ebLast: EbPrior | undefined;
}

export function buildModel(P: Pmpe, D: Bundle, LIVE: LiveLedger, VLIVE: LiveVenues, base: string): Model {
  const R = D.recession || {}, E = D.earnings || {}, M = D.macro || {}, I = D.info || {}, SY = D.synthetic || {}, BN = D.bayesnet || {};
  const L: Ledger = LIVE && LIVE.ok ? Object.assign({}, D.ledger, { records: LIVE.records, summary: null }) : (D.ledger || {});
  const RS = R.summary || {}, ES = E.summary || {}, MS = M.summary || {}, IS = I.summary || {}, SS = SY.summary || {};
  const LREC = (L.records || []).slice().sort((a, b) => a.seq - b.seq);
  const FC = LREC.filter((r) => r.type === "forecast");
  const RESOLVED = new Map(LREC.filter((r) => r.type === "resolution").map((r): [string, LedgerRecord] => [r.event_id, r]));
  const VOID = new Set(LREC.filter((r) => r.type === "void").map((r) => r.event_id));
  const RH = RS.hypotheses || (R.tests || []).filter((t) => t.kind === "preregistered");
  const EH = ES.hypotheses || (E.tests || []).filter((t) => t.kind === "preregistered");
  const MH: Record<string, Hyp> = {};
  (MS.hypotheses || []).forEach((h) => { MH[h.id as string] = h; });
  const V = D.venues || {}, VS = V.summary || {}, VH: Record<string, Hyp> = {};
  (VS.hypotheses || []).forEach((h) => { VH[h.id as string] = h; });
  const VLIVE_OK = !!(VLIVE && VLIVE.ok);
  const VLED = new Map(((VLIVE_OK ? VLIVE.rows : V.ledger) || []).map((r): [number, VenueRow] => [Number(r.seq), r]));
  const VWHERE = VLIVE_OK ? "live comparison" : "comparison bundled with this page";
  const VSRC = VLIVE_OK ? `${VWHERE}, fetched ${utc(VLIVE.fetched)}` : `${VWHERE}${VLIVE && VLIVE.error ? ` (live copy not used: ${VLIVE.error})` : ""}`;
  const CHAIN = ((): Chain => {
    const GEN = "0".repeat(64);
    let prev = GEN, ok = 0;
    const bad: number[] = [];
    LREC.forEach((r, i) => { if (r.prev_hash === prev && r.seq === i) ok++; else bad.push(r.seq); prev = r.hash; });
    const live = !!(LIVE && LIVE.ok), headMatches = !!(L.verify && L.verify.head === prev);
    const verified = bad.length === 0 && (live || (!!L.verify && L.verify.ok === true && headMatches));
    return { ok, bad, n: LREC.length, head: prev, headMatches, live, verified };
  })();
  const ebLast = (ES.eb_priors || []).slice(-1)[0];
  return {
    P, D, base, LIVE, VLIVE, R, E, M, I, SY, BN, V, L, RS, ES, MS, IS, SS, VS, LREC, FC, RESOLVED, VOID, RH, EH, MH, VH,
    VLIVE_OK, VLED, VWHERE, VSRC, CHAIN, ebLast,
  };
}

export const ModelCtx = React.createContext<Model>(null as unknown as Model);
export const useModel = (): Model => React.useContext(ModelCtx);

// ------------------------------------------------------------------ ledger helpers
export const hyp = (arr: Hyp[] | undefined, i: number): Hyp => (Array.isArray(arr) && arr[i]) || {};
export const scoreOf = (list: Score[] | undefined, f: string): Partial<Score> => (list || []).find((r) => r.forecast === f) || {};
export const sigH = (h: Hyp): boolean => isNum(h.p_holm) && h.p_holm < 0.05;

export interface LedgerScore { n: number; days: number; nM: number; brier: number | null; ll: number | null; bMarket: number | null; bModelM: number | null }
/** Resolved, non-void forecasts recorded before their event closed. */
export function ledgerScore(m: Model): LedgerScore {
  const { P, FC, RESOLVED, VOID } = m;
  const rows = FC.filter((r) => RESOLVED.has(r.event_id) && !VOID.has(r.event_id) && Date.parse(r.ts) < Date.parse(r.close_time));
  const y = rows.map((r) => (((RESOLVED.get(r.event_id) as LedgerRecord).outcome as number) >= 0.5 ? 1 : 0)), p = rows.map((r) => r.p);
  const withM = rows.map((r, i): [unknown, number, number] => [get(r, "market.mid", null), y[i], p[i]]).filter((x) => isNum(x[0])) as [number, number, number][];
  return {
    n: rows.length, days: uniq(rows.map((r) => String(r.close_time).slice(0, 10))).length, nM: withM.length,
    brier: rows.length ? P.brier(p, y) : null, ll: rows.length ? P.logLoss(p, y) : null,
    bMarket: withM.length ? P.brier(withM.map((x) => x[0]), withM.map((x) => x[1])) : null,
    bModelM: withM.length ? P.brier(withM.map((x) => x[2]), withM.map((x) => x[1])) : null,
  };
}

export interface Status { key: "void" | "resolved" | "closed" | "open"; label: string; outcome?: number }
export function status(m: Model, r: LedgerRecord): Status {
  if (m.VOID.has(r.event_id)) return { key: "void", label: "void" };
  const res = m.RESOLVED.get(r.event_id);
  if (res) return { key: "resolved", label: "resolved", outcome: res.outcome };
  return Date.parse(r.close_time) <= Date.now() ? { key: "closed", label: "closed, awaiting result" } : { key: "open", label: "open" };
}

// ------------------------------------------------------------------ names
const NAMES: Record<string, string> = {
  src_anxious: "SPF anxious index", src_spread: "Term spread", src_sahm: "Sahm rule", src_claims: "Initial claims",
  prior: "Training-window prior", base_rate: "Base rate", best_single: "Best single source", linear_pool: "Linear pool (average)",
  median: "Median", log_pool: "Log pool", extremized: "Extremized log pool", naive_bayes: "Naive Bayes",
  dependence_adjusted_bayes: "Dependence-adjusted Bayes", stacking: "Stacking", bma: "Bayesian model averaging", optimal_linear: "Optimal linear pool",
  p_firm_eb: "Firm history, empirical Bayes", p_firm_raw: "Firm history, raw rate", p_revisions: "Analyst revisions", p_dispersion: "Forecast dispersion",
  p_season: "Seasonal rate", prior_rolling: "Rolling base rate", prior_expanding: "Expanding base rate",
  p_market: "Market price", p_model: "Model", src_model: "Nowcast source", src_base: "Base-rate source",
};
export const nm = (k: unknown): string => NAMES[k as string] || String(k).replace(/_/g, " ");
export const MFAM: Record<string, string> = {
  core_mom: "Core CPI m/m", core_yoy: "Core CPI y/y", cpi_mom: "CPI m/m", cpi_yoy: "CPI y/y", gdp: "GDP", payrolls: "Payrolls",
  u3: "Unemployment (U-3)", fed: "FOMC decision", all: "All families",
};
const FAMILY: Record<string, [string, string]> = {
  KXPAYROLLS: ["Nonfarm payrolls", "Payroll change, thousands (strike)"], KXU3: ["Unemployment rate (U-3)", "Unemployment rate, % (strike)"],
  KXCPI: ["CPI m/m", "CPI m/m, % (strike)"], KXCPICORE: ["Core CPI m/m", "Core CPI m/m, % (strike)"], KXGDP: ["GDP", "GDP growth, % (strike)"],
};
export const famOf = (r: LedgerRecord): string => String(r.event_id || "").replace(/-T-?[\d.]+$/, "");
export const famInfo = (f: string): [string, string] => FAMILY[String(f).split("-")[0]] || [f, "strike"];

// ------------------------------------------------------------------ recession study columns
export const REC_SRC: [string, string][] = [["src_anxious", "SPF anxious index"], ["src_spread", "Term spread"], ["src_sahm", "Sahm rule"], ["src_claims", "Initial claims"]];
export const REC_AGG: [string, string][] = [["linear_pool", "Linear pool"], ["naive_bayes", "Naive Bayes"], ["dependence_adjusted_bayes", "Dependence-adjusted Bayes"], ["stacking", "Stacking"]];
export const REC_ALL = ["base_rate", "best_single", "linear_pool", "median", "log_pool", "extremized", "naive_bayes", "dependence_adjusted_bayes", "stacking", "bma", "optimal_linear"];
export const REC_RAW: Record<string, [string, (v: unknown) => string]> = {
  anxious: ["SPF probability of a real-GDP decline in t+1", (v) => pct(v, 1)],
  spread: ["10y minus 3m Treasury spread, average of quarter t−3", (v) => sgn(v, 2) + " pp"],
  sahm: ["Real-time Sahm rule, first month of t", (v) => fx(v, 2) + " pp"],
  claims: ["Initial claims, 4-week average, log change y/y", (v) => sgn(v, 3)],
};

export type BadgeKey ="historical" | "descriptive" | "synthetic" | "live" | "illustrative" | "computed" | "reference";
export const BADGES: Record<BadgeKey, [string, string]> = {
  historical: ["historical one-time test", "Pre-registered test, run once on held-out history"],
  descriptive: ["descriptive", "Measured on real markets; no hypothesis test"],
  synthetic: ["synthetic", "Simulation with a known true probability"],
  live: ["live", "Forecasts recorded in the hash-chained ledger before the outcome"],
  illustrative: ["illustrative", "Teaching parameters; computed live in your browser"],
  computed: ["computed in browser", "Computed live with pmpe.js"],
  reference: ["reference", "Definitions and conventions"],
};

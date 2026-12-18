// 9. Experiments: every study side by side, and every result table with CSV and JSON downloads that carry their
// provenance.
import React from "react";
import { Dataset, doDownload } from "../download";
import { fmtP, fx, get, int, isNum, sc, sgn, shortHash, utc } from "../format";
import { BadgeKey, Model, hyp, ledgerScore, nm, sigH, useModel } from "../model";
import type { Hyp, Manifest, Row } from "../types";
import { Badge, Col, DlButtons, Head, Seg, SortTable } from "../ui";

interface CmpRow {
  study: string; type: string; question: string | undefined; sample: string; window: string; metric: string; result: string; verdict: string;
  experiment_id: unknown; created: unknown;
}
const TYPE_BADGE: Record<string, BadgeKey> = { "historical one-time test": "historical", descriptive: "descriptive", synthetic: "synthetic", live: "live" };
const CMP_COLS: Col<CmpRow>[] = [
  { key: "study", label: "Study", txt: true, fmt: (x, r) => <><b>{x}</b><span className="pe-block"><Badge k={TYPE_BADGE[r.type] || "reference"} /></span></> },
  { key: "question", label: "Question", txt: true, wrap: "wrap-m" }, { key: "sample", label: "Sample", txt: true, wrap: "wrap-s" }, { key: "window", label: "Test window", txt: true, wrap: "wrap-s" },
  { key: "metric", label: "Primary metric", txt: true, wrap: "wrap-m" }, { key: "result", label: "Result", txt: true, wrap: "wrap-m" }, { key: "verdict", label: "Verdict", txt: true, wrap: "wrap-m" },
  { key: "experiment_id", label: "Experiment id · created", txt: true, fmt: (x, r) => <><span className="mono">{x ? String(x) : "–"}</span><small className="pe-muted pe-block">{r.created ? utc(r.created) : ""}</small></> }];

function comparisonRows(m: Model): CmpRow[] {
  const { R, E, M, V, I, SY, RS, ES, MS, IS, SS, VS, VH, MH, RH, EH, FC, RESOLVED, CHAIN } = m;
  const LS0 = ledgerScore(m);
  const v = (h: Hyp): string => (isNum(h.p_holm) ? (h.p_holm < 0.05 && (h.mean_diff as number) < 0 ? "supported" : "not supported") : "–");
  const rh = [0, 1].map((i) => hyp(RH, i)), eh = [0, 1, 2, 3].map((i) => hyp(EH, i));
  const h1 = MH["M-H1"] || {}, h2 = MH["M-H2"] || {}, h3 = MH["M-H3"] || {}, bs = h3.bootstrap || {};
  const sk = (I.table || []).map((r) => r.skill).filter(isNum);
  const bc = Object.entries(SS.s1_best_counts || {}).sort((a, b) => b[1] - a[1]);
  const s2r = SS.s2_regret || {}, ns = Object.keys(s2r).map(Number).sort((a, b) => a - b), s2a = s2r[String(ns[0])] || {};
  const s3 = SS.s3 || [], sHi = Math.max(...s3.map((r) => r.sigma_model)), g = (mm: string) => s3.find((r) => r.sigma_model === sHi && r.model === mm) || ({} as Record<string, unknown>);
  const man = (mf: Manifest | undefined, k: "experiment_id" | "created_utc"): unknown => (mf ? mf[k] : "");
  const rows: CmpRow[] = [
    {
      study: "R", type: "historical one-time test", question: RS.question, sample: `${RS.n_oos} quarters, ${RS.oos_events} recession quarters`, window: (RS.oos_window || []).join(" to "),
      metric: "Out-of-sample log loss; one-sided Diebold-Mariano tests, Holm-adjusted",
      result: `R-H1 DAB − naive Bayes ${sgn(rh[0].mean_diff, 3)} (Holm p ${fmtP(rh[0].p_holm)}); R-H2 DAB − linear pool ${sgn(rh[1].mean_diff, 3)} (Holm p ${fmtP(rh[1].p_holm)})`,
      verdict: `R-H1 ${v(rh[0])}; R-H2 ${v(rh[1])}`, experiment_id: man(R.manifest, "experiment_id"), created: man(R.manifest, "created_utc"),
    },
    {
      study: "E", type: "historical one-time test", question: ES.question, sample: `${ES.n_test} forecasts, ${ES.test_quarters} quarters`, window: (ES.test_window || []).join(" to "),
      metric: "Out-of-sample log loss; one-sided DM tests clustered by quarter, Holm-adjusted",
      result: eh.map((h, i) => `E-H${i + 1} ${sgn(h.mean_diff, 4)} (Holm p ${fmtP(h.p_holm)})`).join("; "),
      verdict: eh.map((h, i) => `E-H${i + 1} ${v(h)}`).join("; "), experiment_id: man(E.manifest, "experiment_id"), created: man(E.manifest, "created_utc"),
    },
    {
      study: "M", type: "historical one-time test", question: MS.question, sample: `${MS.test_markets} markets, ${MS.test_releases} releases`, window: MS.test_window_start ? `from ${MS.test_window_start}` : "",
      metric: "Encompassing regression; DM on log loss; P&L of the 2¢ rule after fees",
      result: `M-H1 t = ${fx(h1.t_model, 2)} (Holm p ${fmtP(h1.p_holm)}); M-H2 market − model ${sgn(h2.mean_diff_market_minus_model, 3)} (Holm p ${fmtP(h2.p_holm)}); M-H3 ${sc(h3.mean, 2)} per contract (CI ${sc(bs.lo)} to ${sc(bs.hi)})`,
      verdict: `M-H1 ${sigH(h1) ? "supported" : "not supported"}; M-H2 ${sigH(h2) ? ((h2.mean_diff_market_minus_model as number) < 0 ? "market better" : "model better") : "not supported"}; M-H3 ${sigH(h3) ? "supported" : "not supported"}`,
      experiment_id: man(M.manifest, "experiment_id"), created: man(M.manifest, "created_utc"),
    },
  ];
  if (VS.hypotheses) {
    const v1 = VH["V-H1"] || {}, v2 = VH["V-H2"] || {}, v3 = VH["V-H3"] || {}, d1 = v1.mean_diff_kalshi_minus_polymarket as number;
    const nd = get<number>(VS, "settlement.resolved_but_different_from_kalshi", NaN), ss: Hyp = (get<Hyp[]>(VS, "sensitivity.same_settlement_only", []) || []).find((x) => x.id === "V-H3") || {};
    rows.push({
      study: "V", type: "historical one-time test", question: VS.question, sample: `${int(VS.pairs)} pairs, ${int(VS.releases)} release dates`, window: `${VS.period_first || ""} to ${VS.period_last || ""}`,
      metric: "Log loss against Kalshi's result; DM test on release-date averages (two-sided); encompassing regression clustered by release date; Holm-adjusted",
      result: `V-H1 Kalshi − Polymarket ${sgn(d1, 3)} (Holm p ${fmtP(v1.p_holm)}); V-H2 Polymarket weight t = ${fx(v2.t_polymarket, 2)} (Holm p ${fmtP(v2.p_holm)}); V-H3 Kalshi weight t = ${fx(v3.t_kalshi, 2)} (Holm p ${fmtP(v3.p_holm)})`,
      verdict: `V-H1 ${sigH(v1) ? (d1 < 0 ? "supported: Kalshi better" : "supported: Polymarket better") : "not supported"}; V-H2 ${sigH(v2) ? "supported" : "not supported"}; V-H3 ${sigH(v3) ? `supported, but only through the ${int(nd)} pairs the venues settled differently (t = ${fx(ss.t_kalshi, 2)} without them)` : "not supported"}`,
      experiment_id: man(V.manifest, "experiment_id"), created: man(V.manifest, "created_utc"),
    });
  }
  rows.push(
    {
      study: "I", type: "descriptive", question: "Log-loss skill of Kalshi prices over a base rate, by domain and horizon", sample: `${Object.values(IS.domains || {}).reduce((s, d) => s + (d.markets || 0), 0)} markets in ${Object.keys(IS.domains || {}).length} domains`, window: IS.note || "",
      metric: "Log-loss skill = 1 − LL(market) / LL(base rate)", result: sk.length ? `skill ${fx(Math.min(...sk), 2)} to ${fx(Math.max(...sk), 2)} across ${sk.length} domain-horizon cells` : "", verdict: "descriptive; no test", experiment_id: man(I.manifest, "experiment_id"), created: man(I.manifest, "created_utc"),
    },
    {
      study: "S1", type: "synthetic", question: "Which aggregator wins as source correlation, count and training size vary?", sample: `${(SY.s1 || []).length} settings`, window: "simulation",
      metric: "Log-loss regret against the true probability", result: bc.map(([k, n]) => `${nm(k)} best in ${n}`).join("; "), verdict: "dependence adjustment matters once sources correlate", experiment_id: man(SY.manifest, "experiment_id"), created: man(SY.manifest, "created_utc"),
    },
    {
      study: "S2", type: "synthetic", question: "Raw, pooled or empirical-Bayes base rates for short histories?", sample: `${(SY.s2 || []).length} settings`, window: "simulation",
      metric: "Log-loss regret", result: `n = ${ns[0]}: raw ${fx(s2a.raw)}, pooled ${fx(s2a.pooled)}, EB ${fx(s2a.empirical_bayes)}`, verdict: "empirical Bayes lowest at short histories", experiment_id: man(SY.manifest, "experiment_id"), created: man(SY.manifest, "created_utc"),
    },
    {
      study: "S3", type: "synthetic", question: "How much apparent EV survives model noise?", sample: `${s3.length ? (SY.s3 || []).length : 0} settings`, window: "simulation",
      metric: "Apparent vs realized EV per contract", result: `σ = ${sHi}: raw ${sc(g("raw").apparent_ev)} apparent, ${sc(g("raw").realised_ev)} realized; shrunk ${sc(g("shrunk").apparent_ev)} apparent`, verdict: "apparent edges overstate realized ones", experiment_id: man(SY.manifest, "experiment_id"), created: man(SY.manifest, "created_utc"),
    },
    {
      study: "Ledger", type: "live", question: "Forecasts recorded before the outcome", sample: `${FC.length} forecasts, ${RESOLVED.size} resolved`, window: FC.length ? `${utc(FC[0].ts)} to ${utc(FC[FC.length - 1].ts)}` : "",
      metric: "Brier and log loss once resolved", result: (LS0.n ? `model Brier ${fx(LS0.brier, 4)} on ${LS0.n} resolved${LS0.nM ? `; on the ${LS0.nM} with quotes, market ${fx(LS0.bMarket, 4)} vs model ${fx(LS0.bModelM, 4)}` : ""}; ` : "") + (CHAIN.verified ? `chain verified, ${CHAIN.n} records (${CHAIN.live ? "live" : "snapshot"})` : "chain check failed"),
      verdict: LS0.n ? `running record: ${LS0.days} release ${LS0.days === 1 ? "day" : "days"} so far, no test` : "awaiting resolutions", experiment_id: "head " + shortHash(CHAIN.head), created: FC.length ? FC[0].ts : "",
    },
  );
  return rows;
}

type DsDef = [string, string, (m: Model) => unknown[] | undefined, string];
const DATASETS: DsDef[] = [["scoresR", "R scores", (m) => m.R.scores, "pmpe_R_scores"], ["testsR", "R tests", (m) => m.R.tests, "pmpe_R_tests"], ["forecastsR", "R forecasts", (m) => m.R.forecasts, "pmpe_R_forecasts"],
  ["scoresE", "E scores", (m) => m.E.scores, "pmpe_E_scores"], ["testsE", "E tests", (m) => m.E.tests, "pmpe_E_tests"], ["quarterE", "E by quarter", (m) => m.E.by_quarter, "pmpe_E_by_quarter"],
  ["scoresM", "M scores", (m) => m.M.scores, "pmpe_M_scores"], ["familyM", "M by family", (m) => m.M.by_family, "pmpe_M_by_family"],
  ["scoresV", "V scores", (m) => m.V.scores, "pmpe_V_scores"], ["familyV", "V by family", (m) => m.V.by_family, "pmpe_V_by_family"],
  ["infoI", "I table", (m) => m.I.table, "pmpe_I_table"], ["balancedI", "I balanced", (m) => m.I.balanced, "pmpe_I_balanced"],
  ["s1", "S1", (m) => m.SY.s1, "pmpe_S1"], ["s2", "S2", (m) => m.SY.s2, "pmpe_S2"], ["s3", "S3", (m) => m.SY.s3, "pmpe_S3"], ["ledger", "Ledger records", (m) => m.LREC, "pmpe_ledger_records"]];

export function Experiments() {
  const m = useModel();
  const [ex, setEx] = React.useState("scoresR");
  const comp = React.useMemo(() => comparisonRows(m), [m]);
  const DL = React.useMemo(() => {
    const out: Record<string, Dataset> = { comparison: { name: "pmpe_study_comparison", rows: () => comp }, bundle: { name: "pmpe_results_bundle", rows: () => m.D } };
    DATASETS.forEach(([id, , fn, name]) => { out[id] = { name, rows: () => fn(m) || [] }; });
    return out;
  }, [m, comp]);
  const dl = (id: string, fmt: string): void => doDownload(m, id, fmt, DL[id]);
  const ds = DATASETS.find((d) => d[0] === ex) || DATASETS[0];
  const rows = (ds[2](m) || []) as Row[];
  const view: Row[] = ds[0] === "ledger" ? rows.map((r) => ({
    seq: r.seq, type: r.type, ts: r.ts, event_id: r.event_id, p: r.p, bid: get(r, "market.bid", null), ask: get(r, "market.ask", null), mid: get(r, "market.mid", null),
    best_side: get(r, "extra.comparison.best_side", null), best_ev: get(r, "extra.comparison.best_ev", null), close_time: r.close_time, hash: r.hash,
  })) : rows;
  const keys: string[] = [];
  view.forEach((r) => Object.keys(r).forEach((k) => { if (!keys.includes(k)) keys.push(k); }));
  const cols = keys.map((k): Col<Row> => ({ key: k, label: k, txt: typeof (view[0] || {})[k] === "string", mono: k === "hash", fmt: k === "hash" ? (x) => shortHash(x) : null }));
  return (
    <>
      <section className="pe-card">
        <Head title="Comparison across studies" badges={["historical", "descriptive", "synthetic", "live"]} extra={<DlButtons id="comparison" onDl={(f) => dl("comparison", f)} />} />
        <div id="pe-cmp-table"><SortTable id="cmp" rows={comp} cols={CMP_COLS} /></div>
        <p className="pe-note">“Supported” means the pre-registered test (one-sided; two-sided for V-H1) rejects at 5% after Holm adjustment within the study's family. DAB = dependence-adjusted Bayes.</p>
      </section>
      <section className="pe-card">
        <Head title="Result tables" badges={["historical", "synthetic", "live"]} extra={<span className="pe-dl"><button type="button" className="pe-btn pe-btn--sm" data-dl="bundle|json" onClick={() => dl("bundle", "json")}>Whole bundle (JSON)</button></span>} />
        <div className="pe-toolbar pe-toolbar--wrap"><Seg name="ds" items={DATASETS.map(([id, label]): [string, string] => [id, label])} cur={ex} onPick={setEx} /></div>
        <div className="pe-toolbar"><span className="pe-note" id="pe-ds-info">{`${rows.length} rows × ${keys.length} columns${ds[0] === "ledger" ? " shown (downloads include every field)" : ""}.`}</span><span id="pe-ds-dl"><DlButtons id={ds[0]} onDl={(f) => dl(ds[0], f)} /></span></div>
        <div id="pe-ds-table" className="pe-ds"><SortTable key={ds[0]} id={"ds-" + ds[0]} rows={view} cols={cols} /></div>
      </section>
    </>
  );
}

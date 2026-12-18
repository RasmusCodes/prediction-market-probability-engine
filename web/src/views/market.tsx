// 6. Market vs model: the calculator (EV after fees, the no-trade band and risk-limited sizing), study M, study V
// (Kalshi vs Polymarket) and S3 (apparent vs realized edge).
import React from "react";
import { Spec, narrow, relRows, relSpec, rgba, theme } from "../charts";
import type { Limits, MarketComparison } from "../engine";
import { cents, clamp, cls, fmtP, fx, get, int, isNum, num, pct, pp, sc, sgn, str, uniq, usd, utc } from "../format";
import { MFAM, Model, sigH, useModel } from "../model";
import type { Hyp, LedgerComparison, LedgerRecord, MacroFamily, S3Row, VenueFamily } from "../types";
import { Chart, Col, Head, Kpi, SortTable, useActions } from "../ui";

export type MkKey = "q" | "sd" | "bid" | "ask" | "depthYes" | "depthNo" | "fee" | "bankroll" | "kelly" | "maxFrac" | "minEdge" | "maxLoss" | "share";
export type Mk = Record<MkKey, number | string> & { from: string | null; edited: boolean };
export const MK_DEFAULT: Mk = { q: 0.6, sd: 0.25, bid: 52, ask: 55, depthYes: "", depthNo: "", fee: 0.07, bankroll: 1000, kelly: 0.25, maxFrac: 0.05, minEdge: 1, maxLoss: "", share: 1, from: null, edited: false };
/** The calculator's inputs for a ledger record (its model p and recorded quote), or the illustrative defaults. */
export function mkFor(rec: LedgerRecord | null): Mk {
  const m = (rec && rec.market) || ({} as Partial<NonNullable<LedgerRecord["market"]>>);
  return Object.assign({}, MK_DEFAULT, rec ? { q: rec.p, bid: Math.round((m.bid as number) * 10000) / 100, ask: Math.round((m.ask as number) * 10000) / 100, from: rec.event_id } : {});
}

const MK_FIELDS: [MkKey, string, number, number, number | ""][] = [["q", "Model P(YES)", 0.0001, 0.0001, 0.9999], ["sd", "Model uncertainty, logit sd", 0.05, 0, 3], ["bid", "YES bid (¢)", 1, 0, 100], ["ask", "YES ask (¢)", 1, 0, 100],
  ["depthYes", "Size at ask (contracts)", 1, 0, ""], ["depthNo", "Size at bid (contracts)", 1, 0, ""], ["fee", "Taker fee rate", 0.005, 0, 0.5], ["bankroll", "Bankroll ($)", 50, 0, ""],
  ["kelly", "Kelly multiplier", 0.05, 0, 1], ["maxFrac", "Max fraction of bankroll", 0.01, 0, 1], ["minEdge", "Min edge (¢ / contract)", 0.1, 0, 50], ["maxLoss", "Max loss ($)", 10, 0, ""], ["share", "Max share of shown size", 0.05, 0, 1]];
const CAPN: Record<string, string> = { kelly: "Fractional Kelly", max_fraction: "Max fraction of bankroll", max_loss: "Max loss", depth: "Share of shown size", min_edge: "Minimum edge" };

interface CalcOk {
  err?: undefined; q: number; sd: number; bid: number; ask: number; fee: number; lim: Limits; r: MarketComparison; fy: number; fn: number;
  twoSided: boolean; side0: "yes" | "no"; pEdge: number; lo: number; hi: number; evWorst: number; warnings: string[]; verdict: string;
}
type Calc = CalcOk | { err: string };

function calc(m: Model, mk: Mk): Calc {
  const { P } = m;
  const q = num(mk.q, NaN), sd = Math.max(0, num(mk.sd, 0)), bid = num(mk.bid, NaN) / 100, ask = num(mk.ask, NaN) / 100, fee = Math.max(0, num(mk.fee, 0.07));
  if (!(q > 0 && q < 1)) return { err: "The model probability must be strictly between 0 and 1." };
  if (!(bid >= 0 && ask <= 1 && bid < ask)) return { err: "Need 0 ≤ bid < ask ≤ 100¢." };
  const blank = (v: unknown): boolean => v === "" || v == null;
  const lim: Limits = {
    bankroll: Math.max(0, num(mk.bankroll, 1000)), kellyMultiplier: Math.max(0, num(mk.kelly, 0.25)), maxFraction: Math.max(0, num(mk.maxFrac, 0.05)),
    minEdge: num(mk.minEdge, 1) / 100, maxLoss: blank(mk.maxLoss) ? null : Math.max(0, num(mk.maxLoss, 0)), maxShareOfDepth: clamp(num(mk.share, 1), 0, 1),
  };
  const dY = blank(mk.depthYes) ? null : Math.max(0, num(mk.depthYes, 0)), dN = blank(mk.depthNo) ? null : Math.max(0, num(mk.depthNo, 0));
  const r = P.compareToMarket(q, bid, ask, fee, lim, dY, dN);
  const fy = P.kalshiFee(ask, 100, fee) / 100, fn = P.kalshiFee(1 - bid, 100, fee) / 100;
  const twoSided = bid > 0 && ask < 1, side0 = r.evYes >= r.evNo ? "yes" : "no";
  const pe = (cost: number): number => (sd <= 0 ? (q > cost ? 1 : 0) : P.normCdf((P.logit(q) - P.logit(cost)) / sd));
  const z = 1.6448536269514722, lo = sd > 0 ? P.expit(P.logit(q) - z * sd) : q, hi = sd > 0 ? P.expit(P.logit(q) + z * sd) : q;
  const warnings: string[] = [];
  if (!twoSided) warnings.push("one-sided book: no executable comparison");
  if (ask - bid > 0.10) warnings.push("spread wider than 10¢: the price pins the probability down only loosely");
  const verdict = !twoSided ? "one-sided book: no executable comparison" : r.side == null ? "no trade: the difference does not cover half the spread plus fees"
    : `positive EV on ${r.side.toUpperCase()} (${(r.bestEv * 100).toFixed(1)}c per contract); size ${r.sizing.contracts} contracts (bound by ${r.sizing.binding})`;
  return {
    q, sd, bid, ask, fee, lim, r, fy, fn, twoSided, side0, pEdge: side0 === "yes" ? pe(r.breakevenYes) : 1 - pe(r.breakevenNo), lo, hi,
    evWorst: r.side === "yes" ? lo - ask - fy : r.side === "no" ? bid - hi - fn : NaN, warnings, verdict,
  };
}

function evSpec(c: Calc): Spec | null {
  const t = theme();
  if (!c || c.err != null) return null;
  const bNo = c.r.breakevenNo, bYes = c.r.breakevenYes;
  const x0 = Math.max(0, Math.min(bNo, c.lo, c.q) - 0.15), x1 = Math.min(1, Math.max(bYes, c.hi, c.q) + 0.15);
  const xs: number[] = [];
  for (let i = 0; i <= 200; i++) xs.push(x0 + ((x1 - x0) * i) / 200);
  const evq = Math.max(c.r.evYes, c.r.evNo) * 100;
  return {
    data: [
      { x: xs, y: xs.map((x) => (x - c.ask - c.fy) * 100), mode: "lines", name: "EV buy YES", line: { color: t.s[0], width: 2 }, hovertemplate: "q %{x:.1%}: %{y:.1f}¢<extra>buy YES</extra>" },
      { x: xs, y: xs.map((x) => (c.bid - x - c.fn) * 100), mode: "lines", name: "EV buy NO", line: { color: t.s[1], width: 2 }, hovertemplate: "q %{x:.1%}: %{y:.1f}¢<extra>buy NO</extra>" },
      { x: [c.q], y: [evq], mode: "markers", name: "Your model", marker: { color: t.ink, size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: "model q %{x:.1%}: best EV %{y:.1f}¢<extra></extra>" },
    ],
    layout: {
      height: narrow() ? 300 : 320, xaxis: { title: "model probability q", tickformat: ".0%", range: [x0, x1] }, yaxis: { title: "EV after fees (¢ per contract)" },
      shapes: [
        { type: "rect", xref: "x", yref: "paper", x0: bNo, x1: bYes, y0: 0, y1: 1, fillcolor: rgba(t.muted, 0.16), line: { width: 0 }, layer: "below" },
        { type: "rect", xref: "x", yref: "paper", x0: c.lo, x1: c.hi, y0: 0, y1: 0.06, fillcolor: rgba(t.ink, 0.25), line: { width: 0 } },
        { type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: t.axis, width: 1 } },
        { type: "line", xref: "x", yref: "paper", x0: c.r.mid, x1: c.r.mid, y0: 0, y1: 1, line: { color: t.muted, width: 1, dash: "dot" } }],
      annotations: [{ x: bYes, y: 0.80, yref: "paper", yanchor: "top", xanchor: "left", showarrow: false, text: " ← no-trade band", font: { size: 11, color: t.muted } },
        { x: c.r.mid, y: 0.08, yref: "paper", xanchor: "left", showarrow: false, text: " mid", font: { size: 10, color: t.muted } }],
    },
  };
}

/** Polymarket's price for the same proposition at the record's time (study V matching; descriptive). */
function PolyLine({ rec }: { rec: LedgerRecord }) {
  const { VLED, VWHERE, VSRC } = useModel();
  const v = VLED.get(Number(rec.seq));
  if (!v) return <><br /><span className="pe-muted">{`Polymarket: not in the ${VWHERE} yet; the daily ledger job adds each new forecast.`}</span></>;
  const why: Record<string, string> = { straddle: "the strike falls inside a Polymarket bracket", "no Polymarket event": "Polymarket has no event for this release", edge1: "the nearest brackets are one step off" };
  if (!v.match) return <><br /><span className="pe-muted">{`Polymarket: no set of brackets pays on exactly these values (${why[v.reason as string] || v.reason || "no event"}).`}</span></>;
  let labels: unknown = v.union;
  try { labels = (JSON.parse(v.union as string) as string[]).join(", "); } catch (e) { /* keep the raw text */ }
  const near = v.match === "edge1" ? " (near-match: Polymarket also pays when the print equals the strike)" : "";
  if (v.poly_status === "pending") return <><br /><span className="pe-muted">{`Polymarket: brackets ${str(labels)} of “${str(v.pm_title)}” match${near}. Their price at this record's time is added by the daily ledger job once the record is 6 hours old, when the three-hour price bucket it uses is final.`}</span></>;
  return v.poly_status === "ok"
    ? <><br />Polymarket, same proposition at the same time: <b>{pct(v.p_poly, 1)}</b>{` against the Kalshi mid of ${pct(get(rec, "market.mid", NaN), 1)}: brackets ${str(labels)} of “${str(v.pm_title)}”${near}; oldest bracket price ${fx(v.poly_age_h, 1)} h old. Descriptive only; ${VSRC}.`}</>
    : <><br /><span className="pe-muted">{`Polymarket: “${str(v.pm_title)}” matches, but ${str(v.poly_status)} at the record time.`}</span></>;
}

type HypRow = [string, string | undefined, string, number | undefined, string, number | undefined, string];
function HypTable({ rows }: { rows: HypRow[] }) {
  return (
    <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Hypothesis</th><th className="txt">Claim</th><th className="txt">Estimate</th><th>p</th><th>Holm p</th><th className="txt">Verdict</th></tr></thead><tbody>
      {rows.map(([id, claim, est, p, side, holm, v]) => <tr key={id}><td className="txt"><b>{id}</b></td><td className="txt wrap">{claim || ""}</td><td className="txt wrap">{est}</td><td title={side}>{fmtP(p)}</td><td>{fmtP(holm)}</td><td className="txt">{v}</td></tr>)}
    </tbody></table></div>
  );
}

/** A dumbbell chart of two log losses per family. Each side: legend name, word in the hover text, palette index. */
type Side = [string, string, number];
const famChart = (fam: { family: string; a: number; b: number }[], sa: Side, sb: Side): Spec => {
  const t = theme(), y = fam.map((f) => MFAM[f.family] || f.family), cx: (number | null)[] = [], cy: (string | null)[] = [];
  fam.forEach((f, i) => { cx.push(f.a, f.b, null); cy.push(y[i], y[i], null); });
  const dots = (x: number[], [name, word, c]: Side) => ({ x, y, mode: "markers", name, marker: { color: t.s[c], size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: `%{y}: ${word} %{x:.3f}<extra></extra>` });
  return {
    data: [
      { x: cx, y: cy, mode: "lines", line: { color: t.ruleStrong, width: 2 }, hoverinfo: "skip", showlegend: false },
      dots(fam.map((f) => f.a), sa), dots(fam.map((f) => f.b), sb)],
    layout: { height: 300, xaxis: { title: "log loss" }, yaxis: { type: "category", autorange: "reversed", showline: false, ticks: "" }, margin: { l: 120, r: 16, t: 30, b: 46 } },
  };
};

export function Market({ mk, onEdit }: { mk: Mk; onEdit: (k: MkKey, v: string) => void }) {
  const m = useModel();
  const { FC, MH, MS, M, SY, SS } = m;
  const act = useActions();
  const c = React.useMemo(() => calc(m, mk), [m, mk]);
  const rec = mk.from ? FC.find((r) => r.event_id === mk.from) || null : null;
  const recC = rec ? get<LedgerComparison>(rec, "extra.comparison", {}) || {} : null;
  const h1 = MH["M-H1"] || {}, h2 = MH["M-H2"] || {}, h3 = MH["M-H3"] || {}, bs = h3.bootstrap || {};
  const coefM = Array.isArray(h1.coef) ? h1.coef[h1.coef.length - 1] : NaN, seM = Array.isArray(h1.se_cluster) ? h1.se_cluster[h1.se_cluster.length - 1] : NaN;
  const d2 = h2.mean_diff_market_minus_model as number;
  const hrows: HypRow[] = [
    ["M-H1", h1.claim, `model weight ${fx(coefM, 3)} (clustered SE ${fx(seM, 3)}), t = ${fx(h1.t_model, 2)}, ${int(h1.clusters)} releases`, h1.p_one_sided, "one-sided", h1.p_holm, sigH(h1) ? "supported" : "not supported"],
    ["M-H2", h2.claim, `market − model log loss ${sgn(d2, 3)} nats, DM = ${fx(h2.dm_stat, 2)}, ${int(h2.releases)} releases`, h2.p_two_sided, "two-sided", h2.p_holm, sigH(h2) ? (d2 < 0 ? "supported: market better" : "supported: model better") : "not supported"],
    ["M-H3", h3.claim, `mean ${sc(h3.mean)} per contract (95% bootstrap CI ${sc(bs.lo)} to ${sc(bs.hi)}), ${int(h3.n)} trades; apparent EV ${sc(h3.mean_apparent_ev)}`, h3.p_one_sided, "one-sided", h3.p_holm, sigH(h3) ? "supported" : "not supported"],
  ];
  const ts = MS.trading_sensitivity || {};
  const trows = Object.keys(ts).sort((a, b) => +a - +b).map((k) => ({ th: +k, n: ts[k].n, clusters: ts[k].clusters, mean: ts[k].mean, se: ts[k].se, t: ts[k].t, p: ts[k].p_one_sided, app: ts[k].mean_apparent_ev, ratio: ts[k].mean / ts[k].mean_apparent_ev }));
  const tcols: Col<(typeof trows)[number]>[] = [
    { key: "th", label: "Threshold", fmt: (x) => cents(x, 0) }, { key: "n", label: "Trades" }, { key: "clusters", label: "Releases" },
    { key: "mean", label: "Mean P&L / contract", fmt: (x) => sc(x, 2), cls: (x) => cls(x) }, { key: "se", label: "SE", fmt: (x) => cents(x, 2) },
    { key: "t", label: "t", fmt: (x) => fx(x, 2) }, { key: "p", label: "p (one-sided)", fmt: (x) => fmtP(x) },
    { key: "app", label: "Mean apparent EV", fmt: (x) => sc(x, 2) }, { key: "ratio", label: "Realized / apparent", fmt: (x) => fx(x, 2) }];
  const fam = M.by_family || [];
  const frows = fam.map((f) => Object.assign({ name: MFAM[f.family] || f.family, d: f.ll_model - f.ll_market }, f));
  const fcols: Col<(typeof frows)[number]>[] = [
    { key: "name", label: "Family", txt: true }, { key: "markets", label: "Markets" }, { key: "releases", label: "Releases" },
    { key: "ll_market", label: "LL market", fmt: (x) => fx(x, 3) }, { key: "ll_model", label: "LL model", fmt: (x) => fx(x, 3) },
    { key: "d", label: "Model − market", fmt: (x) => sgn(x, 3), cls: (x) => (x > 0 ? "neg" : x < 0 ? "pos" : "") },
    { key: "brier_market", label: "Brier market", fmt: (x) => fx(x, 3) }, { key: "brier_model", label: "Brier model", fmt: (x) => fx(x, 3) }];
  const s3s = SS.s3 || [];
  const s3Spec = (): Spec => {
    const t = theme(), xs = uniq(s3s.map((r) => r.sigma_model)).sort((a, b) => a - b);
    const line = (model: string, key: "apparent_ev" | "realised_ev", color: string, dash: string, name: string) => ({
      x: xs, y: xs.map((s) => { const r = s3s.find((z) => z.sigma_model === s && z.model === model); return r ? r[key] * 100 : null; }), mode: "lines+markers", name,
      line: { color, width: 2, dash }, marker: { size: 8, color, line: { color: t.surface, width: 2 } }, hovertemplate: `${name}, σ %{x}: %{y:.2f}¢<extra></extra>`,
    });
    return {
      data: [line("raw", "apparent_ev", t.s[0], "dash", "Raw model, apparent"), line("raw", "realised_ev", t.s[0], "solid", "Raw model, realized"), line("shrunk", "apparent_ev", t.s[2], "dash", "Shrunk model, apparent"), line("shrunk", "realised_ev", t.s[2], "solid", "Shrunk model, realized")],
      layout: { height: 320, xaxis: { title: "model noise σ (logit sd)", type: "log", tickvals: xs, ticktext: xs.map(String) }, yaxis: { title: "EV per contract (¢)", zeroline: true, zerolinecolor: t.axis } },
    };
  };
  const s3cols: Col<S3Row>[] = [
    { key: "sigma_market", label: "σ market" }, { key: "sigma_model", label: "σ model" }, { key: "rho", label: "ρ" }, { key: "model", label: "Model", txt: true },
    { key: "trades", label: "Trades", fmt: (x) => fx(x, 1) }, { key: "apparent_ev", label: "Apparent EV", fmt: (x) => sc(x, 2) }, { key: "realised_ev", label: "Realized EV", fmt: (x) => sc(x, 2), cls: (x) => cls(x) },
    { key: "share_positive", label: "Share profitable", fmt: (x) => pct(x, 1) }];
  const loadSel = mk.from ? String((FC.find((r) => r.event_id === mk.from) || ({} as Partial<LedgerRecord>)).seq) : "";
  return (
    <>
      <section className="pe-card">
        <Head title="Model vs market calculator" badges={["computed"]} extra={
          <label className="pe-field pe-field--inline"><span>Load ledger market</span>
            <select id="pe-mk-load" value={loadSel} onChange={(e) => { const v = e.target.value; const r = FC.find((x) => String(x.seq) === v); act.loadCalc(r || null, false); act.writeHash(); }}>
              <option value="">Illustrative example</option>{FC.map((r) => <option key={r.seq} value={r.seq}>{`#${r.seq} ${r.event_id}`}</option>)}
            </select></label>} />
        <p className="pe-note pe-card__note" id="pe-mk-src">{rec && recC
          ? <><b>{`Loaded from ledger record #${rec.seq}`}</b>{" "}<code>{rec.event_id}</code>{`, recorded ${utc(rec.ts)}: ${str(rec.question)}`}{mk.edited ? <>{" "}<span className="pe-pill">inputs edited</span></> : null}<br />
            {"Recorded verdict: "}{recC.verdict ? recC.verdict : <span className="pe-muted">none</span>}{(recC.warnings || []).length ? ` · warnings: ${(recC.warnings as string[]).join("; ")}` : ""}
            {c.err != null ? null : recC.verdict ? (c.verdict === recC.verdict ? <>{" · "}<span className="pos">recomputed here: identical ✓</span></> : <>{" · "}<span className="pe-muted">recomputed here: differs (the recorder also used the displayed book size, which the ledger does not store)</span></>) : null}
            <PolyLine rec={rec} /></>
          : "Illustrative inputs. Pick a ledger market above, or click a row in the Probability dashboard. Risk-limit defaults match the engine (bankroll $1,000, quarter Kelly, 5% cap, 1¢ minimum edge)."}</p>
        <div className="pe-form">{MK_FIELDS.map(([k, l, step, min, max]) => (
          <label className="pe-field" key={k}><span>{l}</span><input type="number" id={`pe-mk-${k}`} data-mk={k} step={step} min={min} max={max !== "" ? max : undefined} value={String(mk[k])}
            placeholder={/depth|maxLoss/.test(k) ? "none" : undefined} onChange={(e) => onEdit(k, e.target.value)} /></label>
        ))}</div>
        <div className="pe-split pe-split--even">
          <div id="pe-mk-out"><CalcOut c={c} /></div>
          <div><Chart id="pe-mk-chart" spec={() => evSpec(c)} deps={[mk]} /><p className="pe-note">Gray band: no trade on either side after fees. Dark bar on the axis: the model's 90% interval from its logit sd. Dotted line: the market mid.</p></div>
        </div>
      </section>
      <section className="pe-card">
        <Head title="Study M: did the model beat Kalshi macro markets?" badges={["historical"]} extra={<span className="pe-note">{`${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases from ${MS.test_window_start || ""}, priced ${int(get(M, "manifest.params.hours_before_close", NaN))} hours before close`}</span>} />
        <HypTable rows={hrows} />
        <h4 className="pe-h4">Trading rule sensitivity: buy the side whose model EV after fees exceeds the threshold</h4>
        <div id="pe-ts-table"><SortTable id="ts" rows={trows} cols={tcols} /></div>
        <div className="pe-grid pe-grid--flush">
          <div><h4 className="pe-h4">Log loss by market family (lower is better)</h4>
            <Chart id="pe-fam-chart" spec={() => famChart(fam.map((f: MacroFamily) => ({ family: f.family, a: f.ll_market, b: f.ll_model })), ["Market", "market", 0], ["Model", "model", 1])} deps={[]} />
            <div id="pe-fam-table"><SortTable id="fam" rows={frows} cols={fcols} /></div></div>
          <div><h4 className="pe-h4">Reliability: market vs model</h4>
            <Chart id="pe-mrel-chart" spec={() => { const t = theme(); return relSpec(m.P, [{ name: "Market price", color: t.s[0], rows: relRows(M.reliability, "p_market") }, { name: "Model", color: t.s[1], rows: relRows(M.reliability, "p_model") }], { height: 320 }); }} deps={[]} /></div>
        </div>
      </section>
      <VenuesCard />
      <section className="pe-card">
        <Head title="S3: apparent vs realized edge as model noise grows" badges={["synthetic"]} />
        <p className="pe-note pe-card__note">A model with noisy probabilities picks the markets where its error is largest, so its apparent edge overstates what it realizes (the winner's curse). Shrinking the model toward the market trades less and keeps more of the edge. EV in cents per contract, averaged over market noise and correlation settings.</p>
        <Chart id="pe-s3-chart" spec={s3Spec} deps={[]} />
        <details><summary className="pe-note">{`All ${(SY.s3 || []).length} simulated settings`}</summary><div id="pe-s3-table"><SortTable id="s3" rows={SY.s3 || []} cols={s3cols} /></div></details>
      </section>
    </>
  );
}

function CalcOut({ c }: { c: Calc }) {
  if (c.err != null) return <p className="pe-error">{c.err}</p>;
  const r = c.r, z = r.sizing || ({} as MarketComparison["sizing"]);
  const caps = z.caps ? Object.entries(z.caps) : [];
  return (
    <>
      <p className={`pe-verdict ${c.twoSided && r.side ? "is-pos" : ""}`}>{c.verdict}</p>
      <div className="pe-kpis">
        <Kpi label="Market mid" value={pct(r.mid, 1)} sub={`bid ${cents(c.bid, 1)} · ask ${cents(c.ask, 1)}`} />
        <Kpi label="Model − mid" value={pp(r.difference)} sub="not the edge: spread and fees first" c={cls(r.difference)} />
        <Kpi label="EV buy YES" value={sc(r.evYes, 2)} sub={`fee ${cents(c.fy, 2)} per contract`} c={cls(r.evYes)} />
        <Kpi label="EV buy NO" value={sc(r.evNo, 2)} sub={`fee ${cents(c.fn, 2)} per contract`} c={cls(r.evNo)} />
        <Kpi label="Breakevens" value={`${pct(r.breakevenNo, 1)} | ${pct(r.breakevenYes, 1)}`} sub="buy NO below · buy YES above" />
        <Kpi label="No-trade band" value={`${pct(r.breakevenNo, 1)} – ${pct(r.breakevenYes, 1)}`} sub={`with min edge: ${pct(r.breakevenNo - c.lim.minEdge, 1)} – ${pct(r.breakevenYes + c.lim.minEdge, 1)}`} />
        <Kpi label="P(edge > 0)" value={pct(c.pEdge, 1)} sub={`${c.side0.toUpperCase()} side · model 90% interval ${pct(c.lo, 1)} – ${pct(c.hi, 1)}`} />
        <Kpi label="EV at the cautious end" value={isNum(c.evWorst) ? sc(c.evWorst, 2) : "–"} sub="chosen side, worst end of the interval" c={cls(c.evWorst)} />
        <Kpi label="Kelly fraction" value={pct(z.kellyFull, 1)} sub={`× ${fx(c.lim.kellyMultiplier, 2)} = ${pct(z.kellyUsed != null ? z.kellyUsed : NaN, 1)} of bankroll`} />
        <Kpi label="Position" value={r.side ? `${int(z.contracts)} ${r.side.toUpperCase()}` : "0"} sub={z.binding ? `binding: ${CAPN[z.binding] || z.binding}` : "no trade"} />
        <Kpi label="Expected profit" value={r.side ? usd(z.expectedProfit) : "–"} sub={r.side ? `max loss ${usd(z.maxLoss)} · max gain ${usd(z.maxGain)}` : ""} />
        <Kpi label="Fees on the position" value={r.side ? usd(z.feeTotal) : "–"} sub={`rate ${fx(c.fee, 3)} × n × P × (1 − P), rounded up`} />
      </div>
      {caps.length ? <div className="pe-table-wrap pe-narrow"><table className="pe-table"><thead><tr><th className="txt">Constraint</th><th>Cap (contracts)</th><th></th></tr></thead><tbody>
        {caps.map(([k, v]) => <tr key={k}><td className="txt">{CAPN[k] || k}</td><td>{int(Math.floor(v + 1e-9))}</td><td>{k === z.binding ? <b>binding</b> : ""}</td></tr>)}
      </tbody></table></div> : null}
      {c.warnings.length ? <p className="pe-note">{`Warnings: ${c.warnings.join("; ")}.`}</p> : null}
    </>
  );
}

/** Study V: the same propositions priced on Kalshi and Polymarket 24 hours before close. */
function VenuesCard() {
  const { V, VS, VH } = useModel();
  if (!VS.hypotheses) return null;
  const h1: Hyp = VH["V-H1"] || {}, h2: Hyp = VH["V-H2"] || {}, h3: Hyp = VH["V-H3"] || {};
  const co = h2.coef_const_kalshi_polymarket || [], se = h2.se_cluster || [], d1 = h1.mean_diff_kalshi_minus_polymarket as number;
  const rows: HypRow[] = [
    ["V-H1", h1.claim, `Kalshi − Polymarket log loss ${sgn(d1, 3)} nats (mean of ${int(h1.releases)} release-date averages), DM = ${fx(h1.dm_stat, 2)}`, h1.p_two_sided, "two-sided", h1.p_holm, sigH(h1) ? (d1 < 0 ? "supported: Kalshi better" : "supported: Polymarket better") : "not supported"],
    ["V-H2", h2.claim, `Polymarket weight ${fx(co[2], 3)} (clustered SE ${fx(se[2], 3)}), t = ${fx(h2.t_polymarket, 2)}, ${int(h2.clusters)} release dates`, h2.p_one_sided, "one-sided", h2.p_holm, sigH(h2) ? "supported" : "not supported"],
    ["V-H3", h3.claim, `Kalshi weight ${fx(co[1], 3)} (clustered SE ${fx(se[1], 3)}), t = ${fx(h3.t_kalshi, 2)}`, h3.p_one_sided, "one-sided", h3.p_holm, sigH(h3) ? "supported, see the note below" : "not supported"]];
  const st = get<{ resolved?: number; fractional?: number }>(VS, "settlement.polymarket_status", {}) || {}, nd = get<number>(VS, "settlement.resolved_but_different_from_kalshi", NaN);
  const ss: Hyp = (get<Hyp[]>(VS, "sensitivity.same_settlement_only", []) || []).find((x) => x.id === "V-H3") || {};
  const fam = (V.by_family || []).filter((f) => f.family !== "all"), all = (V.by_family || []).filter((f) => f.family === "all");
  const vrows = fam.concat(all).map((f) => Object.assign({ name: MFAM[f.family] || f.family, d: f.ll_polymarket - f.ll_kalshi, gap: f.mean_abs_gap * 100 }, f));
  const vcols: Col<(typeof vrows)[number]>[] = [
    { key: "name", label: "Family", txt: true }, { key: "pairs", label: "Pairs" }, { key: "releases", label: "Releases" },
    { key: "gap", label: "Mean |gap| (pp)", fmt: (x) => fx(x, 1) }, { key: "ll_kalshi", label: "LL Kalshi", fmt: (x) => fx(x, 3) },
    { key: "ll_polymarket", label: "LL Polymarket", fmt: (x) => fx(x, 3) },
    { key: "d", label: "Polymarket − Kalshi", fmt: (x) => sgn(x, 3), cls: (x) => ((x as number) > 0 ? "neg" : (x as number) < 0 ? "pos" : "") },
    { key: "brier_kalshi", label: "Brier Kalshi", fmt: (x) => fx(x, 3) }, { key: "brier_polymarket", label: "Brier Polymarket", fmt: (x) => fx(x, 3) }];
  return (
    <section className="pe-card">
      <Head title="Study V: Kalshi vs Polymarket on the same propositions" badges={["historical"]} extra={<span className="pe-note">{`${int(VS.pairs)} pairs, ${int(VS.releases)} release dates, ${VS.period_first || ""} to ${VS.period_last || ""}; both venues priced ${int(get(V, "manifest.params.hours_before_close", NaN))} hours before Kalshi's close`}</span>} />
      <p className="pe-note pe-card__note">A pair is a settled Kalshi market and the Polymarket brackets whose union pays on exactly the same published values (payrolls: also when the print equals the strike). Kalshi: mid of the last hourly quote. Polymarket: last three-hour midpoint of every bracket, union over all brackets. Scored against Kalshi's result. Pre-registered as Addendum V; the first run used a settled-price point by mistake and is reported as invalid. Midpoints are not executable prices, so nothing here is an arbitrage claim.</p>
      <HypTable rows={rows} />
      <p className="pe-note">{`V-H3 rests on the ${int(nd)} pairs whose settlement differs between the venues, mostly releases disrupted by the autumn-2025 federal shutdown, where each venue applied its own fallback. Without them (pre-registered sensitivity, ${int((VS.pairs as number) - nd)} pairs) Kalshi's weight has t = ${fx(ss.t_kalshi, 2)} (p ${fmtP(ss.p_one_sided)}). On ordinary releases the two venues carry the same information.`}</p>
      <div className="pe-grid pe-grid--flush">
        <div><h4 className="pe-h4">Log loss by family (lower is better)</h4><Chart id="pe-vfam-chart" spec={() => famChart(fam.map((f: VenueFamily) => ({ family: f.family, a: f.ll_kalshi, b: f.ll_polymarket })), ["Kalshi", "Kalshi", 0], ["Polymarket", "Polymarket", 2])} deps={[]} /></div>
        <div><h4 className="pe-h4">Price gaps and scores by family</h4><div id="pe-vfam-table"><SortTable id="vfam" rows={vrows} cols={vcols} /></div>
          <p className="pe-note">{`Polymarket's own settlement of the union: ${int(st.resolved)} whole, ${int(st.fractional || 0)} fractional; ${int(get(VS, "settlement.resolved_but_different_from_kalshi", NaN))} whole settlements differ from Kalshi's result.`}</p></div>
      </div>
    </section>
  );
}

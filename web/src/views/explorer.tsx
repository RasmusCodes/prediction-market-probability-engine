// 3. Event explorer: the recession study quarter by quarter, the live ledger's strike ladders with every probability
// recomputed in the browser, and how each kind of event is defined, informed and settled.
import React from "react";
import { Spec, narrow, rgba, theme } from "../charts";
import { clamp, esc, fx, get, int, isNum, pct, uniq } from "../format";
import { REC_AGG, REC_ALL, REC_RAW, REC_SRC, famInfo, famOf, nm, scoreOf, useModel } from "../model";
import type { RecForecast } from "../types";
import { Chart, Col, Head, PBar, SortTable, TabKey, useActions } from "../ui";

export function Explorer({ recIdx }: { recIdx: number }) {
  const m = useModel();
  const { R, RS, FC, P } = m;
  const act = useActions();
  const rows = R.forecasts || [];
  const fams = uniq(FC.map(famOf));
  const lrows = React.useMemo(() => FC.filter((r) => r.settlement && (r.sources || [])[0]).map((r) => {
    const s = r.settlement as NonNullable<typeof r.settlement>, src = (r.sources as NonNullable<typeof r.sources>)[0];
    const raw = P.thresholdProb(src.mean, src.sd, s.strike, s.decimals);
    const re = Math.round(clamp(raw, 0.001, 0.999) * 1e4) / 1e4;
    return { seq: r.seq, event_id: r.event_id, strike: s.strike, thr: s.payout_if_unrounded_at_least, src: `${fx(src.mean, 3)} ± ${fx(src.sd, 3)}`, p: r.p, re, ok: Math.abs(re - r.p) <= 1.01e-4, dec: s.decimals };
  }), [FC, P]);
  type LRow = (typeof lrows)[number];
  const lcols: Col<LRow>[] = [
    { key: "seq", label: "#", fmt: (x) => String(x) }, { key: "event_id", label: "Event", txt: true, mono: true },
    { key: "strike", label: "Strike", fmt: (x, r) => fx(x, r.dec) }, { key: "thr", label: "YES needs unrounded ≥", fmt: (x, r) => fx(x, r.dec + 2) },
    { key: "src", label: "Source mean ± sd", fmt: (x) => x }, { key: "p", label: "Recorded p", fmt: (x) => fx(x, 4) },
    { key: "re", label: "Recomputed p", fmt: (x) => fx(x, 4) }, { key: "ok", label: "Match", fmt: (x) => (x ? <span className="pos">✓</span> : <span className="neg">differs</span>) },
  ];
  const recSpec = (): Spec => {
    const t = theme();
    const labels = rows.map((r) => r.target_q);
    const data = REC_SRC.concat(REC_AGG).map(([key, label], i) => ({
      type: "scatter", mode: "lines", x: labels, y: rows.map((r) => r[key]), name: label, xaxis: "x", yaxis: i < 4 ? "y" : "y2",
      line: { color: t.s[i], width: i < 4 ? 1.6 : 2 }, hovertemplate: `${esc(label)}: %{y:.1%}<extra></extra>`,
    }));
    const shapes: object[] = [];
    let s0 = -1;
    rows.forEach((r, i) => {
      if (r.y === 1 && s0 < 0) s0 = i;
      const end = r.y !== 1 || i === rows.length - 1;
      if (end && s0 >= 0) { const e = r.y === 1 ? i : i - 1; shapes.push({ type: "rect", xref: "x", yref: "paper", x0: s0 - 0.5, x1: e + 0.5, y0: 0, y1: 1, fillcolor: rgba(t.muted, 0.16), line: { width: 0 }, layer: "below" }); s0 = -1; }
    });
    shapes.push({ type: "line", xref: "x", yref: "paper", x0: recIdx, x1: recIdx, y0: 0, y1: 1, line: { color: t.ink, width: 1, dash: "dot" } });
    const ticks = labels.filter((q) => /Q1$/.test(q) && +q.slice(0, 4) % 5 === 0);
    return {
      data,
      layout: {
        height: narrow() ? 520 : 480, hovermode: "x unified", shapes, margin: { l: 52, r: 12, t: 24, b: 40 },
        legend: { orientation: "h", x: 0, y: -0.1, yanchor: "top", xanchor: "left" },
        xaxis: { type: "category", tickmode: "array", tickvals: ticks, ticktext: ticks.map((q) => q.slice(0, 4)), anchor: "y2", showgrid: false },
        yaxis: { domain: [0.56, 1], range: [0, 1.02], tickformat: ".0%", title: "sources" },
        yaxis2: { domain: [0, 0.44], range: [0, 1.02], tickformat: ".0%", title: "aggregators" },
        annotations: [{ xref: "paper", yref: "paper", x: 0.01, y: 1, yanchor: "top", xanchor: "left", showarrow: false, text: "Calibrated sources", font: { size: 11, color: t.muted } },
          { xref: "paper", yref: "paper", x: 0.01, y: 0.44, yanchor: "top", xanchor: "left", showarrow: false, text: "Aggregated forecasts", font: { size: 11, color: t.muted } }],
      },
      onClick: (ev) => { const pt = ev && ev.points && ev.points[0]; if (!pt) return; const i = labels.indexOf(pt.x as string); act.selectQuarter(i >= 0 ? i : (pt.pointIndex as number)); },
    };
  };
  const ladderSpec = (fam: string): Spec => {
    const t = theme();
    const recs = FC.filter((r) => famOf(r) === fam && r.settlement).sort((a, b) => (a.settlement as { strike: number }).strike - (b.settlement as { strike: number }).strike);
    const x = recs.map((r) => (r.settlement as { strike: number }).strike);
    return {
      data: [
        { x, y: recs.map((r) => get(r, "market.bid", null)), mode: "lines", line: { color: rgba(t.s[1], 0.85), width: 1 }, name: "bid", showlegend: false, hovertemplate: "strike %{x}: bid %{y:.2f}<extra></extra>" },
        { x, y: recs.map((r) => get(r, "market.ask", null)), mode: "lines", line: { color: rgba(t.s[1], 0.85), width: 1 }, fill: "tonexty", fillcolor: rgba(t.s[1], 0.22), name: "Market bid–ask", hovertemplate: "strike %{x}: ask %{y:.2f}<extra></extra>" },
        { x, y: recs.map((r) => r.p), mode: "lines+markers", name: "Model P(YES)", line: { color: t.s[0], width: 2 }, marker: { size: 8, color: t.s[0], line: { color: t.surface, width: 2 } }, customdata: recs.map((r) => r.event_id), hovertemplate: "%{customdata}<br>model %{y:.1%}<extra></extra>" },
      ],
      layout: { height: 290, xaxis: { title: famInfo(fam)[1] }, yaxis: { title: "P(YES)", tickformat: ".0%", range: [-0.02, 1.02] }, margin: { l: 52, r: 12, t: 30, b: 46 } },
    };
  };
  return (
    <>
      <section className="pe-card">
        <Head title="Recession study, quarter by quarter" badges={["historical"]} extra={<span className="pe-note">{`Study R · ${int(RS.n_oos)} out-of-sample quarters · shaded: NBER recession quarters`}</span>} />
        <div className="pe-toolbar"><label className="pe-field pe-field--inline"><span>Target quarter</span>
          <select id="pe-rq" value={String(recIdx)} onChange={(e) => act.selectQuarter(+e.target.value)}>{rows.map((r, i) => <option key={i} value={i}>{`${r.target_q}${r.y === 1 ? " (recession)" : ""}`}</option>)}</select>
        </label><span className="pe-note">Or click the chart. Each forecast is made at the end of the origin quarter with data available then.</span></div>
        <Chart id="pe-rec-chart" spec={recSpec} deps={[recIdx]} />
        <div id="pe-rec-detail" className="pe-detail"><RecDetail r={rows[recIdx]} /></div>
      </section>
      <section className="pe-card">
        <Head title="Live ledger events" badges={["live", "computed"]} extra={<span className="pe-note">Model survival curve against the market's bid–ask band, by strike</span>} />
        <div className="pe-grid pe-grid--flush">{fams.map((f, i) => <div key={f}><h4 className="pe-h4">{`${famInfo(f)[0]} `}<code>{f}</code></h4><Chart id={`pe-ladder-${i}`} spec={() => ladderSpec(f)} deps={[]} /></div>)}</div>
        <h4 className="pe-h4">Every ledger probability recomputed in your browser</h4>
        <div id="pe-ladder-table"><SortTable id="ladder" rows={lrows} cols={lcols} /></div>
        <p className="pe-note">Recomputed p = 1 − Φ((threshold − mean) / sd), with the rounding-aware threshold from <code>PMPE.thresholdProb</code>, clipped to [0.001, 0.999] and rounded to 4 decimals as the recorder does.</p>
      </section>
      <section className="pe-card">
        <Head title="Domain templates" badges={["reference"]} extra={<span className="pe-note">How each kind of event is defined, informed and settled, and where this project covers it</span>} />
        <div className="pe-domains">{domainTemplates(m, act.go).map(([name, ev, evid, settle, cover]) => (
          <article className="pe-dom" key={name}><h4>{name}</h4><dl><dt>Event</dt><dd>{ev}</dd><dt>Evidence</dt><dd>{evid}</dd><dt>Settlement</dt><dd>{settle}</dd><dt>Covered by</dt><dd>{cover}</dd></dl></article>
        ))}</div>
      </section>
    </>
  );
}

function RecDetail({ r }: { r: RecForecast | undefined }) {
  const { R, RS } = useModel();
  if (!r) return null;
  const y = r.y === 1;
  const ll = (p: unknown): number => (isNum(p) ? -Math.log(Math.max(y ? p : 1 - p, 1e-12)) : NaN);
  const colorOf = (key: string): string => { const i = REC_SRC.concat(REC_AGG).findIndex((x) => x[0] === key); return i >= 0 ? `var(--s${i + 1})` : "var(--pe-faint)"; };
  return (
    <>
      <p className="pe-detail-head"><b>{`Forecast made after ${r.origin} for ${r.target_q}`}</b>{" · outcome: "}{y ? <span className="pe-pill pe-pill--rec">recession quarter</span> : <span className="pe-pill">no recession</span>}{` · prior ${pct(r.prior, 1)} · trained on ${int(r.n_train_agg)} quarters with ${int(r.train_events)} recession quarters`}</p>
      <div className="pe-grid pe-grid--flush">
        <div><h4 className="pe-h4">Sources: raw input and calibrated probability</h4><div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Source</th><th>Raw input</th><th className="txt">P(recession)</th><th>Log loss</th></tr></thead><tbody>
          {REC_SRC.map(([key, label]) => {
            const k = key.slice(4), raw = r["raw_" + k], d = REC_RAW[k] || [k, (v: unknown) => fx(v, 3)];
            return <tr key={key}><td className="txt"><i className="pe-sw" style={{ background: colorOf(key) }} />{label}<small className="pe-muted pe-block">{d[0]}</small></td><td className="mono">{d[1](raw)}</td><td className="txt"><PBar p={r[key]} color={colorOf(key)} /></td><td>{fx(ll(r[key]), 3)}</td></tr>;
          })}
        </tbody></table></div></div>
        <div><h4 className="pe-h4">Aggregators</h4><div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Aggregator</th><th className="txt">Forecast</th><th title="Log loss of this quarter's forecast">This quarter</th><th title={`Mean log loss over all ${int(RS.n_oos)} quarters`}>All quarters</th></tr></thead><tbody>
          {REC_ALL.filter((k) => k in r).map((k) => <tr key={k}><td className="txt">{nm(k)}</td><td className="txt"><PBar p={r[k]} color={colorOf(k)} /></td><td>{fx(ll(r[k]), 3)}</td><td>{fx(scoreOf(R.scores, k).log_loss, 3)}</td></tr>)}
        </tbody></table></div></div>
      </div>
    </>
  );
}

type Domain = [string, string, string, React.ReactNode, React.ReactNode];
function domainTemplates(m: ReturnType<typeof useModel>, goTo: (t: TabKey) => void): Domain[] {
  const { IS, ES, MS, R, RS, FC } = m;
  const dm = IS.domains || {}, sk = IS.skill_by_domain_horizon || {};
  const range = (d: string): string => { const v = Object.values(sk[d] || {}).filter(isNum); return v.length ? `${fx(Math.min(...v), 2)} to ${fx(Math.max(...v), 2)}` : "n/a"; };
  const info = (d: string): string => (dm[d] ? `Study I: ${int(dm[d].markets)} Kalshi markets in ${int(dm[d].series)} series, base rate ${pct(dm[d].base_rate, 0)}, market skill over the base rate ${range(d)} across horizons.` : "");
  const go = (t: TabKey, l: string): React.ReactNode => <React.Fragment key={t}>{" "}<button type="button" className="pe-link" data-goto={t} onClick={() => goTo(t)}>{`${l} →`}</button></React.Fragment>;
  const u3 = FC.find((r) => /^KXU3/.test(r.event_id) && r.settlement && r.settlement.rule);
  const s3 = u3 && u3.settlement;
  const ex = s3 ? ` Ledger example: “${s3.rule}” Published to ${s3.decimals} decimal, so YES needs an unrounded rate of at least ${fx(s3.payout_if_unrounded_at_least, 2)}%.` : "";
  return [
    ["Corporate earnings", "A company reports quarterly earnings per share above the consensus mean (study E), or above a stated figure (exchange contracts).",
      "Firm beat history shrunk toward the cross-section, analyst revisions before the report, forecast dispersion, seasonal beat rates, guidance.",
      "Pin down the figure (GAAP or adjusted EPS), the consensus snapshot and the source; exchange contracts settle on the reported number as their rules define it.",
      <>{`Study E: ${int(ES.n_test)} test forecasts over ${int(ES.test_quarters)} quarters (pre-registered). ${info("earnings")}`}{go("calibration", "Calibration")}</>],
    ["M&A", "An announced deal closes by a stated date, or at all.",
      "Antitrust stage (second request, remedies, litigation), financing, shareholder and foreign-investment approvals, the merger-arbitrage spread, completion rates for similar deals.",
      "Define “closes” (completion, not just approval), the date and time zone, and what happens on termination or a renegotiated price.",
      <>{"Illustrative only: the merger-approval Bayesian network and the absorbing deal pipeline. No real-data study."}{go("evidence", "Evidence tree")}{go("scenarios", "Scenario simulator")}</>],
    ["Regulatory decisions", "An agency approves or decides something by a date: a drug approval by its target date, a rule finalized, a license granted.",
      "Agency calendars and statutory deadlines, advisory-committee votes, historical approval rates by application type, docket activity.",
      "The official publication or announcement is usually the source; a delay past the date resolves NO; check how partial or conditional decisions count.",
      <>{info("regulatory")}{go("experiments", "Experiments")}</>],
    ["Macro releases", "A published statistic is above a strike: CPI m/m above 0.2%, payrolls above 150k, unemployment above 4.1%.",
      "Nowcasts (Cleveland Fed inflation nowcast, Atlanta Fed GDPNow), recent prints, survey consensus, historical forecast-error scales.",
      `The figure as published, at its published precision. Kalshi CPI rounds to one decimal, so “above 0.2%” needs a published 0.3%, that is an unrounded value of at least 0.25%.${ex}`,
      <>{`Study M: ${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases from ${MS.test_window_start || ""} (pre-registered). Live ledger: ${FC.length} forecasts. ${info("macro")}`}{go("market", "Market vs model")}</>],
    ["Recessions", "The NBER dates quarter t+1 as part of a recession.",
      "SPF probability of a GDP decline (the anxious index), the 10y minus 3m term spread, the real-time Sahm rule, initial jobless claims.",
      `The NBER Business Cycle Dating Committee announces peaks and troughs months to more than a year after the fact; study R waits ${int(get(R, "manifest.params.label_lag_quarters", NaN))} quarters before a label enters training.`,
      `Study R: ${int(RS.n_oos)} quarters from ${(RS.oos_window || [])[0] || ""}, ${int(RS.oos_events)} recession quarters (pre-registered). Chart above.`],
    ["Product launches", "A company releases a product or feature by a date.",
      "Official announcements and event calendars, beta or waitlist status, regulatory filings, supply-chain reports, the company’s record of slipping dates.",
      "Define “released” (generally available, or preview and limited beta), the region and the source.",
      <>{info("product")}{go("experiments", "Experiments")}</>],
    ["Political events", "A candidate wins, a bill passes a chamber, an official leaves office by a date.",
      "Polls and poll averages, past results, whip counts and the floor schedule, statements by the people involved.",
      "Certified results or official records; check whether a media call counts and how recounts, delays and ties resolve.",
      <>{info("political")}{go("experiments", "Experiments")}</>],
  ];
}

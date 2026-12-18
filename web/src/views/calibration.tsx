// 7. Calibration: reliability diagrams and Murphy decompositions for each study, recomputed in the browser for the
// recession forecasts, scores by study, and the live ledger's running record.
import React from "react";
import { murphySpec, relRows, relSpec, theme } from "../charts";
import { fx, int, pct, sgn, uniq, utc } from "../format";
import { REC_ALL, ledgerScore, nm, scoreOf, status, useModel } from "../model";
import type { Score } from "../types";
import { Chart, Col, Head, Kpi, Seg, SortTable } from "../ui";

const REC_COLS = ["src_anxious", "src_spread", "src_sahm", "src_claims", "prior"].concat(REC_ALL);
const SCORE_COLS: Col<Score>[] = [
  { key: "forecast", label: "Forecast", txt: true, fmt: (x) => nm(x), sortv: (r) => nm(r.forecast) }, { key: "log_loss", label: "Log loss", fmt: (x) => fx(x, 4) }, { key: "brier", label: "Brier", fmt: (x) => fx(x, 4) },
  { key: "reliability", label: "Reliability", fmt: (x) => fx(x, 4) }, { key: "resolution", label: "Resolution", fmt: (x) => fx(x, 4) }, { key: "cal_slope", label: "Cal. slope", fmt: (x) => fx(x, 2) },
  { key: "cal_intercept", label: "Cal. intercept", fmt: (x) => fx(x, 2) }, { key: "mean_p", label: "Mean p", fmt: (x) => pct(x, 1) }];

export function Calibration() {
  const m = useModel();
  const { P, R, E, M, RS, MS, FC } = m;
  const [recCol, setRecCol] = React.useState("linear_pool");
  const [bins, setBins] = React.useState(10);
  const [earnCol, setEarnCol] = React.useState("dependence_adjusted_bayes");
  const [study, setStudy] = React.useState<"R" | "E" | "M">("R");
  const rows = R.forecasts || [];
  const rp = rows.map((r) => r[recCol] as number), ry = rows.map((r) => r.y);
  const RECM = React.useMemo(() => P.murphy(rp, ry, bins), [P, recCol, bins]); // eslint-disable-line react-hooks/exhaustive-deps
  const sRow = scoreOf(R.scores, recCol);
  const recomb = RECM.reliability - RECM.resolution + RECM.uncertainty + RECM.wbv - RECM.wbc;
  // The ledger's record is read once, when the tab is first shown.
  const ledger = React.useMemo((): React.ReactNode => {
    const LS = ledgerScore(m);
    if (!LS.n) {
      const next = FC.filter((r) => status(m, r).key === "open").map((r) => r.close_time).sort()[0];
      return <p className="pe-empty-state">{`No ledger forecast has resolved yet (0 of ${FC.length}). ${next ? `The first event closes ${utc(next)}; ` : ""}scores appear here once resolution records are appended to the ledger, and only forecasts recorded before each event's close count.`}</p>;
    }
    return (
      <>
        <div className="pe-kpis">
          <Kpi label="Resolved forecasts" value={int(LS.n)} sub={`of ${FC.length}`} />
          <Kpi label="Model Brier" value={fx(LS.brier, 4)} sub={`log loss ${fx(LS.ll, 4)}`} />
          <Kpi label="Market Brier (same set)" value={fx(LS.bMarket, 4)} sub={`${LS.nM} with a two-sided quote`} />
          <Kpi label="Model Brier on that set" value={fx(LS.bModelM, 4)} sub="like-for-like" />
        </div>
        <p className="pe-note">{`${int(LS.n)} resolved forecasts from ${LS.days} release ${LS.days === 1 ? "day" : "days"}. Markets settled by the same report move with the same surprise, so there are far fewer independent observations than forecasts; study M (${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases) is the test, and this is the running record.`}</p>
      </>
    );
  }, [m, FC, MS]);
  const scores = ({ R: R.scores, E: E.scores, M: M.scores })[study] || [];
  return (
    <>
      <section className="pe-card">
        <Head title="Recession study: reliability, computed from the forecasts" badges={["historical", "computed"]} extra={<>
          <label className="pe-field pe-field--inline"><span>Forecast</span><select id="pe-rc-col" value={recCol} onChange={(e) => setRecCol(e.target.value)}>{REC_COLS.filter((c) => rows[0] && c in rows[0]).map((c) => <option key={c} value={c}>{nm(c)}</option>)}</select></label>
          <label className="pe-field pe-field--inline"><span>Bins</span><select id="pe-rc-bins" value={String(bins)} onChange={(e) => setBins(+e.target.value)}><option>5</option><option>10</option><option>20</option></select></label></>} />
        <div className="pe-split pe-split--even">
          <Chart id="pe-rc-chart" deps={[RECM]} spec={() => { const t = theme(); return relSpec(P, [{ name: nm(recCol), color: t.s[0], rows: RECM.rows.map((r) => ({ p: r.meanP, o: r.freq, n: r.n })) }], { counts: true, barW: 0.6 / bins, height: 300 }); }} />
          <div><Chart id="pe-rc-murphy" deps={[RECM]} spec={() => { const t = theme(); return murphySpec([{ name: nm(recCol), color: t.s[0], rel: RECM.reliability, res: RECM.resolution, unc: RECM.uncertainty }]); }} />
            <div id="pe-rc-out">
              <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">{nm(recCol)}</th><th>{`This page (${bins} bins)`}</th><th>Results file</th></tr></thead><tbody>
                <tr><td className="txt">Brier score</td><td>{fx(RECM.brier, 4)}</td><td>{fx(sRow.brier, 4)}</td></tr>
                <tr><td className="txt">Reliability (lower is better)</td><td>{fx(RECM.reliability, 4)}</td><td>{fx(sRow.reliability, 4)}</td></tr>
                <tr><td className="txt">Resolution (higher is better)</td><td>{fx(RECM.resolution, 4)}</td><td>{fx(sRow.resolution, 4)}</td></tr>
                <tr><td className="txt">Uncertainty</td><td>{fx(RECM.uncertainty, 4)}</td><td>{fx(sRow.uncertainty, 4)}</td></tr>
                <tr><td className="txt">Log loss · calibration slope</td><td>{fx(P.logLoss(rp, ry), 4)}</td><td>{`${fx(sRow.log_loss, 4)} · ${fx(sRow.cal_slope, 2)}`}</td></tr>
              </tbody></table></div>
              <p className="pe-note">{`Check: reliability − resolution + uncertainty + within-bin terms (${sgn(RECM.wbv - RECM.wbc, 4)}) = ${fx(recomb, 4)}, the Brier score. Error bars: 95% Wilson intervals; with ${int(RS.oos_events)} recession quarters most bins are thin.`}</p>
            </div></div>
        </div>
      </section>
      <div className="pe-grid">
        <section className="pe-card">
          <Head title="Earnings study: reliability" badges={["historical"]} extra={
            <label className="pe-field pe-field--inline"><span>Forecast</span><select id="pe-ec-col" value={earnCol} onChange={(e) => setEarnCol(e.target.value)}>{uniq((E.reliability || []).map((r) => r.forecast)).map((c) => <option key={c} value={c}>{nm(c)}</option>)}</select></label>} />
          <Chart id="pe-ec-chart" deps={[earnCol]} spec={() => { const t = theme(); return relSpec(P, [{ name: nm(earnCol), color: t.s[0], rows: relRows(E.reliability, earnCol) }], { counts: true, barW: 0.03, height: 300 }); }} />
          <Chart id="pe-ec-murphy" deps={[earnCol]} spec={() => { const t = theme(), s = scoreOf(E.scores, earnCol); return murphySpec([{ name: nm(earnCol), color: t.s[0], rel: s.reliability, res: s.resolution, unc: s.uncertainty }]); }} />
        </section>
        <section className="pe-card">
          <Head title="Macro markets: reliability, market vs model" badges={["historical"]} />
          <Chart id="pe-mc-chart" deps={[]} spec={() => { const t = theme(); return relSpec(P, [{ name: "Market price", color: t.s[0], rows: relRows(M.reliability, "p_market") }, { name: "Model", color: t.s[1], rows: relRows(M.reliability, "p_model") }], { counts: true, barW: 0.03, height: 300 }); }} />
          <Chart id="pe-mc-murphy" deps={[]} spec={() => { const t = theme(), a = scoreOf(M.scores, "p_market"), b = scoreOf(M.scores, "p_model"); return murphySpec([{ name: "Market price", color: t.s[0], rel: a.reliability, res: a.resolution, unc: a.uncertainty }, { name: "Model", color: t.s[1], rel: b.reliability, res: b.resolution, unc: b.uncertainty }]); }} />
        </section>
      </div>
      <div className="pe-grid">
        <section className="pe-card">
          <Head title="Scores by study" badges={["historical"]} extra={<Seg name="cs" items={[["R", "Recession"], ["E", "Earnings"], ["M", "Macro"]]} cur={study} onPick={(v) => setStudy(v as "R" | "E" | "M")} />} />
          <div id="pe-cs-table"><SortTable key={study} id={"cs-" + study} rows={scores} cols={SCORE_COLS} sort={{ key: "log_loss", dir: "asc" }} /></div>
          <p className="pe-note">Log loss in nats (lower is better). Calibration slope: 1 is ideal; below 1, forecasts are too extreme. Click a column to sort.</p>
        </section>
        <section className="pe-card">
          <Head title="Ledger track record" badges={["live"]} />
          {ledger}
        </section>
      </div>
    </>
  );
}

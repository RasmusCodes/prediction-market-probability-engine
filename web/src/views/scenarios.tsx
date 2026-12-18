// 8. Scenario simulator: correlated events and portfolio P&L, a business-cycle Markov chain and an absorbing deal
// pipeline, all computed live with pmpe.js.
import React from "react";
import { Spec, theme } from "../charts";
import { clamp, cls, fx, int, num, pct, usd } from "../format";
import { useModel } from "../model";
import { Chart, Head, Kpi, Seg, Slider } from "../ui";

export type Cell = number | string;
export const MC_NAMES = ["Expansion", "Slowdown", "Recession"];
export const DEAL_NAMES = ["Announced", "Second request", "Cleared", "Blocked", "Closed", "Terminated"];
export const DEAL_P0: Cell[][] = [[0.55, 0.20, 0.22, 0, 0, 0.03], [0, 0.70, 0.18, 0.10, 0, 0.02], [0, 0, 0.30, 0, 0.68, 0.02], [0, 0, 0.10, 0.50, 0, 0.40]];
export const normRows = (Pm: Cell[][]): number[][] => Pm.map((row, i) => {
  const r = row.map((v) => Math.max(0, num(v, 0))), s = r.reduce((a, b) => a + b, 0);
  return s > 0 ? r.map((v) => v / s) : r.map((_, j) => (j === i ? 1 : 0));
});
const rowsOff = (Pm: Cell[][]): boolean => Pm.some((row) => Math.abs(row.reduce((a: number, b) => a + Math.max(0, num(b, 0)), 0) - 1) > 1e-6);
const setCell = (Pm: Cell[][], i: number, j: number, v: string): Cell[][] => Pm.map((row, a) => (a === i ? row.map((x, b) => (b === j ? v : x)) : row));

interface ScEvent { label: string; p: Cell; pos: Cell; price: Cell }

export function Scenarios({ dealP, setDealP }: { dealP: Cell[][]; setDealP: (P: Cell[][]) => void }) {
  return (
    <>
      <Portfolio />
      <div className="pe-grid"><BusinessCycle /><DealPipeline dealP={dealP} setDealP={setDealP} /></div>
    </>
  );
}

function Portfolio() {
  const { P } = useModel();
  const [events, setEvents] = React.useState<ScEvent[]>([{ label: "Event A", p: 0.6, pos: 100, price: 55 }, { label: "Event B", p: 0.5, pos: 100, price: 46 }, { label: "Event C", p: 0.3, pos: -50, price: 33 }]);
  const [rho, setRho] = React.useState(0.4);
  const [n, setN] = React.useState(20000);
  const [seed, setSeed] = React.useState(7);
  const [seedText, setSeedText] = React.useState("7");
  const [fees0, setFees] = React.useState("0");
  const p = events.map((e) => clamp(num(e.p, 0.5), 0.001, 0.999)), pos = events.map((e) => num(e.pos, 0)), price = events.map((e) => clamp(num(e.price, 50), 0, 100) / 100);
  const fees = Math.max(0, num(fees0, 0));
  const key = JSON.stringify([p, pos, price, rho, fees, n, seed]); // labels do not enter the simulation
  const SC = React.useMemo(() => {
    const Rm = p.map((_, i) => p.map((__, j) => (i === j ? 1 : rho)));
    const res = P.portfolioPnl(pos, price, p, Rm, fees, n, seed);
    const counts = new Map<number, number>();
    res.pnl.forEach((v) => { const k = Math.round(v * 100) / 100; counts.set(k, (counts.get(k) || 0) + 1); });
    return { res, counts, n };
  }, [P, key]); // eslint-disable-line react-hooks/exhaustive-deps
  const res = SC.res;
  const analytic = p.reduce((s, pi, j) => s + (pi - price[j]) * pos[j], 0) - fees;
  const edit = (i: number, f: keyof ScEvent, v: string): void => setEvents(events.map((e, j) => (j === i ? { ...e, [f]: v } : e)));
  const spec = (): Spec => {
    const t = theme(), keys = Array.from(SC.counts.keys()).sort((a, b) => a - b);
    return {
      data: [{ type: "bar", x: keys, y: keys.map((k) => (SC.counts.get(k) as number) / SC.n), marker: { color: keys.map((k) => (k >= 0 ? t.pos : t.neg)) }, customdata: keys.map((k) => SC.counts.get(k)), hovertemplate: "P&L $%{x:.2f}: %{y:.1%} (%{customdata} draws)<extra></extra>", showlegend: false }],
      layout: {
        height: 300, bargap: 0.25, xaxis: { title: "P&L ($)", zeroline: true, zerolinecolor: t.axis }, yaxis: { title: "probability", tickformat: ".0%" },
        shapes: [{ type: "line", x0: SC.res.mean, x1: SC.res.mean, yref: "paper", y0: 0, y1: 1, line: { color: t.ink, width: 1.5, dash: "dash" } }, { type: "line", x0: SC.res.q05, x1: SC.res.q05, yref: "paper", y0: 0, y1: 1, line: { color: t.neg, width: 1, dash: "dot" } }],
        annotations: [{ x: SC.res.mean, y: 1, yref: "paper", yanchor: "bottom", text: "mean", showarrow: false, font: { size: 11, color: t.muted } }, { x: SC.res.q05, y: 0.92, yref: "paper", yanchor: "bottom", text: "5%", showarrow: false, font: { size: 11, color: t.muted } }],
      },
    };
  };
  return (
    <section className="pe-card">
      <Head title="Correlated events: portfolio P&L" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">Up to four binary events with a common pairwise correlation (Gaussian copula). Positions are in contracts that pay $1: positive is long YES, negative is short YES. P&L = Σ (outcome − price) × position − fees.</p>
      <div className="pe-toolbar">
        <button type="button" className="pe-btn" data-scadd="1" onClick={() => { if (events.length < 4) setEvents(events.concat([{ label: "Event " + "ABCD"[events.length], p: 0.5, pos: 50, price: 50 }])); }}>Add event</button>
        <label className="pe-field pe-field--inline"><span>Draws</span><select id="pe-sc-n" value={String(n)} onChange={(e) => setN(+e.target.value)}><option value="5000">5,000</option><option value="20000">20,000</option><option value="100000">100,000</option></select></label>
        <label className="pe-field pe-field--inline"><span>Seed</span><input type="number" id="pe-sc-seed" step="1" min="1" value={seedText} onChange={(e) => { setSeedText(e.target.value); setSeed(Math.max(1, Math.round(num(e.target.value, 1)))); }} /></label>
        <button type="button" className="pe-btn" data-scseed="1" onClick={() => { const s = (seed % 2147483646) + 1; setSeed(s); setSeedText(String(s)); }}>New seed</button>
        <label className="pe-field pe-field--inline"><span>Fees ($)</span><input type="number" id="pe-sc-fees" step="1" min="0" value={fees0} onChange={(e) => setFees(e.target.value)} /></label>
      </div>
      <div id="pe-sc-edit"><div className="pe-table-wrap"><table className="pe-table pe-edit"><thead><tr><th className="txt">Event</th><th>P(event)</th><th title="Positive: long YES; negative: short YES (long NO)">Position (contracts)</th><th>Price (¢)</th><th></th></tr></thead><tbody>
        {events.map((e, i) => (
          <tr key={i}>
            <td className="txt"><input type="text" data-sc={`${i}|label`} value={e.label} aria-label={`Event ${i + 1}`} onChange={(ev) => edit(i, "label", ev.target.value)} /></td>
            <td><input type="number" data-sc={`${i}|p`} min="0.001" max="0.999" step="0.01" value={String(e.p)} aria-label="Probability" onChange={(ev) => edit(i, "p", ev.target.value)} /></td>
            <td><input type="number" data-sc={`${i}|pos`} step="10" value={String(e.pos)} aria-label="Position" onChange={(ev) => edit(i, "pos", ev.target.value)} /></td>
            <td><input type="number" data-sc={`${i}|price`} min="0" max="100" step="1" value={String(e.price)} aria-label="Price in cents" onChange={(ev) => edit(i, "price", ev.target.value)} /></td>
            <td>{events.length > 1 ? <button type="button" className="pe-btn pe-btn--x" data-scx={i} aria-label="Remove" onClick={() => setEvents(events.filter((x, j) => j !== i))}>×</button> : null}</td>
          </tr>
        ))}
      </tbody></table></div></div>
      <div className="pe-sliders"><Slider id="sc-rho" label="Pairwise correlation ρ" min={-0.3} max={0.95} step={0.05} value={rho} out={fx(rho, 2)} onChange={setRho} /></div>
      <div className="pe-split pe-split--even">
        <div id="pe-sc-out">
          <div className="pe-kpis">
            <Kpi label="Mean P&L" value={usd(res.mean)} sub={`exact expectation ${usd(analytic)}`} c={cls(res.mean)} />
            <Kpi label="P(loss)" value={pct(res.pLoss, 1)} sub={`${int(n)} draws`} />
            <Kpi label="5% quantile" value={usd(res.q05)} sub={`95% quantile ${usd(res.q95)}`} c={cls(res.q05)} />
            <Kpi label="Expected shortfall (5%)" value={usd(-res.es95)} sub="average of the worst 5% of outcomes" c={cls(-res.es95)} />
            <Kpi label="P(all events)" value={pct(res.pAll, 1)} sub={`independent: ${pct(p.reduce((a, b) => a * b, 1), 1)}`} />
            <Kpi label="P(no event)" value={pct(res.pNone, 1)} sub={`independent: ${pct(p.reduce((a, b) => a * (1 - b), 1), 1)}`} />
          </div>
          <p className="pe-note">Seed <code>{seed}</code>{` · ${int(n)} draws from `}<code>PMPE.portfolioPnl</code>{` (mulberry32 generator, Gaussian copula with pairwise ρ = ${fx(rho, 2)}). The same seed always gives the same numbers.`}</p>
        </div>
        <Chart id="pe-sc-chart" spec={spec} deps={[SC]} />
      </div>
    </section>
  );
}

function Matrix(props: { names: string[]; Pm: Cell[][]; rowNames: string[]; k: string; onEdit: (i: number, j: number, v: string) => void }) {
  return (
    <div className="pe-table-wrap"><table className="pe-table pe-edit pe-matrix"><thead><tr><th className="txt">{"From \\ to"}</th>{props.names.map((n) => <th key={n}>{n}</th>)}</tr></thead><tbody>
      {props.Pm.map((row, i) => (
        <tr key={i}><td className="txt">{props.rowNames[i]}</td>{row.map((v, j) => (
          <td key={j}><input type="number" {...{ [`data-${props.k}`]: `${i}|${j}` }} min="0" max="1" step="0.01" value={String(v)} aria-label={`${props.rowNames[i]} to ${props.names[j]}`} onChange={(e) => props.onEdit(i, j, e.target.value)} /></td>
        ))}</tr>
      ))}
    </tbody></table></div>
  );
}

function BusinessCycle() {
  const { P } = useModel();
  const [Pm0, setPm] = React.useState<Cell[][]>([[0.90, 0.08, 0.02], [0.35, 0.45, 0.20], [0.25, 0.10, 0.65]]);
  const [start, setStart] = React.useState(0);
  const [H, setH] = React.useState(12);
  const Pm = normRows(Pm0), st = start, target = 2;
  const dist: number[][] = [];
  for (let t = 0; t <= H; t++) dist.push(P.matPow(Pm, t)[st]);
  const pi = P.stationary(Pm), hit = st === target ? 1 : P.hittingProb(Pm, st, target, H);
  let eT = NaN;
  if (st !== target) { const P2 = Pm.map((r, i) => (i === target ? r.map((_, j) => (j === target ? 1 : 0)) : r.slice())); const a = P.absorbing(P2, [target]); eT = a.expectedSteps[a.transient.indexOf(st)]; }
  const PH = P.matPow(Pm, H);
  const spec = (): Spec => {
    const t = theme(), xs = dist.map((_, i) => i);
    return {
      data: MC_NAMES.map((n, j) => ({ x: xs, y: dist.map((d) => d[j]), mode: "lines", name: n, line: { color: t.s[j], width: 2 }, hovertemplate: `${n}, quarter %{x}: %{y:.1%}<extra></extra>` })),
      layout: { height: 260, xaxis: { title: "quarters ahead" }, yaxis: { title: "probability", tickformat: ".0%", range: [0, 1] } },
    };
  };
  return (
    <section className="pe-card">
      <Head title="Markov chain: business-cycle states" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">Quarterly transition probabilities (illustrative, not estimated). Rows are the current state; they are rescaled to sum to 1.</p>
      <div id="pe-mc-edit"><Matrix names={MC_NAMES} Pm={Pm0} rowNames={MC_NAMES} k="mc" onEdit={(i, j, v) => setPm(setCell(Pm0, i, j, v))} /></div>
      <div className="pe-toolbar"><span className="pe-label">Start</span><Seg name="mcs" items={MC_NAMES.map((n, i): [number, string] => [i, n])} cur={start} onPick={(v) => setStart(+v)} /></div>
      <div className="pe-sliders"><Slider id="mc-h" label="Horizon" min={1} max={40} step={1} value={H} out={`${H} quarters`} onChange={setH} /></div>
      <Chart id="pe-mc-chart" spec={spec} deps={[JSON.stringify(dist)]} />
      <div id="pe-mc-out">
        {rowsOff(Pm0) ? <p className="pe-note">Rows did not sum to 1 and were rescaled.</p> : null}
        <div className="pe-kpis">
          <Kpi label="Stationary distribution" value={pi.map((v) => pct(v, 0)).join(" / ")} sub={MC_NAMES.join(" / ")} />
          <Kpi label={`P(recession within ${H} quarters)`} value={pct(hit, 1)} sub={`starting in ${MC_NAMES[st].toLowerCase()}`} />
          <Kpi label="Expected quarters to first recession" value={st === target ? "0" : fx(eT, 1)} sub="from the fundamental matrix" />
        </div>
        <h4 className="pe-h4">{`${H}-step transition matrix P`}<sup>{H}</sup></h4>
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">{"From \\ to"}</th>{MC_NAMES.map((n) => <th key={n}>{n}</th>)}</tr></thead><tbody>
          {PH.map((row, i) => <tr key={i}><td className="txt">{MC_NAMES[i]}</td>{row.map((v, j) => <td key={j}>{pct(v, 1)}</td>)}</tr>)}
        </tbody></table></div>
      </div>
    </section>
  );
}

function DealPipeline({ dealP, setDealP }: { dealP: Cell[][]; setDealP: (P: Cell[][]) => void }) {
  const { P } = useModel();
  const T4 = normRows(dealP);
  const Pm = T4.concat([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]);
  const a = P.absorbing(Pm, [4, 5]);
  const spec = (): Spec => {
    const t = theme(), y = a.transient.map((i) => DEAL_NAMES[i]);
    const bar = (j: number, name: string, color: string) => ({ type: "bar", orientation: "h", y, x: a.B.map((r) => r[j]), name, marker: { color }, text: a.B.map((r) => pct(r[j], 0)), textposition: "inside", insidetextanchor: "middle", textfont: { color: "#ffffff", size: 11 }, hovertemplate: `from %{y}: ${name.toLowerCase()} %{x:.1%}<extra></extra>` });
    return { data: [bar(0, "Closed", t.s[0]), bar(1, "Terminated", t.s[1])], layout: { height: 240, barmode: "stack", legend: { traceorder: "normal", orientation: "h", x: 0, y: 1, yanchor: "bottom" }, xaxis: { tickformat: ".0%", range: [0, 1], title: "absorption probability" }, yaxis: { autorange: "reversed", type: "category", showline: false, ticks: "" }, margin: { l: 110, r: 16, t: 30, b: 46 } } };
  };
  return (
    <section className="pe-card">
      <Head title="Absorbing chain: deal pipeline" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">Monthly transitions of a merger from announcement to closing or termination (illustrative). Closed and terminated are absorbing; <code>PMPE.absorbing</code> returns the absorption probabilities B = NR and expected months N·1.</p>
      <div id="pe-deal-edit"><Matrix names={DEAL_NAMES} Pm={dealP} rowNames={DEAL_NAMES.slice(0, 4)} k="deal" onEdit={(i, j, v) => setDealP(setCell(dealP, i, j, v))} /></div>
      <Chart id="pe-deal-chart" spec={spec} deps={[JSON.stringify(a.B)]} />
      <div id="pe-deal-out">
        {rowsOff(dealP) ? <p className="pe-note">Rows did not sum to 1 and were rescaled.</p> : null}
        <div className="pe-kpis pe-kpis--3">
          <Kpi label="P(closes | announced)" value={pct(a.B[0][0], 1)} sub={`terminated ${pct(a.B[0][1], 1)}`} />
          <Kpi label="Expected months to resolution" value={fx(a.expectedSteps[0], 1)} sub="from announcement" />
          <Kpi label="P(closes | second request)" value={pct(a.B[1][0], 1)} sub={`${fx(a.expectedSteps[1], 1)} months to resolution`} />
        </div>
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Start</th><th>P(closed)</th><th>P(terminated)</th><th>Expected months</th>{a.transient.map((j) => <th key={j} title="Expected visits (fundamental matrix N)">{`N: ${DEAL_NAMES[j]}`}</th>)}</tr></thead><tbody>
          {a.transient.map((i, r) => <tr key={i}><td className="txt">{DEAL_NAMES[i]}</td><td>{pct(a.B[r][0], 1)}</td><td>{pct(a.B[r][1], 1)}</td><td>{fx(a.expectedSteps[r], 2)}</td>{a.N[r].map((v, j) => <td key={j}>{fx(v, 2)}</td>)}</tr>)}
        </tbody></table></div>
      </div>
    </section>
  );
}

// 4. Bayesian updating: a beta-binomial rate and the odds form of Bayes' rule, both computed live with pmpe.js.
import React from "react";
import { Spec, narrow, rgba, theme } from "../charts";
import { clamp, cls, fx, get, int, isNum, num, pct, sgn, tf } from "../format";
import { useModel } from "../model";
import { Chart, Head, Kpi, Slider, Tex } from "../ui";

const s2u = (s: number): number => (Math.log(clamp(s, 1, 500)) / Math.log(500)) * 100;
const u2s = (u: number): number => Math.round(Math.exp((u / 100) * Math.log(500)) * 100) / 100;

interface OddsItem { label: string; pEH: string; pEnH: string }

export function Bayes() {
  return <><BetaBinomial /><OddsForm /></>;
}

function BetaBinomial() {
  const { P, E, ebLast } = useModel();
  const [bb, setBb] = React.useState(() => (ebLast
    ? { m: ebLast.a / (ebLast.a + ebLast.b), s: ebLast.a + ebLast.b, n: get<number>(E, "manifest.params.history", 12), k: 10 }
    : { m: 0.6, s: 5, n: 12, k: 10 }));
  const [n0] = React.useState(bb.n); // the note quotes the history length the tab opened with
  const [sPos, setSPos] = React.useState(() => s2u(bb.s)); // where the strength slider sits (log scale)
  const n = Math.round(bb.n), k = Math.min(Math.round(bb.k), n), m = bb.m, s = bb.s;
  const a = m * s, b = (1 - m) * s, post = P.betaPosterior(a, b, k, n), w = s / (s + n);
  const preset = (p: Partial<typeof bb>): void => { const next = Object.assign({}, bb, p); setBb(next); setSPos(s2u(next.s)); };
  const spec = (): Spec => {
    const t = theme();
    const xs: number[] = [];
    for (let i = 1; i < 500; i++) xs.push(i / 500);
    const pr = xs.map((x) => P.betaPdf(x, a, b)), lk = xs.map((x) => P.betaPdf(x, k + 1, n - k + 1)), po = xs.map((x) => P.betaPdf(x, post.a, post.b));
    const peak = Math.max(Math.max(...po), Math.max(...lk));
    const ymax = Math.min(Math.max(Math.max(...pr), peak), 2.2 * peak) * 1.08;
    const bx = [post.lo90].concat(xs.filter((x) => x > post.lo90 && x < post.hi90), [post.hi90]);
    return {
      data: [
        { x: bx, y: bx.map((x) => P.betaPdf(x, post.a, post.b)), fill: "tozeroy", mode: "none", fillcolor: rgba(t.s[2], 0.18), name: "90% credible interval", hoverinfo: "skip" },
        { x: xs, y: pr, mode: "lines", name: `Prior Beta(${fx(a, 2)}, ${fx(b, 2)})`, line: { color: t.s[0], width: 2, dash: "dash" }, hovertemplate: "prior %{y:.2f}<extra></extra>" },
        { x: xs, y: lk, mode: "lines", name: "Likelihood (scaled)", line: { color: t.s[1], width: 2, dash: "dot" }, hovertemplate: "likelihood %{y:.2f}<extra></extra>" },
        { x: xs, y: po, mode: "lines", name: `Posterior Beta(${fx(post.a, 2)}, ${fx(post.b, 2)})`, line: { color: t.s[2], width: 2.5 }, hovertemplate: "posterior %{y:.2f}<extra></extra>" },
      ],
      layout: {
        height: narrow() ? 300 : 340, hovermode: "x unified", xaxis: { title: "θ, the event rate", range: [0, 1], tickformat: ".0%", hoverformat: ".1%" }, yaxis: { title: "density", range: [0, ymax] },
        shapes: [{ type: "line", x0: post.mean, x1: post.mean, yref: "paper", y0: 0, y1: 1, line: { color: t.s[2], width: 1, dash: "dot" } }],
      },
    };
  };
  const formula = n
    ? String.raw`\mathbb{E}[\theta\mid k]=\frac{a+k}{a+b+n}=\underbrace{${tf(w, 3)}}_{w}\times ${tf(m, 3)}+${tf(1 - w, 3)}\times\frac{${k}}{${n}}=${tf(post.mean, 3)}`
    : String.raw`\mathbb{E}[\theta]=\frac{a}{a+b}=${tf(m, 3)}\quad\text{(no data yet)}`;
  return (
    <section className="pe-card">
      <Head title="Beta-binomial: learning a rate from counts" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">{`Prior Beta(a, b) with mean m and strength s = a + b, then k successes in n trials. The posterior is Beta(a + k, b + n − k), and its mean is a weighted average of the prior mean and the observed rate. The default prior is study E's empirical-Bayes prior for firm beat rates${ebLast ? ` (${ebLast.year}: a = ${fx(ebLast.a, 2)}, b = ${fx(ebLast.b, 2)}, fitted on ${int(ebLast.firms)} firms)` : ""}, with ${n0} quarters of history as in the study.`}</p>
      <div className="pe-split">
        <div>
          <div className="pe-sliders pe-sliders--2">
            <Slider id="bb-m" label="Prior mean m" min={0.01} max={0.99} step={0.005} value={bb.m} out={fx(m, 3)} onChange={(v) => setBb({ ...bb, m: v })} />
            <Slider id="bb-s" label="Prior strength s = a + b" min={0} max={100} step={0.5} value={sPos} out={`${fx(s, 2)} (a ${fx(a, 2)}, b ${fx(b, 2)})`} onChange={(v) => { setSPos(v); setBb({ ...bb, s: Math.max(1, u2s(v)) }); }} />
            <Slider id="bb-n" label="Trials n" min={0} max={200} step={1} value={bb.n} out={String(n)} onChange={(v) => setBb({ ...bb, n: v, k: Math.min(bb.k, v) })} />
            <Slider id="bb-k" label="Successes k" min={0} max={n} step={1} value={Math.min(bb.k, n)} out={String(k)} onChange={(v) => setBb({ ...bb, k: v })} />
          </div>
          <div className="pe-row">
            {ebLast ? <button type="button" className="pe-btn" data-bbp="eb" onClick={() => preset({ m: ebLast.a / (ebLast.a + ebLast.b), s: ebLast.a + ebLast.b })}>Study E prior</button> : null}
            <button type="button" className="pe-btn" data-bbp="flat" onClick={() => preset({ m: 0.5, s: 2 })}>Uniform Beta(1, 1)</button>
            <button type="button" className="pe-btn" data-bbp="strong" onClick={() => preset({ s: 100 })}>Confident prior (s = 100)</button>
          </div>
          <div id="pe-bb-out"><div className="pe-kpis pe-kpis--3">
            <Kpi label="Prior mean" value={pct(m, 1)} sub={`worth ${fx(s, 1)} observations`} />
            <Kpi label="Observed rate" value={n ? `${k}/${n} = ${pct(k / n, 1)}` : "no data"} sub="k successes in n trials" />
            <Kpi label="Posterior mean" value={pct(post.mean, 1)} sub={`sd ${pct(post.sd, 1)}`} />
            <Kpi label="90% credible interval" value={`${pct(post.lo90, 1)} – ${pct(post.hi90, 1)}`} sub="equal-tailed" />
            <Kpi label="P(θ > 50%)" value={pct(post.probAbove(0.5), 1)} sub="posterior probability" />
            <Kpi label="Weight on the prior" value={pct(w, 1)} sub="w = s / (s + n)" />
          </div></div>
        </div>
        <div><Chart id="pe-bb-chart" spec={spec} deps={[a, b, k, n, post.a, post.b]} /><div className="pe-formula" id="pe-bb-formula"><Tex src={formula} /></div></div>
      </div>
    </section>
  );
}

function OddsForm() {
  const { P, ES } = useModel();
  const [prior0, setPrior] = React.useState(() => String(isNum(ES.test_beat_rate) ? +ES.test_beat_rate.toFixed(3) : 0.7));
  const [items0, setItems] = React.useState<OddsItem[]>(() => [
    { label: "Upward EPS revisions", pEH: "0.45", pEnH: "0.3" }, { label: "Beat 10 of last 12 quarters", pEH: "0.55", pEnH: "0.35" },
    { label: "Low analyst dispersion", pEH: "0.55", pEnH: "0.45" }]);
  const prior = clamp(num(prior0, 0.5), 0.001, 0.999);
  let clamped = false;
  const items = items0.map((it, i) => {
    const a0 = num(it.pEH, NaN), b0 = num(it.pEnH, NaN);
    const a = clamp(isNum(a0) ? a0 : 0.5, 1e-6, 1), b = clamp(isNum(b0) ? b0 : 0.5, 1e-6, 1);
    if (a !== a0 || b !== b0) clamped = true;
    return { label: it.label || `Evidence ${i + 1}`, llr: Math.log(a / b), a, b };
  });
  const path = P.posteriorPath(prior, items.map((x) => ({ label: x.label, llr: x.llr })));
  let seq = prior;
  items.forEach((x) => { seq = P.bayesBinary(seq, x.a, x.b); });
  const post = path.length ? path[path.length - 1].posterior : prior;
  const edit = (i: number, f: keyof OddsItem, v: string): void => setItems(items0.map((it, j) => (j === i ? { ...it, [f]: v } : it)));
  const spec = (): Spec => {
    const t = theme();
    const x = ["Prior"].concat(path.map((s, i) => `${i + 1}. ${s.label.length > 22 ? s.label.slice(0, 21) + "…" : s.label}`), ["Posterior"]);
    const y = [P.logit(prior)].concat(path.map((s) => s.llr), [0]);
    const text = [pct(prior, 1)].concat(path.map((s) => pct(s.posterior, 1)), [pct(post, 1)]);
    return {
      data: [{
        type: "waterfall", x, y, measure: ["absolute"].concat(path.map(() => "relative"), ["total"]), text, textposition: "outside", cliponaxis: false,
        textfont: { color: t.ink2, size: 11 }, increasing: { marker: { color: t.s[0] } }, decreasing: { marker: { color: t.s[1] } }, totals: { marker: { color: t.muted } },
        connector: { line: { color: t.axis, width: 1, dash: "dot" } }, customdata: [["prior log-odds"]].concat(path.map((s) => [`ln LR ${sgn(s.llr, 3)}`]), [["posterior log-odds"]]),
        hovertemplate: "%{x}<br>%{customdata[0]}<br>probability after: %{text}<extra></extra>", showlegend: false,
      }],
      layout: { height: narrow() ? 320 : 330, xaxis: { type: "category", tickangle: narrow() ? -30 : 0 }, yaxis: { title: "log-odds (nats)", zeroline: true, zerolinecolor: t.axis }, margin: { l: 56, r: 12, t: 30, b: 60 } },
    };
  };
  const pathKey = JSON.stringify([prior, path.map((s) => [s.label, s.llr])]);
  return (
    <section className="pe-card">
      <Head title="Odds form: one piece of evidence at a time" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">Each item multiplies the odds by its likelihood ratio P(E | H) / P(E | not H); on the log-odds scale it adds λ = ln LR. The default prior is study E's test-period beat rate; the evidence items are illustrative.</p>
      <div className="pe-toolbar">
        <label className="pe-field pe-field--inline"><span>Prior P(H)</span><input type="number" id="pe-od-prior" min="0.001" max="0.999" step="0.01" value={prior0} onChange={(e) => setPrior(e.target.value)} /></label>
        <button type="button" className="pe-btn" data-odadd="1" onClick={() => { if (items0.length < 8) setItems(items0.concat([{ label: `Evidence ${items0.length + 1}`, pEH: "0.6", pEnH: "0.4" }])); }}>Add evidence</button>
      </div>
      <div id="pe-od-edit"><div className="pe-table-wrap"><table className="pe-table pe-edit"><thead><tr><th className="txt">Evidence</th><th>P(E | H)</th><th>P(E | not H)</th><th>LR</th><th></th></tr></thead><tbody>
        {items0.map((it, i) => (
          <tr key={i}>
            <td className="txt"><input type="text" data-od={`${i}|label`} value={it.label} aria-label={`Evidence ${i + 1}`} onChange={(e) => edit(i, "label", e.target.value)} /></td>
            <td><input type="number" data-od={`${i}|pEH`} min="0.001" max="1" step="0.01" value={it.pEH} aria-label="P(E given H)" onChange={(e) => edit(i, "pEH", e.target.value)} /></td>
            <td><input type="number" data-od={`${i}|pEnH`} min="0.001" max="1" step="0.01" value={it.pEnH} aria-label="P(E given not H)" onChange={(e) => edit(i, "pEnH", e.target.value)} /></td>
            <td className="mono" data-od-lr={i}>{fx(Math.exp(items[i].llr), 2)}</td>
            <td>{items0.length > 1 ? <button type="button" className="pe-btn pe-btn--x" data-odx={i} aria-label="Remove" onClick={() => setItems(items0.filter((x, j) => j !== i))}>×</button> : null}</td>
          </tr>
        ))}
      </tbody></table></div></div>
      <Chart id="pe-od-chart" spec={spec} deps={[pathKey]} />
      <div id="pe-od-table">
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th>#</th><th className="txt">Evidence</th><th>Likelihood ratio</th><th>λ = ln LR</th><th>P(H) before</th><th>P(H) after</th></tr></thead><tbody>
          {path.map((s, i) => <tr key={i}><td>{i + 1}</td><td className="txt">{s.label}</td><td>{fx(Math.exp(s.llr), 3)}</td><td className={cls(s.llr)}>{sgn(s.llr, 3)}</td><td>{pct(s.prior, 1)}</td><td><b>{pct(s.posterior, 1)}</b></td></tr>)}
        </tbody></table></div>
        <p className="pe-note">{`Prior ${pct(prior, 1)} (log-odds ${sgn(P.logit(prior), 3)}) plus Σλ = ${sgn(path.reduce((sum, x) => sum + x.llr, 0), 3)} gives ${pct(post, 2)}. Check: applying Bayes' theorem in probability form, one item at a time, gives ${pct(seq, 2)}.${clamped ? " Some inputs were outside (0, 1] and were clamped." : ""}`}</p>
      </div>
    </section>
  );
}

// 5. Evidence tree: evidence items in dependence groups, real public headlines as evidence, and the merger-approval
// Bayesian network with its variable-elimination trace.
import React from "react";
import { provenance, saveFile, toCSV } from "../download";
import type { BayesNet, Grouped } from "../engine";
import { MINUS, cents, clamp, cls, fx, get, int, isNum, num, pct, pp, sgn, tf, utc } from "../format";
import { useModel } from "../model";
import type { NewsHeadline } from "../types";
import { Head, Kpi, Seg, Slider, useBoxWidth } from "../ui";

// ------------------------------------------------------------------ evidence items and dependence groups
interface EtItem { label: string; pEH: string; pEnH: string; llr: number; llrText: string; group: string; rho: string }
interface EvItem { label: string; llr: number; group: string; rho: number }

const etItem = (label: string, pEH: string, pEnH: string, llr: number, group: string, rho: string): EtItem =>
  ({ label, pEH, pEnH, llr, llrText: tf(num(llr, 0), 3), group, rho });

export function Evidence() {
  return <><EvidenceItems /><NewsCard /><BayesNetCard /></>;
}

function EvidenceItems() {
  const { P } = useModel();
  const [prior0, setPrior] = React.useState("0.15");
  const [its, setIts] = React.useState<EtItem[]>(() => [
    etItem("Yield curve inverted", "", "", 0.9, "rates", "0.6"),
    etItem("Futures price rate cuts", "", "", 0.5, "rates", "0.6"),
    etItem("Sahm rule triggered", "0.6", "0.15", Math.log(4), "labor", "0.5"),
    etItem("Initial claims up y/y", "", "", 0.6, "labor", "0.5"),
    etItem("Survey: GDP decline likely", "", "", 0.7, "", "0"),
  ]);
  const prior = clamp(num(prior0, 0.5), 0.001, 0.999);
  const items: EvItem[] = its.map((it, i) => ({ label: it.label || `Evidence ${i + 1}`, llr: num(it.llr, 0), group: String(it.group || "").trim(), rho: clamp(num(it.rho, 0), 0, 0.99) }));
  const res = P.groupedEvidence(items.map((it) => ({ llr: it.llr, group: it.group, rho: it.rho })));
  const lp = P.logit(prior), naive = P.expit(lp + res.naiveLlr), adj = P.expit(lp + res.totalLlr);
  const nEff = res.groups.reduce((s, g) => s + g.effectiveSources, 0);
  const edit = (i: number, f: keyof EtItem, v: string): void => setIts(its.map((it0, j) => {
    if (j !== i) return it0;
    const it = { ...it0 };
    if (f === "label" || f === "group" || f === "rho") it[f] = v;
    else if (f === "llr") { it.llr = num(v, 0); it.llrText = v; it.pEH = ""; it.pEnH = ""; }
    else if (f === "pEH" || f === "pEnH") {
      it[f] = v;
      const a = num(it.pEH, NaN), b = num(it.pEnH, NaN);
      if (a > 0 && a <= 1 && b > 0 && b <= 1) { it.llr = Math.log(a / b); it.llrText = tf(it.llr, 3); }
    }
    return it;
  }));
  // Adding or removing a row redraws the editor, which shows every λ to three decimals again.
  const redrawn = (list: EtItem[]): EtItem[] => list.map((it) => ({ ...it, llrText: tf(num(it.llr, 0), 3) }));
  return (
    <section className="pe-card">
      <Head title="Evidence items and dependence groups" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">Give each item a log-likelihood ratio λ, directly or from P(E | H) and P(E | not H). Items in the same group share information: k items with average correlation ρ count as k / (1 + (k − 1)ρ) independent ones, so the group's summed λ is scaled by 1 / (1 + (k − 1)ρ) (<code>PMPE.groupedEvidence</code>).</p>
      <div className="pe-toolbar">
        <label className="pe-field pe-field--inline"><span>Prior P(H)</span><input type="number" id="pe-et-prior" min="0.001" max="0.999" step="0.01" value={prior0} onChange={(e) => setPrior(e.target.value)} /></label>
        <button type="button" className="pe-btn" data-etadd="1" onClick={() => { setIts(redrawn(its.length < 10 ? its.concat([etItem(`Evidence ${its.length + 1}`, "", "", 0.5, "", "0.5")]) : its)); }}>Add evidence</button>
      </div>
      <div id="pe-et-edit"><div className="pe-table-wrap"><table className="pe-table pe-edit"><thead><tr><th className="txt">Evidence</th><th>P(E | H)</th><th>P(E | not H)</th><th>λ = ln LR</th><th className="txt">Group</th><th>ρ in group</th><th></th></tr></thead><tbody>
        {its.map((it, i) => (
          <tr key={i} data-row={i}>
            <td className="txt"><input type="text" data-et={`${i}|label`} value={it.label} aria-label={`Evidence ${i + 1}`} onChange={(e) => edit(i, "label", e.target.value)} /></td>
            <td><input type="number" data-et={`${i}|pEH`} min="0.001" max="1" step="0.01" value={it.pEH} placeholder="–" aria-label="P(E given H)" onChange={(e) => edit(i, "pEH", e.target.value)} /></td>
            <td><input type="number" data-et={`${i}|pEnH`} min="0.001" max="1" step="0.01" value={it.pEnH} placeholder="–" aria-label="P(E given not H)" onChange={(e) => edit(i, "pEnH", e.target.value)} /></td>
            <td><input type="number" data-et={`${i}|llr`} step="0.05" value={it.llrText} aria-label="log-likelihood ratio" onChange={(e) => edit(i, "llr", e.target.value)} /></td>
            <td className="txt"><input type="text" data-et={`${i}|group`} value={it.group} placeholder="none" aria-label="Dependence group" onChange={(e) => edit(i, "group", e.target.value)} /></td>
            <td><input type="number" data-et={`${i}|rho`} min="0" max="0.99" step="0.05" value={it.rho} aria-label="Within-group correlation" onChange={(e) => edit(i, "rho", e.target.value)} /></td>
            <td>{its.length > 1 ? <button type="button" className="pe-btn pe-btn--x" data-etx={i} aria-label="Remove" onClick={() => setIts(redrawn(its.filter((x, j) => j !== i)))}>×</button> : null}</td>
          </tr>
        ))}
      </tbody></table></div></div>
      <div id="pe-et-out"><div className="pe-kpis">
        <Kpi label="Naive posterior" value={pct(naive, 1)} sub={`Σλ ${sgn(res.naiveLlr, 3)}, every item independent`} />
        <Kpi label="Dependence-adjusted" value={pct(adj, 1)} sub={`Σλ ${sgn(res.totalLlr, 3)} after group weights`} />
        <Kpi label="Double counting removed" value={sgn(res.doubleCount, 3) + " nats"} sub={`${pct(naive - adj, 1)} of probability`} />
        <Kpi label="Effective sources" value={fx(nEff, 2)} sub={`from ${items.length} items in ${res.groups.length} groups`} />
      </div></div>
      <EvTree prior={prior} items={items} res={res} naive={naive} adj={adj} />
      <p className="pe-legend"><span><i className="pe-sw" style={{ background: "var(--s1)" }} />λ for H</span><span><i className="pe-sw" style={{ background: "var(--s2)" }} />λ against H</span><span><i className="pe-sw pe-sw--naive" />group sum, counted naively</span><span><i className="pe-sw pe-sw--thin" style={{ background: "var(--s1)" }} />group after dependence adjustment</span></p>
    </section>
  );
}

interface TRow { lvl: number; kind: "prior" | "item" | "group" | "post"; label: string; meta?: string; val?: number; adj?: number; solo?: boolean; y: number; cy: number }

function EvTree(props: { prior: number; items: EvItem[]; res: Grouped; naive: number; adj: number }) {
  const { P } = useModel();
  const ref = React.useRef<HTMLDivElement>(null);
  const W = useBoxWidth(ref);
  let svg: React.ReactNode = null;
  if (W) {
    const { items, res } = props;
    const rows: TRow[] = [{ lvl: 0, kind: "prior", label: `Prior P(H) = ${pct(props.prior, 1)}`, meta: `log-odds ${sgn(P.logit(props.prior), 2)}`, y: 0, cy: 0 }];
    res.groups.forEach((g) => {
      const members = items.filter((it, i) => (it.group || "_solo" + i) === g.group);
      if (String(g.group).startsWith("_solo")) rows.push({ lvl: 1, kind: "item", label: members[0] ? members[0].label : "", val: g.sumLlr, solo: true, y: 0, cy: 0 });
      else {
        rows.push({ lvl: 1, kind: "group", label: `Group “${g.group}”`, meta: `k ${g.k} · ρ ${fx(g.rho, 2)} · n_eff ${fx(g.effectiveSources, 2)} · Σλ ${sgn(g.sumLlr, 2)} → ${sgn(g.adjustedLlr, 2)}`, val: g.sumLlr, adj: g.adjustedLlr, y: 0, cy: 0 });
        members.forEach((mm) => rows.push({ lvl: 2, kind: "item", label: mm.label, val: mm.llr, y: 0, cy: 0 }));
      }
    });
    rows.push({ lvl: 0, kind: "post", label: `Posterior: naive ${pct(props.naive, 1)} · dependence-adjusted ${pct(props.adj, 1)}`, y: 0, cy: 0 });
    const valW = 58, barX1 = W - valW - 6, barX0 = Math.max(W * 0.5, barX1 - 300), labW = barX0 - 10;
    const maxAbs = Math.max(0.5, ...rows.filter((r) => isNum(r.val)).map((r) => Math.abs(r.val as number)));
    const anyNeg = rows.some((r) => isNum(r.val) && r.val < 0);
    const zero = anyNeg ? (barX0 + barX1) / 2 : barX0 + 2;
    const scale = (anyNeg ? (barX1 - barX0) / 2 - 4 : barX1 - barX0 - 6) / maxAbs;
    const rh = (r: TRow): number => (r.kind === "group" ? 44 : 30);
    let y = 6;
    rows.forEach((r) => { r.y = y; r.cy = y + (r.kind === "group" ? 14 : rh(r) / 2); y += rh(r); });
    const H = y + 6;
    const fit = (s: string, px: number): string => { const n = Math.max(4, Math.floor(px / 6.7)); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
    const els: React.ReactNode[] = [<line key="zero" className="zero" x1={zero} x2={zero} y1={rows[0].y + rh(rows[0])} y2={rows[rows.length - 1].y} />];
    rows.forEach((r, i) => {
      const x = 8 + r.lvl * 18;
      if (r.lvl > 0) {
        let p = i - 1;
        while (p >= 0 && rows[p].lvl !== r.lvl - 1) p--;
        if (p >= 0) { const px = 8 + rows[p].lvl * 18 + 5, py = rows[p].kind === "group" ? rows[p].y + 39 : rows[p].cy + 7; els.push(<path key={`ln${i}`} className="ln" d={`M${px},${py} V${r.cy} H${x - 3}`} />); }
      }
      const bold = r.kind !== "item";
      if (r.kind === "post") els.push(<line key={`sep${i}`} className="sep" x1="0" x2={W} y1={r.y} y2={r.y} />);
      els.push(<text key={`lbl${i}`} className={bold ? "lbl b" : "lbl"} x={x} y={r.kind === "group" ? r.y + 18 : r.cy + 4}>{fit(r.label, r.kind === "post" || r.kind === "prior" ? W - x - 10 : labW - x)}</text>);
      if (r.meta) els.push(<text key={`meta${i}`} className="meta" x={r.kind === "prior" ? W - 6 : x} y={r.kind === "group" ? r.y + 34 : r.cy + 4} textAnchor={r.kind === "prior" ? "end" : "start"}>{fit(r.meta, r.kind === "prior" ? 160 : labW - x + (barX1 - barX0) - 10)}</text>);
      if (isNum(r.val)) {
        const w = Math.abs(r.val) * scale, bx = r.val >= 0 ? zero : zero - w;
        if (r.kind === "group") {
          const ad = r.adj as number;
          els.push(<rect key={`nv${i}`} className="naive" x={bx} y={r.cy - 8} width={Math.max(w, 1)} height="16" rx="3" />);
          const wa = Math.abs(ad) * scale, ax = ad >= 0 ? zero : zero - wa;
          els.push(<rect key={`ad${i}`} className={ad >= 0 ? "pos" : "neg"} x={ax} y={r.cy - 4} width={Math.max(wa, 1)} height="8" rx="2" />);
          els.push(<text key={`val${i}`} className="val b" x={W - 6} y={r.cy + 4} textAnchor="end">{sgn(ad, 2)}</text>);
        } else {
          els.push(<rect key={`bar${i}`} className={r.val >= 0 ? "pos" : "neg"} x={bx} y={r.cy - 5} width={Math.max(w, 1)} height="10" rx="2" />);
          els.push(<text key={`val${i}`} className="val" x={W - 6} y={r.cy + 4} textAnchor="end">{sgn(r.val, 2)}</text>);
        }
      }
    });
    svg = <svg className="pe-svg pe-tree" viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label="Evidence tree: prior, dependence groups and items with their log-likelihood ratios">{els}</svg>;
  }
  return <div id="pe-et-tree" className="pe-svgbox" ref={ref}>{svg}</div>;
}

// ------------------------------------------------------------------ public news as evidence (results/news/example.json)
const NW_LR: [number, string][] = [[1 / 3, "1/3"], [0.5, "1/2"], [2 / 3, "2/3"], [1, "1"], [1.5, "1.5"], [2, "2"], [3, "3"]];
/** GDELT stores titles tokenized ("2 . 7 pct", "6 %,"); close the gaps for display only (downloads keep the stored text). */
const tidy = (t: unknown): string => String(t || "").replace(/\s+([.,:;?!%)])/g, "$1").replace(/([($])\s+/g, "$1").replace(/(\d)\.\s+(\d)/g, "$1.$2").replace(/(\d),\s+(\d{3})\b/g, "$1,$2");
function NwLink({ it }: { it: { url?: string; publisher?: string } }) {
  return /^https?:\/\//i.test(it.url || "") ? <a href={it.url} target="_blank" rel="noopener noreferrer">{it.publisher || it.url}</a> : <>{it.publisher || ""}</>;
}
interface NwState { lr: Record<string, number>; base: "market" | "model"; rs: number; rb: number; phi: number }

function NewsCard() {
  const m = useModel();
  const { P, D } = m;
  const NW = D.news && Array.isArray(D.news.items) ? D.news : null;
  const phiDefault = (base: string): number => (base === "market" ? num(get(NW, "already_priced_default", 0.95), 0.95) : 0);
  const [nw, setNw] = React.useState<NwState>(() => ({ lr: {}, base: "market", rs: 0.9, rb: 0, phi: phiDefault("market") }));
  if (!NW) return <section className="pe-card"><Head title="Public news as evidence" badges={["descriptive", "computed"]} /><p className="pe-note">The news example is not in this data bundle.</p></section>;
  const ev = NW.event || {}, pit = NW.point_in_time || {}, dropped = NW.dropped_examples || [];
  const smap = new Map<number, NewsHeadline[]>(); // stories in order of first appearance, each with its copies
  NW.items.forEach((it) => { if (!smap.has(it.story)) smap.set(it.story, []); (smap.get(it.story) as NewsHeadline[]).push(it); });
  const st = Array.from(smap, ([story, items]) => ({ story, items }));
  const big = st.reduce((a, b) => (b.items.length > a.items.length ? b : a), st[0] || { story: 0, items: [] });
  const settled = String(ev.settlement || "").replace(/(^|\s)-(\d)/g, "$1" + MINUS + "$2");
  const lrOf = (story: number | string): number => num(nw.lr[String(story)], 1);
  const compute = () => { // LR 1 = says nothing about the question: not assessed, no weight (as in pmpe.news)
    const base = nw.base === "model" ? num(ev.model_p, NaN) : num(ev.market_mid, NaN);
    const items = NW.items.map((it) => { const lr = lrOf(it.story); return { story: it.story, llr: lr === 1 ? null : Math.log(lr) }; });
    const r = P.newsEvidence(items, nw.rs, nw.rb, nw.phi), lb = P.logit(base);
    return Object.assign(r, { base, naive: P.expit(lb + r.naiveLlr), once: P.expit(lb + r.newsLlr), post: P.expit(lb + r.incrementalLlr), nScored: items.filter((x) => x.llr != null).length });
  };
  const r = compute(), market = nw.base === "market";
  const byStory = new Map(r.stories.map((s) => [s.story, s]));
  const download = (fmt: "csv" | "json"): void => { // the JSON is an items file for `python -m pmpe.news combine`, which reproduces these numbers
    const items = NW.items.map((it) => { const lr = lrOf(it.story), o: Record<string, unknown> = Object.assign({}, it); if (lr !== 1) o.lr = lr; return o; });
    const prov = Object.assign(provenance(m, "news"), {
      dataset: "pmpe_news_evidence", news_source: NW.source || "", news_query: NW.query || "",
      news_url: get(NW, "fetched.url", ""), news_retrieved_utc: get(NW, "fetched.retrieved_utc", ""), news_sha256: get(NW, "fetched.sha256", ""),
      news_terms: get(NW, "fetched.terms", ""), event: ev.ticker || "", ledger_seq: ev.seq, as_of: ev.as_of || "",
    });
    if (fmt === "csv") {
      const pc: Record<string, unknown> = {};
      Object.keys(prov).forEach((k) => { pc["_" + k] = (prov as Record<string, unknown>)[k]; });
      saveFile("pmpe_news_evidence.csv", toCSV(items.map((it) => Object.assign({ story: it.story, published_utc: it.published_utc, publisher: it.publisher, title: it.title, url: it.url, lr: it.lr == null ? 1 : it.lr, id: it.id }, pc)), Object.keys(pc)), "text/csv");
      return;
    }
    const start = nw.base === "model" ? `--prior ${r.base}` : `--market-mid ${r.base}`;
    saveFile("pmpe_news_evidence.json", JSON.stringify({
      schema: "pmpe.news-items/1", provenance: prov,
      settings: { as_of: ev.as_of, start: r.base, start_kind: nw.base === "model" ? "model forecast" : "market mid", rho_story: nw.rs, rho_between: nw.rb, already_priced: nw.phi, threshold: NW.threshold },
      reproduce: `python -m pmpe.news combine pmpe_news_evidence.json --as-of ${ev.as_of} ${start} --already-priced ${nw.phi} --rho-story ${nw.rs} --rho-between ${nw.rb} --threshold ${NW.threshold}`,
      result: { naive_llr: r.naiveLlr, story_llr: r.storyLlr, news_llr: r.newsLlr, incremental_llr: r.incrementalLlr, posterior_naive: r.naive, posterior_without_market_discount: r.once, posterior: r.post },
      items,
    }, null, 2), "application/json");
  };
  return (
    <section className="pe-card" id="pe-news">
      <Head title="Public news as evidence" badges={["descriptive", "computed"]} extra={
        <span className="pe-dl"><button type="button" className="pe-btn pe-btn--sm" data-nwdl="csv" onClick={() => download("csv")}>CSV</button><button type="button" className="pe-btn pe-btn--sm" data-nwdl="json" onClick={() => download("json")}>JSON</button></span>} />
      <p className="pe-note pe-card__note">{`Real headlines from the ${NW.source || "news search"} for `}<code>{NW.query || ""}</code>{`, fetched ${utc(get(NW, "fetched.retrieved_utc", ""))}, as they stood before live-ledger forecast #${ev.seq == null ? "" : ev.seq}: `}<b>{ev.question || ev.ticker || ""}</b>{" ("}<code>{ev.ticker || ""}</code>{`), recorded ${utc(ev.as_of)}. Only titles, links, publishers and times are stored. Score a story with a likelihood ratio LR = P(story | YES) / P(story | NO); LR 1 means it says nothing about the question and gives it no weight. The copies of one story count as k / (1 + (k − 1)ρ) items and the stories as one group with correlation ρ between them. When the market price is the start, only the share 1 − φ of the news is new, because the price already reflects public news (`}<code>PMPE.newsEvidence</code>, the port of <code>pmpe.news</code>).</p>
      <div className="pe-kpis">
        <Kpi label="Headlines fetched" value={int(pit.n_fetched)} sub={`search window from ${utc((NW.window || [])[0])}`} />
        <Kpi label="Published before the forecast" value={int(pit.kept)} sub="the only ones used" />
        <Kpi label="Dropped as too late" value={int(pit.dropped_published_at_or_after)} sub={`published at or after ${utc(pit.as_of)}${pit.dropped_undated ? `; ${int(pit.dropped_undated)} undated` : ""}`} c={pit.dropped_published_at_or_after ? "neg" : ""} />
        <Kpi label="Stories" value={int(st.length)} sub={big.items.length > 1 ? `largest: ${big.items.length} copies of one report` : "no story has copies"} />
      </div>
      {dropped.length ? <details><summary className="pe-note">{`Headlines the point-in-time filter dropped (${int(dropped.length)} of ${int(pit.dropped_published_at_or_after)} shown)`}</summary>
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Published (UTC)</th><th className="txt">Headline</th><th className="txt">Publisher</th></tr></thead><tbody>
          {dropped.map((d, i) => <tr key={i}><td className="txt mono">{utc(d.published_utc).replace(/ UTC$/, "")}</td><td className="txt wrap">{tidy(d.title)}</td><td className="txt"><NwLink it={d} /></td></tr>)}
        </tbody></table></div>
        <p className="pe-note">The search asked for articles up to the forecast time and still returned these; some report the result. Without the filter they would leak the answer into the forecast.</p></details> : null}
      <div className="pe-toolbar"><span className="pe-label">Start from</span>
        <Seg name="nwbase" items={[["market", `market mid ${pct(ev.market_mid, 1)}`], ["model", `model ${pct(ev.model_p, 1)}`]]} cur={nw.base} onPick={(b) => setNw({ ...nw, base: b, phi: phiDefault(b) })} />
        {big.items.length > 1 ? <button type="button" className="pe-btn" data-nwdemo={big.story} onClick={() => setNw({ ...nw, lr: { [String(big.story)]: 2 } })}>{`Example: score the ${big.items.length} copies of story ${big.story + 1} at LR 2`}</button> : null}
        <button type="button" className="pe-btn" data-nwreset="1" onClick={() => setNw({ ...nw, lr: {} })}>Set every story to LR 1</button>
      </div>
      <div className="pe-sliders">
        <Slider id="nw-rs" label="ρ between copies of a story" min={0} max={1} step={0.05} value={nw.rs} out={fx(nw.rs, 2)} onChange={(v) => setNw({ ...nw, rs: num(v, 0.9) })} />
        <Slider id="nw-rb" label="ρ between stories" min={0} max={1} step={0.05} value={nw.rb} out={fx(nw.rb, 2)} onChange={(v) => setNw({ ...nw, rb: num(v, 0) })} />
        <Slider id="nw-phi" label="φ, share already in the start price" min={0} max={1} step={0.01} value={nw.phi} out={fx(nw.phi, 2)} onChange={(v) => setNw({ ...nw, phi: num(v, 0.95) })} />
      </div>
      <div id="pe-nw-out"><div className="pe-kpis">
        <Kpi label="Start" value={pct(r.base, 1)} sub={market ? `market mid (bid ${cents(ev.bid, 0)} / ask ${cents(ev.ask, 0)})` : "model forecast in the ledger"} />
        <Kpi label="Every copy counted" value={pct(r.naive, 1)} sub={r.nScored ? `Σλ ${sgn(r.naiveLlr, 3)} from ${r.nScored} scored headline${r.nScored === 1 ? "" : "s"}` : "no story scored yet"} />
        <Kpi label="Copies counted once" value={pct(r.once, 1)} sub={`λ ${sgn(r.newsLlr, 3)} from ${r.nStoriesAssessed} scored stor${r.nStoriesAssessed === 1 ? "y" : "ies"}`} />
        <Kpi label={market ? "After the market overlap" : "Posterior"} value={pct(r.post, 1)} sub={`${pct(1 - nw.phi, 0)} of λ is new: ${sgn(r.incrementalLlr, 3)}`} />
      </div></div>
      <div className="pe-table-wrap"><table className="pe-table pe-edit"><thead><tr><th>Story</th><th className="txt">First seen (UTC)</th><th className="txt">Headline and publishers</th><th>Copies</th><th>LR</th><th title="Sum of ln LR over the copies">Σλ, every copy</th><th title="After the correlation between copies">λ, copies once</th></tr></thead><tbody>
        {st.map(({ story, items }) => {
          const t = items.map((it) => it.published_utc).filter(Boolean).sort()[0], s = byStory.get(story);
          return (
            <tr key={story}>
              <td>{story + 1}</td>
              <td className="txt mono">{utc(t).replace(/ UTC$/, "")}</td>
              <td className="txt wrap">{tidy(items[0].title)}<br /><small>{items.map((it, j) => <React.Fragment key={j}>{j ? " · " : ""}<NwLink it={it} /></React.Fragment>)}</small></td>
              <td>{items.length}</td>
              <td><select data-nwlr={story} style={{ minWidth: "4.5em" }} aria-label={`Likelihood ratio for story ${story + 1}`} value={String(lrOf(story))}
                onChange={(e) => setNw({ ...nw, lr: { ...nw.lr, [String(story)]: num(e.target.value, 1) } })}>{NW_LR.map(([v, l]) => <option key={l} value={String(v)}>{l}</option>)}</select></td>
              <td id={`pe-nw-sum-${story}`} className={s && s.kAssessed ? cls(s.sumLlr) : undefined}>{s && s.kAssessed ? sgn(s.sumLlr, 3) : "–"}</td>
              <td id={`pe-nw-adj-${story}`} className={s && s.kAssessed ? cls(s.adjustedLlr) : undefined}>{s && s.kAssessed ? sgn(s.adjustedLlr, 3) : "–"}</td>
            </tr>
          );
        })}
      </tbody></table></div>
      <p className="pe-note">{`Most of these headlines are not about US CPI: a keyword search also returns other countries' price indices, foreign central-bank decisions and general market news, and LR 1 is the right score for those. Copies are merged only when their titles nearly match, so different reports of one event stay separate stories; ρ between stories is the dial for that overlap. The default φ = ${fx(phiDefault("market"), 2)} comes from study M, where public nowcasts kept a weight of about 0.05 next to Kalshi prices; no study here measures φ for news. This contract settled ${num(ev.outcome, NaN) >= 0.5 ? "YES" : "NO"} (${settled}); one event cannot show whether scoring headlines helps.`}</p>
    </section>
  );
}

// ------------------------------------------------------------------ merger-approval Bayesian network
type Marg = Record<string, { prior: number[]; post: number[] }>;

function BayesNetCard() {
  const { P, BN } = useModel();
  const net = BN.network, tr = BN.example_trace || {};
  const [bn, setBn] = React.useState<Record<string, number>>(() => {
    const ev: Record<string, number> = {};
    if (net) Object.entries(tr.evidence || {}).forEach(([k, s]) => { const n = net.nodes.find((x) => x.name === k); if (n && n.states.indexOf(s) >= 0) ev[k] = n.states.indexOf(s); });
    return ev;
  });
  const traceCheck = React.useMemo((): React.ReactNode => {
    if (!(net && tr.query)) return "";
    const evIdx: Record<string, number> = {};
    Object.entries(tr.evidence || {}).forEach(([k, s]) => { const n = net.nodes.find((x) => x.name === k); if (n) evIdx[k] = n.states.indexOf(s); });
    const live = P.bnQuery(net, tr.query, evIdx), r = tr.result || [];
    const ok = r.length === live.dist.length && r.every((v, i) => Math.abs(v - live.dist[i]) < 1e-9) && Math.abs(live.pEvidence - (tr.p_evidence as number)) < 1e-9;
    return <>{`Normalizing the last factor by P(evidence) = ${fx(tr.p_evidence, 6)} gives P(${tr.query} | ${Object.entries(tr.evidence || {}).map(([k, s]) => `${k} = ${s}`).join(", ")}) = [${r.map((v) => fx(v, 4)).join(", ")}]. Exact enumeration in your browser (`}<code>PMPE.bnQuery</code>{`): [${live.dist.map((v) => fx(v, 4)).join(", ")}], P(evidence) = ${fx(live.pEvidence, 6)} `}{ok ? <span className="pos">✓ identical</span> : <span className="neg">differs</span>}.</>;
  }, [P, net, tr]);
  const fmtF = (v: unknown): string => (Array.isArray(v) ? "[" + v.map(fmtF).join(", ") + "]" : isNum(v) ? v.toFixed(4) : String(v));
  const evText = Object.entries(tr.evidence || {}).map(([k, s]) => `${k} = ${s}`).join(", ");
  let body: React.ReactNode = <p className="pe-note">The network is not in this data bundle.</p>;
  if (net) {
    const pe = P.bnQuery(net, net.nodes[0].name, bn).pEvidence;
    const BNM: Marg = {};
    net.nodes.forEach((n) => { BNM[n.name] = { prior: P.bnQuery(net, n.name, {}).dist, post: pe > 0 ? P.bnQuery(net, n.name, bn).dist : n.states.map(() => NaN) }; });
    const q = "closes" in BNM ? "closes" : net.nodes[net.nodes.length - 1].name, qn = net.nodes.find((n) => n.name === q) as BayesNet["nodes"][number], last = qn.states.length - 1;
    const pick = (name: string, v: string): void => { const next = { ...bn }; if (v === "-1") delete next[name]; else next[name] = +v; setBn(next); };
    body = (
      <>
        <div className="pe-split">
          <div>
            <div className="pe-bn-ctl">{net.nodes.map((n) => (
              <div className="pe-bn-row" key={n.name}><span>{n.name.replace(/_/g, " ")}</span>
                <div className="pe-seg" role="group" aria-label={n.name}>
                  {[["-1", "unknown"]].concat(n.states.map((s, i) => [String(i), s])).map(([v, l]) => (
                    <button key={v} type="button" data-bn={`${n.name}|${v}`} aria-pressed={(n.name in bn ? String(bn[n.name]) : "-1") === v} onClick={() => pick(n.name, v)}>{l}</button>
                  ))}
                </div>
              </div>
            ))}</div>
            <Dag net={net} ev={bn} marg={BNM} />
          </div>
          <div id="pe-bn-out">
            <div className="pe-kpis pe-kpis--3">
              <Kpi label={`P(${q.replace(/_/g, " ")} = ${qn.states[last]})`} value={pct(BNM[q].post[last], 1)} sub={`prior ${pct(BNM[q].prior[last], 1)}`} />
              <Kpi label="P(evidence)" value={fx(pe, 4)} sub="probability of the observed combination" />
              <Kpi label="Observed nodes" value={String(Object.keys(bn).length)} sub={Object.keys(bn).map((k) => `${k.replace(/_/g, " ")} = ${(net.nodes.find((n) => n.name === k) as BayesNet["nodes"][number]).states[bn[k]]}`).join(", ") || "none"} />
            </div>
            <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Node</th><th className="txt">Parents</th><th>P(yes), no evidence</th><th>P(yes | evidence)</th><th>Change</th></tr></thead><tbody>
              {net.nodes.map((n) => {
                const l = n.states.length - 1, a = BNM[n.name].prior[l], b = BNM[n.name].post[l];
                return <tr key={n.name}><td className="txt">{n.name.replace(/_/g, " ")}{n.name in bn ? <>{" "}<span className="pe-pill">observed</span></> : null}</td><td className="txt">{n.parents.join(", ") || "–"}</td><td>{pct(a, 1)}</td><td><b>{pct(b, 1)}</b></td><td className={cls(b - a)}>{pp(b - a)}</td></tr>;
              })}
            </tbody></table></div>
          </div>
        </div>
        <h4 className="pe-h4">{`Variable elimination for P(${tr.query || ""} | ${evText}), precomputed by the Python engine`}</h4>
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th>Step</th><th className="txt">Eliminate</th><th className="txt">Factors multiplied</th><th>Product size</th><th className="txt">New factor</th><th className="txt">Values</th></tr></thead><tbody>
          {(tr.steps || []).map((s, i) => <tr key={i}><td>{i + 1}</td><td className="txt mono">{s.eliminate}</td><td className="txt wrap mono">{(s.multiplied || []).join(" × ")}</td><td>{int(s.product_size)}</td><td className="txt mono">{get(s, "new_factor.label", "")}</td><td className="txt mono">{fmtF(get(s, "new_factor.values", ""))}</td></tr>)}
        </tbody></table></div>
        <p className="pe-note">{traceCheck}</p>
      </>
    );
  }
  return (
    <section className="pe-card">
      <Head title="Merger-approval Bayesian network" badges={["illustrative", "computed"]} />
      <p className="pe-note pe-card__note">{`${BN.label || "Illustrative network"}. Set any node to yes or no; every marginal is recomputed by exact enumeration.`}</p>
      {body}
    </section>
  );
}

function Dag({ net, ev, marg }: { net: BayesNet; ev: Record<string, number>; marg: Marg }) {
  const ref = React.useRef<HTMLDivElement>(null);
  const W = useBoxWidth(ref);
  let svg: React.ReactNode = null;
  if (W) {
    const depth: Record<string, number> = {};
    net.nodes.forEach((n) => { depth[n.name] = n.parents.length ? 1 + Math.max(...n.parents.map((p) => depth[p] || 0)) : 0; });
    const layers: BayesNet["nodes"][] = [];
    net.nodes.forEach((n) => { (layers[depth[n.name]] = layers[depth[n.name]] || []).push(n); });
    const maxL = Math.max(...layers.map((l) => l.length)), bw = Math.min(180, (W - 16) / maxL - 18), bh = 58, gap = 36;
    const pos: Record<string, { x: number; y: number }> = {};
    layers.forEach((l, i) => l.forEach((n, j) => { pos[n.name] = { x: ((j + 0.5) / l.length) * W - bw / 2, y: 8 + i * (bh + gap) }; }));
    const H = layers.length * (bh + gap) - gap + 16;
    svg = (
      <svg className="pe-svg pe-dag" viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label="Merger-approval Bayesian network">
        <defs><marker id="pe-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" className="arrow" /></marker></defs>
        {net.nodes.flatMap((n) => n.parents.map((p) => { const a = pos[p], b = pos[n.name]; return <line key={`${p}>${n.name}`} className="edge" x1={a.x + bw / 2} y1={a.y + bh} x2={b.x + bw / 2} y2={b.y - 2} markerEnd="url(#pe-arrow)" />; }))}
        {net.nodes.map((n) => {
          const p = pos[n.name], last = n.states.length - 1, obs = n.name in ev;
          const q = marg && marg[n.name] ? marg[n.name].post[last] : NaN;
          return (
            <g key={n.name} className={`node${obs ? " obs" : ""}${n.name === "closes" ? " query" : ""}`}>
              <rect x={p.x} y={p.y} width={bw} height={bh} rx="9" /><text className="nm" x={p.x + 10} y={p.y + 19}>{n.name.replace(/_/g, " ")}</text>
              <rect className="track" x={p.x + 10} y={p.y + 27} width={bw - 20} height="6" rx="3" /><rect className="fill" x={p.x + 10} y={p.y + 27} width={Math.max(0, (bw - 20) * (isNum(q) ? q : 0))} height="6" rx="3" />
              <text className="pv" x={p.x + 10} y={p.y + 48}>{obs ? "observed: " + n.states[ev[n.name]] : `P(${n.states[last]}) = ${pct(q, 1)}`}</text>
            </g>
          );
        })}
      </svg>
    );
  }
  return <div id="pe-bn-dag" className="pe-svgbox" ref={ref}>{svg}</div>;
}

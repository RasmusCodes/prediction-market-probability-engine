// 2. Probability dashboard: the live forecast ledger, its verification and one record in full.
import React from "react";
import { cents, cls, fx, get, int, isNum, pct, pp, sc, shortHash, uniq, utc } from "../format";
import { Status, famInfo, famOf, status, useModel } from "../model";
import type { LedgerComparison, LedgerRecord } from "../types";
import { Col, Head, Kpi, LedgerSrc, Seg, SortTable, useActions } from "../ui";

interface DashRow {
  seq: number; fam: string; event_id: string; question: string | undefined; p: number; _quote: string; _mid: number | null;
  _diff: number | null; _ev: React.ReactNode; _evv: number | null; _h: number | null; _status: Status; _out: number | undefined;
}

const COLS: Col<DashRow>[] = [
  { key: "seq", label: "#", fmt: (x) => String(x) },
  { key: "event_id", label: "Event", txt: true, mono: true },
  { key: "question", label: "Question", txt: true, wrap: true },
  { key: "p", label: "Model p", fmt: (x) => pct(x, 1) },
  { key: "_quote", label: "Bid / ask", sortv: (r) => r._mid, fmt: (x) => x },
  { key: "_mid", label: "Mid", fmt: (x) => (isNum(x) ? pct(x, 1) : <span className="pe-muted">one-sided</span>) },
  { key: "_diff", label: "Model − mid", fmt: (x) => pp(x), cls: (x) => cls(x) },
  { key: "_ev", label: "Best EV after fees", sortv: (r) => r._evv, fmt: (x) => x },
  { key: "_h", label: "Hours to close", fmt: (x) => fx(x, 1), title: "At the time the forecast was recorded" },
  { key: "_status", label: "Status", txt: true, sortv: (r) => r._status.key, fmt: (x) => <span className={`pe-pill pe-pill--${x.key}`}>{x.label}</span> },
  { key: "_out", label: "Outcome", fmt: (x) => (x == null ? "–" : x >= 0.5 ? "YES" : "NO") },
];

export function Dashboard() {
  const m = useModel();
  const { L, FC, LREC, CHAIN, LIVE, MH, RESOLVED } = m;
  const act = useActions();
  const [fam, setFam] = React.useState("all");
  const [pick, setPick] = React.useState<string>(FC.length ? String(FC[0].seq) : "");
  // Status is read once, when the tab is first shown, as in the plain-JavaScript terminal.
  const st = React.useMemo(() => FC.map((r) => status(m, r)), [m, FC]);
  const v = L.verify || {};
  const count = (k: string): number => st.filter((s) => s.key === k).length;
  const nextClose = FC.filter((r, i) => st[i].key === "open").map((r) => r.close_time).sort()[0];
  const posEv = FC.filter((r) => get(r, "extra.comparison.best_side", null)).length;
  const h2 = MH["M-H2"] || {}, h3 = MH["M-H3"] || {};
  const note = (FC.find((r) => get(r, "extra.note", null)) || ({} as Partial<LedgerRecord>)).extra;
  const fams = uniq(FC.map(famOf));
  const rowsAll = React.useMemo((): DashRow[] => FC.map((r, i) => {
    const mk = r.market || ({} as Partial<NonNullable<LedgerRecord["market"]>>), c = get<LedgerComparison>(r, "extra.comparison", {}) || {};
    const mid = isNum(mk.mid) ? mk.mid : null;
    let ev: React.ReactNode;
    if (c.best_side) ev = <span className="pos">{`${String(c.best_side).toUpperCase()} ${sc(c.best_ev)}`}</span>;
    else if (isNum(c.best_ev)) ev = <span className="pe-muted">{`no trade (${sc(c.best_ev)})`}</span>;
    else ev = <span className="pe-muted" title={(c.warnings || []).join("; ")}>no executable quote</span>;
    return {
      seq: r.seq, fam: famOf(r), event_id: r.event_id, question: r.question, p: r.p, _quote: `${cents(mk.bid, 0)} / ${cents(mk.ask, 0)}`, _mid: mid,
      _diff: mid == null ? null : (isNum(c.difference) ? c.difference : r.p - mid), _ev: ev, _evv: isNum(c.best_ev) ? c.best_ev : null,
      _h: get<number | null>(r, "extra.hours_to_close", null), _status: st[i], _out: st[i].outcome,
    };
  }), [FC, st]);
  const rows = fam === "all" ? rowsAll : rowsAll.filter((r) => r.fam === fam);
  const open = (seq: number): void => { const rec = FC.find((r) => String(r.seq) === String(seq)); if (rec) act.loadCalc(rec, true); };
  const live = LIVE;
  return (
    <>
      <section className="pe-card">
        <Head title="Live forecast ledger" badges={["live"]} extra={<span className="pe-note">{`${FC.length} forecasts · ${count("open")} open · ${count("resolved")} resolved${count("closed") ? ` · ${count("closed")} closed, awaiting result` : ""}`}</span>} />
        <div className="pe-kpis">
          <Kpi label="Forecasts" value={int(FC.length)} sub={`${uniq(FC.map(famOf)).length} event families`} />
          <Kpi label="Next close" value={nextClose ? utc(nextClose) : "–"} sub="first scheduled resolution" />
          <Kpi label="Positive EV after fees" value={`${posEv} of ${FC.length}`} sub="as recorded; not traded" />
          <Kpi label="Resolved and scored" value={int(get(L, "summary.resolved_scored", RESOLVED.size))} sub="scores appear in Calibration" />
          <Kpi label="Chain" value={CHAIN.verified ? "verified" : "check failed"} sub={`${CHAIN.live ? "live" : "snapshot"} · head ${shortHash(CHAIN.head)}`} c={CHAIN.verified ? "pos" : "neg"} />
        </div>
        <div className="pe-callout"><b>Not a trading signal.</b>{` In study M this model did not beat the market out of sample: the market's log loss was ${(h2.mean_diff_market_minus_model as number) < 0 ? "lower" : "higher"} by ${fx(Math.abs(h2.mean_diff_market_minus_model as number), 3)} nats (M-H2), and the pre-registered 2¢ rule ${(h3.mean as number) < 0 ? "lost" : "made"} ${cents(Math.abs(h3.mean as number))} per contract after fees (M-H3). These forecasts build a public, tamper-evident track record; nothing is traded.${note && note.note ? ` Ledger note: “${note.note}”` : ""}`}</div>
        <div className="pe-toolbar"><span className="pe-label">Event family</span>
          <Seg name="fam" items={([["all", "All"]] as [string, string][]).concat(fams.map((f): [string, string] => [f, famInfo(f)[0]]))} cur={fam} onPick={setFam} />
          <span className="pe-note">Click a row to open it in the market-vs-model calculator.</span></div>
        <div id="pe-dash-table">
          <SortTable id="dash" rows={rows} cols={COLS} rowProps={(r) => ({
            "data-ledger": r.seq, tabIndex: 0, className: "is-click", title: `Open ${r.event_id} in the market-vs-model calculator`,
            onClick: () => open(r.seq),
            onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(r.seq); } },
          })} />
        </div>
      </section>
      <div className="pe-grid">
        <section className="pe-card">
          <Head title="Ledger verification" badges={["live", "computed"]} />
          <table className="pe-kv"><tbody>
            <tr><td>Records shown</td><td>{CHAIN.live ? <><span className="pos">live</span>{" · "}</> : <><span className="neg">snapshot</span>{" · "}</>}<LedgerSrc /></td></tr>
            <tr><td>SHA-256 recomputed in your browser</td><td>{live && isNum(live.hashOk) ? `${live.hashOk} of ${live.n} match${(live.badHash || []).length ? ` · mismatch at #${(live.badHash || []).join(", #")}` : ""}` : "–"}</td></tr>
            <tr><td>Chain links re-checked in your browser</td><td>{`${CHAIN.ok} of ${CHAIN.n} consistent${CHAIN.bad.length ? ` · broken at #${CHAIN.bad.join(", #")}` : ""}`}</td></tr>
            <tr><td>Bundled snapshot unchanged in the live copy</td><td>{live && typeof live.prefix === "boolean" ? (live.prefix ? <><span className="pos">yes</span>{` · first ${int(live.snapN)} records identical`}</> : <span className="neg">no</span>) : "–"}</td></tr>
            <tr><td>Anchored heads (<code>ledger/ANCHORS.md</code>)</td><td>{live && isNum(live.anchorsOk) ? `${live.anchorsOk} of ${live.anchorsInCopy} match${(live.anchors as number) > (live.anchorsInCopy as number) ? ` (${(live.anchors as number) - (live.anchorsInCopy as number)} newer than this copy)` : ""}` : "–"}</td></tr>
            <tr><td>Python verifier at export (<code>pmpe live verify</code>)</td><td>{v.ok ? <span className="pos">ok</span> : <span className="neg">failed</span>}{` · ${int(v.records)} records · ${(v.problems || []).length} problems`}{CHAIN.live ? "" : <>{" · head "}{CHAIN.headMatches ? "matches" : <span className="neg">differs</span>}</>}</td></tr>
            <tr><td>Head (SHA-256)</td><td className="mono wrap">{CHAIN.head || "–"}</td></tr>
            <tr><td>First / last record</td><td>{FC.length ? utc(LREC[0].ts) + " / " + utc(LREC[LREC.length - 1].ts) : "–"}</td></tr>
          </tbody></table>
          <p className="pe-note">Each record stores the SHA-256 hash of the record before it, and its own hash covers its content plus that link. Editing, deleting or reordering any old record breaks the chain at that point, and each head hash is committed to the public repository. Your browser fetches the current ledger from GitHub, recomputes every hash from the raw lines and checks that the snapshot bundled with this page is an unchanged prefix of it; if any check fails, it shows the snapshot instead.</p>
        </section>
        <section className="pe-card">
          <Head title="Record anatomy" badges={["live"]} extra={
            <label className="pe-field pe-field--inline"><span>Record</span>
              <select id="pe-anat" value={pick} onChange={(e) => setPick(e.target.value)}>{FC.map((r) => <option key={r.seq} value={r.seq}>{`#${r.seq} ${r.event_id}`}</option>)}</select>
            </label>} />
          <div id="pe-anat-body"><Anatomy pick={pick} /></div>
        </section>
      </div>
    </>
  );
}

function Anatomy({ pick }: { pick: string }) {
  const { FC } = useModel();
  const r = FC.find((x) => String(x.seq) === String(pick)) || FC[0];
  if (!r) return null;
  const s = r.settlement || ({} as Partial<NonNullable<LedgerRecord["settlement"]>>), src = (r.sources || [])[0] || ({} as Partial<NonNullable<LedgerRecord["sources"]>[number]>);
  const mk = r.market || ({} as Partial<NonNullable<LedgerRecord["market"]>>);
  const kv: [string, string | undefined][] = [["schema", r.schema], ["seq · type · ts", `${r.seq} · ${r.type} · ${utc(r.ts)}`], ["event", r.event_id], ["question", r.question],
    ["model p", `${pct(r.p, 2)} (${r.aggregator || ""})`], ["source", `${src.name || "–"}: mean ${fx(src.mean, 3)}, sd ${fx(src.sd, 3)}`],
    ["settlement", `${s.venue || ""}: strike ${fx(s.strike, s.decimals || 0)}, published to ${s.decimals} decimal(s), YES needs an unrounded value ≥ ${fx(s.payout_if_unrounded_at_least, (s.decimals || 0) + 2)}`],
    ["market at record", `bid ${cents(mk.bid, 0)}, ask ${cents(mk.ask, 0)}, 24h volume ${int(mk.volume_24h)}, open interest ${int(mk.open_interest)}`],
    ["close", utc(r.close_time)], ["model version · code", `${r.model_version} · ${r.code_commit || "–"}`], ["prev_hash", r.prev_hash], ["hash", r.hash]];
  return (
    <>
      <table className="pe-kv"><tbody>{kv.map(([k, x]) => <tr key={k}><td>{k}</td><td className={/hash/.test(k) ? "mono wrap" : "wrap"}>{x}</td></tr>)}</tbody></table>
      {s.rule ? <p className="pe-note">{`Rule: ${s.rule}`}</p> : null}
    </>
  );
}

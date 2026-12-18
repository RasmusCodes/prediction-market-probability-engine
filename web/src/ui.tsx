// Shared building blocks: badges, stat tiles, sliders, segmented buttons, formulas, charts and sortable tables.
import React from "react";
import { PCFG, Spec, hasKatex, hasPlotly, themed } from "./charts";
import { clamp, esc, fmtP, fx, int, isNum, pct, utc } from "./format";
import { BADGES, BadgeKey, useModel } from "./model";
import type { LedgerRecord } from "./types";

export type TabKey = "overview" | "dashboard" | "explorer" | "bayes" | "evidence" | "market" | "calibration" | "scenarios" | "experiments" | "math";

/** Per panel: whether it is the visible tab, and a counter that moves when charts must be redrawn (theme change,
 *  resize, Plotly or KaTeX arriving late). Charts and diagrams in hidden panels wait until their tab is shown. */
export interface PanelState { active: boolean; epoch: number; katex: number }
export const PanelCtx = React.createContext<PanelState>({ active: true, epoch: 0, katex: 0 });

/** What panels can ask of the terminal: switch tab, open a ledger record in the calculator, pick a recession quarter. */
export interface Actions {
  go(tab: TabKey): void;
  loadCalc(rec: LedgerRecord | null, go: boolean): void;
  selectQuarter(i: number): void;
  writeHash(): void;
}
export const ActionsCtx = React.createContext<Actions>(null as unknown as Actions);
export const useActions = (): Actions => React.useContext(ActionsCtx);

export function Badge({ k }: { k: BadgeKey }) {
  return <span className={`pe-badge pe-badge--${k}`} title={BADGES[k][1]}>{BADGES[k][0]}</span>;
}
export function Kpi(props: { label: React.ReactNode; value: React.ReactNode; sub?: React.ReactNode; c?: string }) {
  return <div className="pe-kpi"><span>{props.label}</span><b className={props.c || ""}>{props.value}</b>{props.sub ? <small>{props.sub}</small> : null}</div>;
}
export function Head(props: { title: React.ReactNode; badges?: BadgeKey[]; extra?: React.ReactNode }) {
  return <div className="pe-card__head"><h3>{props.title}</h3>{(props.badges || []).map((k) => <Badge key={k} k={k} />)}{props.extra}</div>;
}
export function Slider(props: { id: string; label: string; min: number; max: number; step: number; value: number; out: React.ReactNode; onChange: (v: number) => void }) {
  return (
    <div className="pe-slider">
      <label htmlFor={`pe-${props.id}`}><span>{props.label}</span><output id={`pe-${props.id}-v`}>{props.out}</output></label>
      <input type="range" id={`pe-${props.id}`} min={props.min} max={props.max} step={props.step} value={props.value}
        onChange={(e) => props.onChange(+e.target.value)} />
    </div>
  );
}
/** Segmented buttons; data-<name> keeps the attribute the plain-JavaScript terminal used. */
export function Seg<T extends string | number>(props: { name: string; items: [T, string][]; cur: T; onPick: (v: T) => void }) {
  return (
    <div className="pe-seg" role="group">
      {props.items.map(([v, l]) => (
        <button key={String(v)} type="button" {...{ [`data-${props.name}`]: String(v) }} aria-pressed={String(v) === String(props.cur)}
          onClick={() => props.onPick(v)}>{l}</button>
      ))}
    </div>
  );
}
export function PBar({ p, color }: { p: unknown; color: string }) {
  return <><span className="pe-pbar"><i style={{ width: `${(clamp(isNum(p) ? p : 0, 0, 1) * 100).toFixed(1)}%`, background: color }} /></span><span className="pe-pbar__v">{pct(p, 1)}</span></>;
}
/** Where the ledger records on screen came from: the live copy on GitHub, or the bundled snapshot and why. */
export function LedgerSrc() {
  const { CHAIN, LIVE, D } = useModel();
  return CHAIN.live
    ? <>live from <code>ledger/forecasts.jsonl</code>{` on GitHub, fetched ${utc(LIVE.fetched)}`}</>
    : <>{`snapshot bundled with this page (${utc(D.generated_utc)}); live copy not used: ${(LIVE && LIVE.error) || "not fetched"}`}</>;
}
export function DlButtons({ id, onDl }: { id: string; onDl: (fmt: "csv" | "json") => void }) {
  return (
    <span className="pe-dl">
      <button type="button" className="pe-btn pe-btn--sm" data-dl={`${id}|csv`} onClick={() => onDl("csv")}>CSV</button>
      <button type="button" className="pe-btn pe-btn--sm" data-dl={`${id}|json`} onClick={() => onDl("json")}>JSON</button>
    </span>
  );
}

/** A display formula: KaTeX when it loaded, otherwise the TeX source as plain text. */
export function Tex({ src }: { src: string }) {
  const ref = React.useRef<HTMLSpanElement>(null);
  const { katex } = React.useContext(PanelCtx);
  React.useLayoutEffect(() => {
    const n = ref.current;
    if (!n) return;
    if (hasKatex()) {
      try {
        (window.katex as KatexStatic).render(src, n, { displayMode: true, throwOnError: false, strict: "ignore", output: "htmlAndMathml" });
        n.classList.remove("pe-tex--plain");
        return;
      } catch (e) { /* plain-text fallback below */ }
    }
    n.textContent = src;
    n.classList.add("pe-tex--plain");
  }, [src, katex]);
  return <span ref={ref} className="pe-tex pe-tex--block" data-tex={src} />;
}

/** A Plotly chart. spec() is called when the chart's tab is visible and deps, the theme or the width changed. Without
 *  Plotly the element says so and the panel's text and tables carry the numbers. */
export function Chart(props: { id?: string; spec: () => Spec | null; deps: unknown[] }) {
  const ref = React.useRef<PlotlyGraphDiv>(null);
  const click = React.useRef<((ev: PlotlyClickEvent) => void) | null>(null);
  const { active, epoch } = React.useContext(PanelCtx);
  React.useEffect(() => {
    const el = ref.current;
    if (!el || !active) return;
    if (!hasPlotly()) {
      if (!el.querySelector(".pe-noplot")) el.innerHTML = '<p class="pe-noplot">Chart unavailable: Plotly did not load (offline or blocked). The numbers are in the text and tables of this panel.</p>';
      return;
    }
    let spec: Spec | null;
    try { spec = props.spec(); } catch (e) { console.error(e); el.innerHTML = `<p class="pe-error">Chart error: ${esc((e as Error).message)}</p>`; return; }
    if (!spec) return;
    if (el.querySelector(".pe-noplot, .pe-error")) el.innerHTML = "";
    try {
      void (window.Plotly as PlotlyStatic).react(el, spec.data, themed(spec.layout || {}), PCFG);
      click.current = spec.onClick || null;
      if (click.current && !el.__peClick && el.on) {
        el.on("plotly_click", (ev) => { if (click.current) click.current(ev); });
        el.__peClick = true;
      }
    } catch (e) { console.error(e); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, epoch, ...props.deps]);
  React.useEffect(() => {
    const el = ref.current;
    return () => { if (el && window.Plotly && window.Plotly.purge) window.Plotly.purge(el); };
  }, []);
  return <div className="pe-chart" id={props.id} ref={ref} />;
}

/** Width of a diagram's box, measured when its tab is shown and when the terminal's width changes. */
export function useBoxWidth(ref: React.RefObject<HTMLElement>): number | null {
  const { active, epoch } = React.useContext(PanelCtx);
  const [w, setW] = React.useState<number | null>(null);
  React.useLayoutEffect(() => {
    const el = ref.current;
    if (!el || !active) return;
    const next = Math.max(280, Math.round(el.getBoundingClientRect().width || 640));
    setW((cur) => (cur === next ? cur : next));
  }, [active, epoch, ref]);
  return w;
}

// ------------------------------------------------------------------ sortable tables
export interface SortState { key: string; dir: "asc" | "desc" }
/** Sort choices live per table id for the whole session, as in the plain-JavaScript terminal. */
const SORTS: Record<string, SortState> = {};

interface ColBase { label: string; txt?: boolean; wrap?: boolean | string; mono?: boolean; nosort?: boolean; title?: string }
type ColFor<R, K extends keyof R> = ColBase & {
  key: K; fmt?: ((v: R[K], r: R) => React.ReactNode) | null; cls?: (v: R[K], r: R) => string; sortv?: (r: R) => unknown;
};
export type Col<R> = { [K in keyof R & string]: ColFor<R, K> }[keyof R & string];

export function autoFmt(v: unknown, key: string): string {
  if (v == null || v === "") return "–";
  if (typeof v === "number") {
    if (/^p_|p_value|p_holm/.test(key)) return fmtP(v);
    if (Number.isInteger(v)) return int(v);
    if (Math.abs(v) >= 1000) return int(v);
    return fx(v, 4);
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "object") { const s = JSON.stringify(v); return s.length > 80 ? s.slice(0, 78) + "…" : s; }
  return String(v);
}

export function SortTable<R extends object>(props: {
  id: string; rows: R[]; cols: Col<R>[]; sort?: SortState; rowProps?: (r: R) => React.HTMLAttributes<HTMLTableRowElement> & Record<string, unknown>;
}) {
  const { id, cols } = props;
  const [, bump] = React.useState(0);
  const st = SORTS[id] || props.sort || null;
  const rows = props.rows.slice();
  if (st) {
    const c = cols.find((x) => x.key === st.key);
    if (c) {
      const val = c.sortv || ((r: R) => (r as Record<string, unknown>)[c.key]);
      const dir = st.dir === "desc" ? -1 : 1;
      const isNull = (x: unknown): boolean => x == null || x === "" || (typeof x === "number" && !isFinite(x));
      rows.sort((a, b) => {
        const va = val(a), vb = val(b), na = isNull(va), nb = isNull(vb);
        if (na || nb) return na === nb ? 0 : na ? 1 : -1;
        return (typeof va === "number" && typeof vb === "number" ? va - vb : String(va).localeCompare(String(vb), "en", { numeric: true })) * dir;
      });
    }
  }
  const onSort = (key: string): void => {
    const cur = SORTS[id] || props.sort;
    SORTS[id] = cur && cur.key === key ? { key, dir: cur.dir === "asc" ? "desc" : "asc" } : { key, dir: "asc" };
    bump((n) => n + 1);
  };
  return (
    <div className="pe-table-wrap"><table className="pe-table">
      <thead><tr>{cols.map((c) => {
        const on = !!st && st.key === c.key;
        const aria = on ? (st && st.dir === "desc" ? "descending" : "ascending") : "none";
        return (
          <th key={c.key} scope="col" className={c.txt ? "txt" : ""} aria-sort={aria} title={c.title}>
            {c.nosort ? c.label : <button type="button" className="pe-th" data-sort={`${id}|${c.key}`} onClick={() => onSort(c.key)}>{c.label}<i aria-hidden="true">{on ? (st && st.dir === "desc" ? " ▼" : " ▲") : ""}</i></button>}
          </th>
        );
      })}</tr></thead>
      <tbody>{rows.length ? rows.map((r, i) => (
        <tr key={i} {...(props.rowProps ? props.rowProps(r) : {})}>{cols.map((c) => {
          const v = (r as Record<string, unknown>)[c.key];
          const fmt = c.fmt as ((v: unknown, r: R) => React.ReactNode) | null | undefined;
          const clsFn = c.cls as ((v: unknown, r: R) => string) | undefined;
          const k = [clsFn ? clsFn(v, r) : "", c.txt ? "txt" : "", c.wrap ? (c.wrap === true ? "wrap" : c.wrap) : "", c.mono ? "mono" : ""].filter(Boolean).join(" ");
          return <td key={c.key} className={k || undefined}>{fmt ? fmt(v, r) : autoFmt(v, c.key)}</td>;
        })}</tr>
      )) : <tr><td className="txt pe-empty" colSpan={cols.length}>No rows.</td></tr>}</tbody>
    </table></div>
  );
}

/** Shows an error in place of a panel that failed to render, as the plain-JavaScript terminal did. */
export class Boundary extends React.Component<{ prefix: string; children?: React.ReactNode }, { err: Error | null }> {
  state: { err: Error | null } = { err: null };
  static getDerivedStateFromError(err: Error) { return { err }; }
  componentDidCatch(err: Error) { console.error(err); }
  render() {
    return this.state.err ? <p className="pe-error">{this.props.prefix}{this.state.err.message}</p> : this.props.children;
  }
}

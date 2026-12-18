// Chart helpers: colours from the terminal's CSS tokens (so charts follow the host page's light or dark theme), the
// shared Plotly layout, and the reliability and Murphy-decomposition charts several panels use.
import type { Pmpe } from "./engine";
import { esc, fx, isNum } from "./format";
import type { RelRow } from "./types";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Obj = Record<string, any>;
export interface Spec { data: Obj[]; layout?: Obj; onClick?: (ev: PlotlyClickEvent) => void }

let ROOT: HTMLElement = document.documentElement;
/** The terminal's host element: theme tokens are read from it and narrow layouts follow its width. */
export function setRoot(el: HTMLElement): void { ROOT = el; }
export const root = (): HTMLElement => ROOT;

export interface Theme {
  s: string[]; grid: string; axis: string; ink: string; ink2: string; muted: string; faint: string; surface: string; rule: string;
  ruleStrong: string; accent: string; pos: string; neg: string; font: string;
}
const FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
export function theme(): Theme {
  const cs = getComputedStyle(ROOT);
  const v = (n: string, fb: string): string => (cs.getPropertyValue(n) || "").trim() || fb;
  return {
    s: FALLBACK.map((c, i) => v("--s" + (i + 1), c)), grid: v("--pe-grid", "#e1e0d9"), axis: v("--pe-axis", "#c3c2b7"),
    ink: v("--pe-ink", "#1a1a18"), ink2: v("--pe-ink-2", "#2f2e2a"), muted: v("--pe-muted", "#6b6963"), faint: v("--pe-faint", "#8f8c84"),
    surface: v("--pe-surface", "#ffffff"), rule: v("--pe-rule", "#e6e2d8"), ruleStrong: v("--pe-rule-strong", "#d3cec1"),
    accent: v("--pe-accent", "#14594b"), pos: v("--pe-pos", "#157347"), neg: v("--pe-neg", "#b42318"), font: cs.fontFamily || "system-ui, sans-serif",
  };
}
export function rgba(c0: string, a: number): string {
  let c = String(c0).trim(), m: RegExpExecArray | null;
  if ((m = /^#([0-9a-f]{3})$/i.exec(c))) c = "#" + m[1].split("").map((x) => x + x).join("");
  if ((m = /^#([0-9a-f]{6})/i.exec(c))) { const n = parseInt(m[1], 16); return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`; }
  if ((m = /^rgba?\(([^)]+)\)/i.exec(c))) return `rgba(${m[1].split(/[\s,/]+/).filter(Boolean).slice(0, 3).join(",")},${a})`;
  return c;
}
export const hasPlotly = (): boolean => !!(window.Plotly && window.Plotly.react);
export const hasKatex = (): boolean => !!(window.katex && window.katex.render);
export const narrow = (): boolean => ROOT.clientWidth < 640;

export function themed(l: Obj): Obj {
  const t = theme();
  const axis = (a0: Obj | undefined): Obj => {
    const a: Obj = Object.assign({}, a0 || {});
    const title: Obj = typeof a.title === "string" ? { text: a.title } : Object.assign({}, a.title || {});
    title.font = Object.assign({ color: t.muted, size: 12 }, title.font || {});
    delete a.title;
    return Object.assign({
      gridcolor: t.grid, linecolor: t.axis, zerolinecolor: t.axis, tickcolor: t.axis, showline: true, zeroline: false,
      ticks: "outside", ticklen: 3, automargin: true, tickfont: { color: t.muted, size: 11 },
    }, a, { title });
  };
  const out: Obj = Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: t.font, size: 12, color: t.ink2 },
    margin: { l: 56, r: 16, t: 30, b: 46 }, hovermode: "closest", dragmode: false,
    legend: { orientation: "h", x: 0, xanchor: "left", y: 1, yanchor: "bottom", font: { color: t.ink2, size: 11.5 }, bgcolor: "rgba(0,0,0,0)" },
    hoverlabel: { bgcolor: t.surface, bordercolor: t.ruleStrong, font: { color: t.ink, family: t.font, size: 12 } },
  }, l);
  Object.keys(out).forEach((k) => { if (/^[xy]axis\d*$/.test(k)) out[k] = axis(out[k]); });
  if (!out.xaxis) out.xaxis = axis({});
  if (!out.yaxis) out.yaxis = axis({});
  return out;
}
export const PCFG = { displaylogo: false, displayModeBar: false, responsive: false };

// ------------------------------------------------------------------ shared calibration charts
export interface RelPoint { p: number; o: number; n: number }
export interface RelSeries { name: string; color: string; rows: RelPoint[] }
export function relSpec(P: Pmpe, series: RelSeries[], opts: { height?: number; counts?: boolean; barW?: number } = {}): Spec {
  const t = theme();
  const data: Obj[] = [{ x: [0, 1], y: [0, 1], mode: "lines", name: "Perfect calibration", line: { color: t.muted, width: 1, dash: "dash" }, hoverinfo: "skip" }];
  series.forEach((s) => {
    const lo: number[] = [], hi: number[] = [], cd: number[][] = [];
    s.rows.forEach((r) => {
      const k = Math.round(r.o * r.n), w = r.n > 0 ? P.wilson(k, r.n) : [NaN, NaN];
      lo.push(Math.max(0, r.o - w[0])); hi.push(Math.max(0, w[1] - r.o)); cd.push([r.n, k, w[0], w[1]]);
    });
    data.push({
      x: s.rows.map((r) => r.p), y: s.rows.map((r) => r.o), mode: "lines+markers", name: s.name, line: { color: s.color, width: 1.5 },
      marker: { color: s.color, size: 9, line: { color: t.surface, width: 2 } }, customdata: cd,
      error_y: { type: "data", symmetric: false, array: hi, arrayminus: lo, color: rgba(s.color, 0.55), thickness: 1.5, width: 0 },
      hovertemplate: `${esc(s.name)}<br>forecast %{x:.1%} → observed %{y:.1%}<br>%{customdata[1]} of %{customdata[0]} · 95% Wilson %{customdata[2]:.1%} to %{customdata[3]:.1%}<extra></extra>`,
    });
  });
  const layout: Obj = { height: opts.height || 340, xaxis: { range: [-0.02, 1.02], tickformat: ".0%", title: "forecast probability" }, yaxis: { range: [-0.02, 1.02], tickformat: ".0%", title: "observed frequency" } };
  if (opts.counts) {
    series.forEach((s) => data.push({
      type: "bar", x: s.rows.map((r) => r.p), y: s.rows.map((r) => r.n), yaxis: "y2", name: s.name + " count", showlegend: false,
      marker: { color: rgba(s.color, 0.5) }, width: opts.barW || 0.025, hovertemplate: "n = %{y}<extra></extra>",
    }));
    layout.xaxis.anchor = "y2";
    layout.yaxis.domain = [0.3, 1];
    layout.yaxis2 = { domain: [0, 0.2], title: "count", rangemode: "tozero", nticks: 3 };
    layout.barmode = "group";
    layout.height = (opts.height || 340) + 70;
  }
  return { data, layout };
}
export interface MurphySeries { name: string; color: string; rel: number | undefined; res: number | undefined; unc: number | undefined }
export function murphySpec(series: MurphySeries[]): Spec {
  const t = theme(), cats = ["Reliability", "Resolution", "Uncertainty"];
  const mx = Math.max(1e-6, ...series.flatMap((s) => [s.rel, s.res, s.unc].filter(isNum)));
  return {
    data: series.map((s) => ({
      type: "bar", orientation: "h", y: cats, x: [s.rel, s.res, s.unc], name: s.name, marker: { color: s.color },
      text: [s.rel, s.res, s.unc].map((v) => fx(v, 4)), textposition: "outside", cliponaxis: false, textfont: { color: t.ink2, size: 11 },
      hovertemplate: `${esc(s.name)} · %{y}: %{x:.4f}<extra></extra>`,
    })),
    layout: {
      height: 120 + 46 * series.length, barmode: "group", bargap: 0.3, showlegend: series.length > 1, margin: { l: 90, r: 50, t: 30, b: 40 },
      xaxis: { range: [0, mx * 1.3], title: "Brier components" }, yaxis: { autorange: "reversed", type: "category", showline: false, ticks: "" },
    },
  };
}
export const relRows = (list: RelRow[] | undefined, f: string): RelPoint[] =>
  (list || []).filter((r) => r.forecast === f).sort((a, b) => a.bin - b.bin).map((r) => ({ p: r.mean_p, o: r.freq, n: r.n }));

// The terminal shell: header chips, the ten tabs and their panels, the footer, URL-hash routing, and the listeners
// that redraw charts when the host page's theme or the terminal's width changes, or Plotly or KaTeX arrives late.
import React from "react";
import { hasKatex, hasPlotly, root, theme } from "./charts";
import { int, shortHash, utc } from "./format";
import { REPO, useModel } from "./model";
import type { LedgerRecord } from "./types";
import { Actions, ActionsCtx, Boundary, LedgerSrc, PanelCtx, TabKey } from "./ui";
import { Bayes } from "./views/bayes";
import { Calibration } from "./views/calibration";
import { Dashboard } from "./views/dashboard";
import { Evidence } from "./views/evidence";
import { Experiments } from "./views/experiments";
import { Explorer } from "./views/explorer";
import { MK_DEFAULT, Market, Mk, MkKey, mkFor } from "./views/market";
import { MathTab } from "./views/math";
import { Overview } from "./views/overview";
import { Cell, DEAL_P0, Scenarios } from "./views/scenarios";

const TABS: [TabKey, string][] = [["overview", "Overview"], ["dashboard", "Probability dashboard"], ["explorer", "Event explorer"], ["bayes", "Bayesian updating"],
  ["evidence", "Evidence tree"], ["market", "Market vs model"], ["calibration", "Calibration"], ["scenarios", "Scenario simulator"],
  ["experiments", "Experiments"], ["math", "Math"]];
const TAB_KEYS = TABS.map((t) => t[0]);
const isTab = (t: unknown): t is TabKey => TAB_KEYS.includes(t as TabKey);

function readHash(): { tab: TabKey | null; event: string | null; q: string | null } {
  const q = new URLSearchParams(String(location.hash || "").replace(/^#/, ""));
  const t = q.get("tab");
  return { tab: isTab(t) ? t : null, event: q.get("event"), q: q.get("q") };
}
function toTop(): void { const r = root().getBoundingClientRect(); if (r.top < 0 && root().scrollIntoView) root().scrollIntoView({ block: "start" }); }

interface Nav { tab: TabKey; recIdx: number; mkFrom: string | null }

export function App() {
  const m = useModel();
  const { R, FC, CHAIN, LIVE, D, P } = m;
  const [init] = React.useState(() => {
    const h = readHash();
    let recIdx = Math.max(0, (R.forecasts || []).length - 1);
    if (h.q) { const i = (R.forecasts || []).findIndex((r) => r.target_q === h.q); if (i >= 0) recIdx = i; }
    let mk: Mk = Object.assign({}, MK_DEFAULT);
    if (h.event) { const rec = FC.find((r) => r.event_id === h.event); if (rec) mk = mkFor(rec); }
    return { tab: h.tab || ("overview" as TabKey), writeHash: !!h.tab, recIdx, mk };
  });
  const [tab, setTab] = React.useState<TabKey>(init.tab);
  const [seen, setSeen] = React.useState<TabKey[]>([init.tab]);
  const [recIdx, setRecIdx] = React.useState(init.recIdx);
  const [mk, setMk] = React.useState<Mk>(init.mk);
  const [dealP, setDealP] = React.useState<Cell[][]>(DEAL_P0);
  const [epoch, setEpoch] = React.useState(0); // moves when charts must be redrawn: theme, width, Plotly arriving late
  const [katex, setKatex] = React.useState(0); // moves when KaTeX arrives after the terminal started
  const [, setTick] = React.useState(0);
  const nav = React.useRef<Nav>({ tab: init.tab, recIdx: init.recIdx, mkFrom: init.mk.from });
  const after = React.useRef<{ reveal: TabKey | null; top: boolean; focus: TabKey | null }>({ reveal: null, top: false, focus: null });

  // The URL hash says which tab is open, which ledger market the calculator shows and which recession quarter is picked.
  const writeHash = React.useCallback((): void => {
    const n = nav.current, q = new URLSearchParams();
    q.set("tab", n.tab);
    if (n.tab === "market" && n.mkFrom) q.set("event", n.mkFrom);
    const rr = (R.forecasts || [])[n.recIdx];
    if (n.tab === "explorer" && rr) q.set("q", rr.target_q);
    const h = "#" + q.toString();
    if (location.hash !== h) { try { history.replaceState(null, "", h); } catch (e) { /* sandboxed frame */ } }
  }, [R]);
  const activate = React.useCallback((t0: string, opts: { reveal?: boolean; noHash?: boolean } = {}): void => {
    const t: TabKey = isTab(t0) ? t0 : "overview";
    nav.current.tab = t;
    setTab(t);
    setSeen((s) => (s.includes(t) ? s : s.concat([t])));
    if (opts.reveal) after.current.reveal = t;
    setTick((x) => x + 1);
    if (!opts.noHash) writeHash();
  }, [writeHash]);
  const loadCalc = React.useCallback((rec: LedgerRecord | null, go: boolean): void => {
    const next = mkFor(rec);
    nav.current.mkFrom = next.from;
    setMk(next);
    if (go) { activate("market"); after.current.top = true; }
  }, [activate]);
  const selectQuarter = React.useCallback((i: number): void => {
    if (!(i >= 0 && i < (R.forecasts || []).length)) return;
    nav.current.recIdx = i;
    setRecIdx(i);
    if (nav.current.tab === "explorer") writeHash();
  }, [R, writeHash]);
  const actions = React.useMemo((): Actions => ({
    go: (t) => { activate(t, { reveal: true }); after.current.top = true; },
    loadCalc, selectQuarter, writeHash,
  }), [activate, loadCalc, selectQuarter, writeHash]);
  const editMk = React.useCallback((k: MkKey, v: string): void => setMk((cur) => Object.assign({}, cur, { [k]: v, edited: true })), []);

  // Scrolling and focus that wait for the new tab to be on screen.
  React.useLayoutEffect(() => {
    const a = after.current;
    if (a.reveal) { const b = document.getElementById("pe-tab-" + a.reveal); if (b && b.scrollIntoView) b.scrollIntoView({ block: "nearest", inline: "nearest" }); a.reveal = null; }
    if (a.focus) { const b = document.getElementById("pe-tab-" + a.focus); if (b) b.focus(); a.focus = null; }
    if (a.top) { toTop(); a.top = false; }
  });

  React.useEffect(() => {
    if (init.writeHash) writeHash();
    const onHash = (): void => {
      const h = readHash();
      if (h.event && h.event !== nav.current.mkFrom) { const rec = FC.find((r) => r.event_id === h.event); if (rec) loadCalc(rec, false); }
      if (h.tab && h.tab !== nav.current.tab) activate(h.tab, { noHash: true });
    };
    window.addEventListener("hashchange", onHash);
    // Charts read their colours from the host page's CSS tokens, so redraw them when its theme changes.
    let themeT: ReturnType<typeof setTimeout> | undefined, rz: ReturnType<typeof setTimeout> | undefined;
    const sig = (): string => { const t = theme(); return t.s.join() + t.ink + t.grid + t.surface; };
    let themeSig = sig();
    const onTheme = (): void => {
      clearTimeout(themeT);
      themeT = setTimeout(() => { const s = sig(); if (s === themeSig) return; themeSig = s; setEpoch((x) => x + 1); }, 60);
    };
    let mo: MutationObserver | null = null;
    try {
      mo = new MutationObserver(onTheme);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
      if (document.body) mo.observe(document.body, { attributes: true, attributeFilter: ["data-theme", "class"] });
    } catch (e) { /* old browser */ }
    const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    if (mq) { if (mq.addEventListener) mq.addEventListener("change", onTheme); else if (mq.addListener) mq.addListener(onTheme); }
    let lastW = root().clientWidth;
    const onResize = (): void => {
      clearTimeout(rz);
      rz = setTimeout(() => { const w = root().clientWidth; if (Math.abs(w - lastW) < 2) return; lastW = w; setEpoch((x) => x + 1); }, 150);
    };
    window.addEventListener("resize", onResize);
    const hadPlotly = hasPlotly(), hadKatex = hasKatex();
    const onLoad = (): void => {
      if (!hadPlotly && hasPlotly()) setEpoch((x) => x + 1);
      if (!hadKatex && hasKatex()) setKatex((x) => x + 1);
    };
    window.addEventListener("load", onLoad);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("load", onLoad);
      if (mo) mo.disconnect();
      if (mq) { if (mq.removeEventListener) mq.removeEventListener("change", onTheme); else if (mq.removeListener) mq.removeListener(onTheme); }
      clearTimeout(themeT); clearTimeout(rz);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const onTabKey = (e: React.KeyboardEvent<HTMLButtonElement>, k: TabKey): void => {
    let i = TAB_KEYS.indexOf(k);
    if (e.key === "ArrowRight") i = (i + 1) % TAB_KEYS.length; else if (e.key === "ArrowLeft") i = (i - 1 + TAB_KEYS.length) % TAB_KEYS.length;
    else if (e.key === "Home") i = 0; else if (e.key === "End") i = TAB_KEYS.length - 1; else return;
    e.preventDefault();
    after.current.focus = TAB_KEYS[i];
    activate(TAB_KEYS[i], { reveal: true });
  };

  const ok = CHAIN.verified;
  const chipTitle = CHAIN.live ? `Live ledger, fetched ${utc(LIVE.fetched)}: ${LIVE.hashOk}/${LIVE.n} SHA-256 hashes recomputed in your browser`
    : `Snapshot bundled with this page; live copy not used: ${(LIVE && LIVE.error) || "not fetched"}`;
  const body = (k: TabKey): React.ReactNode => {
    switch (k) {
      case "overview": return <Overview />;
      case "dashboard": return <Dashboard />;
      case "explorer": return <Explorer recIdx={recIdx} />;
      case "bayes": return <Bayes />;
      case "evidence": return <Evidence />;
      case "market": return <Market mk={mk} onEdit={editMk} />;
      case "calibration": return <Calibration />;
      case "scenarios": return <Scenarios dealP={dealP} setDealP={setDealP} />;
      case "experiments": return <Experiments />;
      case "math": return <MathTab dealP={dealP} />;
    }
  };
  return (
    <ActionsCtx.Provider value={actions}>
      <div className="pe-shell">
        <header className="pe-top">
          <div className="pe-brand"><b>Prediction-market probability engine</b><span>Source aggregation, market comparison and calibration. Study results from the pre-registered runs; everything interactive is computed in your browser.</span></div>
          <div className="pe-status" aria-label="Data status">
            <span className={`pe-chip ${ok ? "is-ok" : "is-bad"}`} title={`${chipTitle}; chain links re-checked: ${CHAIN.ok}/${CHAIN.n}`}><i />{`Ledger ${CHAIN.live ? "live" : "snapshot"} · ${ok ? "verified" : "check failed"} · ${int(CHAIN.n)} records · `}<code>{shortHash(CHAIN.head)}</code></span>
            <span className="pe-chip"><i className="is-acc" />{`${D.model_version || "pmpe"} · pmpe.js ${P.version || ""}`}</span>
            <span className="pe-chip">{`Results ${utc(D.generated_utc)}`}</span>
          </div>
        </header>
        <nav className="pe-tabs" role="tablist" aria-label="Terminal sections">{TABS.map(([k, l], i) => (
          <button key={k} type="button" role="tab" id={`pe-tab-${k}`} aria-controls={`pe-panel-${k}`} aria-selected={k === tab} tabIndex={k === tab ? 0 : -1} data-tab={k}
            onClick={() => activate(k)} onKeyDown={(e) => onTabKey(e, k)}><span className="n">{String(i + 1).padStart(2, "0")}</span>{l}</button>
        ))}</nav>
        {TABS.map(([k]) => (
          <Panel key={k} k={k} active={k === tab} epoch={epoch} katex={katex}>{seen.includes(k) ? body(k) : null}</Panel>
        ))}
        <footer className="pe-foot">Study results: <code>data/terminal_data.js</code>{`, generated ${utc(D.generated_utc)} by ${D.model_version || "pmpe"}. Ledger: `}<LedgerSrc />{". Interactive numbers: "}<code>pmpe.js</code>{` ${P.version || ""}, the browser port of the Python core, checked against it value by value. Badges say what each panel shows: `}<b>historical one-time test</b> (pre-registered, run once on held-out data), <b>descriptive</b>, <b>synthetic</b> (simulation with a known truth), <b>live</b> (forecast ledger), <b>illustrative</b> (teaching parameters). Not investment advice: the model did not beat the market in study M, and ledger forecasts are recorded, never traded. Code, pre-registration and tutorial: <a href={REPO} target="_blank" rel="noopener">github.com/RasmusCodes/prediction-market-probability-engine</a>{" · "}<a href={`${m.base}data/terminal_data.json`} download>results bundle (JSON)</a></footer>
      </div>
    </ActionsCtx.Provider>
  );
}

function Panel(props: { k: TabKey; active: boolean; epoch: number; katex: number; children?: React.ReactNode }) {
  const { k, active, epoch, katex } = props;
  const value = React.useMemo(() => ({ active, epoch, katex }), [active, epoch, katex]);
  return (
    <section className="pe-panel" role="tabpanel" id={`pe-panel-${k}`} aria-labelledby={`pe-tab-${k}`} data-panel={k} hidden={!active}>
      <PanelCtx.Provider value={value}><Boundary prefix="This section failed to render: ">{props.children}</Boundary></PanelCtx.Provider>
    </section>
  );
}

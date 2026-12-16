/* Prediction-market probability engine: research terminal (front end of prediction-market-probability-engine).
 * Study results come from data/terminal_data.js (window.PMPE_DATA, exported by the Python package). Every
 * interactive number is computed in the browser by pmpe.js (window.PMPE), the port of the Python core that
 * web/test checks value by value. Plotly draws the charts and KaTeX sets the formulas when they load; without
 * them every number is still on the page as text and tables. The network requests go to the public repository: the
 * live forecast ledger, re-hashed here before use, and the daily Polymarket comparison for its forecasts; without them
 * the bundled snapshots are shown, so the page still works from file://.
 */
(function () {
  'use strict';

  const root = document.getElementById('pe-terminal');
  if (!root) return;
  const P = window.PMPE;
  const D = window.PMPE_DATA;
  const BASE = root.getAttribute('data-base') || './';
  const REPO = 'https://github.com/RasmusCodes/prediction-market-probability-engine';
  const TUTORIAL = REPO + '/tree/main/docs/tutorial';
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  if (!P || !D) {
    root.innerHTML = '<p class="pe-error">The terminal could not start: ' + (P ? 'the results bundle (data/terminal_data.js)' : 'pmpe.js') + ' did not load.</p>';
    return;
  }

  // ------------------------------------------------------------------ live ledger
  // The bundle holds a snapshot of the ledger, while a scheduled job keeps appending forecast and resolution records to
  // ledger/forecasts.jsonl in the public repository. Fetch that file, recompute every record's SHA-256 from its raw
  // line, check the anchored heads, and require the bundled snapshot to be an unchanged prefix. Use the live copy only
  // if all of that holds; otherwise (offline, GitHub unreachable, any check failing) start with the snapshot and say why.
  const RAW = 'https://raw.githubusercontent.com/RasmusCodes/prediction-market-probability-engine/main/ledger/';
  const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
  function unhashed(line, h) { // the canonical body the hash covers: the raw line without its own "hash" member
    const a = '"hash":"' + h + '",', b = ',"hash":"' + h + '"';
    return line.includes(a) ? line.replace(a, '') : line.replace(b, '');
  }
  async function liveLedger(snapshot) {
    if (!(window.fetch && window.crypto && window.crypto.subtle && window.TextEncoder)) throw new Error('this browser cannot fetch and hash');
    const fetchText = (f) => fetch(RAW + f, { cache: 'no-cache' }).then((r) => { if (!r.ok) throw new Error(`${f} returned HTTP ${r.status}`); return r.text(); });
    const [text, anchorsMd] = await Promise.all([fetchText('forecasts.jsonl'), fetchText('ANCHORS.md').catch(() => '')]);
    const lines = text.split(/\r?\n/).filter((s) => s.trim());
    const records = lines.map((s) => JSON.parse(s));
    const enc = new TextEncoder();
    const digests = await Promise.all(lines.map((s, i) => window.crypto.subtle.digest('SHA-256', enc.encode(unhashed(s, records[i].hash)))));
    const badHash = records.filter((r, i) => hex(digests[i]) !== r.hash).map((r) => r.seq);
    const snap = (snapshot.records || []).slice().sort((a, b) => a.seq - b.seq);
    const prefix = snap.length <= records.length && snap.every((r, i) => records[i].hash === r.hash);
    const anchors = [];
    anchorsMd.replace(/\|\s*(\S+Z)\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|/g, (m, t, s, h) => { anchors.push({ t, seq: +s, h }); return m; });
    const inCopy = anchors.filter((a) => a.seq < records.length);
    const out = { records, n: records.length, hashOk: records.length - badHash.length, badHash, prefix, snapN: snap.length,
      anchors: anchors.length, anchorsInCopy: inCopy.length, anchorsOk: inCopy.filter((a) => records[a.seq].hash === a.h).length,
      fetched: new Date().toISOString().slice(0, 19) + 'Z' };
    out.ok = !badHash.length && prefix && out.anchorsOk === out.anchorsInCopy;
    if (!out.ok) out.error = badHash.length ? `${badHash.length} record hashes do not match their content` : !prefix ? 'it does not extend the bundled snapshot unchanged' : 'an anchored head hash does not match';
    return out;
  }
  const timeout = (ms) => new Promise((resolve, reject) => setTimeout(() => reject(new Error(`no answer from GitHub within ${ms / 1000} s`)), ms));

  // The same daily job then rewrites results/venues/ledger_polymarket.csv (Polymarket's price for each ledger forecast's
  // proposition, study V matching). Fetch it alongside the ledger so new forecasts show it without a new bundle; fall
  // back to the bundled copy when it cannot be fetched or read.
  const RAW_V = 'https://raw.githubusercontent.com/RasmusCodes/prediction-market-probability-engine/main/results/venues/';
  function parseCSV(text) { // RFC 4180: quoted fields may hold commas, doubled quotes and line breaks
    const rows = []; let row = [], cell = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (quoted) {
        if (c !== '"') cell += c;
        else if (text[i + 1] === '"') { cell += '"'; i++; } else quoted = false;
      } else if (c === '"') quoted = true;
      else if (c === ',') { row.push(cell); cell = ''; }
      else if (c === '\n' || c === '\r') {
        if (c === '\r' && text[i + 1] === '\n') i++;
        row.push(cell); rows.push(row); row = []; cell = '';
      } else cell += c;
    }
    if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
    const [head, ...body] = rows.filter((r) => r.length > 1 || r[0] !== '');
    return { head: head || [], rows: body.map((r) => Object.fromEntries((head || []).map((k, j) => [k, r[j] == null || r[j] === '' ? null : r[j]]))) };
  }
  async function liveVenues() {
    if (!window.fetch) throw new Error('this browser cannot fetch');
    const r = await fetch(RAW_V + 'ledger_polymarket.csv', { cache: 'no-cache' });
    if (!r.ok) throw new Error(`ledger_polymarket.csv returned HTTP ${r.status}`);
    const { head, rows } = parseCSV(await r.text());
    if (!['seq', 'match', 'union', 'poly_status', 'p_poly'].every((k) => head.includes(k))) throw new Error('ledger_polymarket.csv has unexpected columns');
    rows.forEach((o) => ['seq', 'p_poly', 'p_poly_raw', 'bracket_sum', 'poly_age_h'].forEach((k) => { if (o[k] != null) { const x = Number(o[k]); o[k] = isFinite(x) ? x : null; } }));
    return { ok: true, rows, fetched: new Date().toISOString().slice(0, 19) + 'Z' };
  }
  function run(LIVE, VLIVE) {
    try { start(LIVE, VLIVE); } catch (e) { console.error(e); root.innerHTML = `<p class="pe-error">The terminal could not start: ${esc(e.message)}</p>`; }
  }
  const failed = (e) => ({ ok: false, error: String((e && e.message) || e) });
  const venuesP = Promise.race([liveVenues(), timeout(6000)]).catch(failed);
  Promise.race([liveLedger(D.ledger || {}), timeout(6000)]).then((L) => venuesP.then((VL) => run(L, VL)), (e) => venuesP.then((VL) => run(failed(e), VL)));

  function start(LIVE, VLIVE) {

  // ------------------------------------------------------------------ formatting
  const MINUS = '−';
  const isNum = (v) => typeof v === 'number' && isFinite(v);
  const num = (v, fb) => { const x = typeof v === 'number' ? v : parseFloat(v); return isFinite(x) ? x : fb; };
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const neg = (s) => String(s).replace(/^-/, MINUS);
  const fx = (v, d) => (isNum(v) ? neg(v.toFixed(d == null ? 3 : d)) : '–');
  const tf = (v, d) => (isNum(v) ? v.toFixed(d == null ? 3 : d) : '?');
  const sgn = (v, d) => (isNum(v) ? (v > 0 ? '+' : v < 0 ? MINUS : '') + Math.abs(v).toFixed(d == null ? 3 : d) : '–');
  const int = (v) => (isNum(v) ? neg(Math.round(v).toLocaleString('en-US')) : '–');
  const pct = (v, d) => (isNum(v) ? neg((v * 100).toFixed(d == null ? 1 : d)) + '%' : '–');
  const pp = (v, d) => (isNum(v) ? (v > 0 ? '+' : v < 0 ? MINUS : '') + Math.abs(v * 100).toFixed(d == null ? 1 : d) + ' pp' : '–');
  const cents = (v, d) => (isNum(v) ? neg((v * 100).toFixed(d == null ? 1 : d)) + '¢' : '–');
  const sc = (v, d) => (isNum(v) ? (v > 0 ? '+' : v < 0 ? MINUS : '') + Math.abs(v * 100).toFixed(d == null ? 1 : d) + '¢' : '–');
  const usd = (v) => (isNum(v) ? (v < 0 ? MINUS : '') + '$' + Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : '–');
  const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻' };
  function fmtP(p) {
    if (!isNum(p)) return '–';
    if (p <= 0) return '<10⁻¹⁶';
    if (p >= 0.001) return p.toFixed(3);
    let e = Math.floor(Math.log10(p)), m = p / Math.pow(10, e);
    if (m >= 9.95) { m /= 10; e += 1; }
    return m.toFixed(1) + '×10' + String(e).split('').map((c) => SUP[c] || c).join('');
  }
  const cls = (v) => (isNum(v) ? (v > 0 ? 'pos' : v < 0 ? 'neg' : '') : '');
  const shortHash = (h) => (h ? String(h).slice(0, 8) + '…' + String(h).slice(-6) : '–');
  const utc = (ts) => (ts ? String(ts).replace('T', ' ').replace(/(:\d\d)?Z$/, ' UTC') : '–');
  const get = (o, path, fb) => { let x = o; for (const k of path.split('.')) { if (x == null || typeof x !== 'object') return fb; x = x[k]; } return x == null ? fb : x; };
  const uniq = (a) => Array.from(new Set(a));

  // ------------------------------------------------------------------ names and badges
  const NAMES = {
    src_anxious: 'SPF anxious index', src_spread: 'Term spread', src_sahm: 'Sahm rule', src_claims: 'Initial claims',
    prior: 'Training-window prior', base_rate: 'Base rate', best_single: 'Best single source', linear_pool: 'Linear pool (average)',
    median: 'Median', log_pool: 'Log pool', extremized: 'Extremized log pool', naive_bayes: 'Naive Bayes',
    dependence_adjusted_bayes: 'Dependence-adjusted Bayes', stacking: 'Stacking', bma: 'Bayesian model averaging', optimal_linear: 'Optimal linear pool',
    p_firm_eb: 'Firm history, empirical Bayes', p_firm_raw: 'Firm history, raw rate', p_revisions: 'Analyst revisions', p_dispersion: 'Forecast dispersion',
    p_season: 'Seasonal rate', prior_rolling: 'Rolling base rate', prior_expanding: 'Expanding base rate',
    p_market: 'Market price', p_model: 'Model', src_model: 'Nowcast source', src_base: 'Base-rate source',
  };
  const nm = (k) => NAMES[k] || String(k).replace(/_/g, ' ');
  const MFAM = { core_mom: 'Core CPI m/m', core_yoy: 'Core CPI y/y', cpi_mom: 'CPI m/m', cpi_yoy: 'CPI y/y', gdp: 'GDP', payrolls: 'Payrolls', u3: 'Unemployment (U-3)', fed: 'FOMC decision', all: 'All families' };
  const FAMILY = { KXPAYROLLS: ['Nonfarm payrolls', 'Payroll change, thousands (strike)'], KXU3: ['Unemployment rate (U-3)', 'Unemployment rate, % (strike)'],
    KXCPI: ['CPI m/m', 'CPI m/m, % (strike)'], KXCPICORE: ['Core CPI m/m', 'Core CPI m/m, % (strike)'], KXGDP: ['GDP', 'GDP growth, % (strike)'] };
  const famOf = (r) => String(r.event_id || '').replace(/-T-?[\d.]+$/, '');
  const famInfo = (f) => FAMILY[String(f).split('-')[0]] || [f, 'strike'];
  const BADGES = {
    historical: ['historical one-time test', 'Pre-registered test, run once on held-out history'],
    descriptive: ['descriptive', 'Measured on real markets; no hypothesis test'],
    synthetic: ['synthetic', 'Simulation with a known true probability'],
    live: ['live', 'Forecasts recorded in the hash-chained ledger before the outcome'],
    illustrative: ['illustrative', 'Teaching parameters; computed live in your browser'],
    computed: ['computed in browser', 'Computed live with pmpe.js'],
    reference: ['reference', 'Definitions and conventions'],
  };
  const badge = (k) => `<span class="pe-badge pe-badge--${k}" title="${esc(BADGES[k][1])}">${esc(BADGES[k][0])}</span>`;
  const kpi = (label, value, sub, c) => `<div class="pe-kpi"><span>${label}</span><b class="${c || ''}">${value}</b>${sub ? `<small>${sub}</small>` : ''}</div>`;
  const head = (title, badges, extra) => `<div class="pe-card__head"><h3>${title}</h3>${(badges || []).map(badge).join('')}${extra || ''}</div>`;
  const slider = (id, label, min, max, step, val) => `<div class="pe-slider"><label for="pe-${id}"><span>${label}</span><output id="pe-${id}-v"></output></label><input type="range" id="pe-${id}" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;
  const seg = (name, items, cur) => `<div class="pe-seg" role="group">${items.map(([v, l]) => `<button type="button" data-${name}="${esc(v)}" aria-pressed="${String(v) === String(cur)}">${esc(l)}</button>`).join('')}</div>`;
  const pbar = (p, color) => `<span class="pe-pbar"><i style="width:${(clamp(isNum(p) ? p : 0, 0, 1) * 100).toFixed(1)}%;background:${color}"></i></span><span class="pe-pbar__v">${pct(p, 1)}</span>`;
  const dlButtons = (id) => `<span class="pe-dl"><button type="button" class="pe-btn pe-btn--sm" data-dl="${id}|csv">CSV</button><button type="button" class="pe-btn pe-btn--sm" data-dl="${id}|json">JSON</button></span>`;

  // ------------------------------------------------------------------ data
  const R = D.recession || {}, E = D.earnings || {}, M = D.macro || {}, I = D.info || {}, SY = D.synthetic || {}, BN = D.bayesnet || {};
  const L = LIVE && LIVE.ok ? Object.assign({}, D.ledger, { records: LIVE.records, summary: null }) : (D.ledger || {});
  const RS = R.summary || {}, ES = E.summary || {}, MS = M.summary || {}, IS = I.summary || {}, SS = SY.summary || {};
  const LREC = (L.records || []).slice().sort((a, b) => a.seq - b.seq);
  const FC = LREC.filter((r) => r.type === 'forecast');
  const RESOLVED = new Map(LREC.filter((r) => r.type === 'resolution').map((r) => [r.event_id, r]));
  const VOID = new Set(LREC.filter((r) => r.type === 'void').map((r) => r.event_id));
  const hyp = (arr, i) => (Array.isArray(arr) && arr[i]) || {};
  const RH = RS.hypotheses || (R.tests || []).filter((t) => t.kind === 'preregistered');
  const EH = ES.hypotheses || (E.tests || []).filter((t) => t.kind === 'preregistered');
  const MH = {};
  (MS.hypotheses || []).forEach((h) => { MH[h.id] = h; });
  const V = D.venues || {}, VS = V.summary || {}, VH = {};
  (VS.hypotheses || []).forEach((h) => { VH[h.id] = h; });
  const VLIVE_OK = !!(VLIVE && VLIVE.ok);
  const VLED = new Map(((VLIVE_OK ? VLIVE.rows : V.ledger) || []).map((r) => [Number(r.seq), r]));
  const VWHERE = VLIVE_OK ? 'live comparison' : 'comparison bundled with this page';
  const VSRC = VLIVE_OK ? `${VWHERE}, fetched ${utc(VLIVE.fetched)}` : `${VWHERE}${VLIVE && VLIVE.error ? ` (live copy not used: ${VLIVE.error})` : ''}`;
  const scoreOf = (list, f) => (list || []).find((r) => r.forecast === f) || {};
  const sigH = (h) => isNum(h.p_holm) && h.p_holm < 0.05;
  const CHAIN = (function () {
    const GEN = '0'.repeat(64);
    let prev = GEN, ok = 0; const bad = [];
    LREC.forEach((r, i) => { if (r.prev_hash === prev && r.seq === i) ok++; else bad.push(r.seq); prev = r.hash; });
    const live = !!(LIVE && LIVE.ok), headMatches = !!(L.verify && L.verify.head === prev);
    const verified = bad.length === 0 && (live || (!!L.verify && L.verify.ok === true && headMatches));
    return { ok, bad, n: LREC.length, head: prev, headMatches, live, verified };
  })();
  function ledgerScore() { // resolved, non-void forecasts recorded before their event closed
    const rows = FC.filter((r) => RESOLVED.has(r.event_id) && !VOID.has(r.event_id) && Date.parse(r.ts) < Date.parse(r.close_time));
    const y = rows.map((r) => (RESOLVED.get(r.event_id).outcome >= 0.5 ? 1 : 0)), p = rows.map((r) => r.p);
    const withM = rows.map((r, i) => [get(r, 'market.mid', null), y[i], p[i]]).filter((x) => isNum(x[0]));
    return { n: rows.length, days: uniq(rows.map((r) => String(r.close_time).slice(0, 10))).length, nM: withM.length,
      brier: rows.length ? P.brier(p, y) : null, ll: rows.length ? P.logLoss(p, y) : null,
      bMarket: withM.length ? P.brier(withM.map((x) => x[0]), withM.map((x) => x[1])) : null,
      bModelM: withM.length ? P.brier(withM.map((x) => x[2]), withM.map((x) => x[1])) : null };
  }
  const LEDGER_SRC = CHAIN.live
    ? `live from <code>ledger/forecasts.jsonl</code> on GitHub, fetched ${esc(utc(LIVE.fetched))}`
    : `snapshot bundled with this page (${esc(utc(D.generated_utc))}); live copy not used: ${esc((LIVE && LIVE.error) || 'not fetched')}`;
  function status(r) {
    if (VOID.has(r.event_id)) return { key: 'void', label: 'void' };
    const res = RESOLVED.get(r.event_id);
    if (res) return { key: 'resolved', label: 'resolved', outcome: res.outcome };
    return Date.parse(r.close_time) <= Date.now() ? { key: 'closed', label: 'closed, awaiting result' } : { key: 'open', label: 'open' };
  }
  const REC_SRC = [['src_anxious', 'SPF anxious index'], ['src_spread', 'Term spread'], ['src_sahm', 'Sahm rule'], ['src_claims', 'Initial claims']];
  const REC_AGG = [['linear_pool', 'Linear pool'], ['naive_bayes', 'Naive Bayes'], ['dependence_adjusted_bayes', 'Dependence-adjusted Bayes'], ['stacking', 'Stacking']];
  const REC_ALL = ['base_rate', 'best_single', 'linear_pool', 'median', 'log_pool', 'extremized', 'naive_bayes', 'dependence_adjusted_bayes', 'stacking', 'bma', 'optimal_linear'];
  const REC_RAW = {
    anxious: ['SPF probability of a real-GDP decline in t+1', (v) => pct(v, 1)],
    spread: ['10y minus 3m Treasury spread, average of quarter t−3', (v) => sgn(v, 2) + ' pp'],
    sahm: ['Real-time Sahm rule, first month of t', (v) => fx(v, 2) + ' pp'],
    claims: ['Initial claims, 4-week average, log change y/y', (v) => sgn(v, 3)],
  };

  // ------------------------------------------------------------------ state
  const ebLast = (ES.eb_priors || []).slice(-1)[0];
  const MK_DEFAULT = { q: 0.6, sd: 0.25, bid: 52, ask: 55, depthYes: '', depthNo: '', fee: 0.07, bankroll: 1000, kelly: 0.25, maxFrac: 0.05, minEdge: 1, maxLoss: '', share: 1, from: null, edited: false };
  const S = {
    tab: 'overview', recIdx: Math.max(0, (R.forecasts || []).length - 1), dashFam: 'all', pick: FC.length ? FC[0].seq : null,
    bb: ebLast ? { m: ebLast.a / (ebLast.a + ebLast.b), s: ebLast.a + ebLast.b, n: get(E, 'manifest.params.history', 12), k: 10 } : { m: 0.6, s: 5, n: 12, k: 10 },
    odds: { prior: isNum(ES.test_beat_rate) ? +ES.test_beat_rate.toFixed(3) : 0.7, items: [
      { label: 'Upward EPS revisions', pEH: 0.45, pEnH: 0.30 }, { label: 'Beat 10 of last 12 quarters', pEH: 0.55, pEnH: 0.35 },
      { label: 'Low analyst dispersion', pEH: 0.55, pEnH: 0.45 }] },
    ev: { prior: 0.15, items: [
      { label: 'Yield curve inverted', pEH: '', pEnH: '', llr: 0.9, group: 'rates', rho: 0.6 },
      { label: 'Futures price rate cuts', pEH: '', pEnH: '', llr: 0.5, group: 'rates', rho: 0.6 },
      { label: 'Sahm rule triggered', pEH: 0.6, pEnH: 0.15, llr: Math.log(4), group: 'labor', rho: 0.5 },
      { label: 'Initial claims up y/y', pEH: '', pEnH: '', llr: 0.6, group: 'labor', rho: 0.5 },
      { label: 'Survey: GDP decline likely', pEH: '', pEnH: '', llr: 0.7, group: '', rho: 0 }] },
    bn: {}, mk: Object.assign({}, MK_DEFAULT),
    cal: { recCol: 'linear_pool', bins: 10, earnCol: 'dependence_adjusted_bayes', study: 'R' },
    sc: { events: [{ label: 'Event A', p: 0.6, pos: 100, price: 55 }, { label: 'Event B', p: 0.5, pos: 100, price: 46 }, { label: 'Event C', p: 0.3, pos: -50, price: 33 }], rho: 0.4, n: 20000, seed: 7, fees: 0 },
    mc: { P: [[0.90, 0.08, 0.02], [0.35, 0.45, 0.20], [0.25, 0.10, 0.65]], start: 0, H: 12 },
    deal: { P: [[0.55, 0.20, 0.22, 0, 0, 0.03], [0, 0.70, 0.18, 0.10, 0, 0.02], [0, 0, 0.30, 0, 0.68, 0.02], [0, 0, 0.10, 0.50, 0, 0.40]] },
    ex: 'scoresR', sort: {},
  };
  (function () {
    const tr = BN.example_trace || {}, net = BN.network;
    if (!net) return;
    Object.entries(tr.evidence || {}).forEach(([k, s]) => { const n = net.nodes.find((x) => x.name === k); if (n && n.states.indexOf(s) >= 0) S.bn[k] = n.states.indexOf(s); });
  })();

  // ------------------------------------------------------------------ theme, charts, svg, tex
  const FALLBACK = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'];
  function theme() {
    const cs = getComputedStyle(root);
    const v = (n, fb) => (cs.getPropertyValue(n) || '').trim() || fb;
    return { s: FALLBACK.map((c, i) => v('--s' + (i + 1), c)), grid: v('--pe-grid', '#e1e0d9'), axis: v('--pe-axis', '#c3c2b7'),
      ink: v('--pe-ink', '#1a1a18'), ink2: v('--pe-ink-2', '#2f2e2a'), muted: v('--pe-muted', '#6b6963'), faint: v('--pe-faint', '#8f8c84'),
      surface: v('--pe-surface', '#ffffff'), rule: v('--pe-rule', '#e6e2d8'), ruleStrong: v('--pe-rule-strong', '#d3cec1'),
      accent: v('--pe-accent', '#14594b'), pos: v('--pe-pos', '#157347'), neg: v('--pe-neg', '#b42318'), font: cs.fontFamily || 'system-ui, sans-serif' };
  }
  function rgba(c, a) {
    c = String(c).trim(); let m;
    if ((m = /^#([0-9a-f]{3})$/i.exec(c))) c = '#' + m[1].split('').map((x) => x + x).join('');
    if ((m = /^#([0-9a-f]{6})/i.exec(c))) { const n = parseInt(m[1], 16); return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`; }
    if ((m = /^rgba?\(([^)]+)\)/i.exec(c))) return `rgba(${m[1].split(/[\s,/]+/).filter(Boolean).slice(0, 3).join(',')},${a})`;
    return c;
  }
  const hasPlotly = () => !!(window.Plotly && window.Plotly.react);
  const hasKatex = () => !!(window.katex && window.katex.render);
  const narrow = () => root.clientWidth < 640;
  function themed(l) {
    const t = theme();
    const axis = (a) => {
      a = Object.assign({}, a || {});
      const title = typeof a.title === 'string' ? { text: a.title } : Object.assign({}, a.title || {});
      title.font = Object.assign({ color: t.muted, size: 12 }, title.font || {});
      delete a.title;
      return Object.assign({ gridcolor: t.grid, linecolor: t.axis, zerolinecolor: t.axis, tickcolor: t.axis, showline: true, zeroline: false,
        ticks: 'outside', ticklen: 3, automargin: true, tickfont: { color: t.muted, size: 11 } }, a, { title });
    };
    const out = Object.assign({ paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: t.font, size: 12, color: t.ink2 },
      margin: { l: 56, r: 16, t: 30, b: 46 }, hovermode: 'closest', dragmode: false,
      legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1, yanchor: 'bottom', font: { color: t.ink2, size: 11.5 }, bgcolor: 'rgba(0,0,0,0)' },
      hoverlabel: { bgcolor: t.surface, bordercolor: t.ruleStrong, font: { color: t.ink, family: t.font, size: 12 } } }, l);
    Object.keys(out).forEach((k) => { if (/^[xy]axis\d*$/.test(k)) out[k] = axis(out[k]); });
    if (!out.xaxis) out.xaxis = axis({});
    if (!out.yaxis) out.yaxis = axis({});
    return out;
  }
  const PCFG = { displaylogo: false, displayModeBar: false, responsive: false };
  let CHARTS = [], SVGS = [];
  const RENDERED = new Set(), STALE = new Set();
  function chart(tab, el, fn) {
    if (!el) return null;
    CHARTS = CHARTS.filter((c) => c.el.isConnected && c.el !== el);
    const c = { tab, el, fn };
    CHARTS.push(c);
    draw(c);
    return c;
  }
  function draw(c) {
    if (!c || !c.el.isConnected) return;
    if (!hasPlotly()) {
      if (!c.el.querySelector('.pe-noplot')) c.el.innerHTML = '<p class="pe-noplot">Chart unavailable: Plotly did not load (offline or blocked). The numbers are in the text and tables of this panel.</p>';
      return;
    }
    let spec;
    try { spec = c.fn(); } catch (e) { console.error(e); c.el.innerHTML = `<p class="pe-error">Chart error: ${esc(e.message)}</p>`; return; }
    if (!spec) return;
    if (c.el.querySelector('.pe-noplot, .pe-error')) c.el.innerHTML = '';
    try {
      window.Plotly.react(c.el, spec.data, themed(spec.layout || {}), PCFG);
      c.onClick = spec.onClick || null;
      if (c.onClick && !c.el.__peClick && c.el.on) { c.el.on('plotly_click', (ev) => { const cc = CHARTS.find((x) => x.el === c.el); if (cc && cc.onClick) cc.onClick(ev); }); c.el.__peClick = true; }
    } catch (e) { console.error(e); }
  }
  const redraw = (tab) => CHARTS.filter((c) => c.tab === tab && c.el.isConnected).forEach(draw);
  const chartById = (id) => CHARTS.find((c) => c.el.id === id);
  function svgDraw(tab, el, fn) {
    if (!el) return;
    SVGS = SVGS.filter((s) => s.el.isConnected && s.el !== el);
    SVGS.push({ tab, el, fn });
    fn(el);
  }
  const redrawSvgs = (tab) => SVGS.filter((s) => s.tab === tab && s.el.isConnected).forEach((s) => s.fn(s.el));
  const widthOf = (el) => Math.max(280, Math.round((el && el.getBoundingClientRect().width) || 640));
  function tex(scope) {
    $$('[data-tex]', scope).forEach((n) => {
      const src = n.getAttribute('data-tex');
      if (hasKatex()) {
        try { window.katex.render(src, n, { displayMode: n.classList.contains('pe-tex--block'), throwOnError: false, strict: 'ignore', output: 'htmlAndMathml' }); n.classList.remove('pe-tex--plain'); return; } catch (e) { /* plain-text fallback below */ }
      }
      n.textContent = src;
      n.classList.add('pe-tex--plain');
    });
  }
  const T = (src, inline) => `<span class="pe-tex${inline ? '' : ' pe-tex--block'}" data-tex="${esc(src)}"></span>`;
  function $(sel, el) { return (el || root).querySelector(sel); }
  function $$(sel, el) { return Array.from((el || root).querySelectorAll(sel)); }

  // ------------------------------------------------------------------ sortable tables and downloads
  const TABLES = {};
  function autoFmt(v, key) {
    if (v == null || v === '') return '–';
    if (typeof v === 'number') {
      if (/^p_|p_value|p_holm/.test(key)) return fmtP(v);
      if (Number.isInteger(v)) return int(v);
      if (Math.abs(v) >= 1000) return int(v);
      return fx(v, 4);
    }
    if (typeof v === 'boolean') return v ? 'yes' : 'no';
    if (typeof v === 'object') { const s = JSON.stringify(v); return esc(s.length > 80 ? s.slice(0, 78) + '…' : s); }
    return esc(v);
  }
  function mountTable(host, id, rows, cols, opts) {
    if (!host) return;
    TABLES[id] = { host, rows: rows || [], cols, opts: opts || {} };
    renderTable(id);
  }
  function renderTable(id) {
    const t = TABLES[id];
    if (!t || !t.host.isConnected) return;
    const st = S.sort[id] || t.opts.sort || null;
    const rows = t.rows.slice();
    if (st) {
      const c = t.cols.find((x) => x.key === st.key);
      if (c) {
        const val = c.sortv || ((r) => r[c.key]);
        const dir = st.dir === 'desc' ? -1 : 1;
        const isNull = (x) => x == null || x === '' || (typeof x === 'number' && !isFinite(x));
        rows.sort((a, b) => {
          const va = val(a), vb = val(b), na = isNull(va), nb = isNull(vb);
          if (na || nb) return na === nb ? 0 : na ? 1 : -1;
          return (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb), 'en', { numeric: true })) * dir;
        });
      }
    }
    const th = t.cols.map((c) => {
      const on = st && st.key === c.key;
      const aria = on ? (st.dir === 'desc' ? 'descending' : 'ascending') : 'none';
      const inner = c.nosort ? esc(c.label) : `<button type="button" class="pe-th" data-sort="${id}|${esc(c.key)}">${esc(c.label)}<i aria-hidden="true">${on ? (st.dir === 'desc' ? ' ▼' : ' ▲') : ''}</i></button>`;
      return `<th scope="col" class="${c.txt ? 'txt' : ''}" aria-sort="${aria}"${c.title ? ` title="${esc(c.title)}"` : ''}>${inner}</th>`;
    }).join('');
    const body = rows.map((r) => `<tr${t.opts.rowAttr ? ' ' + t.opts.rowAttr(r) : ''}>${t.cols.map((c) => {
      const v = r[c.key];
      const k = [c.cls ? c.cls(v, r) : '', c.txt ? 'txt' : '', c.wrap ? (c.wrap === true ? 'wrap' : c.wrap) : '', c.mono ? 'mono' : ''].filter(Boolean).join(' ');
      return `<td${k ? ` class="${k}"` : ''}>${c.fmt ? c.fmt(v, r) : autoFmt(v, c.key)}</td>`;
    }).join('')}</tr>`).join('');
    t.host.innerHTML = `<div class="pe-table-wrap"><table class="pe-table"><thead><tr>${th}</tr></thead><tbody>${body || `<tr><td class="txt pe-empty" colspan="${t.cols.length}">No rows.</td></tr>`}</tbody></table></div>`;
  }
  function flat(o, pre, out) {
    out = out || {};
    Object.entries(o || {}).forEach(([k, v]) => { const key = pre ? pre + '.' + k : k; if (v && typeof v === 'object' && !Array.isArray(v)) flat(v, key, out); else out[key] = v; });
    return out;
  }
  function toCSV(rows, tail) { // tail: columns to put last (provenance)
    const cols = [], seen = new Set(tail || []);
    rows.forEach((r) => Object.keys(r).forEach((k) => { if (!seen.has(k)) { seen.add(k); cols.push(k); } }));
    cols.push(...(tail || []));
    const cell = (v) => { if (v == null) return ''; if (typeof v === 'object') v = JSON.stringify(v); v = String(v); return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
    return [cols.map(cell).join(',')].concat(rows.map((r) => cols.map((c) => cell(r[c])).join(','))).join('\r\n') + '\r\n';
  }
  function saveFile(name, text, type) {
    try {
      const url = URL.createObjectURL(new Blob([text], { type: type + ';charset=utf-8' }));
      const a = document.createElement('a');
      a.href = url; a.download = name; a.style.display = 'none';
      document.body.appendChild(a); a.click();
      setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 2000);
    } catch (e) { console.error(e); }
  }
  const DL = {};
  const DS_STUDY = { scoresR: 'recession', testsR: 'recession', forecastsR: 'recession', scoresE: 'earnings', testsE: 'earnings', quarterE: 'earnings',
    scoresM: 'macro', familyM: 'macro', scoresV: 'venues', familyV: 'venues', infoI: 'info', balancedI: 'info', s1: 'synthetic', s2: 'synthetic', s3: 'synthetic' };
  function provenance(id) { // what every download says about itself: run, code, model version, and for the ledger where it came from
    const m = get(D, (DS_STUDY[id] || '_') + '.manifest', null) || {};
    const p = { dataset: (DL[id] || {}).name || id, downloaded_utc: new Date().toISOString().slice(0, 19) + 'Z', model_version: D.model_version || '', bundle_generated_utc: D.generated_utc || '' };
    if (m.experiment_id) Object.assign(p, { experiment_id: m.experiment_id, study: m.study || '', run_utc: m.created_utc || '', git_commit: get(m, 'code.git_commit', ''), source_sha256: get(m, 'code.source_sha256', ''), preregistration: m.preregistration || '' });
    if (id === 'ledger') Object.assign(p, { ledger_source: CHAIN.live ? RAW + 'forecasts.jsonl' : 'snapshot in data/terminal_data.json', ledger_fetched_utc: CHAIN.live ? LIVE.fetched : '', ledger_head: CHAIN.head, ledger_verified: CHAIN.verified });
    return p;
  }
  function doDownload(id, fmt) {
    const d = DL[id];
    if (!d) return;
    const data = d.rows();
    if (id === 'bundle') { saveFile(d.name + '.json', JSON.stringify(data, null, 2), 'application/json'); return; } // carries generated_utc, model_version and every manifest
    const prov = provenance(id);
    if (fmt === 'csv') {
      const pc = {};
      Object.keys(prov).forEach((k) => { pc['_' + k] = prov[k]; });
      saveFile(d.name + '.csv', toCSV((Array.isArray(data) ? data : [data]).map((r) => Object.assign(flat(r), pc)), Object.keys(pc)), 'text/csv');
    } else saveFile(d.name + '.json', JSON.stringify({ provenance: prov, rows: data }, null, 2), 'application/json');
  }
  // ------------------------------------------------------------------ shell, tabs, URL hash
  const TABS = [['overview', 'Overview'], ['dashboard', 'Probability dashboard'], ['explorer', 'Event explorer'], ['bayes', 'Bayesian updating'],
    ['evidence', 'Evidence tree'], ['market', 'Market vs model'], ['calibration', 'Calibration'], ['scenarios', 'Scenario simulator'],
    ['experiments', 'Experiments'], ['math', 'Math']];
  const TAB_KEYS = TABS.map((t) => t[0]);
  const RENDER = {};
  function shell() {
    const ok = CHAIN.verified;
    const chipTitle = CHAIN.live ? `Live ledger, fetched ${utc(LIVE.fetched)}: ${LIVE.hashOk}/${LIVE.n} SHA-256 hashes recomputed in your browser`
      : `Snapshot bundled with this page; live copy not used: ${(LIVE && LIVE.error) || 'not fetched'}`;
    root.innerHTML = `
<div class="pe-shell">
  <header class="pe-top">
    <div class="pe-brand"><b>Prediction-market probability engine</b><span>Source aggregation, market comparison and calibration. Study results from the pre-registered runs; everything interactive is computed in your browser.</span></div>
    <div class="pe-status" aria-label="Data status">
      <span class="pe-chip ${ok ? 'is-ok' : 'is-bad'}" title="${esc(chipTitle)}; chain links re-checked: ${CHAIN.ok}/${CHAIN.n}"><i></i>Ledger ${CHAIN.live ? 'live' : 'snapshot'} · ${ok ? 'verified' : 'check failed'} · ${int(CHAIN.n)} records · <code>${esc(shortHash(CHAIN.head))}</code></span>
      <span class="pe-chip"><i class="is-acc"></i>${esc(D.model_version || 'pmpe')} · pmpe.js ${esc(P.version || '')}</span>
      <span class="pe-chip">Results ${esc(utc(D.generated_utc))}</span>
    </div>
  </header>
  <nav class="pe-tabs" role="tablist" aria-label="Terminal sections">${TABS.map(([k, l], i) => `<button type="button" role="tab" id="pe-tab-${k}" aria-controls="pe-panel-${k}" aria-selected="false" tabindex="-1" data-tab="${k}"><span class="n">${String(i + 1).padStart(2, '0')}</span>${l}</button>`).join('')}</nav>
  ${TABS.map(([k]) => `<section class="pe-panel" role="tabpanel" id="pe-panel-${k}" aria-labelledby="pe-tab-${k}" data-panel="${k}" hidden></section>`).join('')}
  <footer class="pe-foot">Study results: <code>data/terminal_data.js</code>, generated ${esc(utc(D.generated_utc))} by ${esc(D.model_version || 'pmpe')}. Ledger: ${LEDGER_SRC}. Interactive numbers: <code>pmpe.js</code> ${esc(P.version || '')}, the browser port of the Python core, checked against it value by value. Badges say what each panel shows: <b>historical one-time test</b> (pre-registered, run once on held-out data), <b>descriptive</b>, <b>synthetic</b> (simulation with a known truth), <b>live</b> (forecast ledger), <b>illustrative</b> (teaching parameters). Not investment advice: the model did not beat the market in study M, and ledger forecasts are recorded, never traded. Code, pre-registration and tutorial: <a href="${REPO}" target="_blank" rel="noopener">github.com/RasmusCodes/prediction-market-probability-engine</a> · <a href="${esc(BASE)}data/terminal_data.json" download>results bundle (JSON)</a></footer>
</div>`;
  }
  function readHash() {
    const q = new URLSearchParams(String(location.hash || '').replace(/^#/, ''));
    const t = q.get('tab');
    return { tab: TAB_KEYS.includes(t) ? t : null, event: q.get('event'), q: q.get('q') };
  }
  function writeHash() {
    const q = new URLSearchParams();
    q.set('tab', S.tab);
    if (S.tab === 'market' && S.mk.from) q.set('event', S.mk.from);
    const rr = (R.forecasts || [])[S.recIdx];
    if (S.tab === 'explorer' && rr) q.set('q', rr.target_q);
    const h = '#' + q.toString();
    if (location.hash !== h) { try { history.replaceState(null, '', h); } catch (e) { /* sandboxed frame */ } }
  }
  function activate(tab, opts) {
    opts = opts || {};
    if (!TAB_KEYS.includes(tab)) tab = 'overview';
    S.tab = tab;
    $$('.pe-tabs [role="tab"]').forEach((b) => { const on = b.dataset.tab === tab; b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; });
    $$('.pe-panel').forEach((p) => { p.hidden = p.dataset.panel !== tab; });
    const panel = $(`.pe-panel[data-panel="${tab}"]`);
    if (!RENDERED.has(tab)) {
      RENDERED.add(tab);
      try { RENDER[tab](panel); tex(panel); } catch (e) { console.error(e); panel.innerHTML = `<p class="pe-error">This section failed to render: ${esc(e.message)}</p>`; }
    } else {
      STALE.delete(tab);
      redraw(tab);
      redrawSvgs(tab);
    }
    const btn = $(`#pe-tab-${tab}`);
    if (btn && opts.reveal && btn.scrollIntoView) btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    if (!opts.noHash) writeHash();
  }
  function toTop() { const r = root.getBoundingClientRect(); if (r.top < 0 && root.scrollIntoView) root.scrollIntoView({ block: 'start' }); }

  // ------------------------------------------------------------------ 1. overview
  RENDER.overview = function (el) {
    const rs = R.scores || [];
    const llLP = scoreOf(rs, 'linear_pool').log_loss, llDAB = scoreOf(rs, 'dependence_adjusted_bayes').log_loss, llNB = scoreOf(rs, 'naive_bayes').log_loss;
    const rh2 = hyp(RH, 1), eh = [0, 1, 2, 3].map((i) => hyp(EH, i));
    const h1 = MH['M-H1'] || {}, h2 = MH['M-H2'] || {}, h3 = MH['M-H3'] || {};
    let maxCorr = NaN;
    (get(RS, 'last_origin_dab.llr_corr', []) || []).forEach((row, i) => row.forEach((c, j) => { if (i !== j && isNum(c) && !(c <= maxCorr)) maxCorr = c; }));
    const avgWins = isNum(llLP) && isNum(llDAB) && llLP <= llDAB;
    const q1r = `<b>${avgWins ? 'Simple averaging wins' : 'Bayesian aggregation wins'} on recessions.</b> Linear-pool log loss ${fx(llLP)} vs ${fx(llDAB)} for dependence-adjusted Bayes (R-H2, one-sided p = ${fmtP(rh2.p_value)}) and ${fx(llNB)} for naive Bayes, with ${int(RS.oos_events)} recession quarters in ${int(RS.n_oos)} and source log-likelihood ratios correlated up to ${fx(maxCorr, 2)}.`;
    const e1 = eh[0], e2 = eh[1];
    const q1e = `<b>${e1.mean_diff < 0 && sigH(e1) ? 'Dependence-adjusted Bayes wins' : 'No significant gain'} on earnings.</b> Log-loss difference against the linear pool ${sgn(e1.mean_diff, 4)} nats per forecast (E-H1, Holm p = ${fmtP(e1.p_holm)}) and against naive Bayes ${sgn(e2.mean_diff, 4)} (E-H2, Holm p = ${fmtP(e2.p_holm)}), over ${int(ES.n_test)} forecasts.`;
    const s1 = SY.s1 || [];
    const bc = Object.entries(SS.s1_best_counts || {}).sort((a, b) => b[1] - a[1]);
    const q1s = bc.length ? `<b>${esc(nm(bc[0][0]))} is best in ${bc[0][1]} of ${s1.length} simulated settings</b>${bc.slice(1, 3).map(([k, v]) => `, ${esc(nm(k))} in ${v}`).join('')} (S1: ${uniq(s1.map((r) => r.k)).join('/')} sources, correlation ${uniq(s1.map((r) => r.rho)).join('/')}, ${uniq(s1.map((r) => r.n_train)).join('/')} training cases).` : 'S1 results are not in this bundle.';
    const coefM = Array.isArray(h1.coef) ? h1.coef[h1.coef.length - 1] : NaN;
    const q2a = `<b>${sigH(h1) ? 'The model adds information' : 'The model adds nothing the price does not already contain'}.</b> In ${int(MS.test_markets)} Kalshi macro markets (${int(MS.test_releases)} releases) the model's weight next to the market's is ${fx(coefM, 3)} (t = ${fx(h1.t_model, 2)}, M-H1 Holm p = ${fmtP(h1.p_holm)}).`;
    const d2 = h2.mean_diff_market_minus_model;
    const q2b = `<b>The market ${d2 < 0 ? 'beats' : 'trails'} the model</b>: its log loss is ${d2 < 0 ? 'lower' : 'higher'} by ${fx(Math.abs(d2), 3)} nats per market (M-H2, DM = ${fx(h2.dm_stat, 2)}, Holm p = ${fmtP(h2.p_holm)}).`;
    const HOR = ['30d', '7d', '1d', '1h'], bal = I.balanced || [];
    let allUp = bal.length > 0, h0 = '', hN = '';
    const parts = uniq(bal.map((r) => r.domain)).map((d) => {
      const rr = bal.filter((r) => r.domain === d).sort((a, b) => HOR.indexOf(a.horizon) - HOR.indexOf(b.horizon));
      const a = rr[0], z = rr[rr.length - 1]; h0 = a.horizon; hN = z.horizon;
      if (!(z.skill > a.skill)) allUp = false;
      return `${esc(d)} ${fx(a.skill, 2)} → ${fx(z.skill, 2)}`;
    });
    const q2c = `<b>${allUp ? 'Prices sharpen toward the close.' : 'Information flow is mixed.'}</b> Log-loss skill over the base rate for the same markets at each horizon, ${esc(h0)} → ${esc(hN)} before close: ${parts.join(', ')}.`;
    const e3 = eh[2], e4 = eh[3];
    const br = ES.beat_rate_by_year || {}, yrs = Object.keys(br).sort();
    const q3a = `<b>${e3.mean_diff < 0 && sigH(e3) ? 'Shrinking short firm histories helps' : 'Shrinkage gives no significant gain'}.</b> Empirical-Bayes firm beat rates against raw firm rates: ${sgn(e3.mean_diff, 4)} nats per forecast (E-H3, Holm p = ${fmtP(e3.p_holm)}).`;
    const q3b = `<b>${e4.mean_diff < 0 && sigH(e4) ? 'Recent base rates beat long ones' : 'Rolling and expanding base rates tie'}.</b> Rolling against all-history base rate: ${sgn(e4.mean_diff, 4)} nats (E-H4, Holm p = ${fmtP(e4.p_holm)}); the beat rate drifted from ${pct(br[yrs[0]], 0)} in ${esc(yrs[0])} to ${pct(br[yrs[yrs.length - 1]], 0)} in ${esc(yrs[yrs.length - 1])}.`;
    const s2r = SS.s2_regret || {}, ns = Object.keys(s2r).map(Number).sort((a, b) => a - b);
    const lo = s2r[String(ns[0])] || {}, hi = s2r[String(ns[ns.length - 1])] || {};
    const q3c = `<b>Base rates matter most for short histories.</b> Regret with ${ns[0]} observations per unit: raw ${fx(lo.raw)}, pooled ${fx(lo.pooled)}, empirical Bayes ${fx(lo.empirical_bayes)}; with ${ns[ns.length - 1]}: ${fx(hi.raw)}, ${fx(hi.pooled)}, ${fx(hi.empirical_bayes)}.`;
    const ranked = rs.filter((r) => isNum(r.log_loss)).sort((a, b) => a.log_loss - b.log_loss);
    const nbRank = ranked.findIndex((r) => r.forecast === 'naive_bayes') + 1;
    const q4a = `<b>${nbRank === ranked.length ? 'Naive Bayes is the worst forecast' : `Naive Bayes ranks ${nbRank} of ${ranked.length}`} on recessions</b> (log loss ${fx(llNB)}; best: ${esc(nm(ranked.length ? ranked[0].forecast : ''))}, ${fx(ranked.length ? ranked[0].log_loss : NaN)}). Treating correlated sources as independent counts their shared signal more than once.`;
    const q4b = `Dependence-adjusted weights count the four recession sources as ${fx(get(RS, 'last_origin_dab.effective_sources', NaN), 2)} independent ones at the last origin, and the four earnings sources as ${fx(get(ES, 'aggregator_last_year.effective_sources', NaN), 2)}.`;
    const byRho = SS.s1_mean_regret_by_rho || {}, rhos = Object.keys(byRho).sort((a, b) => +a - +b);
    const dabMax = Math.max(...rhos.map((r) => byRho[r].dependence_adjusted_bayes));
    const q4c = `<b>Naive-Bayes regret grows with correlation:</b> ${rhos.map((r) => `${fx(byRho[r].naive_bayes)} at ρ = ${fx(+r, 1)}`).join(', ')}; dependence-adjusted Bayes stays at or below ${fx(dabMax)}.`;
    const bs = h3.bootstrap || {};
    const q5a = `<b>${h3.mean < 0 ? 'No.' : 'Not significantly.'}</b> The pre-registered rule (trade when model EV after taker fees exceeds 2¢) earned ${sc(h3.mean)} per contract on ${int(h3.n)} trades (95% bootstrap CI ${sc(bs.lo)} to ${sc(bs.hi)}; M-H3 one-sided p = ${fmtP(h3.p_one_sided)}), against an apparent EV of ${sc(h3.mean_apparent_ev)}.`;
    const ts = MS.trading_sensitivity || {}, th = Object.keys(ts).sort((a, b) => +a - +b);
    const q5b = `${th.every((k) => ts[k].mean < 0) ? '<b>Every threshold loses:</b>' : '<b>Thresholds differ:</b>'} ${th.map((k) => `${cents(+k, 0)} rule ${sc(ts[k].mean)} per contract (${int(ts[k].n)} trades)`).join(', ')}.`;
    const s3 = SS.s3 || [], sg = uniq(s3.map((r) => r.sigma_model)).sort((a, b) => a - b);
    const g = (s, m) => s3.find((r) => r.sigma_model === s && r.model === m) || {};
    const sLo = sg[0], sHi = sg[sg.length - 1];
    const q5c = `<b>Apparent edges shrink with model noise.</b> At model noise σ = ${sHi} the raw model shows ${sc(g(sHi, 'raw').apparent_ev)} apparent EV but realizes ${sc(g(sHi, 'raw').realised_ev)}; shrinking toward the market cuts the apparent EV to ${sc(g(sHi, 'shrunk').apparent_ev)}. At σ = ${sLo} most of it survives (${sc(g(sLo, 'raw').apparent_ev)} → ${sc(g(sLo, 'raw').realised_ev)}).`;
    const vAll = (V.by_family || []).find((f) => f.family === 'all') || {}, vh1 = VH['V-H1'] || {};
    const q2v = `<b>A second venue prices the same propositions alike.</b> On ${int(VS.pairs)} matched CPI, unemployment, FOMC and payroll propositions, Kalshi and Polymarket mids correlate ${fx(vAll.corr, 3)} (mean gap ${fx(vAll.mean_abs_gap * 100, 1)} points); log loss ${fx(vAll.ll_kalshi)} vs ${fx(vAll.ll_polymarket)} (V-H1 p = ${fmtP(vh1.p_two_sided)}).`;
    const QS = [
      ['Q1', 'When does Bayesian aggregation beat simple averaging?', [['historical', 'R', q1r], ['historical', 'E', q1e], ['synthetic', 'S1', q1s]], [['experiments', 'Experiments'], ['explorer', 'Event explorer']]],
      ['Q2', 'How much information do market prices contain?', [['historical', 'M', q2a], ['historical', 'M', q2b]].concat(VS.pairs ? [['historical', 'V', q2v]] : [], [['descriptive', 'I', q2c]]), [['market', 'Market vs model'], ['experiments', 'Experiments']]],
      ['Q3', 'When do base rates help?', [['historical', 'E', q3a], ['historical', 'E', q3b], ['synthetic', 'S2', q3c]], [['bayes', 'Bayesian updating'], ['calibration', 'Calibration']]],
      ['Q4', 'How should correlated sources be combined?', [['historical', 'R', q4a], ['historical', 'R, E', q4b], ['synthetic', 'S1', q4c]], [['evidence', 'Evidence tree'], ['explorer', 'Event explorer']]],
      ['Q5', 'Is there positive expected value after costs?', [['historical', 'M', q5a], ['historical', 'M', q5b], ['synthetic', 'S3', q5c]], [['market', 'Market vs model'], ['dashboard', 'Probability dashboard']]],
    ];
    const sumI = Object.values(IS.domains || {}).reduce((s, d) => s + (d.markets || 0), 0), nDom = Object.keys(IS.domains || {}).length;
    const studies = [
      ['R', 'historical', 'Recession', RS.question, `${int(RS.n_oos)} quarters, ${int(RS.oos_events)} in recession`, (RS.oos_window || []).join(' to '), R.manifest],
      ['E', 'historical', 'Earnings beats', ES.question, `${int(ES.n_test)} forecasts, ${int(ES.test_quarters)} quarters`, (ES.test_window || []).join(' to '), E.manifest],
      ['M', 'historical', 'Macro markets', MS.question, `${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases`, MS.test_window_start ? 'from ' + MS.test_window_start : '–', M.manifest],
      ...(VS.pairs ? [['V', 'historical', 'Kalshi vs Polymarket', VS.question, `${int(VS.pairs)} pairs, ${int(VS.releases)} release dates`, `${VS.period_first} to ${VS.period_last}`, V.manifest || null]] : []),
      ['I', 'descriptive', 'Information in prices', 'Log-loss skill of Kalshi prices over a base rate, by domain and time to close', `${int(sumI)} markets, ${nDom} domains`, 'later half of each domain', I.manifest || null],
      ['S1', 'synthetic', 'Correlated sources', 'Aggregator regret as source correlation, count and training size vary', `${s1.length} settings`, 'simulation', SY.manifest || null],
      ['S2', 'synthetic', 'Short histories', 'Raw, pooled and empirical-Bayes base rates', `${(SY.s2 || []).length} settings`, 'simulation', SY.manifest || null],
      ['S3', 'synthetic', 'Apparent vs realized edge', 'How much apparent EV survives model noise, raw and shrunk', `${(SY.s3 || []).length} settings`, 'simulation', SY.manifest || null],
      ['Ledger', 'live', 'Forecast ledger', 'Kalshi macro forecasts recorded before the outcome', `${FC.length} forecasts, ${RESOLVED.size} resolved`, FC.length ? 'since ' + utc(FC[0].ts).slice(0, 10) : '–', null],
    ];
    el.innerHTML = `
<section class="pe-card">
  ${head('What this engine does', ['reference'])}
  <p class="pe-lede">The engine estimates the probability of well-defined events by combining several sources with Bayes' rule, adjusting for sources that share information. It then compares those probabilities with prediction-market prices after spreads and fees, and keeps score of its own calibration in a tamper-evident, hash-chained forecast ledger. Four pre-registered studies on real data and three simulations test when each step works. Every number here comes from those studies' results or is computed live in your browser with <code>pmpe.js</code>.</p>
  <div class="pe-kpis">${[
    kpi('Recession quarters', int(RS.n_oos), `${int(RS.oos_events)} in recession · study R`),
    kpi('Earnings forecasts', int(ES.n_test), `${int(ES.test_quarters)} quarters · study E`),
    kpi('Macro markets', int(MS.test_markets), `${int(MS.test_releases)} releases · study M`),
    kpi('Markets profiled', int(sumI), `${nDom} domains · study I`),
    kpi('Simulated settings', int(s1.length + (SY.s2 || []).length + (SY.s3 || []).length), 'S1, S2, S3'),
    kpi('Live forecasts', int(FC.length), `${RESOLVED.size} resolved · ledger`)].join('')}</div>
</section>
<section class="pe-card">
  ${head('Five research questions', ['historical', 'descriptive', 'synthetic'])}
  <div class="pe-qs">${QS.map(([n, q, items, go]) => `<article class="pe-q"><div class="pe-q__n">${n}</div><div class="pe-q__body"><h4>${esc(q)}</h4><ul class="pe-evid">${items.map(([k, sid, t]) => `<li><span class="pe-evid__tag">${badge(k)}<code>${esc(sid)}</code></span><span>${t}</span></li>`).join('')}</ul><p class="pe-q__go">${go.map(([t, l]) => `<button type="button" class="pe-link" data-goto="${t}">${esc(l)} →</button>`).join('')}</p></div></article>`).join('')}</div>
</section>
<section class="pe-card">
  ${head('Studies', ['historical', 'descriptive', 'synthetic', 'live'])}
  <div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Study</th><th class="txt">Type</th><th class="txt">Question</th><th class="txt">Sample</th><th class="txt">Window</th><th class="txt">Experiment id</th><th class="txt">Created</th></tr></thead><tbody>${studies.map(([id, kind, title, q, sample, win, man]) => `<tr><td class="txt"><b>${esc(id)}</b> ${esc(title)}</td><td class="txt">${badge(kind)}</td><td class="txt wrap">${esc(q || '')}</td><td class="txt wrap-s">${esc(sample)}</td><td class="txt wrap-s">${esc(win)}</td><td class="txt mono">${man ? esc(man.experiment_id) : id === 'Ledger' ? 'head ' + esc(shortHash(get(L, 'verify.head', ''))) : '<span class="pe-muted">not in bundle</span>'}</td><td class="txt wrap-s">${man ? esc(utc(man.created_utc)) : id === 'Ledger' && FC.length ? esc(utc(FC[FC.length - 1].ts)) : '–'}</td></tr>`).join('')}</tbody></table></div>
  <p class="pe-note">Pre-registration: ${esc(get(R, 'manifest.preregistration', 'docs/PREREGISTRATION.md'))}. Each manifest records the code hash, git commit and SHA-256 of every input file.</p>
</section>`;
  };

  // ------------------------------------------------------------------ 2. probability dashboard (live ledger)
  RENDER.dashboard = function (el) {
    const v = L.verify || {};
    const st = FC.map(status);
    const count = (k) => st.filter((s) => s.key === k).length;
    const nextClose = FC.filter((r, i) => st[i].key === 'open').map((r) => r.close_time).sort()[0];
    const posEv = FC.filter((r) => get(r, 'extra.comparison.best_side', null)).length;
    const h2 = MH['M-H2'] || {}, h3 = MH['M-H3'] || {};
    const note = (FC.find((r) => get(r, 'extra.note', null)) || {}).extra;
    const fams = uniq(FC.map(famOf));
    el.innerHTML = `
<section class="pe-card">
  ${head('Live forecast ledger', ['live'], `<span class="pe-note">${FC.length} forecasts · ${count('open')} open · ${count('resolved')} resolved${count('closed') ? ` · ${count('closed')} closed, awaiting result` : ''}</span>`)}
  <div class="pe-kpis">${[
    kpi('Forecasts', int(FC.length), `${uniq(FC.map(famOf)).length} event families`),
    kpi('Next close', nextClose ? esc(utc(nextClose)) : '–', 'first scheduled resolution'),
    kpi('Positive EV after fees', `${posEv} of ${FC.length}`, 'as recorded; not traded'),
    kpi('Resolved and scored', int(get(L, 'summary.resolved_scored', RESOLVED.size)), 'scores appear in Calibration'),
    kpi('Chain', CHAIN.verified ? 'verified' : 'check failed', `${CHAIN.live ? 'live' : 'snapshot'} · head ${esc(shortHash(CHAIN.head))}`, CHAIN.verified ? 'pos' : 'neg')].join('')}</div>
  <div class="pe-callout"><b>Not a trading signal.</b> In study M this model did not beat the market out of sample: the market's log loss was ${h2.mean_diff_market_minus_model < 0 ? 'lower' : 'higher'} by ${fx(Math.abs(h2.mean_diff_market_minus_model), 3)} nats (M-H2), and the pre-registered 2¢ rule ${h3.mean < 0 ? 'lost' : 'made'} ${cents(Math.abs(h3.mean))} per contract after fees (M-H3). These forecasts build a public, tamper-evident track record; nothing is traded.${note && note.note ? ` Ledger note: “${esc(note.note)}”` : ''}</div>
  <div class="pe-toolbar"><span class="pe-label">Event family</span>${seg('fam', [['all', 'All']].concat(fams.map((f) => [f, famInfo(f)[0]])), S.dashFam)}<span class="pe-note">Click a row to open it in the market-vs-model calculator.</span></div>
  <div id="pe-dash-table"></div>
</section>
<div class="pe-grid">
  <section class="pe-card">
    ${head('Ledger verification', ['live', 'computed'])}
    <table class="pe-kv"><tbody>
      <tr><td>Records shown</td><td>${CHAIN.live ? '<span class="pos">live</span> · ' : '<span class="neg">snapshot</span> · '}${LEDGER_SRC}</td></tr>
      <tr><td>SHA-256 recomputed in your browser</td><td>${LIVE && isNum(LIVE.hashOk) ? `${LIVE.hashOk} of ${LIVE.n} match${LIVE.badHash.length ? ` · mismatch at #${LIVE.badHash.join(', #')}` : ''}` : '–'}</td></tr>
      <tr><td>Chain links re-checked in your browser</td><td>${CHAIN.ok} of ${CHAIN.n} consistent${CHAIN.bad.length ? ` · broken at #${CHAIN.bad.join(', #')}` : ''}</td></tr>
      <tr><td>Bundled snapshot unchanged in the live copy</td><td>${LIVE && typeof LIVE.prefix === 'boolean' ? (LIVE.prefix ? `<span class="pos">yes</span> · first ${int(LIVE.snapN)} records identical` : '<span class="neg">no</span>') : '–'}</td></tr>
      <tr><td>Anchored heads (<code>ledger/ANCHORS.md</code>)</td><td>${LIVE && isNum(LIVE.anchorsOk) ? `${LIVE.anchorsOk} of ${LIVE.anchorsInCopy} match${LIVE.anchors > LIVE.anchorsInCopy ? ` (${LIVE.anchors - LIVE.anchorsInCopy} newer than this copy)` : ''}` : '–'}</td></tr>
      <tr><td>Python verifier at export (<code>pmpe live verify</code>)</td><td>${v.ok ? '<span class="pos">ok</span>' : '<span class="neg">failed</span>'} · ${int(v.records)} records · ${(v.problems || []).length} problems${CHAIN.live ? '' : ` · head ${CHAIN.headMatches ? 'matches' : '<span class="neg">differs</span>'}`}</td></tr>
      <tr><td>Head (SHA-256)</td><td class="mono wrap">${esc(CHAIN.head || '–')}</td></tr>
      <tr><td>First / last record</td><td>${FC.length ? esc(utc(LREC[0].ts)) + ' / ' + esc(utc(LREC[LREC.length - 1].ts)) : '–'}</td></tr>
    </tbody></table>
    <p class="pe-note">Each record stores the SHA-256 hash of the record before it, and its own hash covers its content plus that link. Editing, deleting or reordering any old record breaks the chain at that point, and each head hash is committed to the public repository. Your browser fetches the current ledger from GitHub, recomputes every hash from the raw lines and checks that the snapshot bundled with this page is an unchanged prefix of it; if any check fails, it shows the snapshot instead.</p>
  </section>
  <section class="pe-card">
    ${head('Record anatomy', ['live'], `<label class="pe-field pe-field--inline"><span>Record</span><select id="pe-anat">${FC.map((r) => `<option value="${r.seq}">#${r.seq} ${esc(r.event_id)}</option>`).join('')}</select></label>`)}
    <div id="pe-anat-body"></div>
  </section>
</div>`;
    const rowsAll = FC.map((r, i) => {
      const m = r.market || {}, c = get(r, 'extra.comparison', {}) || {};
      const mid = isNum(m.mid) ? m.mid : null;
      let ev;
      if (c.best_side) ev = `<span class="pos">${esc(String(c.best_side).toUpperCase())} ${sc(c.best_ev)}</span>`;
      else if (isNum(c.best_ev)) ev = `<span class="pe-muted">no trade (${sc(c.best_ev)})</span>`;
      else ev = `<span class="pe-muted" title="${esc((c.warnings || []).join('; '))}">no executable quote</span>`;
      return { seq: r.seq, fam: famOf(r), event_id: r.event_id, question: r.question, p: r.p, _quote: `${cents(m.bid, 0)} / ${cents(m.ask, 0)}`, _mid: mid,
        _diff: mid == null ? null : (isNum(c.difference) ? c.difference : r.p - mid), _ev: ev, _evv: isNum(c.best_ev) ? c.best_ev : null,
        _h: get(r, 'extra.hours_to_close', null), _status: st[i], _out: st[i].outcome };
    });
    const cols = [
      { key: 'seq', label: '#', fmt: (x) => String(x) },
      { key: 'event_id', label: 'Event', txt: true, mono: true },
      { key: 'question', label: 'Question', txt: true, wrap: true },
      { key: 'p', label: 'Model p', fmt: (x) => pct(x, 1) },
      { key: '_quote', label: 'Bid / ask', sortv: (r) => r._mid, fmt: (x) => x },
      { key: '_mid', label: 'Mid', fmt: (x) => (isNum(x) ? pct(x, 1) : '<span class="pe-muted">one-sided</span>') },
      { key: '_diff', label: 'Model − mid', fmt: (x) => pp(x), cls: (x) => cls(x) },
      { key: '_ev', label: 'Best EV after fees', sortv: (r) => r._evv, fmt: (x) => x },
      { key: '_h', label: 'Hours to close', fmt: (x) => fx(x, 1), title: 'At the time the forecast was recorded' },
      { key: '_status', label: 'Status', txt: true, sortv: (r) => r._status.key, fmt: (x) => `<span class="pe-pill pe-pill--${x.key}">${esc(x.label)}</span>` },
      { key: '_out', label: 'Outcome', fmt: (x) => (x == null ? '–' : x >= 0.5 ? 'YES' : 'NO') },
    ];
    const mount = () => mountTable($('#pe-dash-table', el), 'dash', S.dashFam === 'all' ? rowsAll : rowsAll.filter((r) => r.fam === S.dashFam), cols,
      { rowAttr: (r) => `data-ledger="${r.seq}" tabindex="0" class="is-click" title="Open ${esc(r.event_id)} in the market-vs-model calculator"` });
    mount();
    el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-fam]');
      if (!b) return;
      S.dashFam = b.dataset.fam;
      $$('[data-fam]', el).forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.fam === S.dashFam)));
      mount();
    });
    const anat = () => {
      const r = FC.find((x) => String(x.seq) === String(S.pick)) || FC[0];
      if (!r) return;
      const s = r.settlement || {}, src = (r.sources || [])[0] || {}, m = r.market || {};
      const kv = [['schema', r.schema], ['seq · type · ts', `${r.seq} · ${r.type} · ${utc(r.ts)}`], ['event', r.event_id], ['question', r.question],
        ['model p', `${pct(r.p, 2)} (${r.aggregator || ''})`], ['source', `${src.name || '–'}: mean ${fx(src.mean, 3)}, sd ${fx(src.sd, 3)}`],
        ['settlement', `${s.venue || ''}: strike ${fx(s.strike, s.decimals || 0)}, published to ${s.decimals} decimal(s), YES needs an unrounded value ≥ ${fx(s.payout_if_unrounded_at_least, (s.decimals || 0) + 2)}`],
        ['market at record', `bid ${cents(m.bid, 0)}, ask ${cents(m.ask, 0)}, 24h volume ${int(m.volume_24h)}, open interest ${int(m.open_interest)}`],
        ['close', utc(r.close_time)], ['model version · code', `${r.model_version} · ${r.code_commit || '–'}`], ['prev_hash', r.prev_hash], ['hash', r.hash]];
      $('#pe-anat-body', el).innerHTML = `<table class="pe-kv"><tbody>${kv.map(([k, x]) => `<tr><td>${esc(k)}</td><td class="${/hash/.test(k) ? 'mono wrap' : 'wrap'}">${esc(x)}</td></tr>`).join('')}</tbody></table>${s.rule ? `<p class="pe-note">Rule: ${esc(s.rule)}</p>` : ''}`;
    };
    const sel = $('#pe-anat', el);
    if (sel) { sel.value = String(S.pick); sel.addEventListener('change', () => { S.pick = sel.value; anat(); }); }
    anat();
  };
  // ------------------------------------------------------------------ 3. event explorer
  function recSpec() {
    const t = theme(), rows = R.forecasts || [];
    const labels = rows.map((r) => r.target_q);
    const data = REC_SRC.concat(REC_AGG).map(([key, label], i) => ({
      type: 'scatter', mode: 'lines', x: labels, y: rows.map((r) => r[key]), name: label, xaxis: 'x', yaxis: i < 4 ? 'y' : 'y2',
      line: { color: t.s[i], width: i < 4 ? 1.6 : 2 }, hovertemplate: `${esc(label)}: %{y:.1%}<extra></extra>`,
    }));
    const shapes = [];
    let s0 = -1;
    rows.forEach((r, i) => {
      if (r.y === 1 && s0 < 0) s0 = i;
      const end = r.y !== 1 || i === rows.length - 1;
      if (end && s0 >= 0) { const e = r.y === 1 ? i : i - 1; shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: s0 - 0.5, x1: e + 0.5, y0: 0, y1: 1, fillcolor: rgba(t.muted, 0.16), line: { width: 0 }, layer: 'below' }); s0 = -1; }
    });
    shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: S.recIdx, x1: S.recIdx, y0: 0, y1: 1, line: { color: t.ink, width: 1, dash: 'dot' } });
    const ticks = labels.filter((q) => /Q1$/.test(q) && +q.slice(0, 4) % 5 === 0);
    return {
      data,
      layout: { height: narrow() ? 520 : 480, hovermode: 'x unified', shapes, margin: { l: 52, r: 12, t: 24, b: 40 },
        legend: { orientation: 'h', x: 0, y: -0.1, yanchor: 'top', xanchor: 'left' },
        xaxis: { type: 'category', tickmode: 'array', tickvals: ticks, ticktext: ticks.map((q) => q.slice(0, 4)), anchor: 'y2', showgrid: false },
        yaxis: { domain: [0.56, 1], range: [0, 1.02], tickformat: '.0%', title: 'sources' },
        yaxis2: { domain: [0, 0.44], range: [0, 1.02], tickformat: '.0%', title: 'aggregators' },
        annotations: [{ xref: 'paper', yref: 'paper', x: 0.01, y: 1, yanchor: 'top', xanchor: 'left', showarrow: false, text: 'Calibrated sources', font: { size: 11, color: t.muted } },
          { xref: 'paper', yref: 'paper', x: 0.01, y: 0.44, yanchor: 'top', xanchor: 'left', showarrow: false, text: 'Aggregated forecasts', font: { size: 11, color: t.muted } }] },
      onClick: (ev) => { const pt = ev && ev.points && ev.points[0]; if (!pt) return; const i = labels.indexOf(pt.x); selectQuarter(i >= 0 ? i : pt.pointIndex); },
    };
  }
  function selectQuarter(i) {
    const rows = R.forecasts || [];
    if (!(i >= 0 && i < rows.length)) return;
    S.recIdx = i;
    const sel = $('#pe-rq');
    if (sel) sel.value = String(i);
    renderRecDetail();
    draw(chartById('pe-rec-chart'));
    if (S.tab === 'explorer') writeHash();
  }
  function renderRecDetail() {
    const host = $('#pe-rec-detail');
    const r = (R.forecasts || [])[S.recIdx];
    if (!host || !r) return;
    const y = r.y === 1;
    const ll = (p) => (isNum(p) ? -Math.log(Math.max(y ? p : 1 - p, 1e-12)) : NaN);
    const colorOf = (key) => { const i = REC_SRC.concat(REC_AGG).findIndex((x) => x[0] === key); return i >= 0 ? `var(--s${i + 1})` : 'var(--pe-faint)'; };
    const src = REC_SRC.map(([key, label]) => { const k = key.slice(4), raw = r['raw_' + k], d = REC_RAW[k] || [k, (v) => fx(v, 3)]; return `<tr><td class="txt"><i class="pe-sw" style="background:${colorOf(key)}"></i>${esc(label)}<small class="pe-muted pe-block">${esc(d[0])}</small></td><td class="mono">${d[1](raw)}</td><td class="txt">${pbar(r[key], colorOf(key))}</td><td>${fx(ll(r[key]), 3)}</td></tr>`; }).join('');
    const agg = REC_ALL.filter((k) => k in r).map((k) => `<tr><td class="txt">${esc(nm(k))}</td><td class="txt">${pbar(r[k], colorOf(k))}</td><td>${fx(ll(r[k]), 3)}</td><td>${fx(scoreOf(R.scores, k).log_loss, 3)}</td></tr>`).join('');
    host.innerHTML = `
<p class="pe-detail-head"><b>Forecast made after ${esc(r.origin)} for ${esc(r.target_q)}</b> · outcome: ${y ? '<span class="pe-pill pe-pill--rec">recession quarter</span>' : '<span class="pe-pill">no recession</span>'} · prior ${pct(r.prior, 1)} · trained on ${int(r.n_train_agg)} quarters with ${int(r.train_events)} recession quarters</p>
<div class="pe-grid pe-grid--flush">
  <div><h4 class="pe-h4">Sources: raw input and calibrated probability</h4><div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Source</th><th>Raw input</th><th class="txt">P(recession)</th><th>Log loss</th></tr></thead><tbody>${src}</tbody></table></div></div>
  <div><h4 class="pe-h4">Aggregators</h4><div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Aggregator</th><th class="txt">Forecast</th><th title="Log loss of this quarter's forecast">This quarter</th><th title="Mean log loss over all ${int(RS.n_oos)} quarters">All quarters</th></tr></thead><tbody>${agg}</tbody></table></div></div>
</div>`;
  }
  function ladderSpec(fam) {
    const t = theme();
    const recs = FC.filter((r) => famOf(r) === fam && r.settlement).sort((a, b) => a.settlement.strike - b.settlement.strike);
    const x = recs.map((r) => r.settlement.strike);
    return {
      data: [
        { x, y: recs.map((r) => get(r, 'market.bid', null)), mode: 'lines', line: { color: rgba(t.s[1], 0.85), width: 1 }, name: 'bid', showlegend: false, hovertemplate: 'strike %{x}: bid %{y:.2f}<extra></extra>' },
        { x, y: recs.map((r) => get(r, 'market.ask', null)), mode: 'lines', line: { color: rgba(t.s[1], 0.85), width: 1 }, fill: 'tonexty', fillcolor: rgba(t.s[1], 0.22), name: 'Market bid–ask', hovertemplate: 'strike %{x}: ask %{y:.2f}<extra></extra>' },
        { x, y: recs.map((r) => r.p), mode: 'lines+markers', name: 'Model P(YES)', line: { color: t.s[0], width: 2 }, marker: { size: 8, color: t.s[0], line: { color: t.surface, width: 2 } }, customdata: recs.map((r) => r.event_id), hovertemplate: '%{customdata}<br>model %{y:.1%}<extra></extra>' },
      ],
      layout: { height: 290, xaxis: { title: famInfo(fam)[1] }, yaxis: { title: 'P(YES)', tickformat: '.0%', range: [-0.02, 1.02] }, margin: { l: 52, r: 12, t: 30, b: 46 } },
    };
  }
  function domainTemplates() {
    const dm = IS.domains || {}, sk = IS.skill_by_domain_horizon || {};
    const range = (d) => { const v = Object.values(sk[d] || {}).filter(isNum); return v.length ? `${fx(Math.min(...v), 2)} to ${fx(Math.max(...v), 2)}` : 'n/a'; };
    const info = (d) => (dm[d] ? `Study I: ${int(dm[d].markets)} Kalshi markets in ${int(dm[d].series)} series, base rate ${pct(dm[d].base_rate, 0)}, market skill over the base rate ${range(d)} across horizons.` : '');
    const go = (t, l) => ` <button type="button" class="pe-link" data-goto="${t}">${l} →</button>`;
    const u3 = FC.find((r) => /^KXU3/.test(r.event_id) && r.settlement && r.settlement.rule);
    const ex = u3 ? ` Ledger example: “${esc(u3.settlement.rule)}” Published to ${u3.settlement.decimals} decimal, so YES needs an unrounded rate of at least ${fx(u3.settlement.payout_if_unrounded_at_least, 2)}%.` : '';
    return [
      ['Corporate earnings', 'A company reports quarterly earnings per share above the consensus mean (study E), or above a stated figure (exchange contracts).',
        'Firm beat history shrunk toward the cross-section, analyst revisions before the report, forecast dispersion, seasonal beat rates, guidance.',
        'Pin down the figure (GAAP or adjusted EPS), the consensus snapshot and the source; exchange contracts settle on the reported number as their rules define it.',
        `Study E: ${int(ES.n_test)} test forecasts over ${int(ES.test_quarters)} quarters (pre-registered). ${info('earnings')}${go('calibration', 'Calibration')}`],
      ['M&amp;A', 'An announced deal closes by a stated date, or at all.',
        'Antitrust stage (second request, remedies, litigation), financing, shareholder and foreign-investment approvals, the merger-arbitrage spread, completion rates for similar deals.',
        'Define “closes” (completion, not just approval), the date and time zone, and what happens on termination or a renegotiated price.',
        `Illustrative only: the merger-approval Bayesian network and the absorbing deal pipeline. No real-data study.${go('evidence', 'Evidence tree')}${go('scenarios', 'Scenario simulator')}`],
      ['Regulatory decisions', 'An agency approves or decides something by a date: a drug approval by its target date, a rule finalized, a license granted.',
        'Agency calendars and statutory deadlines, advisory-committee votes, historical approval rates by application type, docket activity.',
        'The official publication or announcement is usually the source; a delay past the date resolves NO; check how partial or conditional decisions count.',
        `${info('regulatory')}${go('experiments', 'Experiments')}`],
      ['Macro releases', 'A published statistic is above a strike: CPI m/m above 0.2%, payrolls above 150k, unemployment above 4.1%.',
        'Nowcasts (Cleveland Fed inflation nowcast, Atlanta Fed GDPNow), recent prints, survey consensus, historical forecast-error scales.',
        `The figure as published, at its published precision. Kalshi CPI rounds to one decimal, so “above 0.2%” needs a published 0.3%, that is an unrounded value of at least 0.25%.${ex}`,
        `Study M: ${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases from ${esc(MS.test_window_start || '')} (pre-registered). Live ledger: ${FC.length} forecasts. ${info('macro')}${go('market', 'Market vs model')}`],
      ['Recessions', 'The NBER dates quarter t+1 as part of a recession.',
        'SPF probability of a GDP decline (the anxious index), the 10y minus 3m term spread, the real-time Sahm rule, initial jobless claims.',
        `The NBER Business Cycle Dating Committee announces peaks and troughs months to more than a year after the fact; study R waits ${int(get(R, 'manifest.params.label_lag_quarters', NaN))} quarters before a label enters training.`,
        `Study R: ${int(RS.n_oos)} quarters from ${esc((RS.oos_window || [])[0] || '')}, ${int(RS.oos_events)} recession quarters (pre-registered). Chart above.`],
      ['Product launches', 'A company releases a product or feature by a date.',
        'Official announcements and event calendars, beta or waitlist status, regulatory filings, supply-chain reports, the company’s record of slipping dates.',
        'Define “released” (generally available, or preview and limited beta), the region and the source.',
        `${info('product')}${go('experiments', 'Experiments')}`],
      ['Political events', 'A candidate wins, a bill passes a chamber, an official leaves office by a date.',
        'Polls and poll averages, past results, whip counts and the floor schedule, statements by the people involved.',
        'Certified results or official records; check whether a media call counts and how recounts, delays and ties resolve.',
        `${info('political')}${go('experiments', 'Experiments')}`],
    ];
  }
  RENDER.explorer = function (el) {
    const rows = R.forecasts || [];
    const fams = uniq(FC.map(famOf));
    el.innerHTML = `
<section class="pe-card">
  ${head('Recession study, quarter by quarter', ['historical'], `<span class="pe-note">Study R · ${int(RS.n_oos)} out-of-sample quarters · shaded: NBER recession quarters</span>`)}
  <div class="pe-toolbar"><label class="pe-field pe-field--inline"><span>Target quarter</span><select id="pe-rq">${rows.map((r, i) => `<option value="${i}">${esc(r.target_q)}${r.y === 1 ? ' (recession)' : ''}</option>`).join('')}</select></label><span class="pe-note">Or click the chart. Each forecast is made at the end of the origin quarter with data available then.</span></div>
  <div class="pe-chart" id="pe-rec-chart"></div>
  <div id="pe-rec-detail" class="pe-detail"></div>
</section>
<section class="pe-card">
  ${head('Live ledger events', ['live', 'computed'], `<span class="pe-note">Model survival curve against the market's bid–ask band, by strike</span>`)}
  <div class="pe-grid pe-grid--flush">${fams.map((f, i) => `<div><h4 class="pe-h4">${esc(famInfo(f)[0])} <code>${esc(f)}</code></h4><div class="pe-chart" id="pe-ladder-${i}"></div></div>`).join('')}</div>
  <h4 class="pe-h4">Every ledger probability recomputed in your browser</h4>
  <div id="pe-ladder-table"></div>
  <p class="pe-note">Recomputed p = 1 − Φ((threshold − mean) / sd), with the rounding-aware threshold from <code>PMPE.thresholdProb</code>, clipped to [0.001, 0.999] and rounded to 4 decimals as the recorder does.</p>
</section>
<section class="pe-card">
  ${head('Domain templates', ['reference'], '<span class="pe-note">How each kind of event is defined, informed and settled, and where this project covers it</span>')}
  <div class="pe-domains">${domainTemplates().map(([name, ev, evid, settle, cover]) => `<article class="pe-dom"><h4>${name}</h4><dl><dt>Event</dt><dd>${ev}</dd><dt>Evidence</dt><dd>${evid}</dd><dt>Settlement</dt><dd>${settle}</dd><dt>Covered by</dt><dd>${cover}</dd></dl></article>`).join('')}</div>
</section>`;
    const sel = $('#pe-rq', el);
    sel.value = String(S.recIdx);
    sel.addEventListener('change', () => selectQuarter(+sel.value));
    chart('explorer', $('#pe-rec-chart', el), recSpec);
    renderRecDetail();
    fams.forEach((f, i) => chart('explorer', $('#pe-ladder-' + i, el), () => ladderSpec(f)));
    const lrows = FC.filter((r) => r.settlement && (r.sources || [])[0]).map((r) => {
      const s = r.settlement, src = r.sources[0];
      const raw = P.thresholdProb(src.mean, src.sd, s.strike, s.decimals);
      const re = Math.round(clamp(raw, 0.001, 0.999) * 1e4) / 1e4;
      return { seq: r.seq, event_id: r.event_id, strike: s.strike, thr: s.payout_if_unrounded_at_least, src: `${fx(src.mean, 3)} ± ${fx(src.sd, 3)}`, p: r.p, re, ok: Math.abs(re - r.p) <= 1.01e-4, dec: s.decimals };
    });
    mountTable($('#pe-ladder-table', el), 'ladder', lrows, [
      { key: 'seq', label: '#', fmt: (x) => String(x) }, { key: 'event_id', label: 'Event', txt: true, mono: true },
      { key: 'strike', label: 'Strike', fmt: (x, r) => fx(x, r.dec) }, { key: 'thr', label: 'YES needs unrounded ≥', fmt: (x, r) => fx(x, r.dec + 2) },
      { key: 'src', label: 'Source mean ± sd', fmt: (x) => x }, { key: 'p', label: 'Recorded p', fmt: (x) => fx(x, 4) },
      { key: 're', label: 'Recomputed p', fmt: (x) => fx(x, 4) }, { key: 'ok', label: 'Match', fmt: (x) => (x ? '<span class="pos">✓</span>' : '<span class="neg">differs</span>') },
    ]);
  };
  // ------------------------------------------------------------------ 4. Bayesian updating
  const s2u = (s) => (Math.log(clamp(s, 1, 500)) / Math.log(500)) * 100;
  const u2s = (u) => Math.round(Math.exp((u / 100) * Math.log(500)) * 100) / 100;
  let BB = null;
  function bbSpec() {
    const t = theme(), b = BB;
    const xs = [];
    for (let i = 1; i < 500; i++) xs.push(i / 500);
    const pr = xs.map((x) => P.betaPdf(x, b.a, b.b)), lk = xs.map((x) => P.betaPdf(x, b.k + 1, b.n - b.k + 1)), po = xs.map((x) => P.betaPdf(x, b.post.a, b.post.b));
    const peak = Math.max(Math.max(...po), Math.max(...lk));
    const ymax = Math.min(Math.max(Math.max(...pr), peak), 2.2 * peak) * 1.08;
    const bx = [b.post.lo90].concat(xs.filter((x) => x > b.post.lo90 && x < b.post.hi90), [b.post.hi90]);
    return {
      data: [
        { x: bx, y: bx.map((x) => P.betaPdf(x, b.post.a, b.post.b)), fill: 'tozeroy', mode: 'none', fillcolor: rgba(t.s[2], 0.18), name: '90% credible interval', hoverinfo: 'skip' },
        { x: xs, y: pr, mode: 'lines', name: `Prior Beta(${fx(b.a, 2)}, ${fx(b.b, 2)})`, line: { color: t.s[0], width: 2, dash: 'dash' }, hovertemplate: 'prior %{y:.2f}<extra></extra>' },
        { x: xs, y: lk, mode: 'lines', name: 'Likelihood (scaled)', line: { color: t.s[1], width: 2, dash: 'dot' }, hovertemplate: 'likelihood %{y:.2f}<extra></extra>' },
        { x: xs, y: po, mode: 'lines', name: `Posterior Beta(${fx(b.post.a, 2)}, ${fx(b.post.b, 2)})`, line: { color: t.s[2], width: 2.5 }, hovertemplate: 'posterior %{y:.2f}<extra></extra>' },
      ],
      layout: { height: narrow() ? 300 : 340, hovermode: 'x unified', xaxis: { title: 'θ, the event rate', range: [0, 1], tickformat: '.0%', hoverformat: '.1%' }, yaxis: { title: 'density', range: [0, ymax] },
        shapes: [{ type: 'line', x0: b.post.mean, x1: b.post.mean, yref: 'paper', y0: 0, y1: 1, line: { color: t.s[2], width: 1, dash: 'dot' } }] },
    };
  }
  function updateBB(el) {
    const n = Math.round(S.bb.n), k = Math.min(Math.round(S.bb.k), n), m = S.bb.m, s = S.bb.s;
    const a = m * s, b = (1 - m) * s, post = P.betaPosterior(a, b, k, n), w = s / (s + n);
    BB = { a, b, k, n, m, s, post: { a: post.a, b: post.b, mean: post.mean, sd: post.sd, lo90: post.lo90, hi90: post.hi90 } };
    const kIn = $('#pe-bb-k', el);
    kIn.max = String(n);
    if (+kIn.value > n) kIn.value = String(n);
    $('#pe-bb-m-v', el).textContent = fx(m, 3);
    $('#pe-bb-s-v', el).textContent = `${fx(s, 2)} (a ${fx(a, 2)}, b ${fx(b, 2)})`;
    $('#pe-bb-n-v', el).textContent = String(n);
    $('#pe-bb-k-v', el).textContent = String(k);
    $('#pe-bb-out', el).innerHTML = `<div class="pe-kpis pe-kpis--3">${[
      kpi('Prior mean', pct(m, 1), `worth ${fx(s, 1)} observations`),
      kpi('Observed rate', n ? `${k}/${n} = ${pct(k / n, 1)}` : 'no data', 'k successes in n trials'),
      kpi('Posterior mean', pct(post.mean, 1), `sd ${pct(post.sd, 1)}`),
      kpi('90% credible interval', `${pct(post.lo90, 1)} – ${pct(post.hi90, 1)}`, 'equal-tailed'),
      kpi('P(θ > 50%)', pct(post.probAbove(0.5), 1), 'posterior probability'),
      kpi('Weight on the prior', pct(w, 1), 'w = s / (s + n)')].join('')}</div>`;
    const f = $('#pe-bb-formula', el);
    f.innerHTML = n ? T(String.raw`\mathbb{E}[\theta\mid k]=\frac{a+k}{a+b+n}=\underbrace{${tf(w, 3)}}_{w}\times ${tf(m, 3)}+${tf(1 - w, 3)}\times\frac{${k}}{${n}}=${tf(post.mean, 3)}`)
      : T(String.raw`\mathbb{E}[\theta]=\frac{a}{a+b}=${tf(m, 3)}\quad\text{(no data yet)}`);
    tex(f);
    const c = chartById('pe-bb-chart');
    if (c) draw(c); else chart('bayes', $('#pe-bb-chart', el), bbSpec);
  }
  let OD = null;
  function odSpec() {
    const t = theme(), o = OD;
    const x = ['Prior'].concat(o.path.map((s, i) => `${i + 1}. ${s.label.length > 22 ? s.label.slice(0, 21) + '…' : s.label}`), ['Posterior']);
    const y = [P.logit(o.prior)].concat(o.path.map((s) => s.llr), [0]);
    const text = [pct(o.prior, 1)].concat(o.path.map((s) => pct(s.posterior, 1)), [pct(o.post, 1)]);
    return {
      data: [{ type: 'waterfall', x, y, measure: ['absolute'].concat(o.path.map(() => 'relative'), ['total']), text, textposition: 'outside', cliponaxis: false,
        textfont: { color: t.ink2, size: 11 }, increasing: { marker: { color: t.s[0] } }, decreasing: { marker: { color: t.s[1] } }, totals: { marker: { color: t.muted } },
        connector: { line: { color: t.axis, width: 1, dash: 'dot' } }, customdata: [['prior log-odds']].concat(o.path.map((s) => [`ln LR ${sgn(s.llr, 3)}`]), [['posterior log-odds']]),
        hovertemplate: '%{x}<br>%{customdata[0]}<br>probability after: %{text}<extra></extra>', showlegend: false }],
      layout: { height: narrow() ? 320 : 330, xaxis: { type: 'category', tickangle: narrow() ? -30 : 0 }, yaxis: { title: 'log-odds (nats)', zeroline: true, zerolinecolor: t.axis }, margin: { l: 56, r: 12, t: 30, b: 60 } },
    };
  }
  function odEditor(el) {
    $('#pe-od-edit', el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table pe-edit"><thead><tr><th class="txt">Evidence</th><th>P(E | H)</th><th>P(E | not H)</th><th>LR</th><th></th></tr></thead><tbody>${S.odds.items.map((it, i) => `<tr><td class="txt"><input type="text" data-od="${i}|label" value="${esc(it.label)}" aria-label="Evidence ${i + 1}"></td><td><input type="number" data-od="${i}|pEH" min="0.001" max="1" step="0.01" value="${esc(it.pEH)}" aria-label="P(E given H)"></td><td><input type="number" data-od="${i}|pEnH" min="0.001" max="1" step="0.01" value="${esc(it.pEnH)}" aria-label="P(E given not H)"></td><td class="mono" data-od-lr="${i}"></td><td>${S.odds.items.length > 1 ? `<button type="button" class="pe-btn pe-btn--x" data-odx="${i}" aria-label="Remove">×</button>` : ''}</td></tr>`).join('')}</tbody></table></div>`;
  }
  function updateOD(el) {
    const prior = clamp(num(S.odds.prior, 0.5), 0.001, 0.999);
    let clamped = false;
    const items = S.odds.items.map((it, i) => {
      const a0 = num(it.pEH, NaN), b0 = num(it.pEnH, NaN);
      const a = clamp(isNum(a0) ? a0 : 0.5, 1e-6, 1), b = clamp(isNum(b0) ? b0 : 0.5, 1e-6, 1);
      if (a !== a0 || b !== b0) clamped = true;
      return { label: it.label || `Evidence ${i + 1}`, llr: Math.log(a / b), a, b };
    });
    const path = P.posteriorPath(prior, items.map((x) => ({ label: x.label, llr: x.llr })));
    let seq = prior;
    items.forEach((x) => { seq = P.bayesBinary(seq, x.a, x.b); });
    const post = path.length ? path[path.length - 1].posterior : prior;
    OD = { prior, path, post };
    items.forEach((x, i) => { const c = $(`[data-od-lr="${i}"]`, el); if (c) c.textContent = fx(Math.exp(x.llr), 2); });
    $('#pe-od-table', el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table"><thead><tr><th>#</th><th class="txt">Evidence</th><th>Likelihood ratio</th><th>λ = ln LR</th><th>P(H) before</th><th>P(H) after</th></tr></thead><tbody>${path.map((s, i) => `<tr><td>${i + 1}</td><td class="txt">${esc(s.label)}</td><td>${fx(Math.exp(s.llr), 3)}</td><td class="${cls(s.llr)}">${sgn(s.llr, 3)}</td><td>${pct(s.prior, 1)}</td><td><b>${pct(s.posterior, 1)}</b></td></tr>`).join('')}</tbody></table></div>
<p class="pe-note">Prior ${pct(prior, 1)} (log-odds ${sgn(P.logit(prior), 3)}) plus Σλ = ${sgn(path.reduce((s, x) => s + x.llr, 0), 3)} gives ${pct(post, 2)}. Check: applying Bayes' theorem in probability form, one item at a time, gives ${pct(seq, 2)}.${clamped ? ' Some inputs were outside (0, 1] and were clamped.' : ''}</p>`;
    const c = chartById('pe-od-chart');
    if (c) draw(c); else chart('bayes', $('#pe-od-chart', el), odSpec);
  }
  RENDER.bayes = function (el) {
    el.innerHTML = `
<section class="pe-card">
  ${head('Beta-binomial: learning a rate from counts', ['illustrative', 'computed'])}
  <p class="pe-note pe-card__note">Prior Beta(a, b) with mean m and strength s = a + b, then k successes in n trials. The posterior is Beta(a + k, b + n − k), and its mean is a weighted average of the prior mean and the observed rate. The default prior is study E's empirical-Bayes prior for firm beat rates${ebLast ? ` (${ebLast.year}: a = ${fx(ebLast.a, 2)}, b = ${fx(ebLast.b, 2)}, fitted on ${int(ebLast.firms)} firms)` : ''}, with ${S.bb.n} quarters of history as in the study.</p>
  <div class="pe-split">
    <div>
      <div class="pe-sliders pe-sliders--2">${slider('bb-m', 'Prior mean m', 0.01, 0.99, 0.005, S.bb.m)}${slider('bb-s', 'Prior strength s = a + b', 0, 100, 0.5, s2u(S.bb.s))}${slider('bb-n', 'Trials n', 0, 200, 1, S.bb.n)}${slider('bb-k', 'Successes k', 0, S.bb.n, 1, S.bb.k)}</div>
      <div class="pe-row">${ebLast ? '<button type="button" class="pe-btn" data-bbp="eb">Study E prior</button>' : ''}<button type="button" class="pe-btn" data-bbp="flat">Uniform Beta(1, 1)</button><button type="button" class="pe-btn" data-bbp="strong">Confident prior (s = 100)</button></div>
      <div id="pe-bb-out"></div>
    </div>
    <div><div class="pe-chart" id="pe-bb-chart"></div><div class="pe-formula" id="pe-bb-formula"></div></div>
  </div>
</section>
<section class="pe-card">
  ${head('Odds form: one piece of evidence at a time', ['illustrative', 'computed'])}
  <p class="pe-note pe-card__note">Each item multiplies the odds by its likelihood ratio P(E | H) / P(E | not H); on the log-odds scale it adds λ = ln LR. The default prior is study E's test-period beat rate; the evidence items are illustrative.</p>
  <div class="pe-toolbar"><label class="pe-field pe-field--inline"><span>Prior P(H)</span><input type="number" id="pe-od-prior" min="0.001" max="0.999" step="0.01" value="${S.odds.prior}"></label><button type="button" class="pe-btn" data-odadd="1">Add evidence</button></div>
  <div id="pe-od-edit"></div>
  <div class="pe-chart" id="pe-od-chart"></div>
  <div id="pe-od-table"></div>
</section>`;
    const sync = () => { $('#pe-bb-m', el).value = S.bb.m; $('#pe-bb-s', el).value = s2u(S.bb.s); $('#pe-bb-n', el).value = S.bb.n; $('#pe-bb-k', el).max = S.bb.n; $('#pe-bb-k', el).value = S.bb.k; updateBB(el); };
    el.addEventListener('input', (e) => {
      const id = e.target.id;
      if (id === 'pe-bb-m') S.bb.m = +e.target.value;
      else if (id === 'pe-bb-s') S.bb.s = Math.max(1, u2s(+e.target.value));
      else if (id === 'pe-bb-n') { S.bb.n = +e.target.value; S.bb.k = Math.min(S.bb.k, S.bb.n); }
      else if (id === 'pe-bb-k') S.bb.k = +e.target.value;
      else if (id === 'pe-od-prior') { S.odds.prior = e.target.value; updateOD(el); return; }
      else if (e.target.dataset.od) { const [i, f] = e.target.dataset.od.split('|'); S.odds.items[+i][f] = e.target.value; updateOD(el); return; }
      else return;
      updateBB(el);
    });
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.bbp) {
        if (b.dataset.bbp === 'eb' && ebLast) Object.assign(S.bb, { m: ebLast.a / (ebLast.a + ebLast.b), s: ebLast.a + ebLast.b });
        if (b.dataset.bbp === 'flat') Object.assign(S.bb, { m: 0.5, s: 2 });
        if (b.dataset.bbp === 'strong') Object.assign(S.bb, { s: 100 });
        sync();
      } else if (b.dataset.odadd) {
        if (S.odds.items.length < 8) S.odds.items.push({ label: `Evidence ${S.odds.items.length + 1}`, pEH: 0.6, pEnH: 0.4 });
        odEditor(el); updateOD(el);
      } else if (b.dataset.odx) {
        S.odds.items.splice(+b.dataset.odx, 1);
        odEditor(el); updateOD(el);
      }
    });
    updateBB(el);
    odEditor(el);
    updateOD(el);
  };

  // ------------------------------------------------------------------ 5. evidence tree and Bayesian network
  let EV = null;
  function evItems() { return S.ev.items.map((it, i) => ({ label: it.label || `Evidence ${i + 1}`, llr: num(it.llr, 0), group: String(it.group || '').trim(), rho: clamp(num(it.rho, 0), 0, 0.99) })); }
  function drawTree(el) {
    if (!EV) return;
    const W = widthOf(el), items = EV.items, res = EV.res;
    const rows = [{ lvl: 0, kind: 'prior', label: `Prior P(H) = ${pct(EV.prior, 1)}`, meta: `log-odds ${sgn(P.logit(EV.prior), 2)}` }];
    res.groups.forEach((g) => {
      const members = items.filter((it, i) => (it.group || '_solo' + i) === g.group);
      if (String(g.group).startsWith('_solo')) rows.push({ lvl: 1, kind: 'item', label: members[0] ? members[0].label : '', val: g.sumLlr, solo: true });
      else {
        rows.push({ lvl: 1, kind: 'group', label: `Group “${g.group}”`, meta: `k ${g.k} · ρ ${fx(g.rho, 2)} · n_eff ${fx(g.effectiveSources, 2)} · Σλ ${sgn(g.sumLlr, 2)} → ${sgn(g.adjustedLlr, 2)}`, val: g.sumLlr, adj: g.adjustedLlr });
        members.forEach((m) => rows.push({ lvl: 2, kind: 'item', label: m.label, val: m.llr }));
      }
    });
    rows.push({ lvl: 0, kind: 'post', label: `Posterior: naive ${pct(EV.naive, 1)} · dependence-adjusted ${pct(EV.adj, 1)}` });
    const valW = 58, barX1 = W - valW - 6, barX0 = Math.max(W * 0.5, barX1 - 300), labW = barX0 - 10;
    const maxAbs = Math.max(0.5, ...rows.filter((r) => isNum(r.val)).map((r) => Math.abs(r.val)));
    const anyNeg = rows.some((r) => isNum(r.val) && r.val < 0);
    const zero = anyNeg ? (barX0 + barX1) / 2 : barX0 + 2;
    const scale = (anyNeg ? (barX1 - barX0) / 2 - 4 : barX1 - barX0 - 6) / maxAbs;
    const rh = (r) => (r.kind === 'group' ? 44 : 30);
    let y = 6;
    rows.forEach((r) => { r.y = y; r.cy = y + (r.kind === 'group' ? 14 : rh(r) / 2); y += rh(r); });
    const H = y + 6;
    const fit = (s, px) => { const n = Math.max(4, Math.floor(px / 6.7)); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
    let svg = `<svg class="pe-svg pe-tree" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Evidence tree: prior, dependence groups and items with their log-likelihood ratios">`;
    svg += `<line class="zero" x1="${zero}" x2="${zero}" y1="${rows[0].y + rh(rows[0])}" y2="${rows[rows.length - 1].y}"/>`;
    rows.forEach((r, i) => {
      const x = 8 + r.lvl * 18;
      if (r.lvl > 0) {
        let p = i - 1;
        while (p >= 0 && rows[p].lvl !== r.lvl - 1) p--;
        if (p >= 0) { const px = 8 + rows[p].lvl * 18 + 5, py = rows[p].kind === 'group' ? rows[p].y + 39 : rows[p].cy + 7; svg += `<path class="ln" d="M${px},${py} V${r.cy} H${x - 3}"/>`; }
      }
      const bold = r.kind !== 'item';
      if (r.kind === 'post') svg += `<line class="sep" x1="0" x2="${W}" y1="${r.y}" y2="${r.y}"/>`;
      svg += `<text class="${bold ? 'lbl b' : 'lbl'}" x="${x}" y="${r.kind === 'group' ? r.y + 18 : r.cy + 4}">${esc(fit(r.label, r.kind === 'post' || r.kind === 'prior' ? W - x - 10 : labW - x))}</text>`;
      if (r.meta) svg += `<text class="meta" x="${r.kind === 'prior' ? W - 6 : x}" y="${r.kind === 'group' ? r.y + 34 : r.cy + 4}" text-anchor="${r.kind === 'prior' ? 'end' : 'start'}">${esc(fit(r.meta, r.kind === 'prior' ? 160 : labW - x + (barX1 - barX0) - 10))}</text>`;
      if (isNum(r.val)) {
        const w = Math.abs(r.val) * scale, bx = r.val >= 0 ? zero : zero - w;
        if (r.kind === 'group') {
          svg += `<rect class="naive" x="${bx}" y="${r.cy - 8}" width="${Math.max(w, 1)}" height="16" rx="3"/>`;
          const wa = Math.abs(r.adj) * scale, ax = r.adj >= 0 ? zero : zero - wa;
          svg += `<rect class="${r.adj >= 0 ? 'pos' : 'neg'}" x="${ax}" y="${r.cy - 4}" width="${Math.max(wa, 1)}" height="8" rx="2"/>`;
          svg += `<text class="val b" x="${W - 6}" y="${r.cy + 4}" text-anchor="end">${sgn(r.adj, 2)}</text>`;
        } else {
          svg += `<rect class="${r.val >= 0 ? 'pos' : 'neg'}" x="${bx}" y="${r.cy - 5}" width="${Math.max(w, 1)}" height="10" rx="2"/>`;
          svg += `<text class="val" x="${W - 6}" y="${r.cy + 4}" text-anchor="end">${sgn(r.val, 2)}</text>`;
        }
      }
    });
    el.innerHTML = svg + '</svg>';
  }
  function etEditor(el) {
    $('#pe-et-edit', el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table pe-edit"><thead><tr><th class="txt">Evidence</th><th>P(E | H)</th><th>P(E | not H)</th><th>λ = ln LR</th><th class="txt">Group</th><th>ρ in group</th><th></th></tr></thead><tbody>${S.ev.items.map((it, i) => `<tr data-row="${i}"><td class="txt"><input type="text" data-et="${i}|label" value="${esc(it.label)}" aria-label="Evidence ${i + 1}"></td><td><input type="number" data-et="${i}|pEH" min="0.001" max="1" step="0.01" value="${esc(it.pEH)}" placeholder="–" aria-label="P(E given H)"></td><td><input type="number" data-et="${i}|pEnH" min="0.001" max="1" step="0.01" value="${esc(it.pEnH)}" placeholder="–" aria-label="P(E given not H)"></td><td><input type="number" data-et="${i}|llr" step="0.05" value="${tf(num(it.llr, 0), 3)}" aria-label="log-likelihood ratio"></td><td class="txt"><input type="text" data-et="${i}|group" value="${esc(it.group)}" placeholder="none" aria-label="Dependence group"></td><td><input type="number" data-et="${i}|rho" min="0" max="0.99" step="0.05" value="${esc(it.rho)}" aria-label="Within-group correlation"></td><td>${S.ev.items.length > 1 ? `<button type="button" class="pe-btn pe-btn--x" data-etx="${i}" aria-label="Remove">×</button>` : ''}</td></tr>`).join('')}</tbody></table></div>`;
  }
  function updateEvidence(el) {
    const prior = clamp(num(S.ev.prior, 0.5), 0.001, 0.999), items = evItems();
    const res = P.groupedEvidence(items.map((it) => ({ llr: it.llr, group: it.group, rho: it.rho })));
    const lp = P.logit(prior), naive = P.expit(lp + res.naiveLlr), adj = P.expit(lp + res.totalLlr);
    const nEff = res.groups.reduce((s, g) => s + g.effectiveSources, 0);
    EV = { prior, items, res, naive, adj };
    $('#pe-et-out', el).innerHTML = `<div class="pe-kpis">${[
      kpi('Naive posterior', pct(naive, 1), `Σλ ${sgn(res.naiveLlr, 3)}, every item independent`),
      kpi('Dependence-adjusted', pct(adj, 1), `Σλ ${sgn(res.totalLlr, 3)} after group weights`),
      kpi('Double counting removed', sgn(res.doubleCount, 3) + ' nats', `${pct(naive - adj, 1)} of probability`),
      kpi('Effective sources', fx(nEff, 2), `from ${items.length} items in ${res.groups.length} groups`)].join('')}</div>`;
    const t = $('#pe-et-tree', el);
    if (!SVGS.find((s) => s.el === t)) svgDraw('evidence', t, drawTree); else drawTree(t);
  }
  function drawDag(el) {
    const net = BN.network;
    if (!net) return;
    const W = widthOf(el), ev = S.bn;
    const depth = {};
    net.nodes.forEach((n) => { depth[n.name] = n.parents.length ? 1 + Math.max(...n.parents.map((p) => depth[p] || 0)) : 0; });
    const layers = [];
    net.nodes.forEach((n) => { (layers[depth[n.name]] = layers[depth[n.name]] || []).push(n); });
    const maxL = Math.max(...layers.map((l) => l.length)), bw = Math.min(180, (W - 16) / maxL - 18), bh = 58, gap = 36;
    const pos = {};
    layers.forEach((l, i) => l.forEach((n, j) => { pos[n.name] = { x: ((j + 0.5) / l.length) * W - bw / 2, y: 8 + i * (bh + gap) }; }));
    const H = layers.length * (bh + gap) - gap + 16;
    let svg = `<svg class="pe-svg pe-dag" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Merger-approval Bayesian network"><defs><marker id="pe-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrow"/></marker></defs>`;
    net.nodes.forEach((n) => n.parents.forEach((p) => { const a = pos[p], b = pos[n.name]; svg += `<line class="edge" x1="${a.x + bw / 2}" y1="${a.y + bh}" x2="${b.x + bw / 2}" y2="${b.y - 2}" marker-end="url(#pe-arrow)"/>`; }));
    net.nodes.forEach((n) => {
      const p = pos[n.name], last = n.states.length - 1, obs = n.name in ev;
      const q = BNM && BNM[n.name] ? BNM[n.name].post[last] : NaN;
      svg += `<g class="node${obs ? ' obs' : ''}${n.name === 'closes' ? ' query' : ''}"><rect x="${p.x}" y="${p.y}" width="${bw}" height="${bh}" rx="9"/><text class="nm" x="${p.x + 10}" y="${p.y + 19}">${esc(n.name.replace(/_/g, ' '))}</text>`;
      svg += `<rect class="track" x="${p.x + 10}" y="${p.y + 27}" width="${bw - 20}" height="6" rx="3"/><rect class="fill" x="${p.x + 10}" y="${p.y + 27}" width="${Math.max(0, (bw - 20) * (isNum(q) ? q : 0))}" height="6" rx="3"/>`;
      svg += `<text class="pv" x="${p.x + 10}" y="${p.y + 48}">${obs ? 'observed: ' + esc(n.states[ev[n.name]]) : `P(${esc(n.states[last])}) = ${pct(q, 1)}`}</text></g>`;
    });
    el.innerHTML = svg + '</svg>';
  }
  let BNM = null;
  function updateBN(el) {
    const net = BN.network;
    if (!net) return;
    const ev = S.bn, pe = P.bnQuery(net, net.nodes[0].name, ev).pEvidence;
    BNM = {};
    net.nodes.forEach((n) => { BNM[n.name] = { prior: P.bnQuery(net, n.name, {}).dist, post: pe > 0 ? P.bnQuery(net, n.name, ev).dist : n.states.map(() => NaN) }; });
    const q = 'closes' in BNM ? 'closes' : net.nodes[net.nodes.length - 1].name, qn = net.nodes.find((n) => n.name === q), last = qn.states.length - 1;
    $$('[data-bn]', el).forEach((b) => { const [name, v] = b.dataset.bn.split('|'); b.setAttribute('aria-pressed', String((name in ev ? String(ev[name]) : '-1') === v)); });
    $('#pe-bn-out', el).innerHTML = `<div class="pe-kpis pe-kpis--3">${[
      kpi(`P(${esc(q.replace(/_/g, ' '))} = ${esc(qn.states[last])})`, pct(BNM[q].post[last], 1), `prior ${pct(BNM[q].prior[last], 1)}`),
      kpi('P(evidence)', fx(pe, 4), 'probability of the observed combination'),
      kpi('Observed nodes', String(Object.keys(ev).length), Object.keys(ev).map((k) => `${k.replace(/_/g, ' ')} = ${net.nodes.find((n) => n.name === k).states[ev[k]]}`).join(', ') || 'none')].join('')}</div>
<div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Node</th><th class="txt">Parents</th><th>P(yes), no evidence</th><th>P(yes | evidence)</th><th>Change</th></tr></thead><tbody>${net.nodes.map((n) => { const l = n.states.length - 1, a = BNM[n.name].prior[l], b = BNM[n.name].post[l]; return `<tr><td class="txt">${esc(n.name.replace(/_/g, ' '))}${n.name in ev ? ' <span class="pe-pill">observed</span>' : ''}</td><td class="txt">${esc(n.parents.join(', ') || '–')}</td><td>${pct(a, 1)}</td><td><b>${pct(b, 1)}</b></td><td class="${cls(b - a)}">${pp(b - a)}</td></tr>`; }).join('')}</tbody></table></div>`;
    const d = $('#pe-bn-dag', el);
    if (!SVGS.find((s) => s.el === d)) svgDraw('evidence', d, drawDag); else drawDag(d);
  }
  // ------------------------------------------------------------------ public news as evidence (results/news/example.json)
  const NW = D.news && Array.isArray(D.news.items) ? D.news : null;
  const NW_LR = [[1 / 3, '1/3'], [0.5, '1/2'], [2 / 3, '2/3'], [1, '1'], [1.5, '1.5'], [2, '2'], [3, '3']];
  const nwPhiDefault = (base) => (base === 'market' ? num(get(NW, 'already_priced_default', 0.95), 0.95) : 0);
  S.nw = { lr: {}, base: 'market', rs: 0.9, rb: 0, phi: nwPhiDefault('market') };
  // GDELT stores titles tokenized ("2 . 7 pct", "6 %,"); close the gaps for display only (downloads keep the stored text)
  const tidy = (t) => String(t || '').replace(/\s+([.,:;?!%)])/g, '$1').replace(/([($])\s+/g, '$1').replace(/(\d)\.\s+(\d)/g, '$1.$2').replace(/(\d),\s+(\d{3})\b/g, '$1,$2');
  const nwLink = (it) => (/^https?:\/\//i.test(it.url || '') ? `<a href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">${esc(it.publisher || it.url)}</a>` : esc(it.publisher || ''));
  const nwLrOf = (story) => num(S.nw.lr[story], 1);
  function nwStories() { // stories in order of first appearance, each with its copies
    const m = new Map();
    NW.items.forEach((it) => { if (!m.has(it.story)) m.set(it.story, []); m.get(it.story).push(it); });
    return Array.from(m, ([story, items]) => ({ story, items }));
  }
  function nwCompute() { // LR 1 = says nothing about the question: not assessed, no weight (as in pmpe.news)
    const ev = NW.event || {}, base = S.nw.base === 'model' ? num(ev.model_p, NaN) : num(ev.market_mid, NaN);
    const items = NW.items.map((it) => { const lr = nwLrOf(it.story); return { story: it.story, llr: lr === 1 ? null : Math.log(lr) }; });
    const r = P.newsEvidence(items, S.nw.rs, S.nw.rb, S.nw.phi), lb = P.logit(base);
    return Object.assign(r, { base, naive: P.expit(lb + r.naiveLlr), once: P.expit(lb + r.newsLlr), post: P.expit(lb + r.incrementalLlr), nScored: items.filter((x) => x.llr != null).length });
  }
  function nwUpdate(el) {
    const r = nwCompute(), ev = NW.event || {}, market = S.nw.base === 'market';
    $('#pe-nw-rs-v', el).textContent = fx(S.nw.rs, 2);
    $('#pe-nw-rb-v', el).textContent = fx(S.nw.rb, 2);
    $('#pe-nw-phi-v', el).textContent = fx(S.nw.phi, 2);
    $$('[data-nwbase]', el).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.nwbase === S.nw.base)));
    $('#pe-nw-out', el).innerHTML = `<div class="pe-kpis">${[
      kpi('Start', pct(r.base, 1), market ? `market mid (bid ${cents(ev.bid, 0)} / ask ${cents(ev.ask, 0)})` : 'model forecast in the ledger'),
      kpi('Every copy counted', pct(r.naive, 1), r.nScored ? `Σλ ${sgn(r.naiveLlr, 3)} from ${r.nScored} scored headline${r.nScored === 1 ? '' : 's'}` : 'no story scored yet'),
      kpi('Copies counted once', pct(r.once, 1), `λ ${sgn(r.newsLlr, 3)} from ${r.nStoriesAssessed} scored stor${r.nStoriesAssessed === 1 ? 'y' : 'ies'}`),
      kpi(market ? 'After the market overlap' : 'Posterior', pct(r.post, 1), `${pct(1 - S.nw.phi, 0)} of λ is new: ${sgn(r.incrementalLlr, 3)}`)].join('')}</div>`;
    r.stories.forEach((s) => {
      const a = $(`#pe-nw-sum-${s.story}`, el), b = $(`#pe-nw-adj-${s.story}`, el);
      if (a) { a.textContent = s.kAssessed ? sgn(s.sumLlr, 3) : '–'; a.className = s.kAssessed ? cls(s.sumLlr) : ''; }
      if (b) { b.textContent = s.kAssessed ? sgn(s.adjustedLlr, 3) : '–'; b.className = s.kAssessed ? cls(s.adjustedLlr) : ''; }
    });
  }
  const nwSyncSelects = (el) => $$('[data-nwlr]', el).forEach((s) => { s.value = String(nwLrOf(s.dataset.nwlr)); });
  function nwDownload(fmt) { // the JSON is an items file for `python -m pmpe.news combine`, which reproduces these numbers
    const r = nwCompute(), ev = NW.event || {};
    const items = NW.items.map((it) => { const lr = nwLrOf(it.story), o = Object.assign({}, it); if (lr !== 1) o.lr = lr; return o; });
    const prov = Object.assign(provenance('news'), { dataset: 'pmpe_news_evidence', news_source: NW.source || '', news_query: NW.query || '',
      news_url: get(NW, 'fetched.url', ''), news_retrieved_utc: get(NW, 'fetched.retrieved_utc', ''), news_sha256: get(NW, 'fetched.sha256', ''),
      news_terms: get(NW, 'fetched.terms', ''), event: ev.ticker || '', ledger_seq: ev.seq, as_of: ev.as_of || '' });
    if (fmt === 'csv') {
      const pc = {};
      Object.keys(prov).forEach((k) => { pc['_' + k] = prov[k]; });
      saveFile('pmpe_news_evidence.csv', toCSV(items.map((it) => Object.assign({ story: it.story, published_utc: it.published_utc, publisher: it.publisher, title: it.title, url: it.url, lr: it.lr == null ? 1 : it.lr, id: it.id }, pc)), Object.keys(pc)), 'text/csv');
      return;
    }
    const start = S.nw.base === 'model' ? `--prior ${r.base}` : `--market-mid ${r.base}`;
    saveFile('pmpe_news_evidence.json', JSON.stringify({ schema: 'pmpe.news-items/1', provenance: prov,
      settings: { as_of: ev.as_of, start: r.base, start_kind: S.nw.base === 'model' ? 'model forecast' : 'market mid', rho_story: S.nw.rs, rho_between: S.nw.rb, already_priced: S.nw.phi, threshold: NW.threshold },
      reproduce: `python -m pmpe.news combine pmpe_news_evidence.json --as-of ${ev.as_of} ${start} --already-priced ${S.nw.phi} --rho-story ${S.nw.rs} --rho-between ${S.nw.rb} --threshold ${NW.threshold}`,
      result: { naive_llr: r.naiveLlr, story_llr: r.storyLlr, news_llr: r.newsLlr, incremental_llr: r.incrementalLlr, posterior_naive: r.naive, posterior_without_market_discount: r.once, posterior: r.post },
      items }, null, 2), 'application/json');
  }
  function nwCard() {
    if (!NW) return `<section class="pe-card">${head('Public news as evidence', ['descriptive', 'computed'])}<p class="pe-note">The news example is not in this data bundle.</p></section>`;
    const ev = NW.event || {}, pit = NW.point_in_time || {}, st = nwStories(), dropped = NW.dropped_examples || [];
    const big = st.reduce((a, b) => (b.items.length > a.items.length ? b : a), st[0] || { story: 0, items: [] });
    const settled = String(ev.settlement || '').replace(/(^|\s)-(\d)/g, '$1' + MINUS + '$2');
    return `
<section class="pe-card" id="pe-news">
  ${head('Public news as evidence', ['descriptive', 'computed'], `<span class="pe-dl"><button type="button" class="pe-btn pe-btn--sm" data-nwdl="csv">CSV</button><button type="button" class="pe-btn pe-btn--sm" data-nwdl="json">JSON</button></span>`)}
  <p class="pe-note pe-card__note">Real headlines from the ${esc(NW.source || 'news search')} for <code>${esc(NW.query || '')}</code>, fetched ${esc(utc(get(NW, 'fetched.retrieved_utc', '')))}, as they stood before live-ledger forecast #${esc(ev.seq)}: <b>${esc(ev.question || ev.ticker || '')}</b> (<code>${esc(ev.ticker || '')}</code>), recorded ${esc(utc(ev.as_of))}. Only titles, links, publishers and times are stored. Score a story with a likelihood ratio LR = P(story | YES) / P(story | NO); LR 1 means it says nothing about the question and gives it no weight. The copies of one story count as k / (1 + (k − 1)ρ) items and the stories as one group with correlation ρ between them. When the market price is the start, only the share 1 − φ of the news is new, because the price already reflects public news (<code>PMPE.newsEvidence</code>, the port of <code>pmpe.news</code>).</p>
  <div class="pe-kpis">${[
    kpi('Headlines fetched', int(pit.n_fetched), `search window from ${esc(utc((NW.window || [])[0]))}`),
    kpi('Published before the forecast', int(pit.kept), 'the only ones used'),
    kpi('Dropped as too late', int(pit.dropped_published_at_or_after), `published at or after ${esc(utc(pit.as_of))}${pit.dropped_undated ? `; ${int(pit.dropped_undated)} undated` : ''}`, pit.dropped_published_at_or_after ? 'neg' : ''),
    kpi('Stories', int(st.length), big.items.length > 1 ? `largest: ${big.items.length} copies of one report` : 'no story has copies')].join('')}</div>
  ${dropped.length ? `<details><summary class="pe-note">Headlines the point-in-time filter dropped (${int(dropped.length)} of ${int(pit.dropped_published_at_or_after)} shown)</summary>
  <div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Published (UTC)</th><th class="txt">Headline</th><th class="txt">Publisher</th></tr></thead><tbody>${dropped.map((d) => `<tr><td class="txt mono">${esc(utc(d.published_utc).replace(/ UTC$/, ''))}</td><td class="txt wrap">${esc(tidy(d.title))}</td><td class="txt">${nwLink(d)}</td></tr>`).join('')}</tbody></table></div>
  <p class="pe-note">The search asked for articles up to the forecast time and still returned these; some report the result. Without the filter they would leak the answer into the forecast.</p></details>` : ''}
  <div class="pe-toolbar"><span class="pe-label">Start from</span>${seg('nwbase', [['market', `market mid ${pct(ev.market_mid, 1)}`], ['model', `model ${pct(ev.model_p, 1)}`]], S.nw.base)}${big.items.length > 1 ? `<button type="button" class="pe-btn" data-nwdemo="${big.story}">Example: score the ${big.items.length} copies of story ${big.story + 1} at LR 2</button>` : ''}<button type="button" class="pe-btn" data-nwreset="1">Set every story to LR 1</button></div>
  <div class="pe-sliders">${slider('nw-rs', 'ρ between copies of a story', 0, 1, 0.05, S.nw.rs)}${slider('nw-rb', 'ρ between stories', 0, 1, 0.05, S.nw.rb)}${slider('nw-phi', 'φ, share already in the start price', 0, 1, 0.01, S.nw.phi)}</div>
  <div id="pe-nw-out"></div>
  <div class="pe-table-wrap"><table class="pe-table pe-edit"><thead><tr><th>Story</th><th class="txt">First seen (UTC)</th><th class="txt">Headline and publishers</th><th>Copies</th><th>LR</th><th title="Sum of ln LR over the copies">Σλ, every copy</th><th title="After the correlation between copies">λ, copies once</th></tr></thead><tbody>${st.map(({ story, items }) => {
    const t = items.map((it) => it.published_utc).filter(Boolean).sort()[0], lr = nwLrOf(story);
    return `<tr><td>${story + 1}</td><td class="txt mono">${esc(utc(t).replace(/ UTC$/, ''))}</td><td class="txt wrap">${esc(tidy(items[0].title))}<br><small>${items.map(nwLink).join(' · ')}</small></td><td>${items.length}</td><td><select data-nwlr="${story}" style="min-width:4.5em" aria-label="Likelihood ratio for story ${story + 1}">${NW_LR.map(([v, l]) => `<option value="${v}"${Math.abs(v - lr) < 1e-9 ? ' selected' : ''}>${l}</option>`).join('')}</select></td><td id="pe-nw-sum-${story}">–</td><td id="pe-nw-adj-${story}">–</td></tr>`;
  }).join('')}</tbody></table></div>
  <p class="pe-note">Most of these headlines are not about US CPI: a keyword search also returns other countries' price indices, foreign central-bank decisions and general market news, and LR 1 is the right score for those. Copies are merged only when their titles nearly match, so different reports of one event stay separate stories; ρ between stories is the dial for that overlap. The default φ = ${fx(nwPhiDefault('market'), 2)} comes from study M, where public nowcasts kept a weight of about 0.05 next to Kalshi prices; no study here measures φ for news. This contract settled ${num(ev.outcome, NaN) >= 0.5 ? 'YES' : 'NO'} (${esc(settled)}); one event cannot show whether scoring headlines helps.</p>
</section>`;
  }
  RENDER.evidence = function (el) {
    const net = BN.network, tr = BN.example_trace || {};
    let traceCheck = '';
    if (net && tr.query) {
      const evIdx = {};
      Object.entries(tr.evidence || {}).forEach(([k, s]) => { const n = net.nodes.find((x) => x.name === k); if (n) evIdx[k] = n.states.indexOf(s); });
      const live = P.bnQuery(net, tr.query, evIdx), r = tr.result || [];
      const ok = r.length === live.dist.length && r.every((v, i) => Math.abs(v - live.dist[i]) < 1e-9) && Math.abs(live.pEvidence - tr.p_evidence) < 1e-9;
      traceCheck = `Normalizing the last factor by P(evidence) = ${fx(tr.p_evidence, 6)} gives P(${esc(tr.query)} | ${Object.entries(tr.evidence || {}).map(([k, s]) => `${esc(k)} = ${esc(s)}`).join(', ')}) = [${r.map((v) => fx(v, 4)).join(', ')}]. Exact enumeration in your browser (<code>PMPE.bnQuery</code>): [${live.dist.map((v) => fx(v, 4)).join(', ')}], P(evidence) = ${fx(live.pEvidence, 6)} ${ok ? '<span class="pos">✓ identical</span>' : '<span class="neg">differs</span>'}.`;
    }
    const fmtF = (v) => (Array.isArray(v) ? '[' + v.map(fmtF).join(', ') + ']' : isNum(v) ? v.toFixed(4) : String(v));
    el.innerHTML = `
<section class="pe-card">
  ${head('Evidence items and dependence groups', ['illustrative', 'computed'])}
  <p class="pe-note pe-card__note">Give each item a log-likelihood ratio λ, directly or from P(E | H) and P(E | not H). Items in the same group share information: k items with average correlation ρ count as k / (1 + (k − 1)ρ) independent ones, so the group's summed λ is scaled by 1 / (1 + (k − 1)ρ) (<code>PMPE.groupedEvidence</code>).</p>
  <div class="pe-toolbar"><label class="pe-field pe-field--inline"><span>Prior P(H)</span><input type="number" id="pe-et-prior" min="0.001" max="0.999" step="0.01" value="${S.ev.prior}"></label><button type="button" class="pe-btn" data-etadd="1">Add evidence</button></div>
  <div id="pe-et-edit"></div>
  <div id="pe-et-out"></div>
  <div id="pe-et-tree" class="pe-svgbox"></div>
  <p class="pe-legend"><span><i class="pe-sw" style="background:var(--s1)"></i>λ for H</span><span><i class="pe-sw" style="background:var(--s2)"></i>λ against H</span><span><i class="pe-sw pe-sw--naive"></i>group sum, counted naively</span><span><i class="pe-sw pe-sw--thin" style="background:var(--s1)"></i>group after dependence adjustment</span></p>
</section>
${nwCard()}
<section class="pe-card">
  ${head('Merger-approval Bayesian network', ['illustrative', 'computed'])}
  <p class="pe-note pe-card__note">${esc(BN.label || 'Illustrative network')}. Set any node to yes or no; every marginal is recomputed by exact enumeration.</p>
  ${net ? `<div class="pe-split">
    <div><div class="pe-bn-ctl">${net.nodes.map((n) => `<div class="pe-bn-row"><span>${esc(n.name.replace(/_/g, ' '))}</span><div class="pe-seg" role="group" aria-label="${esc(n.name)}"><button type="button" data-bn="${esc(n.name)}|-1">unknown</button>${n.states.map((s, i) => `<button type="button" data-bn="${esc(n.name)}|${i}">${esc(s)}</button>`).join('')}</div></div>`).join('')}</div><div id="pe-bn-dag" class="pe-svgbox"></div></div>
    <div id="pe-bn-out"></div>
  </div>
  <h4 class="pe-h4">Variable elimination for P(${esc(tr.query || '')} | ${Object.entries(tr.evidence || {}).map(([k, s]) => `${esc(k)} = ${esc(s)}`).join(', ')}), precomputed by the Python engine</h4>
  <div class="pe-table-wrap"><table class="pe-table"><thead><tr><th>Step</th><th class="txt">Eliminate</th><th class="txt">Factors multiplied</th><th>Product size</th><th class="txt">New factor</th><th class="txt">Values</th></tr></thead><tbody>${(tr.steps || []).map((s, i) => `<tr><td>${i + 1}</td><td class="txt mono">${esc(s.eliminate)}</td><td class="txt wrap mono">${esc((s.multiplied || []).join(' × '))}</td><td>${int(s.product_size)}</td><td class="txt mono">${esc(get(s, 'new_factor.label', ''))}</td><td class="txt mono">${esc(fmtF(get(s, 'new_factor.values', '')))}</td></tr>`).join('')}</tbody></table></div>
  <p class="pe-note">${traceCheck}</p>` : '<p class="pe-note">The network is not in this data bundle.</p>'}
</section>`;
    etEditor(el);
    updateEvidence(el);
    if (net) updateBN(el);
    if (NW) {
      nwUpdate(el);
      el.addEventListener('input', (e) => {
        const id = e.target.id;
        if (id === 'pe-nw-rs') S.nw.rs = num(e.target.value, 0.9);
        else if (id === 'pe-nw-rb') S.nw.rb = num(e.target.value, 0);
        else if (id === 'pe-nw-phi') S.nw.phi = num(e.target.value, 0.95);
        else return;
        nwUpdate(el);
      });
      el.addEventListener('change', (e) => { const d = e.target.dataset && e.target.dataset.nwlr; if (d == null) return; S.nw.lr[d] = num(e.target.value, 1); nwUpdate(el); });
      el.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        if (b.dataset.nwbase) { S.nw.base = b.dataset.nwbase; S.nw.phi = nwPhiDefault(S.nw.base); const p = $('#pe-nw-phi', el); if (p) p.value = S.nw.phi; nwUpdate(el); }
        else if (b.dataset.nwdemo != null) { S.nw.lr = {}; S.nw.lr[b.dataset.nwdemo] = 2; nwSyncSelects(el); nwUpdate(el); }
        else if (b.dataset.nwreset) { S.nw.lr = {}; nwSyncSelects(el); nwUpdate(el); }
        else if (b.dataset.nwdl) nwDownload(b.dataset.nwdl);
      });
    }
    el.addEventListener('input', (e) => {
      if (e.target.id === 'pe-et-prior') { S.ev.prior = e.target.value; updateEvidence(el); return; }
      const d = e.target.dataset.et;
      if (!d) return;
      const [i, f] = d.split('|'), it = S.ev.items[+i], row = e.target.closest('tr');
      if (!it) return;
      if (f === 'label' || f === 'group') it[f] = e.target.value;
      else if (f === 'rho') it.rho = e.target.value;
      else if (f === 'llr') { it.llr = num(e.target.value, 0); it.pEH = ''; it.pEnH = ''; $$('[data-et$="|pEH"], [data-et$="|pEnH"]', row).forEach((x) => { x.value = ''; }); }
      else {
        it[f] = e.target.value;
        const a = num(it.pEH, NaN), b = num(it.pEnH, NaN);
        if (a > 0 && a <= 1 && b > 0 && b <= 1) { it.llr = Math.log(a / b); const li = $('[data-et$="|llr"]', row); if (li) li.value = tf(it.llr, 3); }
      }
      updateEvidence(el);
    });
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.etadd) { if (S.ev.items.length < 10) S.ev.items.push({ label: `Evidence ${S.ev.items.length + 1}`, pEH: '', pEnH: '', llr: 0.5, group: '', rho: 0.5 }); etEditor(el); updateEvidence(el); }
      else if (b.dataset.etx) { S.ev.items.splice(+b.dataset.etx, 1); etEditor(el); updateEvidence(el); }
      else if (b.dataset.bn) { const [name, v] = b.dataset.bn.split('|'); if (v === '-1') delete S.bn[name]; else S.bn[name] = +v; updateBN(el); }
    });
  };
  // ------------------------------------------------------------------ shared calibration charts
  function relSpec(series, opts) {
    const t = theme();
    opts = opts || {};
    const data = [{ x: [0, 1], y: [0, 1], mode: 'lines', name: 'Perfect calibration', line: { color: t.muted, width: 1, dash: 'dash' }, hoverinfo: 'skip' }];
    series.forEach((s) => {
      const lo = [], hi = [], cd = [];
      s.rows.forEach((r) => { const k = Math.round(r.o * r.n), w = r.n > 0 ? P.wilson(k, r.n) : [NaN, NaN]; lo.push(Math.max(0, r.o - w[0])); hi.push(Math.max(0, w[1] - r.o)); cd.push([r.n, k, w[0], w[1]]); });
      data.push({ x: s.rows.map((r) => r.p), y: s.rows.map((r) => r.o), mode: 'lines+markers', name: s.name, line: { color: s.color, width: 1.5 },
        marker: { color: s.color, size: 9, line: { color: t.surface, width: 2 } }, customdata: cd,
        error_y: { type: 'data', symmetric: false, array: hi, arrayminus: lo, color: rgba(s.color, 0.55), thickness: 1.5, width: 0 },
        hovertemplate: `${esc(s.name)}<br>forecast %{x:.1%} → observed %{y:.1%}<br>%{customdata[1]} of %{customdata[0]} · 95% Wilson %{customdata[2]:.1%} to %{customdata[3]:.1%}<extra></extra>` });
    });
    const layout = { height: opts.height || 340, xaxis: { range: [-0.02, 1.02], tickformat: '.0%', title: 'forecast probability' }, yaxis: { range: [-0.02, 1.02], tickformat: '.0%', title: 'observed frequency' } };
    if (opts.counts) {
      series.forEach((s) => data.push({ type: 'bar', x: s.rows.map((r) => r.p), y: s.rows.map((r) => r.n), yaxis: 'y2', name: s.name + ' count', showlegend: false, marker: { color: rgba(s.color, 0.5) }, width: opts.barW || 0.025, hovertemplate: 'n = %{y}<extra></extra>' }));
      layout.xaxis.anchor = 'y2';
      layout.yaxis.domain = [0.3, 1];
      layout.yaxis2 = { domain: [0, 0.2], title: 'count', rangemode: 'tozero', nticks: 3 };
      layout.barmode = 'group';
      layout.height = (opts.height || 340) + 70;
    }
    return { data, layout };
  }
  function murphySpec(series) {
    const t = theme(), cats = ['Reliability', 'Resolution', 'Uncertainty'];
    const mx = Math.max(1e-6, ...series.flatMap((s) => [s.rel, s.res, s.unc].filter(isNum)));
    return {
      data: series.map((s) => ({ type: 'bar', orientation: 'h', y: cats, x: [s.rel, s.res, s.unc], name: s.name, marker: { color: s.color }, text: [s.rel, s.res, s.unc].map((v) => fx(v, 4)), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink2, size: 11 }, hovertemplate: `${esc(s.name)} · %{y}: %{x:.4f}<extra></extra>` })),
      layout: { height: 120 + 46 * series.length, barmode: 'group', bargap: 0.3, showlegend: series.length > 1, margin: { l: 90, r: 50, t: 30, b: 40 },
        xaxis: { range: [0, mx * 1.3], title: 'Brier components' }, yaxis: { autorange: 'reversed', type: 'category', showline: false, ticks: '' } },
    };
  }
  const relRows = (list, f) => (list || []).filter((r) => r.forecast === f).sort((a, b) => a.bin - b.bin).map((r) => ({ p: r.mean_p, o: r.freq, n: r.n }));

  // ------------------------------------------------------------------ 6. market vs model
  const MK_FIELDS = [['q', 'Model P(YES)', 0.0001, 0.0001, 0.9999], ['sd', 'Model uncertainty, logit sd', 0.05, 0, 3], ['bid', 'YES bid (¢)', 1, 0, 100], ['ask', 'YES ask (¢)', 1, 0, 100],
    ['depthYes', 'Size at ask (contracts)', 1, 0, ''], ['depthNo', 'Size at bid (contracts)', 1, 0, ''], ['fee', 'Taker fee rate', 0.005, 0, 0.5], ['bankroll', 'Bankroll ($)', 50, 0, ''],
    ['kelly', 'Kelly multiplier', 0.05, 0, 1], ['maxFrac', 'Max fraction of bankroll', 0.01, 0, 1], ['minEdge', 'Min edge (¢ / contract)', 0.1, 0, 50], ['maxLoss', 'Max loss ($)', 10, 0, ''], ['share', 'Max share of shown size', 0.05, 0, 1]];
  const CAPN = { kelly: 'Fractional Kelly', max_fraction: 'Max fraction of bankroll', max_loss: 'Max loss', depth: 'Share of shown size', min_edge: 'Minimum edge' };
  let MK = null;
  function loadCalc(rec, go) {
    const m = (rec && rec.market) || {};
    Object.assign(S.mk, MK_DEFAULT, rec ? { q: rec.p, bid: Math.round(m.bid * 10000) / 100, ask: Math.round(m.ask * 10000) / 100, from: rec.event_id } : {});
    if (RENDERED.has('market')) { MK_FIELDS.forEach(([k]) => { const i = $('#pe-mk-' + k); if (i) i.value = S.mk[k]; }); const s = $('#pe-mk-load'); if (s) s.value = rec ? String(rec.seq) : ''; updateCalc(); }
    if (go) { activate('market'); toTop(); }
  }
  function calc() {
    const m = S.mk, q = num(m.q, NaN), sd = Math.max(0, num(m.sd, 0)), bid = num(m.bid, NaN) / 100, ask = num(m.ask, NaN) / 100, fee = Math.max(0, num(m.fee, 0.07));
    if (!(q > 0 && q < 1)) return { err: 'The model probability must be strictly between 0 and 1.' };
    if (!(bid >= 0 && ask <= 1 && bid < ask)) return { err: 'Need 0 ≤ bid < ask ≤ 100¢.' };
    const blank = (v) => v === '' || v == null;
    const lim = { bankroll: Math.max(0, num(m.bankroll, 1000)), kellyMultiplier: Math.max(0, num(m.kelly, 0.25)), maxFraction: Math.max(0, num(m.maxFrac, 0.05)),
      minEdge: num(m.minEdge, 1) / 100, maxLoss: blank(m.maxLoss) ? null : Math.max(0, num(m.maxLoss, 0)), maxShareOfDepth: clamp(num(m.share, 1), 0, 1) };
    const dY = blank(m.depthYes) ? null : Math.max(0, num(m.depthYes, 0)), dN = blank(m.depthNo) ? null : Math.max(0, num(m.depthNo, 0));
    const r = P.compareToMarket(q, bid, ask, fee, lim, dY, dN);
    const fy = P.kalshiFee(ask, 100, fee) / 100, fn = P.kalshiFee(1 - bid, 100, fee) / 100;
    const twoSided = bid > 0 && ask < 1, side0 = r.evYes >= r.evNo ? 'yes' : 'no';
    const pe = (cost) => (sd <= 0 ? (q > cost ? 1 : 0) : P.normCdf((P.logit(q) - P.logit(cost)) / sd));
    const z = 1.6448536269514722, lo = sd > 0 ? P.expit(P.logit(q) - z * sd) : q, hi = sd > 0 ? P.expit(P.logit(q) + z * sd) : q;
    const warnings = [];
    if (!twoSided) warnings.push('one-sided book: no executable comparison');
    if (ask - bid > 0.10) warnings.push('spread wider than 10¢: the price pins the probability down only loosely');
    const verdict = !twoSided ? 'one-sided book: no executable comparison' : r.side == null ? 'no trade: the difference does not cover half the spread plus fees'
      : `positive EV on ${r.side.toUpperCase()} (${(r.bestEv * 100).toFixed(1)}c per contract); size ${r.sizing.contracts} contracts (bound by ${r.sizing.binding})`;
    return { q, sd, bid, ask, fee, lim, r, fy, fn, twoSided, side0, pEdge: side0 === 'yes' ? pe(r.breakevenYes) : 1 - pe(r.breakevenNo), lo, hi,
      evWorst: r.side === 'yes' ? lo - ask - fy : r.side === 'no' ? bid - hi - fn : NaN, warnings, verdict };
  }
  function evSpec() {
    const t = theme(), c = MK;
    if (!c || c.err) return null;
    const bNo = c.r.breakevenNo, bYes = c.r.breakevenYes;
    const x0 = Math.max(0, Math.min(bNo, c.lo, c.q) - 0.15), x1 = Math.min(1, Math.max(bYes, c.hi, c.q) + 0.15);
    const xs = [];
    for (let i = 0; i <= 200; i++) xs.push(x0 + ((x1 - x0) * i) / 200);
    const evq = Math.max(c.r.evYes, c.r.evNo) * 100;
    return {
      data: [
        { x: xs, y: xs.map((x) => (x - c.ask - c.fy) * 100), mode: 'lines', name: 'EV buy YES', line: { color: t.s[0], width: 2 }, hovertemplate: 'q %{x:.1%}: %{y:.1f}¢<extra>buy YES</extra>' },
        { x: xs, y: xs.map((x) => (c.bid - x - c.fn) * 100), mode: 'lines', name: 'EV buy NO', line: { color: t.s[1], width: 2 }, hovertemplate: 'q %{x:.1%}: %{y:.1f}¢<extra>buy NO</extra>' },
        { x: [c.q], y: [evq], mode: 'markers', name: 'Your model', marker: { color: t.ink, size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: 'model q %{x:.1%}: best EV %{y:.1f}¢<extra></extra>' },
      ],
      layout: { height: narrow() ? 300 : 320, xaxis: { title: 'model probability q', tickformat: '.0%', range: [x0, x1] }, yaxis: { title: 'EV after fees (¢ per contract)' },
        shapes: [
          { type: 'rect', xref: 'x', yref: 'paper', x0: bNo, x1: bYes, y0: 0, y1: 1, fillcolor: rgba(t.muted, 0.16), line: { width: 0 }, layer: 'below' },
          { type: 'rect', xref: 'x', yref: 'paper', x0: c.lo, x1: c.hi, y0: 0, y1: 0.06, fillcolor: rgba(t.ink, 0.25), line: { width: 0 } },
          { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0, y1: 0, line: { color: t.axis, width: 1 } },
          { type: 'line', xref: 'x', yref: 'paper', x0: c.r.mid, x1: c.r.mid, y0: 0, y1: 1, line: { color: t.muted, width: 1, dash: 'dot' } }],
        annotations: [{ x: bYes, y: 0.80, yref: 'paper', yanchor: 'top', xanchor: 'left', showarrow: false, text: ' ← no-trade band', font: { size: 11, color: t.muted } },
          { x: c.r.mid, y: 0.08, yref: 'paper', xanchor: 'left', showarrow: false, text: ' mid', font: { size: 10, color: t.muted } }] },
    };
  }
  function polyLine(rec) { // Polymarket's price for the same proposition at the record's time (study V matching; descriptive)
    const v = VLED.get(Number(rec.seq));
    if (!v) return `<br><span class="pe-muted">Polymarket: not in the ${VWHERE} yet; the daily ledger job adds each new forecast.</span>`;
    const why = { straddle: 'the strike falls inside a Polymarket bracket', 'no Polymarket event': 'Polymarket has no event for this release', edge1: 'the nearest brackets are one step off' };
    if (!v.match) return `<br><span class="pe-muted">Polymarket: no set of brackets pays on exactly these values (${esc(why[v.reason] || v.reason || 'no event')}).</span>`;
    let labels = v.union;
    try { labels = JSON.parse(v.union).join(', '); } catch (e) { /* keep the raw text */ }
    const near = v.match === 'edge1' ? ' (near-match: Polymarket also pays when the print equals the strike)' : '';
    if (v.poly_status === 'pending') return `<br><span class="pe-muted">Polymarket: brackets ${esc(labels)} of “${esc(v.pm_title)}” match${near}. Their price at this record's time is added by the daily ledger job once the record is 6 hours old, when the three-hour price bucket it uses is final.</span>`;
    return v.poly_status === 'ok'
      ? `<br>Polymarket, same proposition at the same time: <b>${pct(v.p_poly, 1)}</b> against the Kalshi mid of ${pct(get(rec, 'market.mid', NaN), 1)}: brackets ${esc(labels)} of “${esc(v.pm_title)}”${near}; oldest bracket price ${fx(v.poly_age_h, 1)} h old. Descriptive only; ${esc(VSRC)}.`
      : `<br><span class="pe-muted">Polymarket: “${esc(v.pm_title)}” matches, but ${esc(v.poly_status)} at the record time.</span>`;
  }
  function updateCalc() {
    const out = $('#pe-mk-out');
    if (!out) return;
    MK = calc();
    const rec = S.mk.from ? FC.find((r) => r.event_id === S.mk.from) : null;
    const recC = rec ? get(rec, 'extra.comparison', {}) || {} : null;
    $('#pe-mk-src').innerHTML = rec
      ? `<b>Loaded from ledger record #${rec.seq}</b> <code>${esc(rec.event_id)}</code>, recorded ${esc(utc(rec.ts))}: ${esc(rec.question)}${S.mk.edited ? ' <span class="pe-pill">inputs edited</span>' : ''}<br>Recorded verdict: ${recC.verdict ? esc(recC.verdict) : '<span class="pe-muted">none</span>'}${(recC.warnings || []).length ? ` · warnings: ${esc(recC.warnings.join('; '))}` : ''}${MK.err ? '' : recC.verdict ? (MK.verdict === recC.verdict ? ' · <span class="pos">recomputed here: identical ✓</span>' : ' · <span class="pe-muted">recomputed here: differs (the recorder also used the displayed book size, which the ledger does not store)</span>') : ''}${polyLine(rec)}`
      : 'Illustrative inputs. Pick a ledger market above, or click a row in the Probability dashboard. Risk-limit defaults match the engine (bankroll $1,000, quarter Kelly, 5% cap, 1¢ minimum edge).';
    if (MK.err) { out.innerHTML = `<p class="pe-error">${esc(MK.err)}</p>`; draw(chartById('pe-mk-chart')); return; }
    const c = MK, r = c.r, z = r.sizing || {};
    const caps = z.caps ? Object.entries(z.caps).map(([k, v]) => `<tr><td class="txt">${esc(CAPN[k] || k)}</td><td>${int(Math.floor(v + 1e-9))}</td><td>${k === z.binding ? '<b>binding</b>' : ''}</td></tr>`).join('') : '';
    out.innerHTML = `
<p class="pe-verdict ${c.twoSided && r.side ? 'is-pos' : ''}">${esc(c.verdict)}</p>
<div class="pe-kpis">${[
  kpi('Market mid', pct(r.mid, 1), `bid ${cents(c.bid, 1)} · ask ${cents(c.ask, 1)}`),
  kpi('Model − mid', pp(r.difference), 'not the edge: spread and fees first', cls(r.difference)),
  kpi('EV buy YES', sc(r.evYes, 2), `fee ${cents(c.fy, 2)} per contract`, cls(r.evYes)),
  kpi('EV buy NO', sc(r.evNo, 2), `fee ${cents(c.fn, 2)} per contract`, cls(r.evNo)),
  kpi('Breakevens', `${pct(r.breakevenNo, 1)} | ${pct(r.breakevenYes, 1)}`, 'buy NO below · buy YES above'),
  kpi('No-trade band', `${pct(r.breakevenNo, 1)} – ${pct(r.breakevenYes, 1)}`, `with min edge: ${pct(r.breakevenNo - c.lim.minEdge, 1)} – ${pct(r.breakevenYes + c.lim.minEdge, 1)}`),
  kpi('P(edge > 0)', pct(c.pEdge, 1), `${c.side0.toUpperCase()} side · model 90% interval ${pct(c.lo, 1)} – ${pct(c.hi, 1)}`),
  kpi('EV at the cautious end', isNum(c.evWorst) ? sc(c.evWorst, 2) : '–', 'chosen side, worst end of the interval', cls(c.evWorst)),
  kpi('Kelly fraction', pct(z.kellyFull, 1), `× ${fx(c.lim.kellyMultiplier, 2)} = ${pct(z.kellyUsed != null ? z.kellyUsed : NaN, 1)} of bankroll`),
  kpi('Position', r.side ? `${int(z.contracts)} ${r.side.toUpperCase()}` : '0', z.binding ? `binding: ${esc(CAPN[z.binding] || z.binding)}` : 'no trade'),
  kpi('Expected profit', r.side ? usd(z.expectedProfit) : '–', r.side ? `max loss ${usd(z.maxLoss)} · max gain ${usd(z.maxGain)}` : ''),
  kpi('Fees on the position', r.side ? usd(z.feeTotal) : '–', `rate ${fx(c.fee, 3)} × n × P × (1 − P), rounded up`)].join('')}</div>
${caps ? `<div class="pe-table-wrap pe-narrow"><table class="pe-table"><thead><tr><th class="txt">Constraint</th><th>Cap (contracts)</th><th></th></tr></thead><tbody>${caps}</tbody></table></div>` : ''}
${c.warnings.length ? `<p class="pe-note">Warnings: ${esc(c.warnings.join('; '))}.</p>` : ''}`;
    const ch = chartById('pe-mk-chart');
    if (ch) draw(ch); else chart('market', $('#pe-mk-chart'), evSpec);
  }
  function venuesCard() { // study V: the same propositions priced on Kalshi and Polymarket 24 hours before close
    if (!VS.hypotheses) return '';
    const h1 = VH['V-H1'] || {}, h2 = VH['V-H2'] || {}, h3 = VH['V-H3'] || {};
    const co = h2.coef_const_kalshi_polymarket || [], se = h2.se_cluster || [], d1 = h1.mean_diff_kalshi_minus_polymarket;
    const rows = [
      ['V-H1', h1.claim, `Kalshi − Polymarket log loss ${sgn(d1, 3)} nats (mean of ${int(h1.releases)} release-date averages), DM = ${fx(h1.dm_stat, 2)}`, h1.p_two_sided, 'two-sided', h1.p_holm, sigH(h1) ? (d1 < 0 ? 'supported: Kalshi better' : 'supported: Polymarket better') : 'not supported'],
      ['V-H2', h2.claim, `Polymarket weight ${fx(co[2], 3)} (clustered SE ${fx(se[2], 3)}), t = ${fx(h2.t_polymarket, 2)}, ${int(h2.clusters)} release dates`, h2.p_one_sided, 'one-sided', h2.p_holm, sigH(h2) ? 'supported' : 'not supported'],
      ['V-H3', h3.claim, `Kalshi weight ${fx(co[1], 3)} (clustered SE ${fx(se[1], 3)}), t = ${fx(h3.t_kalshi, 2)}`, h3.p_one_sided, 'one-sided', h3.p_holm, sigH(h3) ? 'supported, see the note below' : 'not supported']];
    const st = get(VS, 'settlement.polymarket_status', {}) || {}, nd = get(VS, 'settlement.resolved_but_different_from_kalshi', NaN);
    const ss = (get(VS, 'sensitivity.same_settlement_only', []) || []).find((x) => x.id === 'V-H3') || {};
    return `
<section class="pe-card">
  ${head('Study V: Kalshi vs Polymarket on the same propositions', ['historical'], `<span class="pe-note">${int(VS.pairs)} pairs, ${int(VS.releases)} release dates, ${esc(VS.period_first || '')} to ${esc(VS.period_last || '')}; both venues priced ${int(get(V, 'manifest.params.hours_before_close', NaN))} hours before Kalshi's close</span>`)}
  <p class="pe-note pe-card__note">A pair is a settled Kalshi market and the Polymarket brackets whose union pays on exactly the same published values (payrolls: also when the print equals the strike). Kalshi: mid of the last hourly quote. Polymarket: last three-hour midpoint of every bracket, union over all brackets. Scored against Kalshi's result. Pre-registered as Addendum V; the first run used a settled-price point by mistake and is reported as invalid. Midpoints are not executable prices, so nothing here is an arbitrage claim.</p>
  <div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Hypothesis</th><th class="txt">Claim</th><th class="txt">Estimate</th><th>p</th><th>Holm p</th><th class="txt">Verdict</th></tr></thead><tbody>${rows.map(([id, claim, est, p, side, holm, v]) => `<tr><td class="txt"><b>${id}</b></td><td class="txt wrap">${esc(claim || '')}</td><td class="txt wrap">${est}</td><td title="${side}">${fmtP(p)}</td><td>${fmtP(holm)}</td><td class="txt">${esc(v)}</td></tr>`).join('')}</tbody></table></div>
  <p class="pe-note">V-H3 rests on the ${int(nd)} pairs whose settlement differs between the venues, mostly releases disrupted by the autumn-2025 federal shutdown, where each venue applied its own fallback. Without them (pre-registered sensitivity, ${int(VS.pairs - nd)} pairs) Kalshi's weight has t = ${fx(ss.t_kalshi, 2)} (p ${fmtP(ss.p_one_sided)}). On ordinary releases the two venues carry the same information.</p>
  <div class="pe-grid pe-grid--flush">
    <div><h4 class="pe-h4">Log loss by family (lower is better)</h4><div class="pe-chart" id="pe-vfam-chart"></div></div>
    <div><h4 class="pe-h4">Price gaps and scores by family</h4><div id="pe-vfam-table"></div>
      <p class="pe-note">Polymarket's own settlement of the union: ${int(st.resolved)} whole, ${int(st.fractional || 0)} fractional; ${int(get(VS, 'settlement.resolved_but_different_from_kalshi', NaN))} whole settlements differ from Kalshi's result.</p></div>
  </div>
</section>`;
  }
  function mountVenues(el) {
    const fam = (V.by_family || []).filter((f) => f.family !== 'all'), all = (V.by_family || []).filter((f) => f.family === 'all');
    if (!$('#pe-vfam-chart', el)) return;
    chart('market', $('#pe-vfam-chart', el), () => {
      const t = theme(), y = fam.map((f) => MFAM[f.family] || f.family), cx = [], cy = [];
      fam.forEach((f, i) => { cx.push(f.ll_kalshi, f.ll_polymarket, null); cy.push(y[i], y[i], null); });
      return { data: [
        { x: cx, y: cy, mode: 'lines', line: { color: t.ruleStrong, width: 2 }, hoverinfo: 'skip', showlegend: false },
        { x: fam.map((f) => f.ll_kalshi), y, mode: 'markers', name: 'Kalshi', marker: { color: t.s[0], size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: '%{y}: Kalshi %{x:.3f}<extra></extra>' },
        { x: fam.map((f) => f.ll_polymarket), y, mode: 'markers', name: 'Polymarket', marker: { color: t.s[2], size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: '%{y}: Polymarket %{x:.3f}<extra></extra>' }],
      layout: { height: 300, xaxis: { title: 'log loss' }, yaxis: { type: 'category', autorange: 'reversed', showline: false, ticks: '' }, margin: { l: 120, r: 16, t: 30, b: 46 } } };
    });
    mountTable($('#pe-vfam-table', el), 'vfam', fam.concat(all).map((f) => Object.assign({ name: MFAM[f.family] || f.family, d: f.ll_polymarket - f.ll_kalshi, gap: f.mean_abs_gap * 100 }, f)), [
      { key: 'name', label: 'Family', txt: true }, { key: 'pairs', label: 'Pairs' }, { key: 'releases', label: 'Releases' },
      { key: 'gap', label: 'Mean |gap| (pp)', fmt: (x) => fx(x, 1) }, { key: 'll_kalshi', label: 'LL Kalshi', fmt: (x) => fx(x, 3) },
      { key: 'll_polymarket', label: 'LL Polymarket', fmt: (x) => fx(x, 3) },
      { key: 'd', label: 'Polymarket − Kalshi', fmt: (x) => sgn(x, 3), cls: (x) => (x > 0 ? 'neg' : x < 0 ? 'pos' : '') },
      { key: 'brier_kalshi', label: 'Brier Kalshi', fmt: (x) => fx(x, 3) }, { key: 'brier_polymarket', label: 'Brier Polymarket', fmt: (x) => fx(x, 3) }]);
  }
  RENDER.market = function (el) {
    const h1 = MH['M-H1'] || {}, h2 = MH['M-H2'] || {}, h3 = MH['M-H3'] || {}, bs = h3.bootstrap || {};
    const coefM = Array.isArray(h1.coef) ? h1.coef[h1.coef.length - 1] : NaN, seM = Array.isArray(h1.se_cluster) ? h1.se_cluster[h1.se_cluster.length - 1] : NaN;
    const d2 = h2.mean_diff_market_minus_model;
    const hrows = [
      ['M-H1', h1.claim, `model weight ${fx(coefM, 3)} (clustered SE ${fx(seM, 3)}), t = ${fx(h1.t_model, 2)}, ${int(h1.clusters)} releases`, h1.p_one_sided, 'one-sided', h1.p_holm, sigH(h1) ? 'supported' : 'not supported'],
      ['M-H2', h2.claim, `market − model log loss ${sgn(d2, 3)} nats, DM = ${fx(h2.dm_stat, 2)}, ${int(h2.releases)} releases`, h2.p_two_sided, 'two-sided', h2.p_holm, sigH(h2) ? (d2 < 0 ? 'supported: market better' : 'supported: model better') : 'not supported'],
      ['M-H3', h3.claim, `mean ${sc(h3.mean)} per contract (95% bootstrap CI ${sc(bs.lo)} to ${sc(bs.hi)}), ${int(h3.n)} trades; apparent EV ${sc(h3.mean_apparent_ev)}`, h3.p_one_sided, 'one-sided', h3.p_holm, sigH(h3) ? 'supported' : 'not supported'],
    ];
    const ts = MS.trading_sensitivity || {};
    const trows = Object.keys(ts).sort((a, b) => +a - +b).map((k) => ({ th: +k, n: ts[k].n, clusters: ts[k].clusters, mean: ts[k].mean, se: ts[k].se, t: ts[k].t, p: ts[k].p_one_sided, app: ts[k].mean_apparent_ev, ratio: ts[k].mean / ts[k].mean_apparent_ev }));
    el.innerHTML = `
<section class="pe-card">
  ${head('Model vs market calculator', ['computed'], `<label class="pe-field pe-field--inline"><span>Load ledger market</span><select id="pe-mk-load"><option value="">Illustrative example</option>${FC.map((r) => `<option value="${r.seq}">#${r.seq} ${esc(r.event_id)}</option>`).join('')}</select></label>`)}
  <p class="pe-note pe-card__note" id="pe-mk-src"></p>
  <div class="pe-form">${MK_FIELDS.map(([k, l, step, min, max]) => `<label class="pe-field"><span>${esc(l)}</span><input type="number" id="pe-mk-${k}" data-mk="${k}" step="${step}" min="${min}"${max !== '' ? ` max="${max}"` : ''} value="${esc(S.mk[k])}"${/depth|maxLoss/.test(k) ? ' placeholder="none"' : ''}></label>`).join('')}</div>
  <div class="pe-split pe-split--even">
    <div id="pe-mk-out"></div>
    <div><div class="pe-chart" id="pe-mk-chart"></div><p class="pe-note">Gray band: no trade on either side after fees. Dark bar on the axis: the model's 90% interval from its logit sd. Dotted line: the market mid.</p></div>
  </div>
</section>
<section class="pe-card">
  ${head('Study M: did the model beat Kalshi macro markets?', ['historical'], `<span class="pe-note">${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases from ${esc(MS.test_window_start || '')}, priced ${int(get(M, 'manifest.params.hours_before_close', NaN))} hours before close</span>`)}
  <div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Hypothesis</th><th class="txt">Claim</th><th class="txt">Estimate</th><th>p</th><th>Holm p</th><th class="txt">Verdict</th></tr></thead><tbody>${hrows.map(([id, claim, est, p, side, holm, v]) => `<tr><td class="txt"><b>${id}</b></td><td class="txt wrap">${esc(claim || '')}</td><td class="txt wrap">${est}</td><td title="${side}">${fmtP(p)}</td><td>${fmtP(holm)}</td><td class="txt">${esc(v)}</td></tr>`).join('')}</tbody></table></div>
  <h4 class="pe-h4">Trading rule sensitivity: buy the side whose model EV after fees exceeds the threshold</h4>
  <div id="pe-ts-table"></div>
  <div class="pe-grid pe-grid--flush">
    <div><h4 class="pe-h4">Log loss by market family (lower is better)</h4><div class="pe-chart" id="pe-fam-chart"></div><div id="pe-fam-table"></div></div>
    <div><h4 class="pe-h4">Reliability: market vs model</h4><div class="pe-chart" id="pe-mrel-chart"></div></div>
  </div>
</section>
${venuesCard()}
<section class="pe-card">
  ${head('S3: apparent vs realized edge as model noise grows', ['synthetic'])}
  <p class="pe-note pe-card__note">A model with noisy probabilities picks the markets where its error is largest, so its apparent edge overstates what it realizes (the winner's curse). Shrinking the model toward the market trades less and keeps more of the edge. EV in cents per contract, averaged over market noise and correlation settings.</p>
  <div class="pe-chart" id="pe-s3-chart"></div>
  <details><summary class="pe-note">All ${(SY.s3 || []).length} simulated settings</summary><div id="pe-s3-table"></div></details>
</section>`;
    const sel = $('#pe-mk-load', el);
    sel.value = S.mk.from ? String((FC.find((r) => r.event_id === S.mk.from) || {}).seq) : '';
    sel.addEventListener('change', () => { const rec = FC.find((r) => String(r.seq) === sel.value); loadCalc(rec || null, false); writeHash(); });
    el.addEventListener('input', (e) => { const k = e.target.dataset.mk; if (!k) return; S.mk[k] = e.target.value; S.mk.edited = true; updateCalc(); });
    updateCalc();
    mountTable($('#pe-ts-table', el), 'ts', trows, [
      { key: 'th', label: 'Threshold', fmt: (x) => cents(x, 0) }, { key: 'n', label: 'Trades' }, { key: 'clusters', label: 'Releases' },
      { key: 'mean', label: 'Mean P&L / contract', fmt: (x) => sc(x, 2), cls: (x) => cls(x) }, { key: 'se', label: 'SE', fmt: (x) => cents(x, 2) },
      { key: 't', label: 't', fmt: (x) => fx(x, 2) }, { key: 'p', label: 'p (one-sided)', fmt: (x) => fmtP(x) },
      { key: 'app', label: 'Mean apparent EV', fmt: (x) => sc(x, 2) }, { key: 'ratio', label: 'Realized / apparent', fmt: (x) => fx(x, 2) }]);
    const fam = M.by_family || [];
    chart('market', $('#pe-fam-chart', el), () => {
      const t = theme(), y = fam.map((f) => MFAM[f.family] || f.family);
      const cx = [], cy = [];
      fam.forEach((f, i) => { cx.push(f.ll_market, f.ll_model, null); cy.push(y[i], y[i], null); });
      return { data: [
        { x: cx, y: cy, mode: 'lines', line: { color: t.ruleStrong, width: 2 }, hoverinfo: 'skip', showlegend: false },
        { x: fam.map((f) => f.ll_market), y, mode: 'markers', name: 'Market', marker: { color: t.s[0], size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: '%{y}: market %{x:.3f}<extra></extra>' },
        { x: fam.map((f) => f.ll_model), y, mode: 'markers', name: 'Model', marker: { color: t.s[1], size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: '%{y}: model %{x:.3f}<extra></extra>' }],
      layout: { height: 300, xaxis: { title: 'log loss' }, yaxis: { type: 'category', autorange: 'reversed', showline: false, ticks: '' }, margin: { l: 120, r: 16, t: 30, b: 46 } } };
    });
    mountTable($('#pe-fam-table', el), 'fam', fam.map((f) => Object.assign({ name: MFAM[f.family] || f.family, d: f.ll_model - f.ll_market }, f)), [
      { key: 'name', label: 'Family', txt: true }, { key: 'markets', label: 'Markets' }, { key: 'releases', label: 'Releases' },
      { key: 'll_market', label: 'LL market', fmt: (x) => fx(x, 3) }, { key: 'll_model', label: 'LL model', fmt: (x) => fx(x, 3) },
      { key: 'd', label: 'Model − market', fmt: (x) => sgn(x, 3), cls: (x) => (x > 0 ? 'neg' : x < 0 ? 'pos' : '') },
      { key: 'brier_market', label: 'Brier market', fmt: (x) => fx(x, 3) }, { key: 'brier_model', label: 'Brier model', fmt: (x) => fx(x, 3) }]);
    chart('market', $('#pe-mrel-chart', el), () => { const t = theme(); return relSpec([{ name: 'Market price', color: t.s[0], rows: relRows(M.reliability, 'p_market') }, { name: 'Model', color: t.s[1], rows: relRows(M.reliability, 'p_model') }], { height: 320 }); });
    mountVenues(el);
    const s3s = SS.s3 || [];
    chart('market', $('#pe-s3-chart', el), () => {
      const t = theme(), xs = uniq(s3s.map((r) => r.sigma_model)).sort((a, b) => a - b);
      const line = (model, key, color, dash, name) => ({ x: xs, y: xs.map((s) => { const r = s3s.find((z) => z.sigma_model === s && z.model === model); return r ? r[key] * 100 : null; }), mode: 'lines+markers', name, line: { color, width: 2, dash }, marker: { size: 8, color, line: { color: t.surface, width: 2 } }, hovertemplate: `${name}, σ %{x}: %{y:.2f}¢<extra></extra>` });
      return { data: [line('raw', 'apparent_ev', t.s[0], 'dash', 'Raw model, apparent'), line('raw', 'realised_ev', t.s[0], 'solid', 'Raw model, realized'), line('shrunk', 'apparent_ev', t.s[2], 'dash', 'Shrunk model, apparent'), line('shrunk', 'realised_ev', t.s[2], 'solid', 'Shrunk model, realized')],
        layout: { height: 320, xaxis: { title: 'model noise σ (logit sd)', type: 'log', tickvals: xs, ticktext: xs.map(String) }, yaxis: { title: 'EV per contract (¢)', zeroline: true, zerolinecolor: t.axis } } };
    });
    mountTable($('#pe-s3-table', el), 's3', SY.s3 || [], [
      { key: 'sigma_market', label: 'σ market' }, { key: 'sigma_model', label: 'σ model' }, { key: 'rho', label: 'ρ' }, { key: 'model', label: 'Model', txt: true },
      { key: 'trades', label: 'Trades', fmt: (x) => fx(x, 1) }, { key: 'apparent_ev', label: 'Apparent EV', fmt: (x) => sc(x, 2) }, { key: 'realised_ev', label: 'Realized EV', fmt: (x) => sc(x, 2), cls: (x) => cls(x) },
      { key: 'share_positive', label: 'Share profitable', fmt: (x) => pct(x, 1) }]);
  };
  // ------------------------------------------------------------------ 7. calibration
  const REC_COLS = ['src_anxious', 'src_spread', 'src_sahm', 'src_claims', 'prior'].concat(REC_ALL);
  let RECM = null;
  function updateRecCal(el) {
    const rows = R.forecasts || [], col = S.cal.recCol;
    const p = rows.map((r) => r[col]), y = rows.map((r) => r.y);
    RECM = P.murphy(p, y, S.cal.bins);
    const sRow = scoreOf(R.scores, col);
    const recomb = RECM.reliability - RECM.resolution + RECM.uncertainty + RECM.wbv - RECM.wbc;
    $('#pe-rc-out', el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">${esc(nm(col))}</th><th>This page (${S.cal.bins} bins)</th><th>Results file</th></tr></thead><tbody>
<tr><td class="txt">Brier score</td><td>${fx(RECM.brier, 4)}</td><td>${fx(sRow.brier, 4)}</td></tr>
<tr><td class="txt">Reliability (lower is better)</td><td>${fx(RECM.reliability, 4)}</td><td>${fx(sRow.reliability, 4)}</td></tr>
<tr><td class="txt">Resolution (higher is better)</td><td>${fx(RECM.resolution, 4)}</td><td>${fx(sRow.resolution, 4)}</td></tr>
<tr><td class="txt">Uncertainty</td><td>${fx(RECM.uncertainty, 4)}</td><td>${fx(sRow.uncertainty, 4)}</td></tr>
<tr><td class="txt">Log loss · calibration slope</td><td>${fx(P.logLoss(p, y), 4)}</td><td>${fx(sRow.log_loss, 4)} · ${fx(sRow.cal_slope, 2)}</td></tr></tbody></table></div>
<p class="pe-note">Check: reliability − resolution + uncertainty + within-bin terms (${sgn(RECM.wbv - RECM.wbc, 4)}) = ${fx(recomb, 4)}, the Brier score. Error bars: 95% Wilson intervals; with ${int(RS.oos_events)} recession quarters most bins are thin.</p>`;
    draw(chartById('pe-rc-chart'));
    draw(chartById('pe-rc-murphy'));
  }
  RENDER.calibration = function (el) {
    const LS = ledgerScore();
    let ledgerHtml;
    if (!LS.n) {
      const next = FC.filter((r) => status(r).key === 'open').map((r) => r.close_time).sort()[0];
      ledgerHtml = `<p class="pe-empty-state">No ledger forecast has resolved yet (0 of ${FC.length}). ${next ? `The first event closes ${esc(utc(next))}; ` : ''}scores appear here once resolution records are appended to the ledger, and only forecasts recorded before each event's close count.</p>`;
    } else {
      ledgerHtml = `<div class="pe-kpis">${[
        kpi('Resolved forecasts', int(LS.n), `of ${FC.length}`), kpi('Model Brier', fx(LS.brier, 4), `log loss ${fx(LS.ll, 4)}`),
        kpi('Market Brier (same set)', fx(LS.bMarket, 4), `${LS.nM} with a two-sided quote`),
        kpi('Model Brier on that set', fx(LS.bModelM, 4), 'like-for-like')].join('')}</div>
<p class="pe-note">${int(LS.n)} resolved forecasts from ${LS.days} release ${LS.days === 1 ? 'day' : 'days'}. Markets settled by the same report move with the same surprise, so there are far fewer independent observations than forecasts; study M (${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases) is the test, and this is the running record.</p>`;
    }
    el.innerHTML = `
<section class="pe-card">
  ${head('Recession study: reliability, computed from the forecasts', ['historical', 'computed'], `<label class="pe-field pe-field--inline"><span>Forecast</span><select id="pe-rc-col">${REC_COLS.filter((c) => (R.forecasts || [])[0] && c in R.forecasts[0]).map((c) => `<option value="${c}">${esc(nm(c))}</option>`).join('')}</select></label><label class="pe-field pe-field--inline"><span>Bins</span><select id="pe-rc-bins"><option>5</option><option>10</option><option>20</option></select></label>`)}
  <div class="pe-split pe-split--even">
    <div class="pe-chart" id="pe-rc-chart"></div>
    <div><div class="pe-chart" id="pe-rc-murphy"></div><div id="pe-rc-out"></div></div>
  </div>
</section>
<div class="pe-grid">
  <section class="pe-card">
    ${head('Earnings study: reliability', ['historical'], `<label class="pe-field pe-field--inline"><span>Forecast</span><select id="pe-ec-col">${uniq((E.reliability || []).map((r) => r.forecast)).map((c) => `<option value="${c}">${esc(nm(c))}</option>`).join('')}</select></label>`)}
    <div class="pe-chart" id="pe-ec-chart"></div>
    <div class="pe-chart" id="pe-ec-murphy"></div>
  </section>
  <section class="pe-card">
    ${head('Macro markets: reliability, market vs model', ['historical'])}
    <div class="pe-chart" id="pe-mc-chart"></div>
    <div class="pe-chart" id="pe-mc-murphy"></div>
  </section>
</div>
<div class="pe-grid">
  <section class="pe-card">
    ${head('Scores by study', ['historical'], seg('cs', [['R', 'Recession'], ['E', 'Earnings'], ['M', 'Macro']], S.cal.study))}
    <div id="pe-cs-table"></div>
    <p class="pe-note">Log loss in nats (lower is better). Calibration slope: 1 is ideal; below 1, forecasts are too extreme. Click a column to sort.</p>
  </section>
  <section class="pe-card">
    ${head('Ledger track record', ['live'])}
    ${ledgerHtml}
  </section>
</div>`;
    const rc = $('#pe-rc-col', el), rb = $('#pe-rc-bins', el), ec = $('#pe-ec-col', el);
    rc.value = S.cal.recCol; rb.value = String(S.cal.bins);
    if (ec) ec.value = S.cal.earnCol;
    chart('calibration', $('#pe-rc-chart', el), () => { const t = theme(); return relSpec([{ name: nm(S.cal.recCol), color: t.s[0], rows: (RECM ? RECM.rows : []).map((r) => ({ p: r.meanP, o: r.freq, n: r.n })) }], { counts: true, barW: 0.6 / S.cal.bins, height: 300 }); });
    chart('calibration', $('#pe-rc-murphy', el), () => { const t = theme(); return RECM ? murphySpec([{ name: nm(S.cal.recCol), color: t.s[0], rel: RECM.reliability, res: RECM.resolution, unc: RECM.uncertainty }]) : null; });
    updateRecCal(el);
    rc.addEventListener('change', () => { S.cal.recCol = rc.value; updateRecCal(el); });
    rb.addEventListener('change', () => { S.cal.bins = +rb.value; updateRecCal(el); });
    const earnSpec = () => { const t = theme(); return relSpec([{ name: nm(S.cal.earnCol), color: t.s[0], rows: relRows(E.reliability, S.cal.earnCol) }], { counts: true, barW: 0.03, height: 300 }); };
    const earnMur = () => { const t = theme(), s = scoreOf(E.scores, S.cal.earnCol); return murphySpec([{ name: nm(S.cal.earnCol), color: t.s[0], rel: s.reliability, res: s.resolution, unc: s.uncertainty }]); };
    chart('calibration', $('#pe-ec-chart', el), earnSpec);
    chart('calibration', $('#pe-ec-murphy', el), earnMur);
    if (ec) ec.addEventListener('change', () => { S.cal.earnCol = ec.value; draw(chartById('pe-ec-chart')); draw(chartById('pe-ec-murphy')); });
    chart('calibration', $('#pe-mc-chart', el), () => { const t = theme(); return relSpec([{ name: 'Market price', color: t.s[0], rows: relRows(M.reliability, 'p_market') }, { name: 'Model', color: t.s[1], rows: relRows(M.reliability, 'p_model') }], { counts: true, barW: 0.03, height: 300 }); });
    chart('calibration', $('#pe-mc-murphy', el), () => { const t = theme(), a = scoreOf(M.scores, 'p_market'), b = scoreOf(M.scores, 'p_model'); return murphySpec([{ name: 'Market price', color: t.s[0], rel: a.reliability, res: a.resolution, unc: a.uncertainty }, { name: 'Model', color: t.s[1], rel: b.reliability, res: b.resolution, unc: b.uncertainty }]); });
    const scoreCols = [{ key: 'forecast', label: 'Forecast', txt: true, fmt: (x) => esc(nm(x)), sortv: (r) => nm(r.forecast) }, { key: 'log_loss', label: 'Log loss', fmt: (x) => fx(x, 4) }, { key: 'brier', label: 'Brier', fmt: (x) => fx(x, 4) },
      { key: 'reliability', label: 'Reliability', fmt: (x) => fx(x, 4) }, { key: 'resolution', label: 'Resolution', fmt: (x) => fx(x, 4) }, { key: 'cal_slope', label: 'Cal. slope', fmt: (x) => fx(x, 2) },
      { key: 'cal_intercept', label: 'Cal. intercept', fmt: (x) => fx(x, 2) }, { key: 'mean_p', label: 'Mean p', fmt: (x) => pct(x, 1) }];
    const mountScores = () => mountTable($('#pe-cs-table', el), 'cs-' + S.cal.study, ({ R: R.scores, E: E.scores, M: M.scores })[S.cal.study] || [], scoreCols, { sort: { key: 'log_loss', dir: 'asc' } });
    mountScores();
    el.addEventListener('click', (e) => { const b = e.target.closest('[data-cs]'); if (!b) return; S.cal.study = b.dataset.cs; $$('[data-cs]', el).forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.cs === S.cal.study))); mountScores(); });
  };

  // ------------------------------------------------------------------ 8. scenario simulator
  const MC_NAMES = ['Expansion', 'Slowdown', 'Recession'];
  const DEAL_NAMES = ['Announced', 'Second request', 'Cleared', 'Blocked', 'Closed', 'Terminated'];
  const normRows = (Pm) => Pm.map((row, i) => { const r = row.map((v) => Math.max(0, num(v, 0))), s = r.reduce((a, b) => a + b, 0); return s > 0 ? r.map((v) => v / s) : r.map((_, j) => (j === i ? 1 : 0)); });
  const rowsOff = (Pm) => Pm.some((row) => Math.abs(row.reduce((a, b) => a + Math.max(0, num(b, 0)), 0) - 1) > 1e-6);
  let SC = null;
  function updateScen(el) {
    const ev = S.sc.events;
    const p = ev.map((e) => clamp(num(e.p, 0.5), 0.001, 0.999)), pos = ev.map((e) => num(e.pos, 0)), price = ev.map((e) => clamp(num(e.price, 50), 0, 100) / 100);
    const rho = S.sc.rho, Rm = p.map((_, i) => p.map((__, j) => (i === j ? 1 : rho))), fees = Math.max(0, num(S.sc.fees, 0));
    const res = P.portfolioPnl(pos, price, p, Rm, fees, S.sc.n, S.sc.seed);
    const counts = new Map();
    res.pnl.forEach((v) => { const k = Math.round(v * 100) / 100; counts.set(k, (counts.get(k) || 0) + 1); });
    const analytic = p.reduce((s, pi, j) => s + (pi - price[j]) * pos[j], 0) - fees;
    SC = { res, counts, n: S.sc.n };
    $('#pe-sc-rho-v', el).textContent = fx(rho, 2);
    $('#pe-sc-out', el).innerHTML = `<div class="pe-kpis">${[
      kpi('Mean P&L', usd(res.mean), `exact expectation ${usd(analytic)}`, cls(res.mean)),
      kpi('P(loss)', pct(res.pLoss, 1), `${int(S.sc.n)} draws`),
      kpi('5% quantile', usd(res.q05), `95% quantile ${usd(res.q95)}`, cls(res.q05)),
      kpi('Expected shortfall (5%)', usd(-res.es95), 'average of the worst 5% of outcomes', cls(-res.es95)),
      kpi('P(all events)', pct(res.pAll, 1), `independent: ${pct(p.reduce((a, b) => a * b, 1), 1)}`),
      kpi('P(no event)', pct(res.pNone, 1), `independent: ${pct(p.reduce((a, b) => a * (1 - b), 1), 1)}`)].join('')}</div>
<p class="pe-note">Seed <code>${S.sc.seed}</code> · ${int(S.sc.n)} draws from <code>PMPE.portfolioPnl</code> (mulberry32 generator, Gaussian copula with pairwise ρ = ${fx(rho, 2)}). The same seed always gives the same numbers.</p>`;
    draw(chartById('pe-sc-chart'));
  }
  function scenEditor(el) {
    $('#pe-sc-edit', el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table pe-edit"><thead><tr><th class="txt">Event</th><th>P(event)</th><th title="Positive: long YES; negative: short YES (long NO)">Position (contracts)</th><th>Price (¢)</th><th></th></tr></thead><tbody>${S.sc.events.map((e, i) => `<tr><td class="txt"><input type="text" data-sc="${i}|label" value="${esc(e.label)}" aria-label="Event ${i + 1}"></td><td><input type="number" data-sc="${i}|p" min="0.001" max="0.999" step="0.01" value="${esc(e.p)}" aria-label="Probability"></td><td><input type="number" data-sc="${i}|pos" step="10" value="${esc(e.pos)}" aria-label="Position"></td><td><input type="number" data-sc="${i}|price" min="0" max="100" step="1" value="${esc(e.price)}" aria-label="Price in cents"></td><td>${S.sc.events.length > 1 ? `<button type="button" class="pe-btn pe-btn--x" data-scx="${i}" aria-label="Remove">×</button>` : ''}</td></tr>`).join('')}</tbody></table></div>`;
  }
  function mcEditor(el, id, names, Pm, rowNames, key) {
    $(id, el).innerHTML = `<div class="pe-table-wrap"><table class="pe-table pe-edit pe-matrix"><thead><tr><th class="txt">From \\ to</th>${names.map((n) => `<th>${esc(n)}</th>`).join('')}</tr></thead><tbody>${Pm.map((row, i) => `<tr><td class="txt">${esc(rowNames[i])}</td>${row.map((v, j) => `<td><input type="number" data-${key}="${i}|${j}" min="0" max="1" step="0.01" value="${esc(v)}" aria-label="${esc(rowNames[i])} to ${esc(names[j])}"></td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  let MCR = null, DLR = null;
  function updateMC(el) {
    const Pm = normRows(S.mc.P), H = S.mc.H, st = S.mc.start, target = 2;
    const dist = [];
    for (let t = 0; t <= H; t++) dist.push(P.matPow(Pm, t)[st]);
    const pi = P.stationary(Pm), hit = st === target ? 1 : P.hittingProb(Pm, st, target, H);
    let eT = NaN;
    if (st !== target) { const P2 = Pm.map((r, i) => (i === target ? r.map((_, j) => (j === target ? 1 : 0)) : r.slice())); const a = P.absorbing(P2, [target]); eT = a.expectedSteps[a.transient.indexOf(st)]; }
    MCR = { dist, H };
    $('#pe-mc-h-v', el).textContent = `${H} quarters`;
    const PH = P.matPow(Pm, H);
    $('#pe-mc-out', el).innerHTML = `${rowsOff(S.mc.P) ? '<p class="pe-note">Rows did not sum to 1 and were rescaled.</p>' : ''}<div class="pe-kpis">${[
      kpi('Stationary distribution', pi.map((v) => pct(v, 0)).join(' / '), MC_NAMES.join(' / ')),
      kpi(`P(recession within ${H} quarters)`, pct(hit, 1), `starting in ${MC_NAMES[st].toLowerCase()}`),
      kpi('Expected quarters to first recession', st === target ? '0' : fx(eT, 1), 'from the fundamental matrix')].join('')}</div>
<h4 class="pe-h4">${H}-step transition matrix P<sup>${H}</sup></h4><div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">From \\ to</th>${MC_NAMES.map((n) => `<th>${n}</th>`).join('')}</tr></thead><tbody>${PH.map((row, i) => `<tr><td class="txt">${MC_NAMES[i]}</td>${row.map((v) => `<td>${pct(v, 1)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    draw(chartById('pe-mc-chart'));
  }
  function updateDeal(el) {
    const T4 = normRows(S.deal.P);
    const Pm = T4.concat([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]);
    const a = P.absorbing(Pm, [4, 5]);
    DLR = a;
    $('#pe-deal-out', el).innerHTML = `${rowsOff(S.deal.P) ? '<p class="pe-note">Rows did not sum to 1 and were rescaled.</p>' : ''}<div class="pe-kpis pe-kpis--3">${[
      kpi('P(closes | announced)', pct(a.B[0][0], 1), `terminated ${pct(a.B[0][1], 1)}`),
      kpi('Expected months to resolution', fx(a.expectedSteps[0], 1), 'from announcement'),
      kpi('P(closes | second request)', pct(a.B[1][0], 1), `${fx(a.expectedSteps[1], 1)} months to resolution`)].join('')}</div>
<div class="pe-table-wrap"><table class="pe-table"><thead><tr><th class="txt">Start</th><th>P(closed)</th><th>P(terminated)</th><th>Expected months</th>${a.transient.map((j) => `<th title="Expected visits (fundamental matrix N)">N: ${esc(DEAL_NAMES[j])}</th>`).join('')}</tr></thead><tbody>${a.transient.map((i, r) => `<tr><td class="txt">${esc(DEAL_NAMES[i])}</td><td>${pct(a.B[r][0], 1)}</td><td>${pct(a.B[r][1], 1)}</td><td>${fx(a.expectedSteps[r], 2)}</td>${a.N[r].map((v) => `<td>${fx(v, 2)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    draw(chartById('pe-deal-chart'));
  }
  RENDER.scenarios = function (el) {
    el.innerHTML = `
<section class="pe-card">
  ${head('Correlated events: portfolio P&L', ['illustrative', 'computed'])}
  <p class="pe-note pe-card__note">Up to four binary events with a common pairwise correlation (Gaussian copula). Positions are in contracts that pay $1: positive is long YES, negative is short YES. P&L = Σ (outcome − price) × position − fees.</p>
  <div class="pe-toolbar"><button type="button" class="pe-btn" data-scadd="1">Add event</button><label class="pe-field pe-field--inline"><span>Draws</span><select id="pe-sc-n"><option value="5000">5,000</option><option value="20000">20,000</option><option value="100000">100,000</option></select></label><label class="pe-field pe-field--inline"><span>Seed</span><input type="number" id="pe-sc-seed" step="1" min="1" value="${S.sc.seed}"></label><button type="button" class="pe-btn" data-scseed="1">New seed</button><label class="pe-field pe-field--inline"><span>Fees ($)</span><input type="number" id="pe-sc-fees" step="1" min="0" value="${S.sc.fees}"></label></div>
  <div id="pe-sc-edit"></div>
  <div class="pe-sliders">${slider('sc-rho', 'Pairwise correlation ρ', -0.3, 0.95, 0.05, S.sc.rho)}</div>
  <div class="pe-split pe-split--even"><div id="pe-sc-out"></div><div class="pe-chart" id="pe-sc-chart"></div></div>
</section>
<div class="pe-grid">
  <section class="pe-card">
    ${head('Markov chain: business-cycle states', ['illustrative', 'computed'])}
    <p class="pe-note pe-card__note">Quarterly transition probabilities (illustrative, not estimated). Rows are the current state; they are rescaled to sum to 1.</p>
    <div id="pe-mc-edit"></div>
    <div class="pe-toolbar"><span class="pe-label">Start</span>${seg('mcs', MC_NAMES.map((n, i) => [i, n]), S.mc.start)}</div>
    <div class="pe-sliders">${slider('mc-h', 'Horizon', 1, 40, 1, S.mc.H)}</div>
    <div class="pe-chart" id="pe-mc-chart"></div>
    <div id="pe-mc-out"></div>
  </section>
  <section class="pe-card">
    ${head('Absorbing chain: deal pipeline', ['illustrative', 'computed'])}
    <p class="pe-note pe-card__note">Monthly transitions of a merger from announcement to closing or termination (illustrative). Closed and terminated are absorbing; <code>PMPE.absorbing</code> returns the absorption probabilities B = NR and expected months N·1.</p>
    <div id="pe-deal-edit"></div>
    <div class="pe-chart" id="pe-deal-chart"></div>
    <div id="pe-deal-out"></div>
  </section>
</div>`;
    scenEditor(el);
    $('#pe-sc-n', el).value = String(S.sc.n);
    chart('scenarios', $('#pe-sc-chart', el), () => {
      if (!SC) return null;
      const t = theme(), keys = Array.from(SC.counts.keys()).sort((a, b) => a - b);
      return { data: [{ type: 'bar', x: keys, y: keys.map((k) => SC.counts.get(k) / SC.n), marker: { color: keys.map((k) => (k >= 0 ? t.pos : t.neg)) }, customdata: keys.map((k) => SC.counts.get(k)), hovertemplate: 'P&L $%{x:.2f}: %{y:.1%} (%{customdata} draws)<extra></extra>', showlegend: false }],
        layout: { height: 300, bargap: 0.25, xaxis: { title: 'P&L ($)', zeroline: true, zerolinecolor: t.axis }, yaxis: { title: 'probability', tickformat: '.0%' },
          shapes: [{ type: 'line', x0: SC.res.mean, x1: SC.res.mean, yref: 'paper', y0: 0, y1: 1, line: { color: t.ink, width: 1.5, dash: 'dash' } }, { type: 'line', x0: SC.res.q05, x1: SC.res.q05, yref: 'paper', y0: 0, y1: 1, line: { color: t.neg, width: 1, dash: 'dot' } }],
          annotations: [{ x: SC.res.mean, y: 1, yref: 'paper', yanchor: 'bottom', text: 'mean', showarrow: false, font: { size: 11, color: t.muted } }, { x: SC.res.q05, y: 0.92, yref: 'paper', yanchor: 'bottom', text: '5%', showarrow: false, font: { size: 11, color: t.muted } }] } };
    });
    updateScen(el);
    mcEditor(el, '#pe-mc-edit', MC_NAMES, S.mc.P, MC_NAMES, 'mc');
    chart('scenarios', $('#pe-mc-chart', el), () => {
      if (!MCR) return null;
      const t = theme(), xs = MCR.dist.map((_, i) => i);
      return { data: MC_NAMES.map((n, j) => ({ x: xs, y: MCR.dist.map((d) => d[j]), mode: 'lines', name: n, line: { color: t.s[j], width: 2 }, hovertemplate: `${n}, quarter %{x}: %{y:.1%}<extra></extra>` })),
        layout: { height: 260, xaxis: { title: 'quarters ahead' }, yaxis: { title: 'probability', tickformat: '.0%', range: [0, 1] } } };
    });
    updateMC(el);
    mcEditor(el, '#pe-deal-edit', DEAL_NAMES, S.deal.P, DEAL_NAMES.slice(0, 4), 'deal');
    chart('scenarios', $('#pe-deal-chart', el), () => {
      if (!DLR) return null;
      const t = theme(), y = DLR.transient.map((i) => DEAL_NAMES[i]);
      const bar = (j, name, color) => ({ type: 'bar', orientation: 'h', y, x: DLR.B.map((r) => r[j]), name, marker: { color }, text: DLR.B.map((r) => pct(r[j], 0)), textposition: 'inside', insidetextanchor: 'middle', textfont: { color: '#ffffff', size: 11 }, hovertemplate: `from %{y}: ${name.toLowerCase()} %{x:.1%}<extra></extra>` });
      return { data: [bar(0, 'Closed', t.s[0]), bar(1, 'Terminated', t.s[1])], layout: { height: 240, barmode: 'stack', legend: { traceorder: 'normal', orientation: 'h', x: 0, y: 1, yanchor: 'bottom' }, xaxis: { tickformat: '.0%', range: [0, 1], title: 'absorption probability' }, yaxis: { autorange: 'reversed', type: 'category', showline: false, ticks: '' }, margin: { l: 110, r: 16, t: 30, b: 46 } } };
    });
    updateDeal(el);
    el.addEventListener('input', (e) => {
      const x = e.target;
      if (x.dataset.sc) { const [i, f] = x.dataset.sc.split('|'); S.sc.events[+i][f] = x.value; if (f !== 'label') updateScen(el); return; }
      if (x.dataset.mc) { const [i, j] = x.dataset.mc.split('|'); S.mc.P[+i][+j] = x.value; updateMC(el); return; }
      if (x.dataset.deal) { const [i, j] = x.dataset.deal.split('|'); S.deal.P[+i][+j] = x.value; updateDeal(el); return; }
      if (x.id === 'pe-sc-rho') { S.sc.rho = +x.value; updateScen(el); }
      else if (x.id === 'pe-sc-seed') { S.sc.seed = Math.max(1, Math.round(num(x.value, 1))); updateScen(el); }
      else if (x.id === 'pe-sc-fees') { S.sc.fees = x.value; updateScen(el); }
      else if (x.id === 'pe-mc-h') { S.mc.H = +x.value; updateMC(el); }
    });
    $('#pe-sc-n', el).addEventListener('change', (e) => { S.sc.n = +e.target.value; updateScen(el); });
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.scadd) { if (S.sc.events.length < 4) { S.sc.events.push({ label: 'Event ' + 'ABCD'[S.sc.events.length], p: 0.5, pos: 50, price: 50 }); scenEditor(el); updateScen(el); } }
      else if (b.dataset.scx) { S.sc.events.splice(+b.dataset.scx, 1); scenEditor(el); updateScen(el); }
      else if (b.dataset.scseed) { S.sc.seed = (S.sc.seed % 2147483646) + 1; $('#pe-sc-seed', el).value = S.sc.seed; updateScen(el); }
      else if (b.dataset.mcs != null) { S.mc.start = +b.dataset.mcs; $$('[data-mcs]', el).forEach((x) => x.setAttribute('aria-pressed', String(+x.dataset.mcs === S.mc.start))); updateMC(el); }
    });
  };
  // ------------------------------------------------------------------ 9. experiments
  function comparisonRows() {
    const LS0 = ledgerScore();
    const v = (h) => (isNum(h.p_holm) ? (h.p_holm < 0.05 && h.mean_diff < 0 ? 'supported' : 'not supported') : '–');
    const rh = [0, 1].map((i) => hyp(RH, i)), eh = [0, 1, 2, 3].map((i) => hyp(EH, i));
    const h1 = MH['M-H1'] || {}, h2 = MH['M-H2'] || {}, h3 = MH['M-H3'] || {}, bs = h3.bootstrap || {};
    const sk = (I.table || []).map((r) => r.skill).filter(isNum);
    const bc = Object.entries(SS.s1_best_counts || {}).sort((a, b) => b[1] - a[1]);
    const s2r = SS.s2_regret || {}, ns = Object.keys(s2r).map(Number).sort((a, b) => a - b), s2a = s2r[String(ns[0])] || {};
    const s3 = SS.s3 || [], sHi = Math.max(...s3.map((r) => r.sigma_model)), g = (m) => s3.find((r) => r.sigma_model === sHi && r.model === m) || {};
    const man = (m, k) => (m ? m[k] : '');
    return [
      { study: 'R', type: 'historical one-time test', question: RS.question, sample: `${RS.n_oos} quarters, ${RS.oos_events} recession quarters`, window: (RS.oos_window || []).join(' to '),
        metric: 'Out-of-sample log loss; one-sided Diebold-Mariano tests, Holm-adjusted',
        result: `R-H1 DAB − naive Bayes ${sgn(rh[0].mean_diff, 3)} (Holm p ${fmtP(rh[0].p_holm)}); R-H2 DAB − linear pool ${sgn(rh[1].mean_diff, 3)} (Holm p ${fmtP(rh[1].p_holm)})`,
        verdict: `R-H1 ${v(rh[0])}; R-H2 ${v(rh[1])}`, experiment_id: man(R.manifest, 'experiment_id'), created: man(R.manifest, 'created_utc') },
      { study: 'E', type: 'historical one-time test', question: ES.question, sample: `${ES.n_test} forecasts, ${ES.test_quarters} quarters`, window: (ES.test_window || []).join(' to '),
        metric: 'Out-of-sample log loss; one-sided DM tests clustered by quarter, Holm-adjusted',
        result: eh.map((h, i) => `E-H${i + 1} ${sgn(h.mean_diff, 4)} (Holm p ${fmtP(h.p_holm)})`).join('; '),
        verdict: eh.map((h, i) => `E-H${i + 1} ${v(h)}`).join('; '), experiment_id: man(E.manifest, 'experiment_id'), created: man(E.manifest, 'created_utc') },
      { study: 'M', type: 'historical one-time test', question: MS.question, sample: `${MS.test_markets} markets, ${MS.test_releases} releases`, window: MS.test_window_start ? `from ${MS.test_window_start}` : '',
        metric: 'Encompassing regression; DM on log loss; P&L of the 2¢ rule after fees',
        result: `M-H1 t = ${fx(h1.t_model, 2)} (Holm p ${fmtP(h1.p_holm)}); M-H2 market − model ${sgn(h2.mean_diff_market_minus_model, 3)} (Holm p ${fmtP(h2.p_holm)}); M-H3 ${sc(h3.mean, 2)} per contract (CI ${sc(bs.lo)} to ${sc(bs.hi)})`,
        verdict: `M-H1 ${sigH(h1) ? 'supported' : 'not supported'}; M-H2 ${sigH(h2) ? (h2.mean_diff_market_minus_model < 0 ? 'market better' : 'model better') : 'not supported'}; M-H3 ${sigH(h3) ? 'supported' : 'not supported'}`,
        experiment_id: man(M.manifest, 'experiment_id'), created: man(M.manifest, 'created_utc') },
      ...(VS.hypotheses ? [(() => {
        const h1 = VH['V-H1'] || {}, h2 = VH['V-H2'] || {}, h3 = VH['V-H3'] || {}, d1 = h1.mean_diff_kalshi_minus_polymarket;
        const nd = get(VS, 'settlement.resolved_but_different_from_kalshi', NaN), ss = (get(VS, 'sensitivity.same_settlement_only', []) || []).find((x) => x.id === 'V-H3') || {};
        return { study: 'V', type: 'historical one-time test', question: VS.question, sample: `${int(VS.pairs)} pairs, ${int(VS.releases)} release dates`, window: `${VS.period_first || ''} to ${VS.period_last || ''}`,
          metric: `Log loss against Kalshi's result; DM test on release-date averages (two-sided); encompassing regression clustered by release date; Holm-adjusted`,
          result: `V-H1 Kalshi − Polymarket ${sgn(d1, 3)} (Holm p ${fmtP(h1.p_holm)}); V-H2 Polymarket weight t = ${fx(h2.t_polymarket, 2)} (Holm p ${fmtP(h2.p_holm)}); V-H3 Kalshi weight t = ${fx(h3.t_kalshi, 2)} (Holm p ${fmtP(h3.p_holm)})`,
          verdict: `V-H1 ${sigH(h1) ? (d1 < 0 ? 'supported: Kalshi better' : 'supported: Polymarket better') : 'not supported'}; V-H2 ${sigH(h2) ? 'supported' : 'not supported'}; V-H3 ${sigH(h3) ? `supported, but only through the ${int(nd)} pairs the venues settled differently (t = ${fx(ss.t_kalshi, 2)} without them)` : 'not supported'}`,
          experiment_id: man(V.manifest, 'experiment_id'), created: man(V.manifest, 'created_utc') };
      })()] : []),
      { study: 'I', type: 'descriptive', question: 'Log-loss skill of Kalshi prices over a base rate, by domain and horizon', sample: `${Object.values(IS.domains || {}).reduce((s, d) => s + (d.markets || 0), 0)} markets in ${Object.keys(IS.domains || {}).length} domains`, window: IS.note || '',
        metric: 'Log-loss skill = 1 − LL(market) / LL(base rate)', result: sk.length ? `skill ${fx(Math.min(...sk), 2)} to ${fx(Math.max(...sk), 2)} across ${sk.length} domain-horizon cells` : '', verdict: 'descriptive; no test', experiment_id: man(I.manifest, 'experiment_id'), created: man(I.manifest, 'created_utc') },
      { study: 'S1', type: 'synthetic', question: 'Which aggregator wins as source correlation, count and training size vary?', sample: `${(SY.s1 || []).length} settings`, window: 'simulation',
        metric: 'Log-loss regret against the true probability', result: bc.map(([k, n]) => `${nm(k)} best in ${n}`).join('; '), verdict: 'dependence adjustment matters once sources correlate', experiment_id: man(SY.manifest, 'experiment_id'), created: man(SY.manifest, 'created_utc') },
      { study: 'S2', type: 'synthetic', question: 'Raw, pooled or empirical-Bayes base rates for short histories?', sample: `${(SY.s2 || []).length} settings`, window: 'simulation',
        metric: 'Log-loss regret', result: `n = ${ns[0]}: raw ${fx(s2a.raw)}, pooled ${fx(s2a.pooled)}, EB ${fx(s2a.empirical_bayes)}`, verdict: 'empirical Bayes lowest at short histories', experiment_id: man(SY.manifest, 'experiment_id'), created: man(SY.manifest, 'created_utc') },
      { study: 'S3', type: 'synthetic', question: 'How much apparent EV survives model noise?', sample: `${s3.length ? (SY.s3 || []).length : 0} settings`, window: 'simulation',
        metric: 'Apparent vs realized EV per contract', result: `σ = ${sHi}: raw ${sc(g('raw').apparent_ev)} apparent, ${sc(g('raw').realised_ev)} realized; shrunk ${sc(g('shrunk').apparent_ev)} apparent`, verdict: 'apparent edges overstate realized ones', experiment_id: man(SY.manifest, 'experiment_id'), created: man(SY.manifest, 'created_utc') },
      { study: 'Ledger', type: 'live', question: 'Forecasts recorded before the outcome', sample: `${FC.length} forecasts, ${RESOLVED.size} resolved`, window: FC.length ? `${utc(FC[0].ts)} to ${utc(FC[FC.length - 1].ts)}` : '',
        metric: 'Brier and log loss once resolved', result: (LS0.n ? `model Brier ${fx(LS0.brier, 4)} on ${LS0.n} resolved${LS0.nM ? `; on the ${LS0.nM} with quotes, market ${fx(LS0.bMarket, 4)} vs model ${fx(LS0.bModelM, 4)}` : ''}; ` : '') + (CHAIN.verified ? `chain verified, ${CHAIN.n} records (${CHAIN.live ? 'live' : 'snapshot'})` : 'chain check failed'),
        verdict: LS0.n ? `running record: ${LS0.days} release ${LS0.days === 1 ? 'day' : 'days'} so far, no test` : 'awaiting resolutions', experiment_id: 'head ' + shortHash(CHAIN.head), created: FC.length ? FC[0].ts : '' },
    ];
  }
  const DATASETS = [['scoresR', 'R scores', () => R.scores, 'pmpe_R_scores'], ['testsR', 'R tests', () => R.tests, 'pmpe_R_tests'], ['forecastsR', 'R forecasts', () => R.forecasts, 'pmpe_R_forecasts'],
    ['scoresE', 'E scores', () => E.scores, 'pmpe_E_scores'], ['testsE', 'E tests', () => E.tests, 'pmpe_E_tests'], ['quarterE', 'E by quarter', () => E.by_quarter, 'pmpe_E_by_quarter'],
    ['scoresM', 'M scores', () => M.scores, 'pmpe_M_scores'], ['familyM', 'M by family', () => M.by_family, 'pmpe_M_by_family'],
    ['scoresV', 'V scores', () => V.scores, 'pmpe_V_scores'], ['familyV', 'V by family', () => V.by_family, 'pmpe_V_by_family'],
    ['infoI', 'I table', () => I.table, 'pmpe_I_table'], ['balancedI', 'I balanced', () => I.balanced, 'pmpe_I_balanced'],
    ['s1', 'S1', () => SY.s1, 'pmpe_S1'], ['s2', 'S2', () => SY.s2, 'pmpe_S2'], ['s3', 'S3', () => SY.s3, 'pmpe_S3'], ['ledger', 'Ledger records', () => LREC, 'pmpe_ledger_records']];
  RENDER.experiments = function (el) {
    const comp = comparisonRows();
    DL.comparison = { name: 'pmpe_study_comparison', rows: () => comp };
    DL.bundle = { name: 'pmpe_results_bundle', rows: () => D };
    DATASETS.forEach(([id, , fn, name]) => { DL[id] = { name, rows: () => fn() || [] }; });
    el.innerHTML = `
<section class="pe-card">
  ${head('Comparison across studies', ['historical', 'descriptive', 'synthetic', 'live'], dlButtons('comparison'))}
  <div id="pe-cmp-table"></div>
  <p class="pe-note">“Supported” means the pre-registered test (one-sided; two-sided for V-H1) rejects at 5% after Holm adjustment within the study's family. DAB = dependence-adjusted Bayes.</p>
</section>
<section class="pe-card">
  ${head('Result tables', ['historical', 'synthetic', 'live'], `<span class="pe-dl"><button type="button" class="pe-btn pe-btn--sm" data-dl="bundle|json">Whole bundle (JSON)</button></span>`)}
  <div class="pe-toolbar pe-toolbar--wrap">${seg('ds', DATASETS.map(([id, label]) => [id, label]), S.ex)}</div>
  <div class="pe-toolbar"><span class="pe-note" id="pe-ds-info"></span><span id="pe-ds-dl"></span></div>
  <div id="pe-ds-table" class="pe-ds"></div>
</section>`;
    mountTable($('#pe-cmp-table', el), 'cmp', comp, [
      { key: 'study', label: 'Study', txt: true, fmt: (x, r) => `<b>${esc(x)}</b><span class="pe-block">${badge({ 'historical one-time test': 'historical', descriptive: 'descriptive', synthetic: 'synthetic', live: 'live' }[r.type] || 'reference')}</span>` },
      { key: 'question', label: 'Question', txt: true, wrap: 'wrap-m' }, { key: 'sample', label: 'Sample', txt: true, wrap: 'wrap-s' }, { key: 'window', label: 'Test window', txt: true, wrap: 'wrap-s' },
      { key: 'metric', label: 'Primary metric', txt: true, wrap: 'wrap-m' }, { key: 'result', label: 'Result', txt: true, wrap: 'wrap-m' }, { key: 'verdict', label: 'Verdict', txt: true, wrap: 'wrap-m' },
      { key: 'experiment_id', label: 'Experiment id · created', txt: true, fmt: (x, r) => `<span class="mono">${x ? esc(x) : '–'}</span><small class="pe-muted pe-block">${r.created ? esc(utc(r.created)) : ''}</small>` }]);
    const show = () => {
      const ds = DATASETS.find((d) => d[0] === S.ex) || DATASETS[0];
      const rows = ds[2]() || [];
      let view = rows, cols;
      if (ds[0] === 'ledger') {
        view = rows.map((r) => ({ seq: r.seq, type: r.type, ts: r.ts, event_id: r.event_id, p: r.p, bid: get(r, 'market.bid', null), ask: get(r, 'market.ask', null), mid: get(r, 'market.mid', null), best_side: get(r, 'extra.comparison.best_side', null), best_ev: get(r, 'extra.comparison.best_ev', null), close_time: r.close_time, hash: r.hash }));
      }
      const keys = [];
      view.forEach((r) => Object.keys(r).forEach((k) => { if (!keys.includes(k)) keys.push(k); }));
      cols = keys.map((k) => ({ key: k, label: k, txt: typeof (view[0] || {})[k] === 'string', mono: k === 'hash', fmt: k === 'hash' ? (x) => esc(shortHash(x)) : null }));
      $('#pe-ds-info', el).textContent = `${rows.length} rows × ${keys.length} columns${ds[0] === 'ledger' ? ' shown (downloads include every field)' : ''}.`;
      $('#pe-ds-dl', el).innerHTML = dlButtons(ds[0]);
      mountTable($('#pe-ds-table', el), 'ds-' + ds[0], view, cols);
    };
    show();
    el.addEventListener('click', (e) => { const b = e.target.closest('[data-ds]'); if (!b) return; S.ex = b.dataset.ds; $$('[data-ds]', el).forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.ds === S.ex))); show(); });
  };

  // ------------------------------------------------------------------ 10. math
  RENDER.math = function (el) {
    const eqW = P.equicorrelatedWeight(4, 0.5), C4 = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0.5)));
    const kq = 0.6, kc = 0.5, ks = P.kellyFraction(kq, kc);
    const fee100 = P.kalshiFee(0.08, 100, 0.07), cAll = 0.08 + fee100 / 100;
    const pipe = P.absorbing(normRows(S.deal.P).concat([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]), [4, 5]);
    const cb = P.correlatedBinaries([0.5, 0.5], [[1, 0.5], [0.5, 1]], 100000, 1), both = cb.filter((r) => r[0] && r[1]).length / cb.length;
    const nb3 = P.naiveBayes([0.3, 0.3, 0.3], 0.15), da3 = P.dependenceAdjusted([0.3, 0.3, 0.3], 0.15, [[1, 0.6, 0.6], [0.6, 1, 0.6], [0.6, 0.6, 1]]);
    const eb = ebLast ? P.betaPosterior(ebLast.a, ebLast.b, 10, 12) : null;
    const secs = [
      ['bayes', "Bayes' theorem in probability, odds and log-odds form", '01_probability_and_bayes.md',
        `<p>For a hypothesis H and evidence E:</p>${T(String.raw`P(H\mid E)=\frac{P(E\mid H)\,P(H)}{P(E\mid H)\,P(H)+P(E\mid \neg H)\,P(\neg H)}`)}<p>Dividing by the same expression for not-H removes the denominator: posterior odds are prior odds times the likelihood ratio.</p>${T(String.raw`\frac{P(H\mid E)}{P(\neg H\mid E)}=\frac{P(E\mid H)}{P(E\mid \neg H)}\cdot\frac{P(H)}{P(\neg H)}`)}<p>Taking logs turns the product into a sum, with logit p = ln(p / (1 − p)):</p>${T(String.raw`\operatorname{logit}P(H\mid E)=\operatorname{logit}P(H)+\lambda,\qquad \lambda=\ln\frac{P(E\mid H)}{P(E\mid \neg H)}`)}`,
        `Prior 0.30, P(E | H) = 0.8, P(E | not H) = 0.4: probability form ${fx(P.bayesBinary(0.3, 0.8, 0.4), 4)}, log-odds form ${fx(P.expit(P.logit(0.3) + Math.log(2)), 4)}.`],
      ['ci', 'Conditional independence: why log-likelihood ratios add', '02_bayesian_updating.md',
        `<p>If the items are independent given H and given not-H, the joint likelihood factorizes and the λ's add:</p>${T(String.raw`P(E_1,\dots,E_k\mid H)=\prod_{i=1}^{k}P(E_i\mid H)\ \Rightarrow\ \operatorname{logit}P(H\mid E_{1:k})=\operatorname{logit}P(H)+\sum_{i=1}^{k}\lambda_i`)}<p>A calibrated source reporting p<sub>i</sub> under the common prior π carries λ<sub>i</sub> = logit p<sub>i</sub> − logit π. Adding them is naive Bayes:</p>${T(String.raw`\operatorname{logit}\hat p_{\mathrm{NB}}=\operatorname{logit}\pi+\sum_{i=1}^{k}\big(\operatorname{logit}p_i-\operatorname{logit}\pi\big)`)}<p>When sources share information their λ's are correlated, and the sum counts the shared part more than once.</p>`,
        `Three sources at 0.30 with prior 0.15: naive Bayes ${pct(nb3, 1)}; dependence-adjusted with pairwise correlation 0.6: ${pct(da3, 1)}.`],
      ['dab', 'Dependence-adjusted weights', '07_correlated_sources.md',
        `${T(String.raw`\operatorname{logit}\hat p=\operatorname{logit}\pi+\sum_i w_i\lambda_i,\qquad w=C^{-1}\operatorname{diag}(C)`)}<p>C is the covariance matrix of the sources' log-likelihood ratios, estimated on training data. For k sources with equal variance and common correlation ρ:</p>${T(String.raw`C=\sigma^2\big[(1-\rho)I+\rho\,\mathbf 1\mathbf 1^{\top}\big]\ \Rightarrow\ w_i=\frac{1}{1+(k-1)\rho},\qquad k_{\mathrm{eff}}=\frac{k}{1+(k-1)\rho}`)}`,
        `k = 4, ρ = 0.5: closed form ${fx(eqW, 4)}; C⁻¹diag(C) gives [${P.dependenceWeights(C4).map((x) => fx(x, 4)).join(', ')}]; effective sources ${fx(P.effectiveSources(C4), 3)}. In the data: ${fx(get(RS, 'last_origin_dab.effective_sources', NaN), 2)} effective recession sources, ${fx(get(ES, 'aggregator_last_year.effective_sources', NaN), 2)} earnings sources.`],
      ['beta', 'Beta-binomial conjugacy and shrinkage', '02_bayesian_updating.md',
        `${T(String.raw`\theta\sim\mathrm{Beta}(a,b),\quad k\mid\theta\sim\mathrm{Bin}(n,\theta)\ \Rightarrow\ \theta\mid k\sim\mathrm{Beta}(a+k,\ b+n-k)`)}${T(String.raw`\mathbb E[\theta\mid k]=\frac{a+k}{a+b+n}=w\,\frac{a}{a+b}+(1-w)\,\frac{k}{n},\qquad w=\frac{a+b}{a+b+n}`)}<p>The prior acts like a + b earlier observations. Empirical Bayes fits a and b to the cross-section, so a firm with a short history is pulled toward the group rate.</p>`,
        eb ? `Study E ${ebLast.year} prior Beta(${fx(ebLast.a, 2)}, ${fx(ebLast.b, 2)}), worth ${fx(ebLast.strength, 2)} observations: a firm that beat 10 of 12 quarters gets ${pct(eb.mean, 1)} instead of ${pct(10 / 12, 1)}.` : ''],
      ['score', 'Proper scoring rules and the Murphy decomposition', '03_scoring_rules.md',
        `${T(String.raw`\mathrm{BS}=\frac1N\sum_{i}(p_i-y_i)^2,\qquad \mathrm{LL}=-\frac1N\sum_i\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big]`)}<p>Both are proper: if the event has probability q, the expected score is best at p = q, so reporting honest probabilities is optimal.</p>${T(String.raw`\arg\min_{p}\ \mathbb E_{y\sim q}\,S(p,y)=q`)}<p>Group forecasts into bins k with n<sub>k</sub> forecasts, mean forecast p̄<sub>k</sub> and observed frequency ō<sub>k</sub> (overall ō):</p>${T(String.raw`\mathrm{BS}=\underbrace{\frac1N\sum_k n_k(\bar p_k-\bar o_k)^2}_{\text{reliability}}-\underbrace{\frac1N\sum_k n_k(\bar o_k-\bar o)^2}_{\text{resolution}}+\underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}`)}<p>plus two small within-bin terms when forecasts inside a bin differ.</p>`,
        `With q = 0.3, the expected log score at p = 0.3 is ${fx(P.expectedScore('log', 0.3, 0.3), 4)} nats and at p = 0.5 it is ${fx(P.expectedScore('log', 0.5, 0.3), 4)}; Brier ${fx(P.expectedScore('brier', 0.3, 0.3), 4)} vs ${fx(P.expectedScore('brier', 0.5, 0.3), 4)}.`],
      ['kl', 'Entropy, KL divergence and the Kelly identity', '05_information_theory.md',
        `${T(String.raw`H(q)=-\sum_i q_i\ln q_i,\qquad \mathrm{KL}(q\,\|\,r)=\sum_i q_i\ln\frac{q_i}{r_i}\ \ge 0`)}<p>Bet fractions b<sub>i</sub> of wealth on outcomes priced r<sub>i</sub> (a contract paying $1 costs r<sub>i</sub>). If the true probabilities are q, the expected log growth of wealth is</p>${T(String.raw`W=\sum_i q_i\ln\frac{b_i}{r_i}=\mathrm{KL}(q\,\|\,r)-\mathrm{KL}(q\,\|\,b)`)}<p>so the best choice is b = q, which earns KL(q‖r): you grow only as far as your probabilities are closer to the truth than the prices are.</p>`,
        `q = 0.6 against a price of 0.5: Kelly growth at the optimal stake ${fx(P.kellyGrowth(kq, kc, ks), 5)} nats per bet; KL(q‖r) = ${fx(P.binaryKL(kq, kc), 5)}.`],
      ['kelly', 'Kelly fraction with fees', null,
        `<p>Buying YES at an all-in cost c per contract (price plus fee) returns (1 − c) / c per dollar staked if the event happens. Staking a fraction s of bankroll:</p>${T(String.raw`G(s)=q\ln\!\Big(1+s\,\frac{1-c}{c}\Big)+(1-q)\ln(1-s)\ \Rightarrow\ s^*=\frac{q-c}{1-c}\quad(q>c)`)}<p>Kalshi's taker fee is 0.07 × contracts × P × (1 − P), rounded up to the next cent. The engine stakes a fraction of s* (a quarter by default) and caps the position at 5% of bankroll, an optional dollar loss limit and the displayed size.</p>${T(String.raw`\mathrm{fee}(P,n)=\big\lceil 0.07\,n\,P\,(1-P)\big\rceil_{\text{cent}}`)}`,
        `Ledger record #0 (q = 0.3051, ask 8¢): fee on 100 contracts ${usd(fee100)}, so c = ${fx(cAll, 4)} and s* = ${pct(P.kellyFraction(0.3051, cAll), 2)} of bankroll.`],
      ['markov', 'Markov chains and the fundamental matrix', null,
        `${T(String.raw`\pi_t=\pi_0P^{t},\qquad \pi P=\pi,\ \ \textstyle\sum_j\pi_j=1`)}${T(String.raw`P=\begin{pmatrix}Q&R\\0&I\end{pmatrix},\qquad N=(I-Q)^{-1}=\sum_{t\ge 0}Q^{t},\qquad B=NR,\qquad \mathbf t=N\mathbf 1`)}<p>N<sub>ij</sub> is the expected number of visits to transient state j starting from i, B holds the absorption probabilities and t the expected number of steps before absorption.</p>`,
        `Default deal pipeline (Scenario simulator): P(closed | announced) = ${pct(pipe.B[0][0], 1)}, expected ${fx(pipe.expectedSteps[0], 2)} months to resolution.`],
      ['copula', 'Gaussian copula for correlated events', null,
        `<p>Draw correlated normals and threshold them; each event keeps its own probability while the events move together:</p>${T(String.raw`Z\sim\mathcal N(0,R),\ \ R_{ij}=\rho\ (i\ne j);\qquad A_i=\mathbf 1\{Z_i<\Phi^{-1}(p_i)\}\ \Rightarrow\ P(A_i)=p_i`)}${T(String.raw`P(A_i\cap A_j)=\Phi_2\big(\Phi^{-1}(p_i),\Phi^{-1}(p_j);\rho\big),\qquad p_i=p_j=\tfrac12:\ \ \tfrac14+\frac{\arcsin\rho}{2\pi}`)}<p>pmpe draws Z = Lε with LLᵀ = R (Cholesky) from a seeded generator, so every run is reproducible.</p>`,
        `p = (0.5, 0.5), ρ = 0.5: simulated P(both) with seed 1 and 100,000 draws ${fx(both, 4)}; exact ${fx(0.25 + Math.asin(0.5) / (2 * Math.PI), 4)}.`],
      ['round', 'Rounding-aware settlement thresholds', null,
        `<p>Statistics are published rounded to d decimals. A contract that pays when the published value is above a strike s on the published grid pays exactly when the unrounded value X reaches s plus half a step:</p>${T(String.raw`\hat X=\operatorname{round}(X,d),\qquad \hat X>s\iff X\ge s+\tfrac12\,10^{-d}\ \Rightarrow\ P(\mathrm{YES})=1-\Phi\!\Big(\frac{s+\frac12 10^{-d}-\mu}{\sigma}\Big)`)}<p>Kalshi CPI rounds to one decimal, so “above 0.2%” needs an unrounded 0.25%. Try it with a forecast mean μ and standard deviation σ:</p><div class="pe-form pe-form--tight"><label class="pe-field"><span>Mean μ</span><input type="number" id="pe-rd-mu" step="0.01" value="0.24"></label><label class="pe-field"><span>SD σ</span><input type="number" id="pe-rd-sd" step="0.01" min="0.001" value="0.1"></label><label class="pe-field"><span>Strike s</span><input type="number" id="pe-rd-s" step="0.1" value="0.2"></label><label class="pe-field"><span>Decimals d</span><input type="number" id="pe-rd-d" step="1" min="0" max="4" value="1"></label></div><p id="pe-rd-out" class="pe-check"></p>`, ''],
    ];
    el.innerHTML = `
<section class="pe-card">
  ${head('The mathematics behind the engine', ['reference', 'computed'], `<a class="pe-link" href="${TUTORIAL}" target="_blank" rel="noopener">Full tutorial on GitHub →</a>`)}
  <nav class="pe-toc">${secs.map(([id, title], i) => `<button type="button" class="pe-link" data-mathgo="${id}">${i + 1}. ${esc(title)}</button>`).join('')}</nav>
  ${hasKatex() ? '' : '<p class="pe-note">KaTeX did not load, so formulas are shown as TeX source.</p>'}
</section>
${secs.map(([id, title, ch, body, check], i) => `<section class="pe-card pe-math" id="pe-math-${id}"><h3>${i + 1}. ${esc(title)}</h3>${body}${check ? `<p class="pe-check">${badge('computed')} ${check}</p>` : ''}<p class="pe-note"><a href="${TUTORIAL}" target="_blank" rel="noopener">Full tutorial${ch ? ` (chapter ${esc(ch)})` : ''} →</a></p></section>`).join('')}`;
    const rd = () => {
      const mu = num($('#pe-rd-mu', el).value, 0), sd = Math.max(1e-6, num($('#pe-rd-sd', el).value, 1)), s = num($('#pe-rd-s', el).value, 0), d = clamp(Math.round(num($('#pe-rd-d', el).value, 1)), 0, 6);
      const naive = 1 - P.normCdf((s - mu) / sd), aware = P.thresholdProb(mu, sd, s, d), step = Math.pow(10, -d);
      $('#pe-rd-out', el).innerHTML = `${badge('computed')} Naive P(X > ${fx(s, d)}) = <b>${pct(naive, 1)}</b>; rounding-aware P(published > ${fx(s, d)}) = P(X ≥ ${fx(Math.floor(s / step + 1e-9) * step + step / 2, d + 1)}) = <b>${pct(aware, 1)}</b> (<code>PMPE.thresholdProb</code>).`;
    };
    el.addEventListener('input', (e) => { if (/^pe-rd-/.test(e.target.id)) rd(); });
    el.addEventListener('click', (e) => { const b = e.target.closest('[data-mathgo]'); if (!b) return; const t = $('#pe-math-' + b.dataset.mathgo, el); if (t && t.scrollIntoView) t.scrollIntoView({ block: 'start', behavior: 'smooth' }); });
    rd();
  };

  // ------------------------------------------------------------------ events, theme, resize, boot
  function bindGlobal() {
    root.addEventListener('click', (e) => {
      const b = e.target.closest('button, tr[data-ledger]');
      if (!b || !root.contains(b)) return;
      if (b.dataset.tab && b.getAttribute('role') === 'tab') { activate(b.dataset.tab); return; }
      if (b.dataset.goto) { activate(b.dataset.goto, { reveal: true }); toTop(); return; }
      if (b.dataset.sort) { const [id, key] = b.dataset.sort.split('|'); const cur = S.sort[id] || (TABLES[id] && TABLES[id].opts.sort); S.sort[id] = cur && cur.key === key ? { key, dir: cur.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'asc' }; renderTable(id); return; }
      if (b.dataset.dl) { const [id, f] = b.dataset.dl.split('|'); doDownload(id, f); return; }
      if (b.tagName === 'TR' && b.dataset.ledger != null) { const rec = FC.find((r) => String(r.seq) === b.dataset.ledger); if (rec) loadCalc(rec, true); }
    });
    root.addEventListener('keydown', (e) => {
      const tab = e.target.closest && e.target.closest('[role="tab"]');
      if (tab) {
        let i = TAB_KEYS.indexOf(tab.dataset.tab);
        if (e.key === 'ArrowRight') i = (i + 1) % TAB_KEYS.length; else if (e.key === 'ArrowLeft') i = (i - 1 + TAB_KEYS.length) % TAB_KEYS.length;
        else if (e.key === 'Home') i = 0; else if (e.key === 'End') i = TAB_KEYS.length - 1; else return;
        e.preventDefault(); activate(TAB_KEYS[i], { reveal: true }); const nb = $('#pe-tab-' + TAB_KEYS[i]); if (nb) nb.focus();
        return;
      }
      const tr = e.target.closest && e.target.closest('tr[data-ledger]');
      if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); tr.click(); }
    });
    window.addEventListener('hashchange', () => {
      const h = readHash();
      if (h.event && h.event !== S.mk.from) { const rec = FC.find((r) => r.event_id === h.event); if (rec) loadCalc(rec, false); }
      if (h.tab && h.tab !== S.tab) activate(h.tab, { noHash: true });
    });
    let themeT = null, themeSig = '';
    const sig = () => { const t = theme(); return t.s.join() + t.ink + t.grid + t.surface; };
    themeSig = sig();
    const onTheme = () => {
      clearTimeout(themeT);
      themeT = setTimeout(() => { const s = sig(); if (s === themeSig) return; themeSig = s; TAB_KEYS.forEach((k) => { if (k !== S.tab && RENDERED.has(k)) STALE.add(k); }); redraw(S.tab); }, 60);
    };
    try {
      const mo = new MutationObserver(onTheme);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
      if (document.body) mo.observe(document.body, { attributes: true, attributeFilter: ['data-theme', 'class'] });
    } catch (e) { /* old browser */ }
    const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    if (mq) { if (mq.addEventListener) mq.addEventListener('change', onTheme); else if (mq.addListener) mq.addListener(onTheme); }
    let lastW = root.clientWidth, rz = null;
    window.addEventListener('resize', () => {
      clearTimeout(rz);
      rz = setTimeout(() => { const w = root.clientWidth; if (Math.abs(w - lastW) < 2) return; lastW = w; TAB_KEYS.forEach((k) => { if (k !== S.tab && RENDERED.has(k)) STALE.add(k); }); redraw(S.tab); redrawSvgs(S.tab); }, 150);
    });
    const hadPlotly = hasPlotly(), hadKatex = hasKatex();
    window.addEventListener('load', () => {
      if (!hadPlotly && hasPlotly()) { TAB_KEYS.forEach((k) => { if (k !== S.tab && RENDERED.has(k)) STALE.add(k); }); redraw(S.tab); }
      if (!hadKatex && hasKatex()) tex(root);
    });
  }
  function boot() {
    shell();
    bindGlobal();
    const h = readHash();
    if (h.q) { const i = (R.forecasts || []).findIndex((r) => r.target_q === h.q); if (i >= 0) S.recIdx = i; }
    if (h.event) { const rec = FC.find((r) => r.event_id === h.event); if (rec) loadCalc(rec, false); }
    activate(h.tab || 'overview', { noHash: !h.tab });
  }
  boot();
  } // start
})();

/* pmpe.js - browser port of the prediction-market probability engine's core mathematics.
 *
 * Same algorithms as the Python package (src/pmpe/core), line for line where it matters, so the
 * terminal reproduces the Python numbers: web/test/golden.json is written by scripts/make_golden.py
 * and web/test/parity.mjs (Node) or web/test/parity.html (browser) checks every value.
 * No dependencies. Exposes window.PMPE (and module.exports under Node).
 */
(function (root) {
  "use strict";
  const LOG_SQRT_2PI = 0.91893853320467274178;
  const SQRT_2PI = 2.5066282746310002;

  // ------------------------------------------------------------------ special functions
  function expit(x) { if (x >= 0) return 1 / (1 + Math.exp(-x)); const e = Math.exp(x); return e / (1 + e); }
  function logit(p, eps) { eps = eps === undefined ? 1e-12 : eps; p = Math.min(Math.max(p, eps), 1 - eps); return Math.log(p) - Math.log1p(-p); }
  function normUpperTail(x) {               // Q(x) = 1 - Phi(x), x > 3, Laplace continued fraction (backward)
    if (x > 38) return 0;
    let f = x;
    for (let k = 120; k > 0; k--) f = x + k / f;
    return Math.exp(-0.5 * x * x - LOG_SQRT_2PI) / f;
  }
  function normCdf(x) {
    if (x !== x) return NaN;
    if (x > 3) return 1 - normUpperTail(x);
    if (x < -3) return normUpperTail(-x);
    let s = x, t = 0, b = x; const q = x * x; let i = 1;
    while (s !== t) { i += 2; b *= q / i; t = s; s += b; }
    return 0.5 + s * Math.exp(-0.5 * q - LOG_SQRT_2PI);
  }
  function normPdf(x) { return Math.exp(-0.5 * x * x - LOG_SQRT_2PI); }
  const A = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00];
  const B = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01];
  const C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00];
  const D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00];
  function normPpf(p) {
    if (!(p > 0 && p < 1)) return p === 0 ? -Infinity : p === 1 ? Infinity : NaN;
    let x, q, r;
    if (p < 0.02425) {
      q = Math.sqrt(-2 * Math.log(p));
      x = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1);
    } else if (p <= 1 - 0.02425) {
      q = p - 0.5; r = q * q;
      x = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1);
    } else {
      q = Math.sqrt(-2 * Math.log1p(-p));
      x = -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1);
    }
    let e;
    if (p > 0.5) { const up = x > 3 ? normUpperTail(x) : 1 - normCdf(x); e = (1 - p) - up; } else { e = normCdf(x) - p; }
    const u = e * SQRT_2PI * Math.exp(0.5 * x * x);
    return x - u / (1 + 0.5 * x * u);
  }
  const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lgamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1; let a = LG[0]; const t = x + 7 + 0.5;
    for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  function lbeta(a, b) { return lgamma(a) + lgamma(b) - lgamma(a + b); }
  function betacf(a, b, x) {
    const tiny = 1e-300, qab = a + b, qap = a + 1, qam = a - 1;
    let c = 1, d = 1 - qab * x / qap; if (Math.abs(d) < tiny) d = tiny; d = 1 / d; let h = d;
    for (let m = 1; m <= 500; m++) {
      const m2 = 2 * m;
      let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < tiny) d = tiny; c = 1 + aa / c; if (Math.abs(c) < tiny) c = tiny; d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < tiny) d = tiny; c = 1 + aa / c; if (Math.abs(c) < tiny) c = tiny; d = 1 / d;
      const del = d * c; h *= del; if (Math.abs(del - 1) < 3e-16) break;
    }
    return h;
  }
  function betainc(a, b, x) {
    if (x <= 0) return 0; if (x >= 1) return 1;
    const lf = a * Math.log(x) + b * Math.log1p(-x) - lbeta(a, b);
    if (x < (a + 1) / (a + b + 2)) return Math.exp(lf) * betacf(a, b, x) / a;
    return 1 - Math.exp(lf) * betacf(b, a, 1 - x) / b;
  }
  function betaincinv(a, b, p) {
    if (p <= 0) return 0; if (p >= 1) return 1;
    let lo = 0, hi = 1;
    for (let i = 0; i < 200; i++) { const mid = 0.5 * (lo + hi); if (betainc(a, b, mid) < p) lo = mid; else hi = mid; if (hi - lo < 1e-14) break; }
    return 0.5 * (lo + hi);
  }

  // ------------------------------------------------------------------ Bayes
  function bayesBinary(prior, pEH, pEnH) { const num = pEH * prior; return num / (num + pEnH * (1 - prior)); }
  function posteriorPath(prior, items) {        // items: [{label, llr}] -> path of {label, llr, prior, posterior}
    let lo = logit(prior); const out = [];
    for (const it of items) { out.push({ label: it.label, llr: it.llr, prior: expit(lo), posterior: expit(lo + it.llr), priorLogit: lo, posteriorLogit: lo + it.llr }); lo += it.llr; }
    return out;
  }
  function betaPosterior(a, b, k, n) {
    const A2 = a + k, B2 = b + n - k, s = A2 + B2;
    return { a: A2, b: B2, mean: A2 / s, sd: Math.sqrt(A2 * B2 / (s * s * (s + 1))),
      lo90: betaincinv(A2, B2, 0.05), hi90: betaincinv(A2, B2, 0.95), probAbove: (x) => 1 - betainc(A2, B2, x) };
  }
  function betaPdf(x, a, b) { if (x <= 0 || x >= 1) return 0; return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x) - lbeta(a, b)); }

  // ------------------------------------------------------------------ scoring and calibration
  function brier(p, y) { let s = 0; for (let i = 0; i < p.length; i++) s += (p[i] - y[i]) ** 2; return s / p.length; }
  function logLoss(p, y, eps) { eps = eps || 1e-12; let s = 0; for (let i = 0; i < p.length; i++) { const q = Math.min(Math.max(p[i], eps), 1 - eps); s -= y[i] * Math.log(q) + (1 - y[i]) * Math.log1p(-q); } return s / p.length; }
  function murphy(p, y, nBins) {
    nBins = nBins || 10; const N = p.length; let ob = 0; for (const v of y) ob += v; ob /= N;
    const bins = Array.from({ length: nBins }, () => ({ n: 0, sp: 0, sy: 0, idx: [] }));
    for (let i = 0; i < N; i++) { const k = Math.min(nBins - 1, Math.max(0, Math.floor(p[i] * nBins))); const bb = bins[k]; bb.n++; bb.sp += p[i]; bb.sy += y[i]; bb.idx.push(i); }
    let rel = 0, res = 0, wbv = 0, wbc = 0; const rows = [];
    for (let k = 0; k < nBins; k++) {
      const bb = bins[k]; if (!bb.n) continue; const f = bb.sp / bb.n, o = bb.sy / bb.n;
      rel += bb.n * (f - o) ** 2; res += bb.n * (o - ob) ** 2;
      for (const i of bb.idx) { wbv += (p[i] - f) ** 2; wbc += 2 * (p[i] - f) * (y[i] - o); }
      rows.push({ bin: k, n: bb.n, meanP: f, freq: o });
    }
    return { brier: brier(p, y), reliability: rel / N, resolution: res / N, uncertainty: ob * (1 - ob), wbv: wbv / N, wbc: wbc / N, rows };
  }
  function wilson(k, n, z) { z = z || 1.959963984540054; const ph = k / n, den = 1 + z * z / n; const c = (ph + z * z / (2 * n)) / den; const h = z * Math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den; return [c - h, c + h]; }
  function expectedScore(rule, p, q) {
    const S = (pp, y) => rule === "brier" ? (pp - y) ** 2 : rule === "log" ? -Math.log(Math.min(Math.max(y ? pp : 1 - pp, 1e-12), 1)) : rule === "absolute" ? Math.abs(pp - y) : -((y ? pp : 1 - pp) / Math.sqrt(pp * pp + (1 - pp) ** 2));
    return q * S(p, 1) + (1 - q) * S(p, 0);
  }

  // ------------------------------------------------------------------ information
  function entropyBits(ps) { let h = 0; for (const p of ps) if (p > 0) h -= p * Math.log2(p); return h; }
  function binaryKL(q, p) { p = Math.min(Math.max(p, 1e-15), 1 - 1e-15); let s = 0; if (q > 0) s += q * Math.log(q / p); if (q < 1) s += (1 - q) * Math.log((1 - q) / (1 - p)); return s; }

  // ------------------------------------------------------------------ linear algebra (small dense)
  function solve(Ain, bin) {                     // Gaussian elimination with partial pivoting
    const n = bin.length, A2 = Ain.map((r) => r.slice()), b = bin.slice();
    for (let c = 0; c < n; c++) {
      let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(A2[r][c]) > Math.abs(A2[piv][c])) piv = r;
      [A2[c], A2[piv]] = [A2[piv], A2[c]]; [b[c], b[piv]] = [b[piv], b[c]];
      for (let r = c + 1; r < n; r++) { const f = A2[r][c] / A2[c][c]; for (let k = c; k < n; k++) A2[r][k] -= f * A2[c][k]; b[r] -= f * b[c]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A2[r][k] * x[k]; x[r] = s / A2[r][r]; }
    return x;
  }
  function inverse(M) { const n = M.length; const cols = []; for (let j = 0; j < n; j++) { const e = new Array(n).fill(0); e[j] = 1; cols.push(solve(M, e)); } return M.map((_, i) => cols.map((c) => c[i])); }
  function matMul(X, Y) { return X.map((r) => Y[0].map((_, j) => r.reduce((s, v, k) => s + v * Y[k][j], 0))); }
  function cholesky(R) {
    const n = R.length, L = R.map(() => new Array(n).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = R[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
    }
    return L;
  }

  // ------------------------------------------------------------------ aggregation
  function linearPool(ps, w) { w = w || ps.map(() => 1 / ps.length); return ps.reduce((s, p, i) => s + w[i] * p, 0); }
  function logPool(ps, w) { w = w || ps.map(() => 1 / ps.length); return expit(ps.reduce((s, p, i) => s + w[i] * logit(p), 0)); }
  function extremize(p, d) { return expit(d * logit(p)); }
  function naiveBayes(ps, prior) { const lp = logit(prior); return expit(lp + ps.reduce((s, p) => s + logit(p) - lp, 0)); }
  function dependenceWeights(Cm) { return solve(Cm, Cm.map((r, i) => r[i])); }
  function dependenceAdjusted(ps, prior, Cm) { const lp = logit(prior); const w = dependenceWeights(Cm); return expit(lp + ps.reduce((s, p, i) => s + w[i] * (logit(p) - lp), 0)); }
  function equicorrelatedWeight(k, rho) { return 1 / (1 + (k - 1) * rho); }
  function effectiveSources(Cm) { const d = Cm.map((r, i) => r[i]); const x = solve(Cm, d); const num = d.reduce((s, v, i) => s + v * x[i], 0); return num / (d.reduce((s, v) => s + v, 0) / d.length); }
  function groupedEvidence(items) {               // items: [{llr, group, rho}]
    const groups = new Map();
    items.forEach((it, i) => { const g = it.group || "_solo" + i; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(it); });
    let total = 0, naive = 0; const out = [];
    for (const [g, its] of groups) {
      const k = its.length; const rho = k > 1 ? its.reduce((s, x) => s + (x.rho === undefined ? 0.5 : x.rho), 0) / k : 0;
      const sum = its.reduce((s, x) => s + x.llr, 0); const adj = sum * equicorrelatedWeight(k, rho);
      out.push({ group: g, k, rho, sumLlr: sum, adjustedLlr: adj, effectiveSources: k / (1 + (k - 1) * rho) }); total += adj; naive += sum;
    }
    return { totalLlr: total, naiveLlr: naive, doubleCount: naive - total, groups: out };
  }
  function newsEvidence(items, rhoStory, rhoBetween, alreadyPriced) { // items: [{story, llr}] with llr null when not assessed (pmpe.news.news_evidence after clustering)
    rhoStory = rhoStory === undefined ? 0.9 : rhoStory; rhoBetween = rhoBetween || 0; alreadyPriced = alreadyPriced || 0;
    const byStory = new Map();
    items.forEach((it) => { if (!byStory.has(it.story)) byStory.set(it.story, []); byStory.get(it.story).push(it); });
    const stories = [], level2 = []; let naive = 0;
    for (const [s, its] of byStory) {
      const llrs = its.map((x) => x.llr).filter((x) => x != null && isFinite(x)), k = llrs.length;
      const r = k ? groupedEvidence(llrs.map((x) => ({ llr: x, group: "story", rho: rhoStory }))) : { totalLlr: 0, naiveLlr: 0 };
      naive += r.naiveLlr;
      stories.push({ story: s, k: its.length, kAssessed: k, sumLlr: r.naiveLlr, adjustedLlr: r.totalLlr, effectiveItems: k ? k / (1 + (k - 1) * rhoStory) : 0 });
      if (k) level2.push({ llr: r.totalLlr, group: "news", rho: rhoBetween });
    }
    const top = level2.length ? groupedEvidence(level2) : { totalLlr: 0, naiveLlr: 0 };
    return { naiveLlr: naive, storyLlr: top.naiveLlr, newsLlr: top.totalLlr, doubleCount: naive - top.totalLlr,
      incrementalLlr: (1 - alreadyPriced) * top.totalLlr, nStoriesAssessed: level2.length, stories };
  }

  // ------------------------------------------------------------------ markets, fees, sizing
  function kalshiFee(price, contracts, rate) { rate = rate === undefined ? 0.07 : rate; if (rate <= 0 || contracts <= 0) return 0; return Math.ceil(rate * contracts * price * (1 - price) * 100 - 1e-9) / 100; }
  function kellyFraction(q, cost) { if (cost <= 0 || cost >= 1) return 0; return Math.max(0, (q - cost) / (1 - cost)); }
  function kellyGrowth(q, cost, s) { if (s <= 0) return 0; if (s >= 1) return -Infinity; const b = (1 - cost) / cost; return q * Math.log1p(s * b) + (1 - q) * Math.log1p(-s); }
  function sizePosition(q, price, feeRate, lim, depth) {
    const fee = (pr, n) => kalshiFee(pr, n, feeRate);
    const unit = fee(price, 100) / 100, cost = price + unit, ev = q - cost;
    const out = { q, price, feePerContract: unit, allInCost: cost, ev, kellyFull: kellyFraction(q, cost), contracts: 0, binding: null };
    if (ev < lim.minEdge) { out.binding = "min_edge"; return out; }
    const frac = lim.kellyMultiplier * out.kellyFull;
    const caps = { kelly: frac * lim.bankroll / cost, max_fraction: lim.maxFraction * lim.bankroll / cost };
    if (lim.maxLoss != null) caps.max_loss = lim.maxLoss / cost;
    if (depth != null) caps.depth = (lim.maxShareOfDepth == null ? 1 : lim.maxShareOfDepth) * depth;
    let binding = "kelly"; for (const k in caps) if (caps[k] < caps[binding]) binding = k;
    let n = Math.floor(caps[binding] + 1e-9);
    while (n > 0 && q * n - (price * n + fee(price, n)) < lim.minEdge * n) n--;
    const f = n > 0 ? fee(price, n) : 0;
    Object.assign(out, { contracts: n, binding, caps, feeTotal: f, expectedProfit: q * n - price * n - f, maxLoss: price * n + f, maxGain: (1 - price) * n - f, kellyUsed: frac });
    return out;
  }
  function compareToMarket(q, bid, ask, feeRate, lim, depthYes, depthNo) {
    const fy = kalshiFee(ask, 100, feeRate) / 100, fn = kalshiFee(1 - bid, 100, feeRate) / 100;
    const evYes = q - ask - fy, evNo = bid - q - fn; const side = evYes >= evNo ? "yes" : "no"; const best = Math.max(evYes, evNo);
    const sizing = side === "yes" ? sizePosition(q, ask, feeRate, lim, depthYes) : sizePosition(1 - q, 1 - bid, feeRate, lim, depthNo);
    return { mid: (bid + ask) / 2, difference: q - (bid + ask) / 2, evYes, evNo, breakevenYes: ask + fy, breakevenNo: bid - fn, side: best > 0 ? side : null, bestEv: best, sizing };
  }
  function thresholdProb(mu, sd, strike, decimals, comparator) {   // P(published value > strike) with rounding
    comparator = comparator || "gt";
    const step = Math.pow(10, -decimals); let q = strike / step; if (Math.abs(q - Math.round(q)) < 1e-4) q = Math.round(q);
    const nxt = (Math.floor(q + 1e-9) + 1) * step; const thr = nxt - step / 2;
    const p = 1 - normCdf((thr - mu) / sd);
    return comparator === "gt" ? p : 1 - p;
  }
  function devig(prices, method) {
    const s = prices.reduce((a, b) => a + b, 0);
    if (method === "additive") return prices.map((p) => p - (s - 1) / prices.length);
    if (method === "power") { let lo = 0.01, hi = 100; for (let i = 0; i < 200; i++) { const k = Math.sqrt(lo * hi); if (prices.reduce((a, p) => a + p ** k, 0) > 1) lo = k; else hi = k; } const k = Math.sqrt(lo * hi); const q = prices.map((p) => p ** k); const t = q.reduce((a, b) => a + b, 0); return q.map((v) => v / t); }
    return prices.map((p) => p / s);
  }

  // ------------------------------------------------------------------ Markov chains
  function matPow(P, n) { let R = P.map((r, i) => r.map((_, j) => (i === j ? 1 : 0))); let Bm = P.map((r) => r.slice()); while (n > 0) { if (n & 1) R = matMul(R, Bm); Bm = matMul(Bm, Bm); n >>= 1; } return R; }
  function stationary(P) { const m = P.length; const Aq = P[0].map((_, j) => P.map((r) => r[j])); for (let i = 0; i < m; i++) Aq[i][i] -= 1; Aq[m - 1] = new Array(m).fill(1); const b = new Array(m).fill(0); b[m - 1] = 1; const pi = solve(Aq, b).map((v) => Math.max(v, 0)); const t = pi.reduce((a, c) => a + c, 0); return pi.map((v) => v / t); }
  function absorbing(P, absorbingIdx) {
    const m = P.length, tr = []; for (let i = 0; i < m; i++) if (!absorbingIdx.includes(i)) tr.push(i);
    const Q = tr.map((i) => tr.map((j) => P[i][j])), R = tr.map((i) => absorbingIdx.map((j) => P[i][j]));
    const IQ = Q.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) - v)); const N = inverse(IQ);
    return { transient: tr, N, B: matMul(N, R), expectedSteps: N.map((r) => r.reduce((a, b) => a + b, 0)) };
  }
  function hittingProb(P, start, target, within) { const P2 = P.map((r) => r.slice()); P2[target] = P2[target].map((_, j) => (j === target ? 1 : 0)); return matPow(P2, within)[start][target]; }

  // ------------------------------------------------------------------ Bayesian networks (exact enumeration; small nets)
  function bnJoint(net) {                         // net.nodes: [{name, states, parents, cpt (nested arrays)}] in topological order
    const names = net.nodes.map((n) => n.name), cards = net.nodes.map((n) => n.states.length);
    const total = cards.reduce((a, b) => a * b, 1), rows = [];
    for (let idx = 0; idx < total; idx++) {
      let r = idx; const a = {}; for (let i = names.length - 1; i >= 0; i--) { a[names[i]] = r % cards[i]; r = Math.floor(r / cards[i]); }
      let p = 1; for (const n of net.nodes) { let t = n.cpt; for (const par of n.parents) t = t[a[par]]; p *= t[a[n.name]]; }
      rows.push({ a, p });
    }
    return rows;
  }
  function bnQuery(net, query, evidence) {        // evidence: {name: stateIndex}
    const node = net.nodes.find((n) => n.name === query); const out = new Array(node.states.length).fill(0); let pe = 0;
    for (const { a, p } of bnJoint(net)) { let ok = true; for (const k in evidence) if (a[k] !== evidence[k]) { ok = false; break; } if (!ok) continue; out[a[query]] += p; pe += p; }
    return { dist: out.map((v) => v / pe), pEvidence: pe };
  }

  // ------------------------------------------------------------------ Monte Carlo (seeded, reproducible)
  function mulberry32(seed) { let a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function normalPair(rng) { let u = rng(); while (u <= 1e-300) u = rng(); const v = rng(); const r = Math.sqrt(-2 * Math.log(u)); return [r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v)]; }
  function correlatedBinaries(p, R, n, seed) {
    const rng = mulberry32(seed || 1), L = cholesky(R), k = p.length, thr = p.map(normPpf), out = [];
    for (let s = 0; s < n; s++) {
      const z = []; while (z.length < k) z.push(...normalPair(rng)); z.length = k;
      const row = new Array(k); for (let i = 0; i < k; i++) { let x = 0; for (let j = 0; j <= i; j++) x += L[i][j] * z[j]; row[i] = x < thr[i] ? 1 : 0; }
      out.push(row);
    }
    return out;
  }
  function portfolioPnl(positions, prices, p, R, fees, n, seed) {
    const E = correlatedBinaries(p, R, n, seed); const pnl = E.map((row) => row.reduce((s, e, j) => s + (e - prices[j]) * positions[j], 0) - fees);
    const sorted = pnl.slice().sort((a, b) => a - b); const q = (x) => sorted[Math.min(sorted.length - 1, Math.floor(x * sorted.length))];
    const mean = pnl.reduce((a, b) => a + b, 0) / n; const tail = sorted.slice(0, Math.max(1, Math.floor(0.05 * n)));
    return { pnl, mean, pLoss: pnl.filter((v) => v < 0).length / n, q05: q(0.05), q95: q(0.95), es95: -tail.reduce((a, b) => a + b, 0) / tail.length,
      pAll: E.filter((r) => r.every((v) => v === 1)).length / n, pNone: E.filter((r) => r.every((v) => v === 0)).length / n };
  }

  const PMPE = { expit, logit, normCdf, normPdf, normPpf, lgamma, lbeta, betainc, betaincinv, bayesBinary, posteriorPath, betaPosterior, betaPdf,
    brier, logLoss, murphy, wilson, expectedScore, entropyBits, binaryKL, solve, inverse, matMul, cholesky,
    linearPool, logPool, extremize, naiveBayes, dependenceWeights, dependenceAdjusted, equicorrelatedWeight, effectiveSources, groupedEvidence, newsEvidence,
    kalshiFee, kellyFraction, kellyGrowth, sizePosition, compareToMarket, thresholdProb, devig,
    matPow, stationary, absorbing, hittingProb, bnJoint, bnQuery, mulberry32, correlatedBinaries, portfolioPnl, version: "1.1.0" };
  if (typeof module !== "undefined" && module.exports) module.exports = PMPE;
  root.PMPE = PMPE;
})(typeof window !== "undefined" ? window : globalThis);

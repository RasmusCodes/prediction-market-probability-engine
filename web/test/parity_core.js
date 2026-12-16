/* Shared parity checker: runs every golden case through PMPE and compares with tolerance. */
(function (root) {
  "use strict";
  function close(a, b, tol) {
    if (typeof b === "number") return typeof a === "number" && Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
    if (typeof b === "string") return a === b;
    if (b === null) return a === null || a === undefined;
    if (Array.isArray(b)) return Array.isArray(a) && a.length === b.length && b.every((v, i) => close(a[i], v, tol));
    return Object.keys(b).every((k) => close(a[k], b[k], tol));
  }
  function call(P, c) {
    const a = c.args;
    switch (c.fn) {
      case "betaPosterior": { const r = P.betaPosterior(...a); return { mean: r.mean, lo90: r.lo90, hi90: r.hi90 }; }
      case "posteriorPath": return P.posteriorPath(a[0], a[1]).map((s) => s.posterior);
      case "murphy": { const r = P.murphy(a[0], a[1], a[2]); return { brier: r.brier, reliability: r.reliability, resolution: r.resolution, uncertainty: r.uncertainty, wbv: r.wbv, wbc: r.wbc }; }
      case "groupedEvidence": { const r = P.groupedEvidence(a[0]); return { totalLlr: r.totalLlr, naiveLlr: r.naiveLlr }; }
      case "newsEvidence": { const r = P.newsEvidence(a[0], a[1], a[2], a[3]); return { naiveLlr: r.naiveLlr, storyLlr: r.storyLlr, newsLlr: r.newsLlr, incrementalLlr: r.incrementalLlr }; }
      case "sizePosition": { const r = P.sizePosition(a[0], a[1], a[2], a[3], a[4]); return { contracts: r.contracts, binding: r.binding, expectedProfit: r.expectedProfit }; }
      case "compareToMarket": { const r = P.compareToMarket(a[0], a[1], a[2], a[3], a[4], a[5], a[6]); return { evYes: r.evYes, evNo: r.evNo, breakevenYes: r.breakevenYes }; }
      case "absorbing": { const r = P.absorbing(a[0], a[1]); return { B: r.B, expectedSteps: r.expectedSteps }; }
      case "bnQuery": return P.bnQuery(a[0], a[1], a[2]).dist;
      default: return P[c.fn](...a);
    }
  }
  function runParity(P, golden) {
    const results = golden.cases.map((c) => { let got; try { got = call(P, c); } catch (e) { got = "ERROR " + e.message; } return { name: c.name, ok: close(got, c.expected, c.tol), got, expected: c.expected }; });
    return { total: results.length, passed: results.filter((r) => r.ok).length, failures: results.filter((r) => !r.ok) };
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { runParity };
  root.runParity = runParity;
})(typeof window !== "undefined" ? window : globalThis);

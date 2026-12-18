// Typed view of pmpe.js (window.PMPE), the browser port of the Python core. The engine itself stays plain JavaScript,
// checked against the Python engine value by value (web/test/parity.mjs); the terminal reaches it only through these
// types.

export interface PathItem { label: string; llr: number }
export interface PathStep extends PathItem { prior: number; posterior: number; priorLogit: number; posteriorLogit: number }
export interface BetaPosterior { a: number; b: number; mean: number; sd: number; lo90: number; hi90: number; probAbove(x: number): number }
export interface MurphyRow { bin: number; n: number; meanP: number; freq: number }
export interface Murphy { brier: number; reliability: number; resolution: number; uncertainty: number; wbv: number; wbc: number; rows: MurphyRow[] }
export interface EvidenceItem { llr: number; group?: string; rho?: number }
export interface EvidenceGroup { group: string; k: number; rho: number; sumLlr: number; adjustedLlr: number; effectiveSources: number }
export interface Grouped { totalLlr: number; naiveLlr: number; doubleCount: number; groups: EvidenceGroup[] }
export interface NewsLlr { story: number; llr: number | null }
export interface NewsStory { story: number; k: number; kAssessed: number; sumLlr: number; adjustedLlr: number; effectiveItems: number }
export interface NewsEvidence {
  naiveLlr: number; storyLlr: number; newsLlr: number; doubleCount: number; incrementalLlr: number; nStoriesAssessed: number; stories: NewsStory[];
}
export interface Limits {
  bankroll: number; kellyMultiplier: number; maxFraction: number; minEdge: number; maxLoss: number | null; maxShareOfDepth: number | null;
}
export interface Sizing {
  q: number; price: number; feePerContract: number; allInCost: number; ev: number; kellyFull: number; contracts: number; binding: string | null;
  caps?: Record<string, number>; feeTotal?: number; expectedProfit?: number; maxLoss?: number; maxGain?: number; kellyUsed?: number;
}
export interface MarketComparison {
  mid: number; difference: number; evYes: number; evNo: number; breakevenYes: number; breakevenNo: number;
  side: "yes" | "no" | null; bestEv: number; sizing: Sizing;
}
export interface Absorbing { transient: number[]; N: number[][]; B: number[][]; expectedSteps: number[] }
export interface BnNode { name: string; states: string[]; parents: string[]; cpt: unknown }
export interface BayesNet { nodes: BnNode[] }
export interface BnResult { dist: number[]; pEvidence: number }
export interface PortfolioPnl { pnl: number[]; mean: number; pLoss: number; q05: number; q95: number; es95: number; pAll: number; pNone: number }
export type ScoringRule = "brier" | "log" | "absolute" | "spherical";

export interface Pmpe {
  version: string;
  // special functions
  expit(x: number): number;
  logit(p: number, eps?: number): number;
  normCdf(x: number): number;
  normPdf(x: number): number;
  normPpf(p: number): number;
  lgamma(x: number): number;
  lbeta(a: number, b: number): number;
  betainc(a: number, b: number, x: number): number;
  betaincinv(a: number, b: number, p: number): number;
  // Bayes
  bayesBinary(prior: number, pEH: number, pEnH: number): number;
  posteriorPath(prior: number, items: PathItem[]): PathStep[];
  betaPosterior(a: number, b: number, k: number, n: number): BetaPosterior;
  betaPdf(x: number, a: number, b: number): number;
  // scoring and calibration
  brier(p: number[], y: number[]): number;
  logLoss(p: number[], y: number[], eps?: number): number;
  murphy(p: number[], y: number[], nBins?: number): Murphy;
  wilson(k: number, n: number, z?: number): [number, number];
  expectedScore(rule: ScoringRule, p: number, q: number): number;
  // information
  entropyBits(ps: number[]): number;
  binaryKL(q: number, p: number): number;
  // linear algebra
  solve(A: number[][], b: number[]): number[];
  inverse(M: number[][]): number[][];
  matMul(X: number[][], Y: number[][]): number[][];
  cholesky(R: number[][]): number[][];
  // aggregation
  linearPool(ps: number[], w?: number[]): number;
  logPool(ps: number[], w?: number[]): number;
  extremize(p: number, d: number): number;
  naiveBayes(ps: number[], prior: number): number;
  dependenceWeights(C: number[][]): number[];
  dependenceAdjusted(ps: number[], prior: number, C: number[][]): number;
  equicorrelatedWeight(k: number, rho: number): number;
  effectiveSources(C: number[][]): number;
  groupedEvidence(items: EvidenceItem[]): Grouped;
  newsEvidence(items: NewsLlr[], rhoStory?: number, rhoBetween?: number, alreadyPriced?: number): NewsEvidence;
  // markets, fees, sizing
  kalshiFee(price: number, contracts: number, rate?: number): number;
  kellyFraction(q: number, cost: number): number;
  kellyGrowth(q: number, cost: number, s: number): number;
  sizePosition(q: number, price: number, feeRate: number, lim: Limits, depth?: number | null): Sizing;
  compareToMarket(q: number, bid: number, ask: number, feeRate: number, lim: Limits, depthYes?: number | null, depthNo?: number | null): MarketComparison;
  thresholdProb(mu: number, sd: number, strike: number, decimals: number, comparator?: "gt" | "le"): number;
  devig(prices: number[], method?: "multiplicative" | "additive" | "power"): number[];
  // Markov chains
  matPow(P: number[][], n: number): number[][];
  stationary(P: number[][]): number[];
  absorbing(P: number[][], absorbingIdx: number[]): Absorbing;
  hittingProb(P: number[][], start: number, target: number, within: number): number;
  // Bayesian networks
  bnJoint(net: BayesNet): { a: Record<string, number>; p: number }[];
  bnQuery(net: BayesNet, query: string, evidence: Record<string, number>): BnResult;
  // Monte Carlo
  mulberry32(seed: number): () => number;
  correlatedBinaries(p: number[], R: number[][], n: number, seed?: number): number[][];
  portfolioPnl(positions: number[], prices: number[], p: number[], R: number[][], fees: number, n: number, seed?: number): PortfolioPnl;
}

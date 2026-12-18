// 10. Math: the formulas behind the engine, each with a number computed in the browser by pmpe.js.
import React from "react";
import { hasKatex } from "../charts";
import { clamp, fx, get, num, pct, usd } from "../format";
import { TUTORIAL, useModel } from "../model";
import { Badge, Head, Tex } from "../ui";
import { Cell, normRows } from "./scenarios";

type Sec = [string, string, string | null, React.ReactNode, React.ReactNode];

export function MathTab({ dealP }: { dealP: Cell[][] }) {
  const { P, RS, ES, ebLast } = useModel();
  // Computed once, when the tab is first shown: the deal pipeline as the Scenario simulator had it then, and whether
  // KaTeX had loaded.
  const [pipe] = React.useState(() => P.absorbing(normRows(dealP).concat([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]), [4, 5]));
  const [katexAtStart] = React.useState(hasKatex);
  const fixed = React.useMemo(() => {
    const eqW = P.equicorrelatedWeight(4, 0.5), C4 = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0.5)));
    const kq = 0.6, kc = 0.5, ks = P.kellyFraction(kq, kc);
    const fee100 = P.kalshiFee(0.08, 100, 0.07), cAll = 0.08 + fee100 / 100;
    const cb = P.correlatedBinaries([0.5, 0.5], [[1, 0.5], [0.5, 1]], 100000, 1), both = cb.filter((r) => r[0] && r[1]).length / cb.length;
    const nb3 = P.naiveBayes([0.3, 0.3, 0.3], 0.15), da3 = P.dependenceAdjusted([0.3, 0.3, 0.3], 0.15, [[1, 0.6, 0.6], [0.6, 1, 0.6], [0.6, 0.6, 1]]);
    const eb = ebLast ? P.betaPosterior(ebLast.a, ebLast.b, 10, 12) : null;
    return { eqW, C4, kq, kc, ks, fee100, cAll, both, nb3, da3, eb };
  }, [P, ebLast]);
  const { eqW, C4, kq, kc, ks, fee100, cAll, both, nb3, da3, eb } = fixed;
  const [rd, setRd] = React.useState({ mu: "0.24", sd: "0.1", s: "0.2", d: "1" });
  const mu = num(rd.mu, 0), sd = Math.max(1e-6, num(rd.sd, 1)), s = num(rd.s, 0), d = clamp(Math.round(num(rd.d, 1)), 0, 6);
  const naive = 1 - P.normCdf((s - mu) / sd), aware = P.thresholdProb(mu, sd, s, d), step = Math.pow(10, -d);
  const rdField = (k: keyof typeof rd, label: string, attrs: React.InputHTMLAttributes<HTMLInputElement>) => (
    <label className="pe-field"><span>{label}</span><input type="number" id={`pe-rd-${k}`} {...attrs} value={rd[k]} onChange={(e) => setRd({ ...rd, [k]: e.target.value })} /></label>
  );
  const secs: Sec[] = [
    ["bayes", "Bayes' theorem in probability, odds and log-odds form", "01_probability_and_bayes.md",
      <><p>For a hypothesis H and evidence E:</p><Tex src={String.raw`P(H\mid E)=\frac{P(E\mid H)\,P(H)}{P(E\mid H)\,P(H)+P(E\mid \neg H)\,P(\neg H)}`} /><p>Dividing by the same expression for not-H removes the denominator: posterior odds are prior odds times the likelihood ratio.</p><Tex src={String.raw`\frac{P(H\mid E)}{P(\neg H\mid E)}=\frac{P(E\mid H)}{P(E\mid \neg H)}\cdot\frac{P(H)}{P(\neg H)}`} /><p>Taking logs turns the product into a sum, with logit p = ln(p / (1 − p)):</p><Tex src={String.raw`\operatorname{logit}P(H\mid E)=\operatorname{logit}P(H)+\lambda,\qquad \lambda=\ln\frac{P(E\mid H)}{P(E\mid \neg H)}`} /></>,
      `Prior 0.30, P(E | H) = 0.8, P(E | not H) = 0.4: probability form ${fx(P.bayesBinary(0.3, 0.8, 0.4), 4)}, log-odds form ${fx(P.expit(P.logit(0.3) + Math.log(2)), 4)}.`],
    ["ci", "Conditional independence: why log-likelihood ratios add", "02_bayesian_updating.md",
      <><p>If the items are independent given H and given not-H, the joint likelihood factorizes and the λ's add:</p><Tex src={String.raw`P(E_1,\dots,E_k\mid H)=\prod_{i=1}^{k}P(E_i\mid H)\ \Rightarrow\ \operatorname{logit}P(H\mid E_{1:k})=\operatorname{logit}P(H)+\sum_{i=1}^{k}\lambda_i`} /><p>A calibrated source reporting p<sub>i</sub> under the common prior π carries λ<sub>i</sub> = logit p<sub>i</sub> − logit π. Adding them is naive Bayes:</p><Tex src={String.raw`\operatorname{logit}\hat p_{\mathrm{NB}}=\operatorname{logit}\pi+\sum_{i=1}^{k}\big(\operatorname{logit}p_i-\operatorname{logit}\pi\big)`} /><p>When sources share information their λ's are correlated, and the sum counts the shared part more than once.</p></>,
      `Three sources at 0.30 with prior 0.15: naive Bayes ${pct(nb3, 1)}; dependence-adjusted with pairwise correlation 0.6: ${pct(da3, 1)}.`],
    ["dab", "Dependence-adjusted weights", "07_correlated_sources.md",
      <><Tex src={String.raw`\operatorname{logit}\hat p=\operatorname{logit}\pi+\sum_i w_i\lambda_i,\qquad w=C^{-1}\operatorname{diag}(C)`} /><p>C is the covariance matrix of the sources' log-likelihood ratios, estimated on training data. For k sources with equal variance and common correlation ρ:</p><Tex src={String.raw`C=\sigma^2\big[(1-\rho)I+\rho\,\mathbf 1\mathbf 1^{\top}\big]\ \Rightarrow\ w_i=\frac{1}{1+(k-1)\rho},\qquad k_{\mathrm{eff}}=\frac{k}{1+(k-1)\rho}`} /></>,
      `k = 4, ρ = 0.5: closed form ${fx(eqW, 4)}; C⁻¹diag(C) gives [${P.dependenceWeights(C4).map((x) => fx(x, 4)).join(", ")}]; effective sources ${fx(P.effectiveSources(C4), 3)}. In the data: ${fx(get(RS, "last_origin_dab.effective_sources", NaN), 2)} effective recession sources, ${fx(get(ES, "aggregator_last_year.effective_sources", NaN), 2)} earnings sources.`],
    ["beta", "Beta-binomial conjugacy and shrinkage", "02_bayesian_updating.md",
      <><Tex src={String.raw`\theta\sim\mathrm{Beta}(a,b),\quad k\mid\theta\sim\mathrm{Bin}(n,\theta)\ \Rightarrow\ \theta\mid k\sim\mathrm{Beta}(a+k,\ b+n-k)`} /><Tex src={String.raw`\mathbb E[\theta\mid k]=\frac{a+k}{a+b+n}=w\,\frac{a}{a+b}+(1-w)\,\frac{k}{n},\qquad w=\frac{a+b}{a+b+n}`} /><p>The prior acts like a + b earlier observations. Empirical Bayes fits a and b to the cross-section, so a firm with a short history is pulled toward the group rate.</p></>,
      eb && ebLast ? `Study E ${ebLast.year} prior Beta(${fx(ebLast.a, 2)}, ${fx(ebLast.b, 2)}), worth ${fx(ebLast.strength, 2)} observations: a firm that beat 10 of 12 quarters gets ${pct(eb.mean, 1)} instead of ${pct(10 / 12, 1)}.` : ""],
    ["score", "Proper scoring rules and the Murphy decomposition", "03_scoring_rules.md",
      <><Tex src={String.raw`\mathrm{BS}=\frac1N\sum_{i}(p_i-y_i)^2,\qquad \mathrm{LL}=-\frac1N\sum_i\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big]`} /><p>Both are proper: if the event has probability q, the expected score is best at p = q, so reporting honest probabilities is optimal.</p><Tex src={String.raw`\arg\min_{p}\ \mathbb E_{y\sim q}\,S(p,y)=q`} /><p>Group forecasts into bins k with n<sub>k</sub> forecasts, mean forecast p̄<sub>k</sub> and observed frequency ō<sub>k</sub> (overall ō):</p><Tex src={String.raw`\mathrm{BS}=\underbrace{\frac1N\sum_k n_k(\bar p_k-\bar o_k)^2}_{\text{reliability}}-\underbrace{\frac1N\sum_k n_k(\bar o_k-\bar o)^2}_{\text{resolution}}+\underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}`} /><p>plus two small within-bin terms when forecasts inside a bin differ.</p></>,
      `With q = 0.3, the expected log score at p = 0.3 is ${fx(P.expectedScore("log", 0.3, 0.3), 4)} nats and at p = 0.5 it is ${fx(P.expectedScore("log", 0.5, 0.3), 4)}; Brier ${fx(P.expectedScore("brier", 0.3, 0.3), 4)} vs ${fx(P.expectedScore("brier", 0.5, 0.3), 4)}.`],
    ["kl", "Entropy, KL divergence and the Kelly identity", "05_information_theory.md",
      <><Tex src={String.raw`H(q)=-\sum_i q_i\ln q_i,\qquad \mathrm{KL}(q\,\|\,r)=\sum_i q_i\ln\frac{q_i}{r_i}\ \ge 0`} /><p>Bet fractions b<sub>i</sub> of wealth on outcomes priced r<sub>i</sub> (a contract paying $1 costs r<sub>i</sub>). If the true probabilities are q, the expected log growth of wealth is</p><Tex src={String.raw`W=\sum_i q_i\ln\frac{b_i}{r_i}=\mathrm{KL}(q\,\|\,r)-\mathrm{KL}(q\,\|\,b)`} /><p>so the best choice is b = q, which earns KL(q‖r): you grow only as far as your probabilities are closer to the truth than the prices are.</p></>,
      `q = 0.6 against a price of 0.5: Kelly growth at the optimal stake ${fx(P.kellyGrowth(kq, kc, ks), 5)} nats per bet; KL(q‖r) = ${fx(P.binaryKL(kq, kc), 5)}.`],
    ["kelly", "Kelly fraction with fees", null,
      <><p>Buying YES at an all-in cost c per contract (price plus fee) returns (1 − c) / c per dollar staked if the event happens. Staking a fraction s of bankroll:</p><Tex src={String.raw`G(s)=q\ln\!\Big(1+s\,\frac{1-c}{c}\Big)+(1-q)\ln(1-s)\ \Rightarrow\ s^*=\frac{q-c}{1-c}\quad(q>c)`} /><p>Kalshi's taker fee is 0.07 × contracts × P × (1 − P), rounded up to the next cent. The engine stakes a fraction of s* (a quarter by default) and caps the position at 5% of bankroll, an optional dollar loss limit and the displayed size.</p><Tex src={String.raw`\mathrm{fee}(P,n)=\big\lceil 0.07\,n\,P\,(1-P)\big\rceil_{\text{cent}}`} /></>,
      `Ledger record #0 (q = 0.3051, ask 8¢): fee on 100 contracts ${usd(fee100)}, so c = ${fx(cAll, 4)} and s* = ${pct(P.kellyFraction(0.3051, cAll), 2)} of bankroll.`],
    ["markov", "Markov chains and the fundamental matrix", null,
      <><Tex src={String.raw`\pi_t=\pi_0P^{t},\qquad \pi P=\pi,\ \ \textstyle\sum_j\pi_j=1`} /><Tex src={String.raw`P=\begin{pmatrix}Q&R\\0&I\end{pmatrix},\qquad N=(I-Q)^{-1}=\sum_{t\ge 0}Q^{t},\qquad B=NR,\qquad \mathbf t=N\mathbf 1`} /><p>N<sub>ij</sub> is the expected number of visits to transient state j starting from i, B holds the absorption probabilities and t the expected number of steps before absorption.</p></>,
      `Default deal pipeline (Scenario simulator): P(closed | announced) = ${pct(pipe.B[0][0], 1)}, expected ${fx(pipe.expectedSteps[0], 2)} months to resolution.`],
    ["copula", "Gaussian copula for correlated events", null,
      <><p>Draw correlated normals and threshold them; each event keeps its own probability while the events move together:</p><Tex src={String.raw`Z\sim\mathcal N(0,R),\ \ R_{ij}=\rho\ (i\ne j);\qquad A_i=\mathbf 1\{Z_i<\Phi^{-1}(p_i)\}\ \Rightarrow\ P(A_i)=p_i`} /><Tex src={String.raw`P(A_i\cap A_j)=\Phi_2\big(\Phi^{-1}(p_i),\Phi^{-1}(p_j);\rho\big),\qquad p_i=p_j=\tfrac12:\ \ \tfrac14+\frac{\arcsin\rho}{2\pi}`} /><p>pmpe draws Z = Lε with LLᵀ = R (Cholesky) from a seeded generator, so every run is reproducible.</p></>,
      `p = (0.5, 0.5), ρ = 0.5: simulated P(both) with seed 1 and 100,000 draws ${fx(both, 4)}; exact ${fx(0.25 + Math.asin(0.5) / (2 * Math.PI), 4)}.`],
    ["round", "Rounding-aware settlement thresholds", null,
      <><p>Statistics are published rounded to d decimals. A contract that pays when the published value is above a strike s on the published grid pays exactly when the unrounded value X reaches s plus half a step:</p><Tex src={String.raw`\hat X=\operatorname{round}(X,d),\qquad \hat X>s\iff X\ge s+\tfrac12\,10^{-d}\ \Rightarrow\ P(\mathrm{YES})=1-\Phi\!\Big(\frac{s+\frac12 10^{-d}-\mu}{\sigma}\Big)`} /><p>Kalshi CPI rounds to one decimal, so “above 0.2%” needs an unrounded 0.25%. Try it with a forecast mean μ and standard deviation σ:</p>
        <div className="pe-form pe-form--tight">{rdField("mu", "Mean μ", { step: "0.01" })}{rdField("sd", "SD σ", { step: "0.01", min: "0.001" })}{rdField("s", "Strike s", { step: "0.1" })}{rdField("d", "Decimals d", { step: "1", min: "0", max: "4" })}</div>
        <p id="pe-rd-out" className="pe-check"><Badge k="computed" />{` Naive P(X > ${fx(s, d)}) = `}<b>{pct(naive, 1)}</b>{`; rounding-aware P(published > ${fx(s, d)}) = P(X ≥ ${fx(Math.floor(s / step + 1e-9) * step + step / 2, d + 1)}) = `}<b>{pct(aware, 1)}</b>{" ("}<code>PMPE.thresholdProb</code>{")."}</p></>, ""],
  ];
  const goTo = (id: string): void => { const t = document.getElementById("pe-math-" + id); if (t && t.scrollIntoView) t.scrollIntoView({ block: "start", behavior: "smooth" }); };
  return (
    <>
      <section className="pe-card">
        <Head title="The mathematics behind the engine" badges={["reference", "computed"]} extra={<a className="pe-link" href={TUTORIAL} target="_blank" rel="noopener">Full tutorial on GitHub →</a>} />
        <nav className="pe-toc">{secs.map(([id, title], i) => <button key={id} type="button" className="pe-link" data-mathgo={id} onClick={() => goTo(id)}>{`${i + 1}. ${title}`}</button>)}</nav>
        {katexAtStart ? null : <p className="pe-note">KaTeX did not load, so formulas are shown as TeX source.</p>}
      </section>
      {secs.map(([id, title, ch, body, check], i) => (
        <section className="pe-card pe-math" id={`pe-math-${id}`} key={id}>
          <h3>{`${i + 1}. ${title}`}</h3>{body}
          {check ? <p className="pe-check"><Badge k="computed" />{" "}{check}</p> : null}
          <p className="pe-note"><a href={TUTORIAL} target="_blank" rel="noopener">{`Full tutorial${ch ? ` (chapter ${ch})` : ""} →`}</a></p>
        </section>
      ))}
    </>
  );
}

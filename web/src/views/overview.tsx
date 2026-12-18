// 1. Overview: what the engine does, the five research questions with their evidence, and the studies.
import React from "react";
import { cents, fmtP, fx, get, int, isNum, pct, sc, sgn, shortHash, str, uniq, utc } from "../format";
import { BadgeKey, hyp, nm, scoreOf, sigH, useModel } from "../model";
import type { Manifest, S3Row } from "../types";
import { Badge, Head, Kpi, TabKey, useActions } from "../ui";

type Item = [BadgeKey, string, React.ReactNode];
type Question = [string, string, Item[], [TabKey, string][]];

export function Overview() {
  const m = useModel();
  const { R, RS, ES, MS, IS, SS, SY, I, V, VS, VH, MH, RH, EH, E, M, FC, RESOLVED, L } = m;
  const act = useActions();
  const rs = R.scores || [];
  const llLP = scoreOf(rs, "linear_pool").log_loss, llDAB = scoreOf(rs, "dependence_adjusted_bayes").log_loss, llNB = scoreOf(rs, "naive_bayes").log_loss;
  const rh2 = hyp(RH, 1), eh = [0, 1, 2, 3].map((i) => hyp(EH, i));
  const h1 = MH["M-H1"] || {}, h2 = MH["M-H2"] || {}, h3 = MH["M-H3"] || {};
  let maxCorr = NaN;
  (get<number[][]>(RS, "last_origin_dab.llr_corr", []) || []).forEach((row, i) => row.forEach((c, j) => { if (i !== j && isNum(c) && !(c <= maxCorr)) maxCorr = c; }));
  const avgWins = isNum(llLP) && isNum(llDAB) && llLP <= llDAB;
  const q1r = <><b>{`${avgWins ? "Simple averaging wins" : "Bayesian aggregation wins"} on recessions.`}</b>{` Linear-pool log loss ${fx(llLP)} vs ${fx(llDAB)} for dependence-adjusted Bayes (R-H2, one-sided p = ${fmtP(rh2.p_value)}) and ${fx(llNB)} for naive Bayes, with ${int(RS.oos_events)} recession quarters in ${int(RS.n_oos)} and source log-likelihood ratios correlated up to ${fx(maxCorr, 2)}.`}</>;
  const e1 = eh[0], e2 = eh[1];
  const q1e = <><b>{`${(e1.mean_diff as number) < 0 && sigH(e1) ? "Dependence-adjusted Bayes wins" : "No significant gain"} on earnings.`}</b>{` Log-loss difference against the linear pool ${sgn(e1.mean_diff, 4)} nats per forecast (E-H1, Holm p = ${fmtP(e1.p_holm)}) and against naive Bayes ${sgn(e2.mean_diff, 4)} (E-H2, Holm p = ${fmtP(e2.p_holm)}), over ${int(ES.n_test)} forecasts.`}</>;
  const s1 = SY.s1 || [];
  const bc = Object.entries(SS.s1_best_counts || {}).sort((a, b) => b[1] - a[1]);
  const q1s = bc.length
    ? <><b>{`${nm(bc[0][0])} is best in ${bc[0][1]} of ${s1.length} simulated settings`}</b>{`${bc.slice(1, 3).map(([k, v]) => `, ${nm(k)} in ${v}`).join("")} (S1: ${uniq(s1.map((r) => r.k)).join("/")} sources, correlation ${uniq(s1.map((r) => r.rho)).join("/")}, ${uniq(s1.map((r) => r.n_train)).join("/")} training cases).`}</>
    : "S1 results are not in this bundle.";
  const coefM = Array.isArray(h1.coef) ? h1.coef[h1.coef.length - 1] : NaN;
  const q2a = <><b>{`${sigH(h1) ? "The model adds information" : "The model adds nothing the price does not already contain"}.`}</b>{` In ${int(MS.test_markets)} Kalshi macro markets (${int(MS.test_releases)} releases) the model's weight next to the market's is ${fx(coefM, 3)} (t = ${fx(h1.t_model, 2)}, M-H1 Holm p = ${fmtP(h1.p_holm)}).`}</>;
  const d2 = h2.mean_diff_market_minus_model as number;
  const q2b = <><b>{`The market ${d2 < 0 ? "beats" : "trails"} the model`}</b>{`: its log loss is ${d2 < 0 ? "lower" : "higher"} by ${fx(Math.abs(d2), 3)} nats per market (M-H2, DM = ${fx(h2.dm_stat, 2)}, Holm p = ${fmtP(h2.p_holm)}).`}</>;
  const HOR = ["30d", "7d", "1d", "1h"], bal = I.balanced || [];
  let allUp = bal.length > 0, h0 = "", hN = "";
  const parts = uniq(bal.map((r) => r.domain)).map((d) => {
    const rr = bal.filter((r) => r.domain === d).sort((a, b) => HOR.indexOf(a.horizon) - HOR.indexOf(b.horizon));
    const a = rr[0], z = rr[rr.length - 1]; h0 = a.horizon; hN = z.horizon;
    if (!(z.skill > a.skill)) allUp = false;
    return `${d} ${fx(a.skill, 2)} → ${fx(z.skill, 2)}`;
  });
  const q2c = <><b>{allUp ? "Prices sharpen toward the close." : "Information flow is mixed."}</b>{` Log-loss skill over the base rate for the same markets at each horizon, ${h0} → ${hN} before close: ${parts.join(", ")}.`}</>;
  const e3 = eh[2], e4 = eh[3];
  const br = ES.beat_rate_by_year || {}, yrs = Object.keys(br).sort();
  const q3a = <><b>{`${(e3.mean_diff as number) < 0 && sigH(e3) ? "Shrinking short firm histories helps" : "Shrinkage gives no significant gain"}.`}</b>{` Empirical-Bayes firm beat rates against raw firm rates: ${sgn(e3.mean_diff, 4)} nats per forecast (E-H3, Holm p = ${fmtP(e3.p_holm)}).`}</>;
  const q3b = <><b>{`${(e4.mean_diff as number) < 0 && sigH(e4) ? "Recent base rates beat long ones" : "Rolling and expanding base rates tie"}.`}</b>{` Rolling against all-history base rate: ${sgn(e4.mean_diff, 4)} nats (E-H4, Holm p = ${fmtP(e4.p_holm)}); the beat rate drifted from ${pct(br[yrs[0]], 0)} in ${str(yrs[0])} to ${pct(br[yrs[yrs.length - 1]], 0)} in ${str(yrs[yrs.length - 1])}.`}</>;
  const s2r = SS.s2_regret || {}, ns = Object.keys(s2r).map(Number).sort((a, b) => a - b);
  const lo = s2r[String(ns[0])] || {}, hi = s2r[String(ns[ns.length - 1])] || {};
  const q3c = <><b>Base rates matter most for short histories.</b>{` Regret with ${ns[0]} observations per unit: raw ${fx(lo.raw)}, pooled ${fx(lo.pooled)}, empirical Bayes ${fx(lo.empirical_bayes)}; with ${ns[ns.length - 1]}: ${fx(hi.raw)}, ${fx(hi.pooled)}, ${fx(hi.empirical_bayes)}.`}</>;
  const ranked = rs.filter((r) => isNum(r.log_loss)).sort((a, b) => (a.log_loss as number) - (b.log_loss as number));
  const nbRank = ranked.findIndex((r) => r.forecast === "naive_bayes") + 1;
  const q4a = <><b>{`${nbRank === ranked.length ? "Naive Bayes is the worst forecast" : `Naive Bayes ranks ${nbRank} of ${ranked.length}`} on recessions`}</b>{` (log loss ${fx(llNB)}; best: ${nm(ranked.length ? ranked[0].forecast : "")}, ${fx(ranked.length ? ranked[0].log_loss : NaN)}). Treating correlated sources as independent counts their shared signal more than once.`}</>;
  const q4b = `Dependence-adjusted weights count the four recession sources as ${fx(get(RS, "last_origin_dab.effective_sources", NaN), 2)} independent ones at the last origin, and the four earnings sources as ${fx(get(ES, "aggregator_last_year.effective_sources", NaN), 2)}.`;
  const byRho = SS.s1_mean_regret_by_rho || {}, rhos = Object.keys(byRho).sort((a, b) => +a - +b);
  const dabMax = Math.max(...rhos.map((r) => byRho[r].dependence_adjusted_bayes));
  const q4c = <><b>Naive-Bayes regret grows with correlation:</b>{` ${rhos.map((r) => `${fx(byRho[r].naive_bayes)} at ρ = ${fx(+r, 1)}`).join(", ")}; dependence-adjusted Bayes stays at or below ${fx(dabMax)}.`}</>;
  const bs = h3.bootstrap || {};
  const q5a = <><b>{(h3.mean as number) < 0 ? "No." : "Not significantly."}</b>{` The pre-registered rule (trade when model EV after taker fees exceeds 2¢) earned ${sc(h3.mean)} per contract on ${int(h3.n)} trades (95% bootstrap CI ${sc(bs.lo)} to ${sc(bs.hi)}; M-H3 one-sided p = ${fmtP(h3.p_one_sided)}), against an apparent EV of ${sc(h3.mean_apparent_ev)}.`}</>;
  const ts = MS.trading_sensitivity || {}, th = Object.keys(ts).sort((a, b) => +a - +b);
  const q5b = <><b>{th.every((k) => ts[k].mean < 0) ? "Every threshold loses:" : "Thresholds differ:"}</b>{` ${th.map((k) => `${cents(+k, 0)} rule ${sc(ts[k].mean)} per contract (${int(ts[k].n)} trades)`).join(", ")}.`}</>;
  const s3 = SS.s3 || [], sg = uniq(s3.map((r) => r.sigma_model)).sort((a, b) => a - b);
  const g = (s: number, mm: string): Partial<S3Row> => s3.find((r) => r.sigma_model === s && r.model === mm) || {};
  const sLo = sg[0], sHi = sg[sg.length - 1];
  const q5c = <><b>Apparent edges shrink with model noise.</b>{` At model noise σ = ${sHi} the raw model shows ${sc(g(sHi, "raw").apparent_ev)} apparent EV but realizes ${sc(g(sHi, "raw").realised_ev)}; shrinking toward the market cuts the apparent EV to ${sc(g(sHi, "shrunk").apparent_ev)}. At σ = ${sLo} most of it survives (${sc(g(sLo, "raw").apparent_ev)} → ${sc(g(sLo, "raw").realised_ev)}).`}</>;
  const vAll = (V.by_family || []).find((f) => f.family === "all") || ({} as Partial<NonNullable<typeof V.by_family>[number]>), vh1 = VH["V-H1"] || {};
  const q2v = <><b>A second venue prices the same propositions alike.</b>{` On ${int(VS.pairs)} matched CPI, unemployment, FOMC and payroll propositions, Kalshi and Polymarket mids correlate ${fx(vAll.corr, 3)} (mean gap ${fx((vAll.mean_abs_gap as number) * 100, 1)} points); log loss ${fx(vAll.ll_kalshi)} vs ${fx(vAll.ll_polymarket)} (V-H1 p = ${fmtP(vh1.p_two_sided)}).`}</>;
  const QS: Question[] = [
    ["Q1", "When does Bayesian aggregation beat simple averaging?", [["historical", "R", q1r], ["historical", "E", q1e], ["synthetic", "S1", q1s]], [["experiments", "Experiments"], ["explorer", "Event explorer"]]],
    ["Q2", "How much information do market prices contain?", ([["historical", "M", q2a], ["historical", "M", q2b]] as Item[]).concat(VS.pairs ? [["historical", "V", q2v]] : [], [["descriptive", "I", q2c]]), [["market", "Market vs model"], ["experiments", "Experiments"]]],
    ["Q3", "When do base rates help?", [["historical", "E", q3a], ["historical", "E", q3b], ["synthetic", "S2", q3c]], [["bayes", "Bayesian updating"], ["calibration", "Calibration"]]],
    ["Q4", "How should correlated sources be combined?", [["historical", "R", q4a], ["historical", "R, E", q4b], ["synthetic", "S1", q4c]], [["evidence", "Evidence tree"], ["explorer", "Event explorer"]]],
    ["Q5", "Is there positive expected value after costs?", [["historical", "M", q5a], ["historical", "M", q5b], ["synthetic", "S3", q5c]], [["market", "Market vs model"], ["dashboard", "Probability dashboard"]]],
  ];
  const sumI = Object.values(IS.domains || {}).reduce((s, d) => s + (d.markets || 0), 0), nDom = Object.keys(IS.domains || {}).length;
  type Study = [string, BadgeKey, string, string | undefined, string, string, Manifest | null | undefined];
  const studies: Study[] = [
    ["R", "historical", "Recession", RS.question, `${int(RS.n_oos)} quarters, ${int(RS.oos_events)} in recession`, (RS.oos_window || []).join(" to "), R.manifest],
    ["E", "historical", "Earnings beats", ES.question, `${int(ES.n_test)} forecasts, ${int(ES.test_quarters)} quarters`, (ES.test_window || []).join(" to "), E.manifest],
    ["M", "historical", "Macro markets", MS.question, `${int(MS.test_markets)} markets, ${int(MS.test_releases)} releases`, MS.test_window_start ? "from " + MS.test_window_start : "–", M.manifest],
    ...(VS.pairs ? [["V", "historical", "Kalshi vs Polymarket", VS.question, `${int(VS.pairs)} pairs, ${int(VS.releases)} release dates`, `${VS.period_first} to ${VS.period_last}`, V.manifest || null] as Study] : []),
    ["I", "descriptive", "Information in prices", "Log-loss skill of Kalshi prices over a base rate, by domain and time to close", `${int(sumI)} markets, ${nDom} domains`, "later half of each domain", I.manifest || null],
    ["S1", "synthetic", "Correlated sources", "Aggregator regret as source correlation, count and training size vary", `${s1.length} settings`, "simulation", SY.manifest || null],
    ["S2", "synthetic", "Short histories", "Raw, pooled and empirical-Bayes base rates", `${(SY.s2 || []).length} settings`, "simulation", SY.manifest || null],
    ["S3", "synthetic", "Apparent vs realized edge", "How much apparent EV survives model noise, raw and shrunk", `${(SY.s3 || []).length} settings`, "simulation", SY.manifest || null],
    ["Ledger", "live", "Forecast ledger", "Kalshi macro forecasts recorded before the outcome", `${FC.length} forecasts, ${RESOLVED.size} resolved`, FC.length ? "since " + utc(FC[0].ts).slice(0, 10) : "–", null],
  ];
  return (
    <>
      <section className="pe-card">
        <Head title="What this engine does" badges={["reference"]} />
        <p className="pe-lede">The engine estimates the probability of well-defined events by combining several sources with Bayes' rule, adjusting for sources that share information. It then compares those probabilities with prediction-market prices after spreads and fees, and keeps score of its own calibration in a tamper-evident, hash-chained forecast ledger. Four pre-registered studies on real data and three simulations test when each step works. Every number here comes from those studies' results or is computed live in your browser with <code>pmpe.js</code>.</p>
        <div className="pe-kpis">
          <Kpi label="Recession quarters" value={int(RS.n_oos)} sub={`${int(RS.oos_events)} in recession · study R`} />
          <Kpi label="Earnings forecasts" value={int(ES.n_test)} sub={`${int(ES.test_quarters)} quarters · study E`} />
          <Kpi label="Macro markets" value={int(MS.test_markets)} sub={`${int(MS.test_releases)} releases · study M`} />
          <Kpi label="Markets profiled" value={int(sumI)} sub={`${nDom} domains · study I`} />
          <Kpi label="Simulated settings" value={int(s1.length + (SY.s2 || []).length + (SY.s3 || []).length)} sub="S1, S2, S3" />
          <Kpi label="Live forecasts" value={int(FC.length)} sub={`${RESOLVED.size} resolved · ledger`} />
        </div>
      </section>
      <section className="pe-card">
        <Head title="Five research questions" badges={["historical", "descriptive", "synthetic"]} />
        <div className="pe-qs">{QS.map(([n, q, items, go]) => (
          <article className="pe-q" key={n}><div className="pe-q__n">{n}</div><div className="pe-q__body"><h4>{q}</h4>
            <ul className="pe-evid">{items.map(([k, sid, t], i) => <li key={i}><span className="pe-evid__tag"><Badge k={k} /><code>{sid}</code></span><span>{t}</span></li>)}</ul>
            <p className="pe-q__go">{go.map(([t, l]) => <button key={t} type="button" className="pe-link" data-goto={t} onClick={() => act.go(t)}>{`${l} →`}</button>)}</p>
          </div></article>
        ))}</div>
      </section>
      <section className="pe-card">
        <Head title="Studies" badges={["historical", "descriptive", "synthetic", "live"]} />
        <div className="pe-table-wrap"><table className="pe-table"><thead><tr><th className="txt">Study</th><th className="txt">Type</th><th className="txt">Question</th><th className="txt">Sample</th><th className="txt">Window</th><th className="txt">Experiment id</th><th className="txt">Created</th></tr></thead>
          <tbody>{studies.map(([id, kind, title, q, sample, win, man]) => (
            <tr key={id}>
              <td className="txt"><b>{id}</b>{` ${title}`}</td>
              <td className="txt"><Badge k={kind} /></td>
              <td className="txt wrap">{q || ""}</td>
              <td className="txt wrap-s">{sample}</td>
              <td className="txt wrap-s">{win}</td>
              <td className="txt mono">{man ? man.experiment_id : id === "Ledger" ? "head " + shortHash(get(L, "verify.head", "")) : <span className="pe-muted">not in bundle</span>}</td>
              <td className="txt wrap-s">{man ? utc(man.created_utc) : id === "Ledger" && FC.length ? utc(FC[FC.length - 1].ts) : "–"}</td>
            </tr>
          ))}</tbody></table></div>
        <p className="pe-note">{`Pre-registration: ${get(R, "manifest.preregistration", "docs/PREREGISTRATION.md")}. Each manifest records the code hash, git commit and SHA-256 of every input file.`}</p>
      </section>
    </>
  );
}

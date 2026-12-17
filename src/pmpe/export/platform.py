"""Machine-readable metadata so the wider research platform can discover this project without running it.

Writes
    project.json                      project metadata: entry points, APIs, outputs and their schemas, data sources
    rts.yaml                          manifest read by the RTS quant terminal (see its sdk/rts_sdk.py)
    results/rts_experiments.json      one entry per pre-registered hypothesis and per descriptive/synthetic study
    results/<study>/qros-run.json     quant-research-os run manifests (schema qros.run-manifest/1, scalar metrics)

Run:  pmpe export platform
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .. import MODEL_VERSION, __version__

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results"
REPO_URL = "https://github.com/RasmusCodes/prediction-market-probability-engine"
PAGE_URL = "https://rasmuscodes.github.io/projects/probability-engine/"


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _v(h: dict, alpha: float = 0.05) -> str:
    p = h.get("p_holm", h.get("p_value"))
    return "supported" if p is not None and p < alpha else "not supported"


def experiments() -> list[dict]:
    out = []
    r = _load(RES / "recession" / "summary.json")
    if r:
        for i, h in enumerate(r["hypotheses"], 1):
            out.append({"name": f"R-H{i} {h['a']} vs {h['b']} (recession next quarter)", "hypothesis": f"R-H{i}",
                        "metrics": {"logloss_diff": h["mean_diff"], "dm_stat": h["dm_stat"], "p_value": h["p_value"],
                                    "p_holm": h["p_holm"]},
                        "oos": True, "costs": "n/a", "result_kind": "historical_forecast_test",
                        "period": "-".join(r["oos_window"]), "verdict": _v(h), "dataset": "public: NBER, SPF, NY Fed, FRED"})
    e = _load(RES / "earnings" / "summary.json")
    if e:
        for i, h in enumerate(e["hypotheses"], 1):
            out.append({"name": f"E-H{i} {h['a']} vs {h['b']} (EPS beat)", "hypothesis": f"E-H{i}",
                        "metrics": {"logloss_diff": h["mean_diff"], "dm_stat": h["dm_stat"], "p_value": h["p_value"],
                                    "p_holm": h["p_holm"]},
                        "oos": True, "costs": "n/a", "result_kind": "historical_forecast_test",
                        "period": "-".join(e["test_window"]), "verdict": _v(h), "dataset": "licensed: I/B/E/S via WRDS"})
    m = _load(RES / "macro_markets" / "summary.json")
    if m:
        for h in m["hypotheses"]:
            met = {k: h[k] for k in ("coef", "t_model", "p_one_sided", "mean_diff_market_minus_model", "dm_stat",
                                     "p_two_sided", "mean", "se", "t", "mean_apparent_ev", "edge_realisation", "p_holm")
                   if k in h and isinstance(h[k], (int, float))}
            out.append({"name": f"{h['id']} {h['claim']}", "hypothesis": h["id"], "metrics": met, "oos": True,
                        "costs": "Kalshi taker fees, quoted spread" if h["id"] == "M-H3" else "n/a",
                        "result_kind": "historical_backtest" if h["id"] == "M-H3" else "historical_forecast_test",
                        "period": f"{m['test_window_start']} onward", "verdict": _v(h), "dataset": "Kalshi public API"})
    v = _load(RES / "venues" / "summary.json")
    if v:
        for h in v["hypotheses"]:
            met = {k: h[k] for k in ("mean_diff_kalshi_minus_polymarket", "dm_stat", "p_two_sided", "t_polymarket",
                                     "t_kalshi", "p_one_sided", "p_holm") if k in h and isinstance(h[k], (int, float))}
            out.append({"name": f"{h['id']} {h['claim']}", "hypothesis": h["id"], "metrics": met, "oos": True,
                        "costs": "n/a", "result_kind": "historical_forecast_test",
                        "period": f"{v['period_first']} to {v['period_last']}", "verdict": _v(h),
                        "dataset": "Kalshi public API; Polymarket Gamma API and data-api"})
    i = _load(RES / "market_info" / "summary.json")
    if i:
        out.append({"name": "I information in Kalshi prices by domain and horizon", "hypothesis": None,
                    "metrics": {f"skill_{d}_{h}": v for d, row in (i.get("balanced_skill") or {}).items()
                                for h, v in row.items() if v is not None},
                    "oos": True, "costs": "n/a", "result_kind": "descriptive", "verdict": "descriptive",
                    "dataset": "Kalshi public API"})
    s = _load(RES / "synthetic" / "summary.json")
    if s:
        met = {f"regret_{agg}_rho{rho}": v for rho, row in s["s1_mean_regret_by_rho"].items() for agg, v in row.items()}
        out.append({"name": "S1-S3 synthetic aggregation, shrinkage and edge-realisation studies", "hypothesis": None,
                    "metrics": met, "oos": True, "costs": "Kalshi taker fees (S3)", "result_kind": "synthetic",
                    "verdict": "dependence adjustment matters once sources correlate", "dataset": "simulated"})
    return out


def write_rts(stamp: str) -> None:
    lines = ["# RTS quant terminal manifest (see quant-terminal sdk/rts_sdk.py).",
             'name: "Prediction-market probability engine"', 'category: "quant_trading"',
             'summary: "Bayesian evidence aggregation without double counting, calibration tracking and '
             'model-versus-market comparison after fees; pre-registered studies on recessions, I/B/E/S earnings '
             'beats and Kalshi macro markets, a Kalshi-versus-Polymarket comparison on the same propositions, plus a '
             'hash-chained live forecast ledger."',
             'data_sources: ["Kalshi public API", "Polymarket public API (Gamma, data-api)", "NBER", "Philadelphia Fed SPF", '
             '"NY Fed yield curve", "FRED", "BLS", "Cleveland Fed nowcasts", "Atlanta Fed GDPNow", "I/B/E/S (WRDS, local)"]',
             'outputs: ["results/rts_experiments.json", "results/*/summary.json", "results/*/qros-run.json", '
             '"ledger/forecasts.jsonl", "web/data/terminal_data.json"]']
    (REPO / "rts.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = [dict(x, logged=stamp) for x in experiments()]
    (RES / "rts_experiments.json").write_text(json.dumps(items, indent=1), encoding="utf-8")


QROS = {"recession": ("R", "pmpe.research.recession", "recession-aggregation"),
        "earnings": ("E", "pmpe.research.earnings", "earnings-aggregation"),
        "macro_markets": ("M", "pmpe.research.macro_markets", "kalshi-macro"),
        "venues": ("V", "pmpe.research.venues", "kalshi-polymarket-venues"),
        "market_info": ("I", "pmpe.research.market_info", "kalshi-information"),
        "synthetic": ("S", "pmpe.research.synthetic", "synthetic-aggregation")}


def write_qros() -> list[str]:
    written = []
    for folder, (sid, module, family) in QROS.items():
        man = _load(RES / folder / "manifest.json")
        if not man:
            continue
        metrics = {}
        for e in experiments():
            if (e.get("hypothesis") or "").startswith(sid + "-") or (sid in ("I", "S") and e["name"].startswith(sid)):
                for k, v in e["metrics"].items():
                    if isinstance(v, (int, float)):
                        metrics[f"{e.get('hypothesis') or sid}.{k}"] = float(v)
        data = [{"role": "input", "dataset": k, "sha256": v, "licensed": k.startswith("ibes")}
                for k, v in (man.get("data_inputs") or {}).items() if isinstance(v, str) and len(v) == 64]
        q = {"schema": "qros.run-manifest/1", "project": "prediction-market-probability-engine",
             "experiment": {"name": f"study {sid}: {folder.replace('_', ' ')}", "family": family,
                            "model_version": MODEL_VERSION,
                            "notes": f"pre-registered in "
                                     f"{man.get('preregistration') if sid == 'V' else 'docs/PREREGISTRATION.md (commit aa789fc)'}"
                                     f"; manifest {man['experiment_id']}",
                            "tags": ["probability", "aggregation", "calibration", "prediction-markets"]},
             "code": {"repo": REPO_URL, "language": "python", "commit": man["code"].get("git_commit"),
                      "dirty": bool(man["code"].get("git_dirty_src")), "source_sha256": man["code"]["source_sha256"],
                      "command": ["python", "-m", module], "cwd": "."},
             "params": man.get("params", {}), "seed": None, "data": data,
             "results": {"metrics": metrics, "meta": {"summary": f"results/{folder}/summary.json"}},
             "started_at": man["created_utc"]}
        (RES / folder / "qros-run.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
        written.append(f"results/{folder}/qros-run.json")
    return written


def write_project(stamp: str, qros_files: list[str]) -> None:
    proj = {
        "schema": "pmpe.project/1", "id": "prediction-market-probability-engine", "name": "Prediction-market probability engine",
        "version": __version__, "model_version": MODEL_VERSION, "updated_utc": stamp, "license": "MIT",
        "repository": REPO_URL, "homepage": PAGE_URL, "language": ["Python", "JavaScript"],
        "description": "Estimates event probabilities from multiple sources (Bayes, dependence-adjusted aggregation), "
                       "compares them with prediction-market prices after spreads and fees, sizes positions under "
                       "explicit risk limits, and tracks calibration in a tamper-evident forecast ledger.",
        "trading": "opt-in and capped: the studies, the HTTP API and the public ledger never trade; pmpe.execution "
                   "places capped limit orders on Kalshi behind a deterministic risk guard, with dry-run and the demo "
                   "exchange as defaults (live needs KALSHI_ENV=live plus --live-confirm; see docs/EXECUTION.md)",
        "entry_points": {
            "cli": ["pmpe collect kalshi|macro|polymarket", "pmpe study recession|earnings|macro|info|synthetic [--validate]",
                    "pmpe study venues [--dry-run|--ledger]",
                    "pmpe live forecast|resolve|verify|anchor|summary", "pmpe export web|platform", "pmpe serve",
                    "pmpe ingest-evidence <dir>", "pmpe daemon [--mode dry-run|semi|auto] [--live-confirm]",
                    "pmpe reconcile [--paper]", "python -m pmpe.news fetch|combine"],
            "python": ["pmpe.core.*", "pmpe.markets.*", "pmpe.ledger.Ledger", "pmpe.research.*", "pmpe.evidence.*",
                       "pmpe.execution.*", "pmpe.news"],
            "http": {"default_port": 8823, "docs": "docs/API.md",
                     "endpoints": ["GET /health", "GET /studies", "GET /studies/{study}", "GET /ledger",
                                   "GET /ledger/verify", "POST /aggregate", "POST /evidence", "POST /bayes/beta",
                                   "GET /threshold", "POST /compare", "POST /news/combine"]},
            "browser": "web/index.html (pmpe.js engine + terminal.js)"},
        "outputs": [
            {"path": "results/<study>/summary.json", "schema": "free-form study summary; keys documented in docs/SCHEMAS.md"},
            {"path": "results/<study>/manifest.json", "schema": "schemas/experiment-manifest.schema.json"},
            {"path": "results/<study>/scores.csv", "schema": "docs/SCHEMAS.md#scores"},
            {"path": "results/<study>/qros-run.json", "schema": "qros.run-manifest/1"},
            {"path": "results/rts_experiments.json", "schema": "RTS quant terminal experiment log"},
            {"path": "ledger/forecasts.jsonl", "schema": "schemas/ledger-record.schema.json"},
            {"path": "web/data/terminal_data.json", "schema": "docs/SCHEMAS.md#terminal-data"},
            {"path": "results/news/example.json", "schema": "docs/SCHEMAS.md#news-items"}],
        "studies": [{"id": "R", "kind": "historical one-time test", "folder": "results/recession"},
                    {"id": "E", "kind": "historical one-time test", "folder": "results/earnings"},
                    {"id": "M", "kind": "historical one-time test", "folder": "results/macro_markets"},
                    {"id": "V", "kind": "historical one-time test (re-run once after an invalid first run)",
                     "folder": "results/venues"},
                    {"id": "I", "kind": "descriptive", "folder": "results/market_info"},
                    {"id": "S", "kind": "synthetic", "folder": "results/synthetic"},
                    {"id": "ledger", "kind": "live", "path": "ledger/forecasts.jsonl"}],
        "qros_manifests": qros_files,
        "data_sources": [
            {"name": "Kalshi public market data", "url": "https://api.elections.kalshi.com/trade-api/v2",
             "redistributed": "aggregates only, plus the single quotes stored with ledger forecasts"},
            {"name": "Polymarket public market data (Gamma API, data-api price history, CLOB book for checks)",
             "url": "https://gamma-api.polymarket.com",
             "redistributed": "aggregates only, plus one price per matched ledger forecast "
                                             "(results/venues/ledger_polymarket.csv, terminal bundle)"},
            {"name": "I/B/E/S (WRDS)", "redistributed": "aggregates only (licensed)"},
            {"name": "NBER business cycle dates", "url": "https://data.nber.org/data/cycles/business_cycle_dates.json",
             "redistributed": "derived quarterly panel"},
            {"name": "Philadelphia Fed SPF anxious index", "redistributed": "derived quarterly panel"},
            {"name": "NY Fed yield-curve file", "redistributed": "derived quarterly panel"},
            {"name": "FRED (SAHMREALTIME, ICNSA)", "redistributed": "derived quarterly panel"},
            {"name": "Cleveland Fed inflation nowcasts", "redistributed": "no"},
            {"name": "Atlanta Fed GDPNow", "redistributed": "no"},
            {"name": "BLS public API", "redistributed": "no"},
            {"name": "GDELT DOC 2.0 API (news article list)", "url": "https://api.gdeltproject.org/api/v2/doc/doc",
             "redistributed": "titles, links, publishers and times for one example (results/news/example.json)"}],
        "preregistration": {"file": "docs/PREREGISTRATION.md", "commit": "aa789fc", "pushed_utc": "2026-11-28T04:22:52Z",
                            "addenda": [{"id": "V", "commit": "ba75f16", "corrections": ["bca19f7", "567d705"]}]},
        "tags": ["bayesian", "forecast-aggregation", "calibration", "prediction-markets", "kalshi", "polymarket", "kelly",
                 "proper-scoring-rules", "bayesian-networks", "markov-chains", "monte-carlo"],
    }
    (REPO / "project.json").write_text(json.dumps(proj, indent=1), encoding="utf-8")


def main():
    stamp = _now()
    write_rts(stamp)
    q = write_qros()
    write_project(stamp, q)
    print(f"wrote project.json, rts.yaml, results/rts_experiments.json and {len(q)} qros manifests")


if __name__ == "__main__":
    main()

"""Export the browser terminal's data: web/data/terminal_data.js (window.PMPE_DATA) and the same as JSON files.

Only public data and aggregated results are exported: the recession panel (public sources), aggregate tables of
the I/B/E/S, Kalshi and Kalshi-vs-Polymarket studies, the simulation summaries, and the live ledger (forecasts with
the single quote each was compared with, plus Polymarket's price for the same proposition at the same time where
one matches). No vendor rows and no venue price histories.

Run:  pmpe export web   (or python -m pmpe.export.web)
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from pmpe import MODEL_VERSION
from pmpe.ledger import Ledger

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results"
OUT = REPO / "web" / "data"


def csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def js(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def deal_network() -> dict:
    from pmpe.core.bayesnet import BayesianNetwork
    bn = BayesianNetwork()
    bn.add_node("hostile_regulator", ["no", "yes"], cpt=[0.7, 0.3])
    bn.add_node("second_request", ["no", "yes"], ["hostile_regulator"], [[0.8, 0.2], [0.25, 0.75]])
    bn.add_node("financing_ok", ["no", "yes"], cpt=[0.05, 0.95])
    bn.add_node("closes", ["no", "yes"], ["hostile_regulator", "financing_ok"],
                [[[0.9, 0.1], [0.05, 0.95]], [[0.97, 0.03], [0.55, 0.45]]])
    bn.add_node("spread_wide", ["no", "yes"], ["second_request"], [[0.7, 0.3], [0.2, 0.8]])
    out, steps, pe = bn.query_ve("closes", {"second_request": "yes"}, trace=True)
    return {"network": bn.to_dict(), "example_trace": {"query": "closes", "evidence": {"second_request": "yes"},
                                                      "steps": steps, "p_evidence": pe, "result": out.values.tolist()},
            "label": "Illustrative merger-approval network (parameters chosen for teaching, not estimated)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    led = Ledger(REPO / "ledger" / "forecasts.jsonl")
    data = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": MODEL_VERSION,
        "recession": {"forecasts": csv(RES / "recession" / "forecasts.csv"), "scores": csv(RES / "recession" / "scores.csv"),
                      "tests": csv(RES / "recession" / "tests.csv"), "summary": js(RES / "recession" / "summary.json"),
                      "manifest": js(RES / "recession" / "manifest.json")},
        "earnings": {"scores": csv(RES / "earnings" / "scores.csv"), "tests": csv(RES / "earnings" / "tests.csv"),
                     "reliability": csv(RES / "earnings" / "reliability.csv"),
                     "by_quarter": csv(RES / "earnings" / "by_quarter.csv"), "summary": js(RES / "earnings" / "summary.json"),
                     "manifest": js(RES / "earnings" / "manifest.json")},
        "macro": {"scores": csv(RES / "macro_markets" / "scores.csv"), "by_family": csv(RES / "macro_markets" / "by_family.csv"),
                  "reliability": csv(RES / "macro_markets" / "reliability.csv"),
                  "summary": js(RES / "macro_markets" / "summary.json"), "manifest": js(RES / "macro_markets" / "manifest.json")},
        "info": {"table": csv(RES / "market_info" / "info_flow.csv"),
                 "balanced": csv(RES / "market_info" / "info_flow_balanced.csv"),
                 "summary": js(RES / "market_info" / "summary.json"),
                 "manifest": js(RES / "market_info" / "manifest.json")},
        "synthetic": {"s1": csv(RES / "synthetic" / "s1_regret_by_cell.csv"), "s2": csv(RES / "synthetic" / "s2_regret.csv"),
                      "s3": csv(RES / "synthetic" / "s3_edge_realisation.csv"), "summary": js(RES / "synthetic" / "summary.json"),
                      "manifest": js(RES / "synthetic" / "manifest.json")},
        "ledger": {"records": led.records(), "verify": led.verify(), "summary": led.summary()},
        "venues": {"scores": csv(RES / "venues" / "scores.csv"), "by_family": csv(RES / "venues" / "by_family.csv"),
                   "summary": js(RES / "venues" / "summary.json"), "manifest": js(RES / "venues" / "manifest.json"),
                   "ledger": csv(RES / "venues" / "ledger_polymarket.csv")},
        "news": js(RES / "news" / "example.json"),
        "bayesnet": deal_network(),
    }
    text = json.dumps(data, allow_nan=False, default=str)
    (OUT / "terminal_data.json").write_text(text, encoding="utf-8")
    (OUT / "terminal_data.js").write_text("window.PMPE_DATA = " + text + ";\n", encoding="utf-8")
    print(f"web/data/terminal_data.js {len(text) / 1024:.0f} KB")


if __name__ == "__main__":
    main()

import json
import re
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from pmpe.api.app import app  # noqa: E402
from pmpe.cli import main as cli_main  # noqa: E402
from pmpe.core import aggregation as ag  # noqa: E402
from pmpe.core.special import expit, logit  # noqa: E402

client = TestClient(app)


def test_health_and_studies():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    studies = client.get("/studies").json()
    assert {s["study"] for s in studies} == {"R", "E", "M", "V", "I", "S"}
    v = client.get("/studies/v").json()
    assert v["summary"]["study"] == "V" and v["manifest"]["experiment_id"].startswith("V-")


def test_aggregate_matches_the_library():
    P = [0.62, 0.71, 0.55]
    r = client.post("/aggregate", json={"probabilities": P, "prior": 0.4, "method": "naive_bayes"}).json()
    assert r["probability"] == pytest.approx(float(ag.naive_bayes_pool(np.array([P]), 0.4)[0]))
    r = client.post("/aggregate", json={"probabilities": P, "prior": 0.4, "method": "dependence_adjusted",
                                        "rho": 0.5}).json()
    lp = logit(0.4)
    expected = expit(lp + sum(logit(p) - lp for p in P) / (1 + 2 * 0.5))
    assert r["probability"] == pytest.approx(expected)
    assert r["effective_sources"] == pytest.approx(3 / 2)
    assert client.post("/aggregate", json={"probabilities": P, "method": "nope"}).status_code == 422


def test_evidence_beta_threshold_compare():
    r = client.post("/evidence", json={"prior": 0.15, "items": [{"llr": 0.9, "group": "rates", "rho": 0.6},
                                                                {"llr": 0.5, "group": "rates", "rho": 0.6}]}).json()
    assert r["posterior_naive"] > r["posterior_adjusted"] > 0.15
    b = client.post("/bayes/beta", json={"a": 2, "b": 5, "successes": 7, "trials": 20}).json()
    assert b["mean"] == pytest.approx(9 / 27)
    t = client.get("/threshold", params={"mu": 0.24, "sd": 0.1, "strike": 0.2, "decimals": 1}).json()
    assert t["payout_if_unrounded_at_least"] == pytest.approx(0.25)
    c = client.post("/compare", json={"q": 0.55, "bid": 0.40, "ask": 0.44, "bid_size": 500, "ask_size": 500}).json()
    from pmpe.markets.contracts import KalshiFee
    fee_per_contract = KalshiFee().taker(0.44, 100) / 100   # 1.73c: fee priced per contract at 100-lot granularity
    assert c["best_side"] == "yes" and c["ev_buy_yes"] == pytest.approx(0.55 - 0.44 - fee_per_contract)
    assert client.post("/compare", json={"q": 0.5, "bid": 0.5, "ask": 0.4}).status_code == 422


def test_ledger_endpoint_verifies():
    if not (REPO / "ledger" / "forecasts.jsonl").exists():
        pytest.skip("no ledger")
    v = client.get("/ledger/verify").json()
    assert v["ok"] is True


def test_cli_help_runs(capsys):
    assert cli_main([]) == 0
    assert "pmpe collect kalshi" in capsys.readouterr().out


def test_platform_metadata_is_consistent():
    proj = REPO / "project.json"
    if not proj.exists():
        pytest.skip("run `pmpe export platform` first")
    p = json.loads(proj.read_text(encoding="utf-8"))
    assert p["schema"] == "pmpe.project/1"
    # orders exist only in the opt-in execution layer, and the claim names its safe defaults
    assert p["trading"].startswith("opt-in") and "dry-run" in p["trading"] and "--live-confirm" in p["trading"]
    # the advertised `pmpe` command groups are exactly the ones the CLI documents, so neither can drift from the other
    # (module entry points such as `python -m pmpe.news` are listed as well and are not command groups). The indent is
    # optional because Python 3.13+ strips the common indentation of docstrings when compiling.
    from pmpe import cli
    documented = set(re.findall(r"^[ \t]*pmpe ([a-z-]+)", cli.__doc__, re.M))
    assert {c.split()[1] for c in p["entry_points"]["cli"] if c.startswith("pmpe ")} == documented
    assert {"ingest-evidence", "daemon", "reconcile"} <= documented
    for f in p["qros_manifests"]:
        q = json.loads((REPO / f).read_text(encoding="utf-8"))
        assert q["schema"] == "qros.run-manifest/1"
        assert q["experiment"]["name"] and q["results"]["metrics"]
        assert all(isinstance(v, float) for v in q["results"]["metrics"].values())
        assert all(len(d["sha256"]) == 64 for d in q.get("data", []))
    exps = json.loads((REPO / "results" / "rts_experiments.json").read_text(encoding="utf-8"))
    ids = {e.get("hypothesis") for e in exps}
    assert {"R-H1", "R-H2", "E-H1", "E-H4", "M-H1", "M-H3"} <= ids

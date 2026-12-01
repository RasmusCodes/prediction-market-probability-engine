"""The live ledger in the repository must always verify: any edit to a past record breaks this test."""
from pathlib import Path

import pytest

from pmpe.ledger import Ledger

LEDGER = Path(__file__).resolve().parents[1] / "ledger" / "forecasts.jsonl"


@pytest.mark.skipif(not LEDGER.exists(), reason="no live ledger yet")
def test_committed_ledger_hash_chain_verifies():
    v = Ledger(LEDGER).verify()
    assert v["ok"], v["problems"][:3]
    recs = Ledger(LEDGER).records()
    forecasts = [r for r in recs if r["type"] == "forecast"]
    assert forecasts, "ledger has no forecasts"
    # every forecast was recorded before its market closed
    assert all(r["ts"] < r["close_time"].replace("+00:00", "Z") or r["ts"] < r["close_time"] for r in forecasts)

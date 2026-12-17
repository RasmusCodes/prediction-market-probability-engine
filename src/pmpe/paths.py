"""Where the evidence and execution layers keep their files.

Everything lives under one home directory: the repository root by default, or ``PMPE_HOME`` when that variable is
set (a deployment directory, or a temporary directory in tests). Runtime state sits under ``data/``, which Git
ignores, so briefs, orders and fills never reach the public repository.

    data/evidence_inbox/              briefs waiting to be ingested (*.json); processed/ and rejected/ below it
    data/evidence/forecasts.jsonl     hash-chained ledger of evidence forecasts (NOT ledger/forecasts.jsonl)
    data/execution/execution.sqlite   orders, fills, settlements, positions, risk decisions
    data/execution/http_audit.jsonl   every Kalshi request and answer, without authentication headers
    config/risk_limits.yaml           risk limits (committed, safe defaults)
    STOP_TRADING                      kill switch: while this file exists no new order is placed
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["REPO", "PUBLIC_LEDGER", "Paths", "paths"]

REPO = Path(__file__).resolve().parents[2]
PUBLIC_LEDGER = REPO / "ledger" / "forecasts.jsonl"


@dataclass(frozen=True)
class Paths:
    home: Path

    @property
    def inbox(self) -> Path:
        return self.home / "data" / "evidence_inbox"

    @property
    def evidence_ledger(self) -> Path:
        return self.home / "data" / "evidence" / "forecasts.jsonl"

    @property
    def execution_db(self) -> Path:
        return self.home / "data" / "execution" / "execution.sqlite"

    @property
    def http_audit(self) -> Path:
        return self.home / "data" / "execution" / "http_audit.jsonl"

    @property
    def risk_config(self) -> Path:
        return self.home / "config" / "risk_limits.yaml"

    @property
    def kill_switch(self) -> Path:
        return self.home / "STOP_TRADING"


def paths(home: str | Path | None = None) -> Paths:
    h = Path(home) if home else Path(os.environ.get("PMPE_HOME") or REPO)
    return Paths(h.resolve())

"""Append-only, hash-chained forecast ledger.

Why: a forecaster's track record is only worth something if old forecasts cannot be quietly edited after the
outcome is known. Each record stores the SHA-256 hash of the previous record, and its own hash covers its content
plus that link:

    hash_n = SHA256( canonical_json(record_n without "hash") ),   record_n["prev_hash"] = hash_{n-1}.

Changing any byte of an old record changes its hash, which no longer matches the ``prev_hash`` stored in the next
record, so ``verify()`` pinpoints the first altered record. Deleting or reordering records breaks the chain the
same way. A chain alone cannot stop someone from rewriting the WHOLE file consistently; for that, the head hash is
anchored outside the file: every commit of ``ledger/forecasts.jsonl`` to the public Git repository is a dated,
third-party-hosted copy, and ``anchor()`` appends the current head hash to ``ledger/ANCHORS.md``.

Records
    forecast    a probability for a well-defined event, made at ``ts`` (UTC) before the event's close.
    resolution  the outcome as settled by the stated source; never edits the forecast it resolves.
    void        the event was cancelled or the question was ill-posed; its forecasts are excluded from scores.
    note        free text (methodology changes, model version bumps).

Scoring uses the forecasts strictly before each event's close time; forecasts recorded after close are flagged
``late`` and excluded.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from ..core.scoring import pointwise_brier, pointwise_log_loss

__all__ = ["Ledger", "LedgerError", "canonical_json", "record_hash", "GENESIS"]

GENESIS = "0" * 64
SCHEMA = "pmpe.ledger-record/1"


class LedgerError(Exception):
    pass


def canonical_json(obj) -> str:
    """Deterministic serialisation: sorted keys, no whitespace, floats as repr - the same bytes on every machine."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def record_hash(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(ts: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    # -------------------------------------------------------------- reading
    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def head(self) -> tuple[int, str]:
        recs = self.records()
        if not recs:
            return -1, GENESIS
        return recs[-1]["seq"], recs[-1]["hash"]

    # -------------------------------------------------------------- writing (append only)
    def _append(self, rec_type: str, body: dict, ts: str | None = None) -> dict:
        seq, prev = self.head()
        if ts is not None and seq >= 0:
            last_ts = self.records()[-1]["ts"]
            if _parse(ts) < _parse(last_ts):
                raise LedgerError("timestamps must not go backwards")
        rec = {"schema": SCHEMA, "seq": seq + 1, "type": rec_type, "ts": ts or _now(), "prev_hash": prev}
        rec.update(body)
        rec["hash"] = record_hash(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(canonical_json(rec) + "\n")
        return rec

    def add_forecast(self, *, event_id: str, question: str, domain: str, p: float, close_time: str,
                     settlement: dict, sources: list[dict], aggregator: str, model_version: str,
                     market: dict | None = None, p_interval: list[float] | None = None, code_commit: str | None = None,
                     author: str = "RasmusCodes", ts: str | None = None, extra: dict | None = None) -> dict:
        if not (0.0 <= p <= 1.0):
            raise LedgerError("p must be a probability")
        body = {"event_id": event_id, "question": question, "domain": domain, "p": round(float(p), 6),
                "close_time": close_time, "settlement": settlement, "sources": sources, "aggregator": aggregator,
                "model_version": model_version, "market": market, "p_interval": p_interval,
                "code_commit": code_commit, "author": author}
        if extra:
            body["extra"] = extra
        return self._append("forecast", body, ts)

    def add_resolution(self, *, event_id: str, outcome: float, source: str, resolved_at: str | None = None,
                       detail: str = "", ts: str | None = None) -> dict:
        if not any(r["type"] == "forecast" and r["event_id"] == event_id for r in self.records()):
            raise LedgerError(f"no forecast recorded for {event_id}")
        if any(r["type"] in ("resolution", "void") and r["event_id"] == event_id for r in self.records()):
            raise LedgerError(f"{event_id} is already resolved")
        return self._append("resolution", {"event_id": event_id, "outcome": float(outcome), "source": source,
                                           "resolved_at": resolved_at, "detail": detail}, ts)

    def add_void(self, *, event_id: str, reason: str, ts: str | None = None) -> dict:
        return self._append("void", {"event_id": event_id, "reason": reason}, ts)

    def add_note(self, text: str, ts: str | None = None) -> dict:
        return self._append("note", {"text": text}, ts)

    def anchor(self, anchors_file: str | Path) -> dict:
        seq, h = self.head()
        line = f"| {_now()} | {seq} | `{h}` |\n"
        p = Path(anchors_file)
        if not p.exists():
            p.write_text("# Ledger anchors\n\nHead of `ledger/forecasts.jsonl` at each anchoring. Each line is "
                         "committed to the public repository, so its Git history dates it.\n\n"
                         "| anchored (UTC) | last seq | head hash |\n|---|---|---|\n", encoding="utf-8")
        with p.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
        return {"seq": seq, "hash": h}

    # -------------------------------------------------------------- verification
    def verify(self) -> dict:
        recs = self.records()
        prev = GENESIS
        problems = []
        last_ts = None
        for i, r in enumerate(recs):
            if r.get("seq") != i:
                problems.append({"seq": i, "problem": f"sequence number {r.get('seq')} out of order"})
            if r.get("prev_hash") != prev:
                problems.append({"seq": i, "problem": "prev_hash does not match the previous record's hash"})
            if record_hash(r) != r.get("hash"):
                problems.append({"seq": i, "problem": "content does not match its hash (record altered)"})
            if last_ts is not None and _parse(r["ts"]) < _parse(last_ts):
                problems.append({"seq": i, "problem": "timestamp earlier than the previous record"})
            prev = r.get("hash")
            last_ts = r["ts"]
        return {"ok": not problems, "records": len(recs), "head": prev, "problems": problems}

    # -------------------------------------------------------------- scoring
    def scored(self) -> list[dict]:
        """One row per (forecast, resolution) pair: the forecast is scored if made before the event closed."""
        recs = self.records()
        res = {r["event_id"]: r for r in recs if r["type"] == "resolution"}
        voids = {r["event_id"] for r in recs if r["type"] == "void"}
        rows = []
        for r in recs:
            if r["type"] != "forecast" or r["event_id"] in voids:
                continue
            late = _parse(r["ts"]) >= _parse(r["close_time"])
            row = {"seq": r["seq"], "event_id": r["event_id"], "domain": r["domain"], "ts": r["ts"], "p": r["p"],
                   "close_time": r["close_time"], "late": late, "resolved": r["event_id"] in res}
            m = r.get("market") or {}
            row["p_market"] = m.get("mid")
            if row["resolved"]:
                y = res[r["event_id"]]["outcome"]
                row["outcome"] = y
                row["brier"] = float(pointwise_brier(r["p"], y))
                row["log_loss"] = float(pointwise_log_loss(r["p"], y))
                if row["p_market"] is not None:
                    row["brier_market"] = float(pointwise_brier(row["p_market"], y))
                    row["log_loss_market"] = float(pointwise_log_loss(row["p_market"], y))
            rows.append(row)
        return rows

    def summary(self) -> dict:
        rows = [r for r in self.scored() if r["resolved"] and not r["late"]]
        out = {"forecasts": sum(1 for r in self.records() if r["type"] == "forecast"),
               "resolved_scored": len(rows)}
        if rows:
            out["brier"] = float(np.mean([r["brier"] for r in rows]))
            out["log_loss"] = float(np.mean([r["log_loss"] for r in rows]))
            mk = [r for r in rows if r.get("brier_market") is not None]
            if mk:
                out["n_with_market"] = len(mk)
                out["brier_model_on_market_subset"] = float(np.mean([r["brier"] for r in mk]))
                out["brier_market"] = float(np.mean([r["brier_market"] for r in mk]))
        return out

"""Local execution log in SQLite: orders, fills, settlements, positions, risk decisions, evaluations and runs.

Every order row carries the evidence-ledger record (seq and hash) that led to it, so each fill and settlement can be
traced back to the forecast, its briefs and their sources. Rows are keyed by exchange environment (demo, live) and
mode (dry-run, semi, auto); dry-run rows form a paper book that never mixes with real orders.

Order statuses
    dry_run    sized and risk-checked, not sent (dry-run mode)
    declined   semi mode: the operator did not answer "y"
    pending    recorded just before the request is sent, so a crash mid-request still leaves a trace
    filled, partial, no_fill   the immediate-or-cancel result (no_fill: nothing traded, nothing rests)
    resting    part of the order rests on the book (not expected for immediate-or-cancel orders)
    unknown    no definite answer (timeout, 408, 5xx): never resent, counted as open until reconcile finds it
    duplicate  Kalshi answered 409 order_already_exists; reconcile looks it up
    rejected   Kalshi refused the order (4xx); not_sent: rate-limited (429), so not processed
    not_found  an unknown or pending order that reconcile could not find after the grace period
    canceled   cancelled on the exchange
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

__all__ = ["OPEN_STATUSES", "REAL_MODES", "ExecutionStore"]

OPEN_STATUSES = ("pending", "unknown", "duplicate", "resting")
REAL_MODES = ("semi", "auto")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    env TEXT NOT NULL,
    mode TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    limit_price REAL,
    count INTEGER NOT NULL,
    status TEXT NOT NULL,
    order_id TEXT,
    fill_count REAL DEFAULT 0,
    remaining_count REAL,
    avg_fill_price REAL,
    fees_usd REAL DEFAULT 0,
    max_risk_usd REAL,
    p_model REAL,
    edge_per_contract REAL,
    forecast_seq INTEGER,
    forecast_hash TEXT,
    close_time TEXT,
    note TEXT
);
CREATE INDEX IF NOT EXISTS orders_forecast ON orders (forecast_hash, env, mode);
CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY,
    env TEXT NOT NULL,
    order_id TEXT,
    ticker TEXT,
    side TEXT,
    price REAL,
    count REAL,
    fee_usd REAL,
    is_taker INTEGER,
    created_utc TEXT,
    raw TEXT
);
CREATE TABLE IF NOT EXISTS settlements (
    env TEXT NOT NULL,
    mode TEXT NOT NULL,
    ticker TEXT NOT NULL,
    settled_utc TEXT NOT NULL,
    result TEXT,
    yes_count REAL,
    no_count REAL,
    cost_usd REAL,
    revenue_usd REAL,
    fee_usd REAL,
    pnl_usd REAL,
    raw TEXT,
    PRIMARY KEY (env, mode, ticker, settled_utc)
);
CREATE TABLE IF NOT EXISTS positions (
    env TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT,
    contracts REAL,
    cost_usd REAL,
    realized_pnl_usd REAL,
    fees_usd REAL,
    updated_utc TEXT,
    PRIMARY KEY (env, ticker)
);
CREATE TABLE IF NOT EXISTS risk_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    env TEXT NOT NULL,
    mode TEXT NOT NULL,
    ticker TEXT,
    side TEXT,
    allowed INTEGER NOT NULL,
    reasons TEXT,
    checks TEXT,
    intent TEXT,
    forecast_hash TEXT
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    env TEXT NOT NULL,
    mode TEXT NOT NULL,
    forecast_hash TEXT,
    ticker TEXT,
    outcome TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    mode TEXT,
    env TEXT,
    summary TEXT
);
"""

_ORDER_COLUMNS = ("client_order_id", "created_utc", "updated_utc", "env", "mode", "ticker", "side", "limit_price",
                  "count", "status", "order_id", "fill_count", "remaining_count", "avg_fill_price", "fees_usd",
                  "max_risk_usd", "p_model", "edge_per_contract", "forecast_seq", "forecast_hash", "close_time", "note")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _modes(mode: str) -> tuple[str, ...]:
    """dry-run is its own (paper) book; semi and auto share the real one."""
    return ("dry-run",) if mode == "dry-run" else REAL_MODES


class ExecutionStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _run(self, sql: str, args=()) -> sqlite3.Cursor:
        with self.db:                                    # one transaction, committed on success
            return self.db.execute(sql, args)

    def _rows(self, sql: str, args=()) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---------------------------------------------------------------- orders
    def add_order(self, row: dict) -> None:
        r = {k: row.get(k) for k in _ORDER_COLUMNS}
        r["created_utc"] = r["created_utc"] or _now()
        r["updated_utc"] = r["created_utc"]
        cols = ", ".join(_ORDER_COLUMNS)
        self._run(f"INSERT INTO orders ({cols}) VALUES ({', '.join('?' * len(_ORDER_COLUMNS))})",
                  [r[k] for k in _ORDER_COLUMNS])

    def update_order(self, client_order_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in _ORDER_COLUMNS and k != "client_order_id"}
        fields["updated_utc"] = _now()
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._run(f"UPDATE orders SET {sets} WHERE client_order_id = ?", [*fields.values(), client_order_id])

    def orders(self, *, env: str | None = None, mode: str | None = None, statuses=None, ticker: str | None = None,
               real: bool | None = None) -> list[dict]:
        """Order rows filtered by env, mode (or real=True for semi+auto, real=False for dry-run), status and ticker."""
        where, args = [], []
        if env is not None:
            where.append("env = ?")
            args.append(env)
        if mode is not None:
            where.append("mode = ?")
            args.append(mode)
        if real is not None:
            ms = REAL_MODES if real else ("dry-run",)
            where.append(f"mode IN ({', '.join('?' * len(ms))})")
            args += list(ms)
        if statuses:
            where.append(f"status IN ({', '.join('?' * len(statuses))})")
            args += list(statuses)
        if ticker is not None:
            where.append("ticker = ?")
            args.append(ticker)
        sql = "SELECT * FROM orders" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created_utc"
        return self._rows(sql, args)

    def forecast_consumed(self, forecast_hash: str, env: str, mode: str) -> bool:
        """True once an order for this forecast was recorded in the same book (paper or real) and environment."""
        ms = _modes(mode)
        q = (f"SELECT 1 FROM orders WHERE forecast_hash = ? AND env = ? AND mode IN ({', '.join('?' * len(ms))}) "
             "LIMIT 1")
        return self.db.execute(q, [forecast_hash, env, *ms]).fetchone() is not None

    # ---------------------------------------------------------------- decisions and evaluations
    def record_decision(self, decision, env: str, mode: str) -> None:
        it = decision.intent
        self._run("INSERT INTO risk_decisions (ts, env, mode, ticker, side, allowed, reasons, checks, intent, "
                  "forecast_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  [decision.ts, env, mode, it.ticker, it.side, int(decision.allowed), json.dumps(decision.reasons),
                   json.dumps([{"name": c.name, "passed": c.passed, "detail": c.detail} for c in decision.checks]),
                   json.dumps(it.to_dict(), default=str), it.forecast_hash])

    def decisions(self, env: str | None = None) -> list[dict]:
        if env is None:
            return self._rows("SELECT * FROM risk_decisions ORDER BY id")
        return self._rows("SELECT * FROM risk_decisions WHERE env = ? ORDER BY id", [env])

    def add_evaluation(self, forecast_hash: str, ticker: str, env: str, mode: str, outcome: str, detail: str) -> bool:
        """Record why a forecast was not traded; only when the outcome or detail changed since the last record."""
        last = self.db.execute("SELECT outcome, detail FROM evaluations WHERE forecast_hash = ? AND env = ? AND "
                               "mode = ? ORDER BY id DESC LIMIT 1", [forecast_hash, env, mode]).fetchone()
        if last is not None and (last["outcome"], last["detail"]) == (outcome, detail):
            return False
        self._run("INSERT INTO evaluations (ts, env, mode, forecast_hash, ticker, outcome, detail) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?)", [_now(), env, mode, forecast_hash, ticker, outcome, detail])
        return True

    def evaluations(self) -> list[dict]:
        return self._rows("SELECT * FROM evaluations ORDER BY id")

    # ---------------------------------------------------------------- fills, settlements, positions
    def add_fill(self, row: dict) -> bool:
        cur = self._run("INSERT OR IGNORE INTO fills (fill_id, env, order_id, ticker, side, price, count, fee_usd, "
                        "is_taker, created_utc, raw) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [row["fill_id"], row["env"], row.get("order_id"), row.get("ticker"), row.get("side"),
                         row.get("price"), row.get("count"), row.get("fee_usd"), int(bool(row.get("is_taker"))),
                         row.get("created_utc"), json.dumps(row.get("raw"), default=str)])
        return cur.rowcount > 0

    def fills(self, env: str | None = None) -> list[dict]:
        if env is None:
            return self._rows("SELECT * FROM fills ORDER BY created_utc")
        return self._rows("SELECT * FROM fills WHERE env = ? ORDER BY created_utc", [env])

    def add_settlement(self, row: dict) -> bool:
        cur = self._run("INSERT OR IGNORE INTO settlements (env, mode, ticker, settled_utc, result, yes_count, "
                        "no_count, cost_usd, revenue_usd, fee_usd, pnl_usd, raw) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, "
                        "?, ?, ?)",
                        [row["env"], row["mode"], row["ticker"], row["settled_utc"], row.get("result"),
                         row.get("yes_count"), row.get("no_count"), row.get("cost_usd"), row.get("revenue_usd"),
                         row.get("fee_usd"), row.get("pnl_usd"), json.dumps(row.get("raw"), default=str)])
        return cur.rowcount > 0

    def settlements(self, env: str | None = None, mode: str | None = None) -> list[dict]:
        where, args = [], []
        if env is not None:
            where.append("env = ?")
            args.append(env)
        if mode is not None:
            where.append("mode = ?")
            args.append(mode)
        return self._rows("SELECT * FROM settlements" + (" WHERE " + " AND ".join(where) if where else "")
                          + " ORDER BY settled_utc", args)

    def realized_pnl(self, env: str, mode: str, since_utc: str | None = None) -> float:
        """Sum of settled P&L in the book of ``mode`` (settlements are stored as 'dry-run' or 'real')."""
        book = "dry-run" if mode == "dry-run" else "real"
        sql = "SELECT COALESCE(SUM(pnl_usd), 0) AS s FROM settlements WHERE env = ? AND mode = ?"
        args = [env, book]
        if since_utc is not None:
            sql += " AND settled_utc >= ?"
            args.append(since_utc)
        return float(self.db.execute(sql, args).fetchone()["s"])

    def replace_positions(self, env: str, rows: list[dict]) -> None:
        with self.db:
            self.db.execute("DELETE FROM positions WHERE env = ?", [env])
            self.db.executemany("INSERT INTO positions (env, ticker, side, contracts, cost_usd, realized_pnl_usd, "
                                "fees_usd, updated_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                [[env, r["ticker"], r.get("side"), r.get("contracts"), r.get("cost_usd"),
                                  r.get("realized_pnl_usd"), r.get("fees_usd"), _now()] for r in rows])

    def positions(self, env: str) -> list[dict]:
        return self._rows("SELECT * FROM positions WHERE env = ? ORDER BY ticker", [env])

    # ---------------------------------------------------------------- runs
    def add_run(self, kind: str, mode: str | None, env: str | None, summary: dict) -> None:
        self._run("INSERT INTO runs (ts, kind, mode, env, summary) VALUES (?, ?, ?, ?, ?)",
                  [_now(), kind, mode, env, json.dumps(summary, default=str)])

    def runs(self) -> list[dict]:
        return self._rows("SELECT * FROM runs ORDER BY id")

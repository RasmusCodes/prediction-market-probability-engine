"""``pmpe daemon`` and ``pmpe reconcile``.

The daemon polls the evidence inbox and acts on fresh forecasts. One iteration:

  1. ingest new briefs (``pmpe.evidence.ingest``) into the evidence ledger;
  2. for the latest forecast on each ticker, while its brief is fresh and no order has been recorded for it in this
     book (paper for dry-run, real for semi and auto): read the quote, size the order (fractional Kelly inside the
     caps) and hand it to the executor, whose risk guard decides. A forecast that showed no edge, or that the guard
     blocked, is looked at again on the next iteration while its brief is fresh;
  3. reconcile: orders, fills, settlements and positions from Kalshi (semi, auto), or paper results (dry-run).

While STOP_TRADING exists, step 2 is skipped (and the guard would refuse any order anyway). Between iterations the
loop sleeps ``--interval-seconds`` (default 300). SIGTERM or SIGINT ends the sleep at once; a signal that arrives
during an iteration lets it finish first, so a request is never cut off halfway. Exit code 0 after a signal, 2 when
the configuration does not allow starting (nothing is sent).

    pmpe daemon [--mode dry-run|semi|auto] [--interval-seconds 300] [--once] [--live-confirm]
                [--max-age-hours 24] [--rho 1] [--risk-config config/risk_limits.yaml] [--log-file FILE]
    pmpe reconcile [--paper]

Both commands first read the KALSHI_* settings from ``.env`` in the pmpe home (``envfile.py``); a variable that is
already set in the environment wins.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import signal
import threading
import time

from ..evidence.ingest import LookupUnavailable, ingest_inbox, latest_forecasts
from ..evidence.schema import DEFAULT_MAX_AGE_HOURS, parse_utc
from ..paths import Paths, paths
from .auth import AuthError
from .envfile import EnvFileError, load_env_file
from .kalshi_exec import (BASES, MODES, ExecConfigError, Executor, KalshiHTTP, MarketData, Quote, StateUnavailable,
                          check_mode, kalshi_env, plan_order, reconcile_exchange, reconcile_paper, signer_from_env)
from .risk import RiskConfigError, RiskGuard, load_limits
from .store import ExecutionStore

__all__ = ["Daemon", "build", "main", "reconcile_main"]

log = logging.getLogger("pmpe.execution.daemon")
MIN_INTERVAL_S = 10.0
MIN_MINUTES_TO_CLOSE = 5.0


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Daemon:
    def __init__(self, *, P: Paths, mode: str, env: str, executor: Executor, market_data: MarketData,
                 store: ExecutionStore, guard: RiskGuard, max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
                 rho: float = 1.0, interval: float = 300.0):
        self.P, self.mode, self.env = P, mode, env
        self.executor, self.market_data, self.store, self.guard = executor, market_data, store, guard
        self.max_age_hours, self.rho, self.interval = max_age_hours, rho, interval
        self._stop = threading.Event()

    def stop(self, signum=None, frame=None) -> None:
        if signum is not None:
            log.info("signal %s received: stopping after the current step", signum)
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    # ---------------------------------------------------------------- steps
    def ingest(self, now: dt.datetime) -> dict:
        rep = ingest_inbox(self.P.inbox, self.P.evidence_ledger, now=now, max_age_hours=self.max_age_hours,
                           rho=self.rho, market_lookup=self.market_data.market, env=self.env)
        for a in rep["accepted"]:
            log.info("brief %s accepted: %s p %.4f (combined over %d brief(s)), ledger seq %d", a["file"],
                     a["ticker"], a["p_combined"], a["briefs_combined"], a["seq"])
        for r in rep["rejected"]:
            log.warning("brief %s rejected: %s", r["file"], " | ".join(r["reasons"]))
        return {k: len(rep[k]) for k in ("accepted", "rejected", "skipped")}

    def _note(self, rec: dict, outcome: str, detail: str) -> dict:
        if self.store.add_evaluation(rec["hash"], rec["event_id"], self.env, self.mode, outcome, detail):
            log.info("%s (forecast seq %s): %s, %s", rec["event_id"], rec["seq"], outcome, detail)
        return {"ticker": rec["event_id"], "status": outcome, "detail": detail}

    def trade(self, now: dt.datetime) -> list[dict]:
        if self.guard.kill_switch_on():
            log.warning("kill switch %s present: no new orders", self.guard.kill_switch)
            return [{"status": "kill_switch"}]
        if not self.executor.paper:
            ok, why = self.market_data.exchange_ready()
            if not ok:
                log.warning("no orders this round: %s", why)
                return [{"status": "exchange_not_ready", "detail": why}]
        results = []
        for ticker, rec in sorted(latest_forecasts(self.P.evidence_ledger).items()):
            if self.stopping:
                break
            created = parse_utc(rec["extra"]["brief"]["created_utc"])
            if (now - created).total_seconds() > self.max_age_hours * 3600:
                continue
            if self.store.forecast_consumed(rec["hash"], self.env, self.mode):
                continue
            try:
                market = self.market_data.market(ticker)
            except LookupUnavailable as e:
                log.warning("%s: market data unavailable (%s); next round", ticker, e)
                continue
            try:
                results.append(self._act(rec, market, now))
            except StateUnavailable as e:
                log.error("account state unreadable (%s): no orders this round", e)
                results.append({"status": "state_unavailable", "detail": str(e)})
                break
        return results

    def _act(self, rec: dict, market: dict | None, now: dt.datetime) -> dict:
        if not market:
            return self._note(rec, "no_trade", "market not found")
        if market.get("status") != "active":
            return self._note(rec, "no_trade", f"market status {market.get('status')!r}")
        quote = Quote.from_market(market)
        if quote.close_time:
            left = (parse_utc(quote.close_time) - now).total_seconds() / 60
            if left < MIN_MINUTES_TO_CLOSE:
                return self._note(rec, "no_trade", f"market closes in {left:.0f} min")
        state = self.executor.account_state(now)
        intent, why = plan_order(rec["p"], quote, self.guard, state, fee_rate=self.market_data.fee_rate(market),
                                 forecast_hash=rec["hash"])
        if intent is None:
            return self._note(rec, "no_trade", why)
        res = self.executor.submit(intent, state, forecast=rec, quote=quote, close_time=quote.close_time,
                                   rule_notes=(rec.get("settlement") or {}).get("rule_notes") or "")
        if res["status"] == "blocked":
            self._note(rec, "blocked", " | ".join(res["reasons"]))
        return {"ticker": rec["event_id"], **res}

    def reconcile(self, now: dt.datetime) -> dict:
        if self.executor.paper:
            out = reconcile_paper(self.market_data, self.store, self.env, now)
        else:
            out = reconcile_exchange(self.executor.http, self.store, self.env, now)
        return {k: out.get(k) for k in ("ok", "new_settlements", "new_fills", "orders_updated",
                                        "realized_pnl_today_usd", "error") if k in out}

    def iteration(self) -> dict:
        now = _utcnow()
        summary = {"utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": self.mode, "env": self.env}
        for name, step in (("ingest", self.ingest), ("trades", self.trade), ("reconcile", self.reconcile)):
            try:
                summary[name] = step(now)
            except Exception as e:                    # the loop survives one bad step; the traceback is logged
                log.exception("%s step failed", name)
                summary[name] = {"error": f"{type(e).__name__}: {e}"}
        self.store.add_run("daemon", self.mode, self.env, summary)
        return summary

    def run(self, once: bool = False) -> int:
        installed = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                installed[sig] = signal.signal(sig, self.stop)
        try:
            log.info("daemon started: mode %s, Kalshi %s, every %.0f s, limits %s", self.mode, self.env,
                     self.interval, json.dumps(self.guard.limits.to_dict()))
            while not self.stopping:
                s = self.iteration()
                log.info("iteration done: %s", json.dumps(s, default=str)[:2000])
                if once:
                    break
                self._stop.wait(self.interval)
        finally:
            for sig, handler in installed.items():
                signal.signal(sig, handler)
            log.info("daemon stopped")
        return 0


def build(args: argparse.Namespace, *, environ=None, session=None, sleep=time.sleep, confirm=None, out=print,
          interactive: bool | None = None) -> Daemon:
    """Wire the daemon from parsed arguments and the environment; raises on any configuration problem."""
    P = paths()
    env = kalshi_env(environ)
    check_mode(args.mode, env, args.live_confirm, interactive=interactive)
    if not 0.0 <= args.rho <= 1.0:
        raise ValueError("--rho must be between 0 and 1")
    if not args.max_age_hours > 0:
        raise ValueError("--max-age-hours must be positive")
    limits = load_limits(args.risk_config or P.risk_config)
    signer = None
    if args.mode != "dry-run":
        signer = signer_from_env(environ)
        if signer is None:
            raise ExecConfigError(f"{args.mode} mode needs KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH")
    store = ExecutionStore(P.execution_db)                 # opened only once every check above has passed
    try:
        guard = RiskGuard(limits, P.kill_switch, sink=lambda d: store.record_decision(d, env, args.mode))
        market_data = MarketData(KalshiHTTP(BASES[env], signer=None, session=session, audit_path=P.http_audit,
                                            sleep=sleep))
        http = None if signer is None else KalshiHTTP(BASES[env], signer=signer, session=session,
                                                      audit_path=P.http_audit, sleep=sleep)
        executor = Executor(mode=args.mode, env=env, guard=guard, store=store, http=http,
                            live_confirm=args.live_confirm, confirm=confirm, out=out, interactive=interactive)
    except Exception:
        store.close()
        raise
    return Daemon(P=P, mode=args.mode, env=env, executor=executor, market_data=market_data, store=store, guard=guard,
                  max_age_hours=args.max_age_hours, rho=args.rho, interval=args.interval_seconds)


def _setup_logging(log_file: str | None) -> None:
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def _load_env_file() -> None:
    """KALSHI_* settings from .env in the pmpe home (variables already set win); logs names, never values."""
    f = paths().home / ".env"
    names = load_env_file(f)
    if names:
        log.info("read %s from %s", ", ".join(names), f)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pmpe daemon", description="Poll the evidence inbox; risk-check, execute by "
                                 "mode and reconcile. Dry-run and the demo exchange by default.")
    ap.add_argument("--mode", choices=MODES, default="dry-run")
    ap.add_argument("--interval-seconds", type=float, default=300.0)
    ap.add_argument("--once", action="store_true", help="run one iteration and exit")
    ap.add_argument("--live-confirm", action="store_true",
                    help="required, with KALSHI_ENV=live, for semi or auto to send orders to the live exchange")
    ap.add_argument("--max-age-hours", type=float, default=DEFAULT_MAX_AGE_HOURS)
    ap.add_argument("--rho", type=float, default=1.0, help="correlation between briefs on one ticker (0..1)")
    ap.add_argument("--risk-config", default=None, help="default config/risk_limits.yaml")
    ap.add_argument("--log-file", default=None)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    _setup_logging(a.log_file)
    if a.interval_seconds < MIN_INTERVAL_S:
        log.error("--interval-seconds must be at least %.0f", MIN_INTERVAL_S)
        return 2
    try:
        _load_env_file()
        d = build(a)
    except (ExecConfigError, RiskConfigError, AuthError, ValueError) as e:
        log.error("not starting: %s", e)
        return 2
    try:
        return d.run(once=a.once)
    finally:
        d.store.close()


def reconcile_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pmpe reconcile", description="Sync orders, fills, settlements and positions "
                                 "into the local execution log (data/execution/execution.sqlite).")
    ap.add_argument("--paper", action="store_true",
                    help="settle the dry-run book from public results, even when API keys are set")
    a = ap.parse_args(argv)
    _setup_logging(None)
    P = paths()
    try:
        _load_env_file()
        env = kalshi_env()
        signer = None if a.paper else signer_from_env()
    except (ExecConfigError, AuthError, EnvFileError) as e:
        log.error("%s", e)
        return 2
    with ExecutionStore(P.execution_db) as store:
        if signer is not None:
            http = KalshiHTTP(BASES[env], signer=signer, audit_path=P.http_audit)
            out = reconcile_exchange(http, store, env)
        else:
            out = reconcile_paper(MarketData.public(env, audit_path=P.http_audit), store, env)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out.get("ok") else 1

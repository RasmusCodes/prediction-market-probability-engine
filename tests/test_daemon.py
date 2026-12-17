"""pmpe daemon and pmpe reconcile end to end against a scripted Kalshi (no network): a dry-run iteration, one order
per forecast, the kill switch, auto mode on a mocked demo exchange with a real request signature, SIGTERM, and the
configurations that refuse to start."""
import base64
import datetime as dt
import json
import logging
import os
import shutil
import signal
import threading

import pytest

from kalshi_fakes import TICKER, FakeResponse, FakeSession, brief_dict, empty_account, exchange_status_ok, market_record
from pmpe.cli import main as cli_main
from pmpe.evidence.ingest import latest_forecasts
from pmpe.execution import daemon as dmod
from pmpe.execution.daemon import build, parser
from pmpe.execution.kalshi_exec import BASES, ORDER_PATH
from pmpe.paths import REPO, paths


def noop(*a, **k):
    return None


@pytest.fixture
def home(tmp_path, monkeypatch):
    """PMPE_HOME in a temporary directory with the shipped risk config; no Kalshi variables; logging left alone."""
    pytest.importorskip("yaml")                               # the risk config is YAML (the exec extra)
    monkeypatch.setenv("PMPE_HOME", str(tmp_path))
    for k in ("KALSHI_ENV", "KALSHI_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(dmod, "_setup_logging", noop)
    (tmp_path / "config").mkdir()
    shutil.copy(REPO / "config" / "risk_limits.yaml", tmp_path / "config" / "risk_limits.yaml")
    return paths()


@pytest.fixture(scope="module")
def demo_key(tmp_path_factory):
    """A throwaway RSA key written outside the repository, as KALSHI_PRIVATE_KEY_PATH would point to."""
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path_factory.mktemp("keys") / "demo.pem"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    return key, path


def drop_brief(P, name="a.json", **over):
    P.inbox.mkdir(parents=True, exist_ok=True)
    f = P.inbox / name
    f.write_text(json.dumps(brief_dict(**over)), encoding="utf-8")
    old = f.stat().st_mtime - 60                              # written a minute ago: complete
    os.utime(f, (old, old))
    return f


def kalshi(**market) -> FakeSession:
    s = FakeSession()
    s.add("GET", f"/markets/{TICKER}", FakeResponse(200, {"market": market_record(**market)}))
    s.add("GET", "/series/KXTEST", FakeResponse(200, {"series": {"ticker": "KXTEST", "fee_multiplier": 1}}))
    return s


def make(args, session, environ=None):
    return build(parser().parse_args(args), environ=environ or {"KALSHI_ENV": "demo"}, session=session, sleep=noop,
                 out=noop)


def posts(s: FakeSession) -> list:
    return [c for c in s.calls if c["method"] == "POST"]


# ------------------------------------------------------------------------------------------------ dry-run
def test_a_dry_run_iteration_ingests_sizes_and_records_without_sending(home):
    drop_brief(home)
    s = kalshi()
    d = make(["--mode", "dry-run", "--once"], s)
    try:
        first = d.iteration()
        assert first["ingest"] == {"accepted": 1, "rejected": 0, "skipped": 0}
        (t,) = first["trades"]
        assert (t["status"], t["ticker"]) == ("dry_run", TICKER)
        rec = latest_forecasts(home.evidence_ledger)[TICKER]
        (row,) = d.store.orders()
        assert (row["status"], row["mode"], row["env"]) == ("dry_run", "dry-run", "demo")
        assert (row["forecast_hash"], row["forecast_seq"]) == (rec["hash"], rec["seq"])
        assert (row["side"], row["limit_price"]) == ("yes", 0.40) and row["max_risk_usd"] <= 10.0
        assert all(c["method"] == "GET" and "KALSHI-ACCESS-KEY" not in c["headers"] for c in s.calls)
        assert first["reconcile"]["ok"] and (home.inbox / "processed" / "a.json").exists()
        second = d.iteration()
        assert second["trades"] == [] and len(d.store.orders()) == 1           # one order per forecast
        assert [r["kind"] for r in d.store.runs()][-1] == "daemon"
    finally:
        d.store.close()


def test_the_kill_switch_stops_new_orders(home):
    drop_brief(home)
    home.kill_switch.touch()
    d = make(["--mode", "dry-run", "--once"], kalshi())
    try:
        out = d.iteration()
        assert out["ingest"]["accepted"] == 1 and out["trades"] == [{"status": "kill_switch"}]
        assert d.store.orders() == []
        home.kill_switch.unlink()
        assert d.iteration()["trades"][0]["status"] == "dry_run"
    finally:
        d.store.close()


def test_a_forecast_without_edge_is_noted_once_and_looked_at_again(home):
    drop_brief(home, p_estimate=0.41, ci_low=0.35, ci_high=0.47)
    d = make(["--mode", "dry-run"], kalshi())
    try:
        a, b = d.iteration(), d.iteration()
        assert a["trades"][0]["status"] == "no_trade" and b["trades"][0]["status"] == "no_trade"
        assert len(d.store.evaluations()) == 1 and d.store.orders() == []
    finally:
        d.store.close()


def test_forecasts_older_than_the_maximum_age_are_not_traded(home):
    drop_brief(home)
    d = make(["--mode", "dry-run"], kalshi())
    try:
        now = dt.datetime.now(dt.timezone.utc)
        assert d.ingest(now)["accepted"] == 1
        d.max_age_hours = 0.5                                  # the brief was written an hour ago
        assert d.trade(now) == [] and d.store.orders() == []
    finally:
        d.store.close()


def test_a_market_that_stopped_trading_gets_no_order(home):
    drop_brief(home)
    s = kalshi()
    d = make(["--mode", "dry-run"], s)
    try:
        now = dt.datetime.now(dt.timezone.utc)
        d.ingest(now)
        s.add("GET", f"/markets/{TICKER}", FakeResponse(200, {"market": market_record(status="closed")}))
        (t,) = d.trade(now)
        assert t["status"] == "no_trade" and "closed" in t["detail"] and d.store.orders() == []
    finally:
        d.store.close()


def test_one_failing_step_does_not_stop_the_iteration(home, monkeypatch):
    d = make(["--mode", "dry-run"], kalshi())
    try:
        def broken(now):
            raise RuntimeError("disk full")

        monkeypatch.setattr(d, "ingest", broken)
        out = d.iteration()
        assert out["ingest"] == {"error": "RuntimeError: disk full"} and out["trades"] == [] and out["reconcile"]["ok"]
    finally:
        d.store.close()


# ------------------------------------------------------------------------------------------------ auto on demo
def auto_env(demo_key):
    return {"KALSHI_ENV": "demo", "KALSHI_KEY_ID": "demo-key-id", "KALSHI_PRIVATE_KEY_PATH": str(demo_key[1])}


def test_auto_mode_against_a_mocked_demo_exchange(home, demo_key):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    drop_brief(home)
    s = kalshi()
    s.add("GET", "/exchange/status", exchange_status_ok())
    empty_account(s)
    s.add("POST", ORDER_PATH, lambda call: FakeResponse(201, {
        "order_id": "ord-9", "client_order_id": call["json"]["client_order_id"],
        "fill_count": call["json"]["count"] + ".00", "remaining_count": "0.00",
        "average_fill_price": call["json"]["price"], "average_fee_paid": "0.0170", "ts_ms": 1}))
    d = make(["--mode", "auto", "--once"], s, environ=auto_env(demo_key))
    try:
        out = d.iteration()
        (t,) = out["trades"]
        assert (t["status"], t["order_id"]) == ("filled", "ord-9")
        (post,) = posts(s)
        assert post["url"] == BASES["demo"] + ORDER_PATH
        h = post["headers"]
        assert h["KALSHI-ACCESS-KEY"] == "demo-key-id"
        demo_key[0].public_key().verify(                       # raises unless the signature is Kalshi's scheme
            base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
            (h["KALSHI-ACCESS-TIMESTAMP"] + "POST/trade-api/v2" + ORDER_PATH).encode(),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256())
        body = post["json"]
        assert (body["side"], body["price"], body["time_in_force"]) == ("bid", "0.4000", "immediate_or_cancel")
        (row,) = d.store.orders()
        assert (row["mode"], row["status"]) == ("auto", "filled")
        assert row["forecast_hash"] == latest_forecasts(home.evidence_ledger)[TICKER]["hash"]
        assert out["reconcile"]["ok"]
        audit = home.http_audit.read_text(encoding="utf-8")
        assert "PRIVATE KEY" not in audit and h["KALSHI-ACCESS-SIGNATURE"] not in audit and "demo-key-id" not in audit
        assert d.iteration()["trades"] == [] and len(posts(s)) == 1         # never a second order for the forecast
    finally:
        d.store.close()


def test_auto_sends_nothing_when_the_account_cannot_be_read(home, demo_key):
    drop_brief(home)
    s = kalshi()
    s.add("GET", "/exchange/status", exchange_status_ok())
    empty_account(s)
    s.add("GET", "/portfolio/balance", FakeResponse(500, None))
    d = make(["--mode", "auto"], s, environ=auto_env(demo_key))
    try:
        out = d.iteration()
        assert out["trades"] == [{"status": "state_unavailable", "detail": "balance unreadable"}]
        assert posts(s) == [] and out["reconcile"]["ok"] is False
    finally:
        d.store.close()


def test_auto_waits_while_the_exchange_is_not_trading(home, demo_key):
    drop_brief(home)
    s = kalshi()
    s.add("GET", "/exchange/status", FakeResponse(200, {"trading_active": False}))
    empty_account(s)
    d = make(["--mode", "auto"], s, environ=auto_env(demo_key))
    try:
        out = d.iteration()
        assert out["trades"][0]["status"] == "exchange_not_ready" and posts(s) == []
    finally:
        d.store.close()


# ------------------------------------------------------------------------------------------------ lifecycle
def test_sigterm_ends_the_loop_cleanly(home, monkeypatch):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers live in the main thread")
    d = make(["--mode", "dry-run", "--interval-seconds", "10"], kalshi())
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    seen = []

    def iteration():
        seen.append(signal.getsignal(signal.SIGTERM))
        if seen[-1] == d.stop:                                 # raise only at the daemon's own handler
            signal.raise_signal(signal.SIGTERM)
        else:
            d.stop()                                           # never hang: the assertion below fails instead
        return {}

    monkeypatch.setattr(d, "iteration", iteration)
    try:
        assert d.run() == 0
    finally:
        d.store.close()
    assert seen == [d.stop] and d.stopping
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


@pytest.mark.parametrize("env, argv, needle", [
    ({"KALSHI_ENV": "live"}, ["--mode", "auto", "--once"], "needs --live-confirm"),
    ({"KALSHI_ENV": "live"}, ["--mode", "semi", "--once"], "needs --live-confirm"),
    ({}, ["--mode", "dry-run", "--once", "--live-confirm"], "KALSHI_ENV is not 'live'"),
    ({"KALSHI_ENV": "production"}, ["--mode", "dry-run", "--once"], "KALSHI_ENV must be"),
    ({}, ["--mode", "auto", "--once"], "needs KALSHI_KEY_ID"),
    ({"KALSHI_KEY_ID": "id-without-a-key-file"}, ["--mode", "auto", "--once"], "KALSHI_PRIVATE_KEY_PATH"),
    ({}, ["--mode", "dry-run", "--once", "--rho", "1.5"], "--rho"),
    ({}, ["--mode", "dry-run", "--interval-seconds", "1"], "--interval-seconds"),
])
def test_bad_configurations_refuse_to_start(home, monkeypatch, caplog, env, argv, needle):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with caplog.at_level(logging.ERROR, logger="pmpe.execution.daemon"):
        assert dmod.main(argv) == 2
    assert needle in caplog.text and not home.execution_db.exists()          # nothing was opened or sent


def test_a_loosened_risk_config_refuses_to_start(home, caplog):
    home.risk_config.write_text("max_position_usd: 50\n", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="pmpe.execution.daemon"):
        assert dmod.main(["--mode", "dry-run", "--once"]) == 2
    assert "only tighten" in caplog.text and not home.execution_db.exists()


def test_cli_daemon_once_and_reconcile(home, capsys):
    assert cli_main(["daemon", "--mode", "dry-run", "--once"]) == 0           # empty inbox: no request is made
    assert home.execution_db.exists()
    assert cli_main(["reconcile", "--paper"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["book"] == "paper (dry-run)" and out["intended_orders"] == 0

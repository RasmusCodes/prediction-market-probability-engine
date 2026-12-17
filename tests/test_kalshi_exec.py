"""Kalshi execution adapter against a scripted HTTP session (nothing reaches the network): request signing, mode and
environment gating, order sizing, submission in every mode and on every kind of answer, account state and
reconciliation."""
import base64
import dataclasses
import datetime as dt
import json
import re
import time
from email.utils import formatdate

import pytest
import requests

from kalshi_fakes import TICKER, FakeResponse, FakeSession, FakeSigner, empty_account, exchange_status_ok, iso, market_record
from pmpe.evidence.ingest import LookupUnavailable
from pmpe.execution import kalshi_exec as kx
from pmpe.execution.auth import AuthError, KalshiSigner, load_signer
from pmpe.execution.kalshi_exec import (BASES, ORDER_PATH, ExecConfigError, Executor, KalshiHTTP, MarketData, Quote,
                                        StateUnavailable, check_mode, client_order_id, exchange_state, kalshi_env,
                                        order_body, paper_state, plan_order, reconcile_exchange, reconcile_paper,
                                        signer_from_env)
from pmpe.execution.risk import AccountState, OrderIntent, Position, RiskGuard, RiskLimits
from pmpe.execution.store import ExecutionStore
from pmpe.markets.contracts import KalshiFee

NOW = dt.datetime(2026, 12, 11, 15, 0, tzinfo=dt.timezone.utc)
H = "ab" * 32                                       # a forecast hash


def noop(*a, **k):
    return None


def client(session, signer=True) -> KalshiHTTP:
    return KalshiHTTP(BASES["demo"], signer=FakeSigner() if signer else None, session=session, min_gap=0, sleep=noop)


def md(session) -> MarketData:
    return MarketData(client(session, signer=False))


def intent(**over) -> OrderIntent:
    kw = dict(ticker=TICKER, side="yes", count=5, limit_price=0.40, p_yes=0.62, fee_usd=0.09, forecast_hash=H)
    kw.update(over)
    return OrderIntent(**kw)


def created(**over) -> FakeResponse:
    j = {"order_id": "ord-1", "client_order_id": "x", "fill_count": "5.00", "remaining_count": "0.00",
         "average_fill_price": "0.4000", "average_fee_paid": "0.0180", "ts_ms": 1765465200000}
    j.update(over)
    return FakeResponse(201, j)


def quote(bid=0.38, ask=0.40, bid_size=500.0, ask_size=500.0) -> Quote:
    return Quote(TICKER, bid, ask, bid_size, ask_size, "active", "2026-12-31T15:00:00Z")


@pytest.fixture
def rig(tmp_path):
    """make(mode=..., env=..., session=..., confirm=...) -> namespace with ex, store, guard, session, kill, lines."""
    stores = []

    def make(mode="auto", env="demo", session=None, confirm=None, live_confirm=False):
        r = type("Rig", (), {})()
        r.session = session if session is not None else FakeSession()
        r.store = ExecutionStore(tmp_path / f"exec{len(stores)}.sqlite")
        stores.append(r.store)
        r.kill = tmp_path / "STOP_TRADING"
        r.guard = RiskGuard(RiskLimits(), r.kill, sink=lambda d: r.store.record_decision(d, env, mode))
        r.http = KalshiHTTP(BASES[env], signer=FakeSigner(), session=r.session, audit_path=tmp_path / "audit.jsonl",
                            min_gap=0, sleep=noop)
        r.lines = []
        r.ex = Executor(mode=mode, env=env, guard=r.guard, store=r.store, http=r.http, live_confirm=live_confirm,
                        confirm=confirm, out=r.lines.append, interactive=True)
        return r

    yield make
    for s in stores:
        s.close()


# ------------------------------------------------------------------------------------------------ signing
def pem_of(key, password: bytes | None = None) -> bytes:
    from cryptography.hazmat.primitives import serialization
    enc = serialization.BestAvailableEncryption(password) if password else serialization.NoEncryption()
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc)


@pytest.fixture(scope="module")
def rsa_key():
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric import rsa
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.mark.parametrize("secret, public, msg, sig", [         # RFC 8032 section 7.1, tests 1 and 2
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe"
     "24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302a"
     "eeb00d291612bb0c00"),
])
def test_ed25519_signatures_match_rfc8032(secret, public, msg, sig):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    s = KalshiSigner("rfc8032", pem_of(ed25519.Ed25519PrivateKey.from_private_bytes(bytes.fromhex(secret))))
    assert s.kind == "ed25519"
    assert s.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex() == public
    assert s.sign(bytes.fromhex(msg)).hex() == sig


def test_headers_sign_timestamp_method_and_path_without_the_query():
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric import ed25519
    key = ed25519.Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    h = KalshiSigner("my-key-id", pem_of(key)).headers("get", "/trade-api/v2/portfolio/orders?limit=5",
                                                         ts_ms=1700000000123)
    assert h["KALSHI-ACCESS-KEY"] == "my-key-id" and h["KALSHI-ACCESS-TIMESTAMP"] == "1700000000123"
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
                            b"1700000000123GET/trade-api/v2/portfolio/orders")


def test_rsa_keys_sign_with_pss_sha256_and_a_digest_length_salt(rsa_key):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    s = KalshiSigner("rsa-key", pem_of(rsa_key))
    h = s.headers("POST", "/trade-api/v2/portfolio/events/orders", ts_ms=1700000000000)
    sig = base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"])
    pss = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32)
    assert s.kind == "rsa"
    rsa_key.public_key().verify(sig, b"1700000000000POST/trade-api/v2/portfolio/events/orders", pss, hashes.SHA256())
    with pytest.raises(InvalidSignature):
        rsa_key.public_key().verify(sig, b"1700000000000GET/trade-api/v2/portfolio/events/orders", pss,
                                    hashes.SHA256())


def test_repr_never_shows_the_key(rsa_key):
    r = repr(KalshiSigner("abcdef-123456-7890", pem_of(rsa_key)))
    assert r == "KalshiSigner(key_id=abcd..., kind=rsa)"


def test_a_key_inside_the_repository_is_refused(tmp_path, rsa_key):
    repo = tmp_path / "repo"
    (repo / "keys").mkdir(parents=True)
    (repo / "keys" / "k.pem").write_bytes(pem_of(rsa_key))
    with pytest.raises(AuthError, match="inside the repository"):
        load_signer("id", repo / "keys" / "k.pem", repo_root=repo)
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "k.pem").write_bytes(pem_of(rsa_key))
    assert load_signer("id", tmp_path / "secrets" / "k.pem", repo_root=repo).kind == "rsa"


def test_unusable_keys_are_refused(tmp_path, rsa_key):
    from cryptography.hazmat.primitives.asymmetric import ec
    repo = tmp_path / "repo"
    for name, data, needle in [("enc.pem", pem_of(rsa_key, b"passphrase"), "encrypted"),
                               ("junk.pem", b"not a key", "not a PEM private key"),
                               ("ec.pem", pem_of(ec.generate_private_key(ec.SECP256R1())), "unsupported key type")]:
        (tmp_path / name).write_bytes(data)
        with pytest.raises(AuthError, match=needle):
            load_signer("id", tmp_path / name, repo_root=repo)
    with pytest.raises(AuthError, match="KALSHI_KEY_ID"):
        load_signer(None, tmp_path / "junk.pem", repo_root=repo)
    with pytest.raises(AuthError, match="does not point to a file"):
        load_signer("id", tmp_path / "missing.pem", repo_root=repo)


def test_signer_from_env(tmp_path, rsa_key):
    assert signer_from_env({}) is None
    with pytest.raises(AuthError):
        signer_from_env({"KALSHI_KEY_ID": "only-the-id"})
    (tmp_path / "k.pem").write_bytes(pem_of(rsa_key))
    s = signer_from_env({"KALSHI_KEY_ID": "kid", "KALSHI_PRIVATE_KEY_PATH": str(tmp_path / "k.pem")},
                        repo_root=tmp_path / "repo")
    assert s.key_id == "kid"


# ------------------------------------------------------------------------------------------------ gating
@pytest.mark.parametrize("value, env", [(None, "demo"), ("", "demo"), ("demo", "demo"), (" live ", "live")])
def test_the_environment_defaults_to_demo(value, env):
    assert kalshi_env({} if value is None else {"KALSHI_ENV": value}) == env


@pytest.mark.parametrize("value", ["prod", "LIVE", "production", "demo2"])
def test_unknown_environments_are_refused(value):
    with pytest.raises(ExecConfigError):
        kalshi_env({"KALSHI_ENV": value})


@pytest.mark.parametrize("mode, env, live_confirm, interactive, needle", [
    ("auto", "live", False, True, "needs --live-confirm"),
    ("semi", "live", False, True, "needs --live-confirm"),
    ("auto", "demo", True, True, "KALSHI_ENV is not 'live'"),
    ("dry-run", "demo", True, True, "KALSHI_ENV is not 'live'"),
    ("semi", "demo", False, False, "interactive terminal"),
    ("market", "demo", False, True, "mode must be one of"),
])
def test_mode_gating_refuses(mode, env, live_confirm, interactive, needle):
    with pytest.raises(ExecConfigError, match=needle):
        check_mode(mode, env, live_confirm, interactive=interactive)


@pytest.mark.parametrize("mode, env, live_confirm", [("dry-run", "demo", False), ("dry-run", "live", False),
                                                     ("semi", "demo", False), ("auto", "demo", False),
                                                     ("semi", "live", True), ("auto", "live", True)])
def test_mode_gating_allows(mode, env, live_confirm):
    check_mode(mode, env, live_confirm, interactive=True)


@pytest.mark.parametrize("mode", ["semi", "auto"])
def test_sending_modes_need_a_key(tmp_path, mode):
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        guard = RiskGuard(RiskLimits(), tmp_path / "STOP_TRADING")
        for http in (None, client(FakeSession(), signer=False)):
            with pytest.raises(ExecConfigError, match="KALSHI_KEY_ID"):
                Executor(mode=mode, env="demo", guard=guard, store=store, http=http, interactive=True)


def test_live_needs_the_flag_and_says_real_money(rig):
    with pytest.raises(ExecConfigError, match="--live-confirm"):
        rig(mode="auto", env="live")
    r = rig(mode="semi", env="live", live_confirm=True, confirm=lambda prompt: False)
    assert r.ex.submit(intent(), AccountState(cash_usd=50.0))["status"] == "declined"
    assert "Kalshi LIVE (real money)" in r.lines[0] and r.session.calls == []


# ------------------------------------------------------------------------------------------------ sizing
def test_plan_buys_yes_below_the_model(tmp_path):
    guard = RiskGuard(RiskLimits(), tmp_path / "STOP_TRADING")
    it, why = plan_order(0.62, quote(), guard, AccountState(), forecast_hash=H)
    # quarter Kelly at the all-in 0.4168: 0.25 x 0.348 x $100 / 0.4168 = 20.9 -> 20 contracts, cost $8.34
    assert (it.side, it.limit_price, it.count, it.forecast_hash) == ("yes", 0.40, 20, H)
    assert guard.check(it, AccountState()).allowed and why.startswith("expected profit")


def test_plan_buys_no_above_the_model(tmp_path):
    it, _ = plan_order(0.30, quote(), RiskGuard(RiskLimits(), tmp_path / "S"), AccountState())
    assert it.side == "no" and it.limit_price == pytest.approx(0.62)
    body = order_body(it, "c")
    assert body["side"] == "ask" and body["price"] == "0.3800"


@pytest.mark.parametrize("p", [0.36, 0.39, 0.41, 0.44])
def test_no_trade_inside_the_spread_plus_fees_plus_edge(tmp_path, p):
    it, why = plan_order(p, quote(), RiskGuard(RiskLimits(), tmp_path / "S"), AccountState())
    assert it is None and why.startswith("no trade")


def test_plan_takes_no_more_than_the_displayed_size(tmp_path):
    it, _ = plan_order(0.62, quote(ask_size=3.0), RiskGuard(RiskLimits(), tmp_path / "S"), AccountState())
    assert it.count == 3


def test_plan_fits_the_risk_room_left(tmp_path):
    guard = RiskGuard(RiskLimits(), tmp_path / "S")
    state = AccountState(positions=(Position(TICKER, "yes", 20, 9.5),))       # $0.50 left on the ticker
    it, _ = plan_order(0.62, quote(), guard, state)
    assert it.count == 1 and guard.check(it, state).allowed
    full = AccountState(positions=(Position(TICKER, "yes", 20, 9.995),))
    it, why = plan_order(0.62, quote(), guard, full)
    assert it is None and "no risk room" in why


def test_plan_charges_the_series_fee(tmp_path):
    it, _ = plan_order(0.62, quote(), RiskGuard(RiskLimits(), tmp_path / "S"), AccountState(), fee_rate=0.14)
    assert it.fee_usd == KalshiFee(taker_rate=0.14).taker(0.40, it.count) and it.fee() == it.fee_usd


def test_plan_needs_a_two_sided_quote(tmp_path):
    guard = RiskGuard(RiskLimits(), tmp_path / "S")
    assert plan_order(0.9, quote(bid=None), guard, AccountState()) == (None, "no two-sided quote")
    assert plan_order(0.9, quote(bid=0.40, ask=0.40), guard, AccountState())[0] is None


def test_order_body_and_client_order_id():
    coid = client_order_id(H)
    assert re.fullmatch(r"pmpe-[0-9a-f]{10}-[0-9a-f]{16}", coid) and re.fullmatch(r"[A-Za-z0-9_\-:+=/]{1,64}", coid)
    assert client_order_id(H) != coid and client_order_id(None).startswith("pmpe-manual-")
    assert order_body(intent(), coid) == {"ticker": TICKER, "client_order_id": coid, "side": "bid", "count": "5",
                                          "price": "0.4000", "time_in_force": "immediate_or_cancel",
                                          "self_trade_prevention_type": "taker_at_cross"}
    with pytest.raises(ValueError, match="only limit orders"):
        order_body(intent(order_type="market", limit_price=None), coid)


# ------------------------------------------------------------------------------------------------ submission
def test_dry_run_records_the_intended_order_and_sends_nothing(rig):
    r = rig(mode="dry-run")
    res = r.ex.submit(intent(), AccountState(), forecast={"seq": 7, "hash": H}, close_time="2026-12-31T15:00:00Z")
    assert res["status"] == "dry_run" and r.session.calls == []
    (row,) = r.store.orders()
    assert (row["status"], row["mode"], row["env"], row["forecast_seq"], row["forecast_hash"]) == (
        "dry_run", "dry-run", "demo", 7, H)
    assert row["max_risk_usd"] == pytest.approx(2.09) and row["edge_per_contract"] == pytest.approx(0.62 - 0.418)
    assert "not sent" in r.lines[0]
    assert r.store.forecast_consumed(H, "demo", "dry-run") and not r.store.forecast_consumed(H, "demo", "auto")


def test_auto_sends_one_ioc_limit_order_to_the_demo_exchange(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    r = rig(mode="auto", session=s)
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0), forecast={"seq": 1, "hash": H})
    assert (res["status"], res["order_id"], res["fill_count"]) == ("filled", "ord-1", 5.0)
    assert res["avg_fill_price"] == pytest.approx(0.40) and res["fees_usd"] == pytest.approx(0.09)
    (call,) = s.calls
    assert call["method"] == "POST" and call["url"] == "https://external-api.demo.kalshi.co/trade-api/v2" + ORDER_PATH
    assert call["json"] == order_body(intent(), res["client_order_id"])
    assert {"KALSHI-ACCESS-KEY", "KALSHI-ACCESS-TIMESTAMP", "KALSHI-ACCESS-SIGNATURE"} <= set(call["headers"])
    (row,) = r.store.orders()
    assert (row["status"], row["order_id"], row["client_order_id"]) == ("filled", "ord-1", res["client_order_id"])


def test_a_no_buy_is_sent_as_a_yes_sell_at_the_bid(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created(average_fill_price="0.3800"))
    r = rig(mode="auto", session=s)
    res = r.ex.submit(intent(side="no", limit_price=0.62, p_yes=0.30), AccountState(cash_usd=100.0))
    assert (s.calls[0]["json"]["side"], s.calls[0]["json"]["price"]) == ("ask", "0.3800")
    assert res["avg_fill_price"] == pytest.approx(0.62)


@pytest.mark.parametrize("fill, rem, status", [("5.00", "0.00", "filled"), ("2.00", "0.00", "partial"),
                                               ("0.00", "0.00", "no_fill"), ("2.00", "3.00", "resting")])
def test_create_answers_map_to_statuses(rig, fill, rem, status):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created(fill_count=fill, remaining_count=rem))
    assert rig(mode="auto", session=s).ex.submit(intent(), AccountState(cash_usd=100.0))["status"] == status


@pytest.mark.parametrize("answer", [requests.Timeout("read timed out"), requests.ConnectionError("reset by peer"),
                                    FakeResponse(503, {"error": {"code": "service_unavailable"}}),
                                    FakeResponse(504, None), FakeResponse(408, None)])
def test_an_unknown_outcome_is_never_resent(rig, answer):
    s = FakeSession()
    s.add("POST", ORDER_PATH, answer)
    empty_account(s)
    r = rig(mode="auto", session=s)
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0))
    assert res["status"] == "unknown" and s.count("POST", ORDER_PATH) == 1
    assert r.store.orders()[0]["status"] == "unknown"
    state = r.ex.account_state()                              # the order counts as open until reconcile finds it
    assert [(o.ticker, o.side, o.status) for o in state.open_orders] == [(TICKER, "yes", "unknown")]
    again = r.ex.submit(intent(), state)
    assert again["status"] == "blocked" and any(x.startswith("duplicate_order") for x in again["reasons"])
    assert s.count("POST", ORDER_PATH) == 1


def test_a_429_is_retried_with_the_same_client_order_id(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, FakeResponse(429, {"error": {"code": "too_many_requests"}}), created())
    r = rig(mode="auto", session=s)
    assert r.ex.submit(intent(), AccountState(cash_usd=100.0))["status"] == "filled"
    assert s.count("POST", ORDER_PATH) == 2 and s.calls[0]["json"] == s.calls[1]["json"]


def test_a_persistent_429_gives_up(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, FakeResponse(429, {"error": {"code": "too_many_requests"}}))
    r = rig(mode="auto", session=s)
    assert r.ex.submit(intent(), AccountState(cash_usd=100.0))["status"] == "not_sent"
    assert s.count("POST", ORDER_PATH) == 4 and r.store.orders()[0]["status"] == "not_sent"


@pytest.mark.parametrize("resp, status, needle", [
    (FakeResponse(409, {"error": {"code": "order_already_exists", "message": "client_order_id in use"}}),
     "duplicate", "order_already_exists"),
    (FakeResponse(400, {"error": {"code": "invalid_parameters", "message": "price"}}),
     "rejected", "HTTP 400 invalid_parameters: price"),
    (FakeResponse(403, {"error": {"code": "forbidden"}}), "rejected", "HTTP 403 forbidden"),
    (FakeResponse(400, None), "rejected", "HTTP 400 http_400"),
])
def test_definite_refusals_are_recorded_once(rig, resp, status, needle):
    s = FakeSession()
    s.add("POST", ORDER_PATH, resp)
    r = rig(mode="auto", session=s)
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0))
    assert res["status"] == status and needle in res["note"] and s.count("POST", ORDER_PATH) == 1
    assert r.store.orders()[0]["status"] == status


def test_an_order_the_guard_rejects_is_never_sent(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    r = rig(mode="auto", session=s)
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0, realized_pnl_today_usd=-15.0))
    assert res["status"] == "blocked" and res["reasons"][0].startswith("max_daily_loss_usd")
    assert s.calls == [] and r.store.orders() == []
    (dec,) = r.store.decisions()
    assert dec["allowed"] == 0 and "max_daily_loss_usd" in dec["reasons"] and dec["forecast_hash"] == H


def test_the_kill_switch_is_checked_again_right_before_sending(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    r = rig(mode="auto", session=s)
    r.guard.sink = lambda d: r.kill.touch()                  # the switch appears just after the guard said yes
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0))
    assert res == {"status": "blocked", "reasons": ["kill_switch: present at send time"]}
    assert s.calls == [] and r.store.orders() == []


def test_the_kill_switch_wins_over_a_yes_in_semi_mode(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    empty_account(s)

    def operator(prompt):
        r.kill.touch()                                       # someone stops trading while the ticket is open
        return True

    r = rig(mode="semi", session=s, confirm=operator)
    res = r.ex.submit(intent(), AccountState(cash_usd=100.0))
    assert res["status"] == "blocked" and any(x.startswith("kill_switch") for x in res["reasons"])
    assert s.count("POST", ORDER_PATH) == 0


def test_semi_mode_shows_a_ticket_and_sends_only_on_yes(rig):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    empty_account(s)
    answers, prompts = [False, True], []

    def operator(prompt):
        prompts.append(prompt)
        return answers.pop(0)

    r = rig(mode="semi", session=s, confirm=operator)
    kw = dict(forecast={"seq": 4, "hash": H}, quote=quote(), rule_notes="Settles on the first print.")
    no = r.ex.submit(intent(), AccountState(cash_usd=100.0), **kw)
    assert no["status"] == "declined" and s.count("POST", ORDER_PATH) == 0
    ticket = r.lines[0]
    for needle in (TICKER, "BUY YES", "book side bid at YES price 0.4000", "limit price  $0.40", "contracts    5",
                   "max $ risk   $2.09", "P(YES) 0.6200", "market bid 0.38 / ask 0.40", "Kalshi DEMO (mock funds)",
                   "seq 4", "rule_notes   Settles on the first print."):
        assert needle in ticket
    yes = r.ex.submit(intent(), AccountState(cash_usd=100.0), **kw)
    assert yes["status"] == "filled" and s.count("POST", ORDER_PATH) == 1
    assert prompts == ["Send this order? [y/N] "] * 2
    assert sorted(o["status"] for o in r.store.orders()) == ["declined", "filled"]


@pytest.mark.parametrize("typed, ok", [("y", True), ("Y", True), (" yes ", True), ("", False), ("n", False),
                                       ("yep", False)])
def test_the_default_prompt_needs_an_explicit_yes(monkeypatch, typed, ok):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)
    assert kx._ask_tty("Send? ") is ok


def test_end_of_input_at_the_prompt_means_no(monkeypatch):
    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert kx._ask_tty("Send? ") is False


def test_the_audit_log_never_holds_credentials(rig, tmp_path):
    s = FakeSession()
    s.add("POST", ORDER_PATH, created())
    empty_account(s)
    r = rig(mode="auto", session=s)
    r.ex.submit(intent(), AccountState(cash_usd=100.0))
    r.ex.account_state()
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    first = json.loads(text.splitlines()[0])
    assert (first["method"], first["path"], first["status"], first["body"]["ticker"]) == ("POST", ORDER_PATH, 201,
                                                                                          TICKER)
    for secret in ("KALSHI-ACCESS", FakeSigner.key_id, FakeSigner().headers("GET", "/")["KALSHI-ACCESS-SIGNATURE"],
                   "PRIVATE KEY"):
        assert secret not in text


# ------------------------------------------------------------------------------------------------ HTTP and data
def test_signed_calls_need_a_key():
    with pytest.raises(ExecConfigError):
        client(FakeSession(), signer=False).call("GET", "/portfolio/balance")


def test_requests_are_signed_over_the_full_path():
    seen = []

    class Recorder(FakeSigner):
        def headers(self, method, path, ts_ms=None):
            seen.append((method, path))
            return super().headers(method, path, ts_ms)

    s = FakeSession()
    empty_account(s)
    KalshiHTTP(BASES["demo"], signer=Recorder(), session=s, min_gap=0, sleep=noop).get_all(
        "/portfolio/orders", "orders", {"status": "resting"})
    assert seen == [("GET", "/trade-api/v2/portfolio/orders")]
    assert s.calls[0]["params"] == {"status": "resting", "limit": 200}


def test_get_all_follows_cursors_and_fails_closed():
    s = FakeSession()
    s.add("GET", "/portfolio/fills", FakeResponse(200, {"fills": [{"fill_id": "a"}], "cursor": "c2"}),
          FakeResponse(200, {"fills": [{"fill_id": "b"}], "cursor": ""}))
    http = client(s)
    assert [f["fill_id"] for f in http.get_all("/portfolio/fills", "fills")] == ["a", "b"]
    assert "cursor" not in s.calls[0]["params"] and s.calls[1]["params"]["cursor"] == "c2"
    s.add("GET", "/portfolio/fills", FakeResponse(500, None))
    assert http.get_all("/portfolio/fills", "fills") is None


def test_reads_are_retried_after_server_errors():
    s = FakeSession()
    s.add("GET", "/portfolio/balance", FakeResponse(503, None), FakeResponse(200, {"balance_dollars": "1.0000"}))
    r, st = client(s).call("GET", "/portfolio/balance")
    assert (st, r.status_code, s.count("GET", "/portfolio/balance")) == ("ok", 200, 2)


def test_market_lookup():
    s = FakeSession({("GET", f"/markets/{TICKER}"): FakeResponse(200, {"market": market_record()}),
                     ("GET", "/markets/KXDOWN-1"): FakeResponse(502, None)})
    m = md(s)
    assert m.market(TICKER)["ticker"] == TICKER and m.market("KXNONE-1") is None
    with pytest.raises(LookupUnavailable):
        m.market("KXDOWN-1")
    assert s.count("GET", "/markets/KXDOWN-1") == 4
    assert all("KALSHI-ACCESS-KEY" not in c["headers"] for c in s.calls)      # public data is not signed


def test_fee_rate_follows_the_series_and_never_drops_below_standard():
    s = FakeSession({("GET", "/series/KXHI"): FakeResponse(200, {"series": {"fee_multiplier": 2}}),
                     ("GET", "/series/KXLO"): FakeResponse(200, {"series": {"fee_multiplier": 0.5}})})
    m = md(s)
    assert m.fee_rate({"event_ticker": "KXHI-26DEC31"}) == pytest.approx(0.14)
    assert m.fee_rate({"series_ticker": "KXHI"}) == pytest.approx(0.14) and s.count("GET", "/series/KXHI") == 1
    assert m.fee_rate({"event_ticker": "KXLO-26DEC31"}) == pytest.approx(0.07)
    assert m.fee_rate({"event_ticker": "KXNOSERIES-1"}) == pytest.approx(0.07)
    assert m.fee_rate({}) == pytest.approx(0.07)


def test_exchange_ready_checks_trading_and_the_clock():
    def status(payload, headers=None):
        return md(FakeSession({("GET", "/exchange/status"): FakeResponse(200, payload, headers)})).exchange_ready()

    assert md(FakeSession({("GET", "/exchange/status"): exchange_status_ok()})).exchange_ready() == (True, "ok")
    assert status({"trading_active": False}, {"Date": formatdate(usegmt=True)})[0] is False
    ok, why = status({"trading_active": True}, {"Date": formatdate(time.time() - 60, usegmt=True)})
    assert not ok and "fix the system clock" in why
    assert status({"trading_active": True})[0] is False                      # no Date header: clock unknown
    assert md(FakeSession()).exchange_ready() == (False, "exchange status unreadable")


# ------------------------------------------------------------------------------------------------ account state
def test_exchange_state_reads_the_account(tmp_path):
    s = FakeSession()
    s.add("GET", "/portfolio/balance", FakeResponse(200, {"balance": 5000, "balance_dollars": "50.0000"}))
    s.add("GET", "/portfolio/orders", FakeResponse(200, {"cursor": "", "orders": [
        {"order_id": "o1", "client_order_id": "c1", "ticker": TICKER, "outcome_side": "no", "book_side": "ask",
         "status": "resting", "yes_price_dollars": "0.3800", "no_price_dollars": "0.6200",
         "remaining_count_fp": "3.00"}]}))
    s.add("GET", "/portfolio/positions", FakeResponse(200, {"cursor": "", "event_positions": [], "market_positions": [
        {"ticker": "KXA-1", "position_fp": "-4.00", "market_exposure_dollars": "2.4000"},
        {"ticker": "KXB-1", "position_fp": "0.00", "market_exposure_dollars": "0.0000"}]}))
    s.add("GET", "/portfolio/settlements", FakeResponse(200, {"cursor": "", "settlements": [
        {"ticker": "KXC-1", "settled_time": "2026-12-11T10:00:00Z", "market_result": "no", "revenue_dollars": "0.0000",
         "yes_total_cost_dollars": "3.0000", "no_total_cost_dollars": "0.0000", "fee_cost": "0.0500"},
        {"ticker": "KXD-1", "settled_time": "2026-12-10T22:00:00Z", "market_result": "yes", "revenue_dollars": "9.0000",
         "yes_total_cost_dollars": "1.0000", "no_total_cost_dollars": "0.0000", "fee_cost": "0.0100"}]}))
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        base = {"side": "yes", "limit_price": 0.30, "count": 2}
        store.add_order({**base, "client_order_id": "local-1", "env": "demo", "mode": "auto", "ticker": "KXE-1",
                         "status": "unknown"})
        store.add_order({**base, "client_order_id": "paper-1", "env": "demo", "mode": "dry-run", "ticker": "KXF-1",
                         "status": "dry_run"})
        store.add_order({**base, "client_order_id": "live-1", "env": "live", "mode": "auto", "ticker": "KXG-1",
                         "status": "unknown"})
        st = exchange_state(client(s), store, "demo", now=NOW)
    assert st.cash_usd == 50.0 and st.source == "kalshi-demo"
    assert sorted((o.ticker, o.side, o.count, o.price, o.status) for o in st.open_orders) == [
        ("KXE-1", "yes", 2.0, 0.30, "unknown"), (TICKER, "no", 3.0, 0.62, "resting")]
    assert st.positions == (Position("KXA-1", "no", 4.0, 2.4),)
    assert st.realized_pnl_today_usd == pytest.approx(-3.05)                 # yesterday's settlement is left out
    assert s.calls[1]["params"]["status"] == "resting"


@pytest.mark.parametrize("broken", ["/portfolio/balance", "/portfolio/orders", "/portfolio/positions",
                                    "/portfolio/settlements"])
def test_exchange_state_fails_closed(tmp_path, broken):
    s = FakeSession()
    empty_account(s)
    s.add("GET", broken, FakeResponse(500, None))
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        with pytest.raises(StateUnavailable):
            exchange_state(client(s), store, "demo", now=NOW)


# ------------------------------------------------------------------------------------------------ reconciliation
def test_reconcile_syncs_orders_fills_settlements_and_positions(tmp_path):
    s = FakeSession()
    s.add("GET", "/portfolio/orders", FakeResponse(200, {"cursor": "", "orders": [
        {"order_id": "o-1", "client_order_id": "pmpe-a", "ticker": TICKER, "outcome_side": "yes", "book_side": "bid",
         "status": "executed", "fill_count_fp": "5.00", "remaining_count_fp": "0.00",
         "taker_fill_cost_dollars": "2.0000", "maker_fill_cost_dollars": "0.0000", "taker_fees_dollars": "0.0900",
         "maker_fees_dollars": "0.0000"}]}))
    s.add("GET", "/portfolio/fills", FakeResponse(200, {"cursor": "", "fills": [
        {"fill_id": "f-1", "order_id": "o-1", "ticker": TICKER, "outcome_side": "yes", "book_side": "bid",
         "count_fp": "5.00", "yes_price_dollars": "0.4000", "no_price_dollars": "0.6000", "is_taker": True,
         "created_time": "2026-12-11T13:00:05Z", "fee_cost": "0.0900"}]}))
    s.add("GET", "/portfolio/settlements", FakeResponse(200, {"cursor": "", "settlements": [
        {"ticker": TICKER, "market_result": "yes", "yes_count_fp": "5.00", "yes_total_cost_dollars": "2.0000",
         "no_count_fp": "0.00", "no_total_cost_dollars": "0.0000", "revenue_dollars": "5.0000",
         "settled_time": "2026-12-11T14:50:00Z", "fee_cost": "0.0900"}]}))
    s.add("GET", "/portfolio/positions", FakeResponse(200, {"cursor": "", "event_positions": [], "market_positions": [
        {"ticker": "KXOPEN-1", "position_fp": "3.00", "market_exposure_dollars": "1.2000",
         "realized_pnl_dollars": "0.0000", "fees_paid_dollars": "0.0300"}]}))
    s.add("GET", "/portfolio/balance", FakeResponse(200, {"balance": 10291, "balance_dollars": "102.9100"}))
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        def row(coid, ticker, status, minutes_ago, h):
            store.add_order({"client_order_id": coid, "env": "demo", "mode": "auto", "ticker": ticker, "side": "yes",
                             "limit_price": 0.40, "count": 5, "status": status, "max_risk_usd": 2.09,
                             "forecast_seq": 1, "forecast_hash": h,
                             "created_utc": iso(NOW - dt.timedelta(minutes=minutes_ago))})

        row("pmpe-a", TICKER, "unknown", 120, "h-a")         # found on Kalshi: filled
        row("pmpe-b", "KXB-1", "pending", 20, "h-b")         # missing for 20 min: not_found
        row("pmpe-c", "KXC-1", "unknown", 5, "h-c")          # missing for 5 min: still unknown
        out = reconcile_exchange(client(s), store, "demo", now=NOW)
        assert out["ok"] and out["balance_usd"] == pytest.approx(102.91)
        assert (out["orders_updated"], out["new_fills"], out["new_settlements"], out["positions"]) == (2, 1, 1, 1)
        rows = {r["client_order_id"]: r for r in store.orders()}
        a = rows["pmpe-a"]
        assert (a["status"], a["order_id"], a["fill_count"]) == ("filled", "o-1", 5.0)
        assert a["avg_fill_price"] == pytest.approx(0.40) and a["fees_usd"] == pytest.approx(0.09)
        assert rows["pmpe-b"]["status"] == "not_found" and rows["pmpe-c"]["status"] == "unknown"
        assert out["realized_pnl_today_usd"] == pytest.approx(2.91) and out["realized_pnl_total_usd"] == pytest.approx(2.91)
        (f,) = store.fills("demo")
        assert (f["side"], f["price"], f["count"], f["order_id"]) == ("yes", 0.40, 5.0, "o-1")
        assert [p["ticker"] for p in store.positions("demo")] == ["KXOPEN-1"]
        g = next(x for x in out["by_forecast"] if x["forecast_hash"] == "h-a")
        assert g["statuses"] == {"filled": 1} and g["contracts_filled"] == 5.0
        assert g["ticker_realized_pnl_usd"] == pytest.approx(2.91)
        again = reconcile_exchange(client(s), store, "demo", now=NOW)                  # idempotent
        assert (again["orders_updated"], again["new_fills"], again["new_settlements"]) == (0, 0, 0)
        assert again["realized_pnl_total_usd"] == pytest.approx(2.91)
        assert [r["kind"] for r in store.runs()] == ["reconcile", "reconcile"]


def test_reconcile_changes_nothing_when_a_read_fails(tmp_path):
    s = FakeSession()
    empty_account(s)
    s.add("GET", "/portfolio/fills", FakeResponse(500, None))
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        store.add_order({"client_order_id": "pmpe-x", "env": "demo", "mode": "auto", "ticker": TICKER, "side": "yes",
                         "limit_price": 0.40, "count": 5, "status": "pending",
                         "created_utc": iso(NOW - dt.timedelta(hours=1))})
        out = reconcile_exchange(client(s), store, "demo", now=NOW)
        assert out == {"ok": False, "env": "demo", "error": "a Kalshi read failed; nothing was changed"}
        assert store.orders()[0]["status"] == "pending"


def test_the_paper_book_settles_from_public_results(tmp_path):
    s = FakeSession({("GET", f"/markets/{TICKER}"): FakeResponse(200, {"market": market_record(status="finalized",
                                                                                               result="yes")})})
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        def row(coid, ticker, close):
            store.add_order({"client_order_id": coid, "env": "demo", "mode": "dry-run", "ticker": ticker,
                             "side": "yes", "limit_price": 0.40, "count": 5, "status": "dry_run", "max_risk_usd": 2.09,
                             "forecast_seq": 3, "forecast_hash": f"h-{coid}", "close_time": iso(close),
                             "created_utc": iso(NOW - dt.timedelta(days=1))})

        row("p1", TICKER, NOW - dt.timedelta(hours=1))
        row("p2", "KXLATER-1", NOW + dt.timedelta(days=1))
        before = paper_state(store, "demo", now=NOW)
        assert sorted(p.ticker for p in before.positions) == ["KXLATER-1", TICKER] and before.cash_usd is None
        out = reconcile_paper(md(s), store, "demo", now=NOW)
        assert (out["new_settlements"], out["awaiting_settlement"], out["intended_orders"]) == (1, 1, 2)
        # 5 YES at 0.40 with $0.09 fees, settled YES: 5.00 - 2.09 = +2.91
        assert out["realized_pnl_total_usd"] == pytest.approx(2.91) and out["realized_pnl_today_usd"] == pytest.approx(2.91)
        (st,) = store.settlements(mode="dry-run")
        assert (st["result"], st["revenue_usd"], st["cost_usd"], st["fee_usd"]) == (
            "yes", 5.0, pytest.approx(2.0), pytest.approx(0.09))
        g = next(x for x in out["by_forecast"] if x["forecast_hash"] == "h-p1")
        assert g["ticker_realized_pnl_usd"] == pytest.approx(2.91) and g["contracts_filled"] == 5.0
        after = paper_state(store, "demo", now=NOW)
        assert [p.ticker for p in after.positions] == ["KXLATER-1"]
        assert after.realized_pnl_today_usd == pytest.approx(2.91)
        again = reconcile_paper(md(s), store, "demo", now=NOW)
        assert again["new_settlements"] == 0 and s.count("GET", f"/markets/{TICKER}") == 1


def test_a_losing_paper_position_counts_towards_the_daily_loss(tmp_path):
    s = FakeSession({("GET", f"/markets/{TICKER}"): FakeResponse(200, {"market": market_record(status="finalized",
                                                                                               result="no")})})
    with ExecutionStore(tmp_path / "x.sqlite") as store:
        store.add_order({"client_order_id": "p1", "env": "demo", "mode": "dry-run", "ticker": TICKER, "side": "yes",
                         "limit_price": 0.40, "count": 20, "status": "dry_run", "max_risk_usd": 8.34,
                         "close_time": iso(NOW - dt.timedelta(hours=1))})
        reconcile_paper(md(s), store, "demo", now=NOW)
        state = paper_state(store, "demo", now=NOW)
        assert state.realized_pnl_today_usd == pytest.approx(-8.34) and state.positions == ()


def test_quote_from_a_market_record():
    q = Quote.from_market(market_record())
    assert (q.yes_bid, q.yes_ask, q.yes_ask_size, q.two_sided, q.mid) == (0.38, 0.40, 500.0, True, pytest.approx(0.39))
    assert dataclasses.replace(q, yes_bid=None).mid is None

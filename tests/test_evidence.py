"""Evidence briefs: strict schema, stale / failed-audit rejection, ingestion into a separate hash-chained ledger."""
import datetime as dt
import hashlib
import json
import os
import re

import pytest

from kalshi_fakes import TICKER, brief_dict, iso, market_record
from pmpe.cli import main as cli_main
from pmpe.core.special import expit, logit
from pmpe.evidence.ingest import (LookupUnavailable, aggregate_briefs, evidence_forecasts, ingest_inbox,
                                  latest_forecasts)
from pmpe.evidence.schema import (OPTIONAL, REQUIRED, SOURCE_FIELDS, BRIEF_ID_RE, DOMAIN_RE, SCHEMA_ID, TICKER_RE,
                                  BriefRejected, load_brief, parse_brief_json, parse_utc, validate_brief)
from pmpe.ledger import Ledger
from pmpe.paths import PUBLIC_LEDGER, REPO

NOW = dt.datetime(2026, 12, 11, 15, 0, tzinfo=dt.timezone.utc)


def reasons(obj, **kw):
    with pytest.raises(BriefRejected) as e:
        validate_brief(obj, now=kw.pop("now", NOW), **kw)
    return " | ".join(e.value.reasons)


# ------------------------------------------------------------------------------------------------ schema
def test_valid_brief_passes_and_is_content_hashed():
    d = brief_dict(NOW)
    b = validate_brief(d, now=NOW)
    assert (b.ticker, b.domain, b.p_estimate, b.ci_low, b.ci_high) == (TICKER, "macro", 0.62, 0.52, 0.71)
    assert b.rule_audit_passed is True and len(b.sources) == 1 and b.sources[0].url.startswith("https://")
    assert re.fullmatch(r"[0-9a-f]{64}", b.sha256)
    assert validate_brief(dict(reversed(list(d.items()))), now=NOW).sha256 == b.sha256   # key order irrelevant
    assert validate_brief({**d, "p_estimate": 0.63}, now=NOW).sha256 != b.sha256
    assert b.to_dict()["sources"][0]["summary"]


def test_example_brief_in_the_repo_is_valid():
    b = load_brief(REPO / "examples" / "evidence_brief.example.json", now=parse_utc("2026-12-11T16:00:00Z"))
    assert b.brief_id == "example-0001" and b.close_time == "2026-12-31T15:00:00Z"


@pytest.mark.parametrize("field", REQUIRED)
def test_every_required_field_is_required(field):
    d = brief_dict(NOW)
    del d[field]
    assert f"missing field(s): {field}" in reasons(d)


def test_unknown_fields_are_rejected():
    assert "unknown field(s): p_estimat" in reasons({**brief_dict(NOW), "p_estimat": 0.6})
    src = {**brief_dict(NOW)["sources"][0], "author": "x"}
    assert "sources[0] has unknown field(s): author" in reasons(brief_dict(NOW, sources=[src]))


@pytest.mark.parametrize("over, expected", [
    ({"p_estimate": "0.62"}, "p_estimate must be a JSON number"),
    ({"p_estimate": True}, "p_estimate must be a JSON number"),
    ({"p_estimate": 0.0}, "strictly between 0 and 1"),
    ({"p_estimate": 1.0}, "strictly between 0 and 1"),
    ({"p_estimate": 1.2, "ci_high": 1.0}, "strictly between 0 and 1"),
    ({"p_estimate": float("nan")}, "p_estimate must be finite"),
    ({"ci_low": 0.65}, "need ci_low <= p_estimate <= ci_high"),
    ({"ci_high": 0.6}, "need ci_low <= p_estimate <= ci_high"),
    ({"ci_low": -0.1}, "ci_low must be between 0 and 1"),
    ({"ci_high": 1.5}, "ci_high must be between 0 and 1"),
    ({"ticker": "kxtest-26dec31-t1"}, "ticker must be a Kalshi market ticker"),
    ({"ticker": ""}, "ticker must be a Kalshi market ticker"),
    ({"domain": "Macro"}, "domain must be a lower-case slug"),
    ({"rule_audit_passed": "true"}, "rule_audit_passed must be JSON true or false"),
    ({"rule_audit_passed": 1}, "rule_audit_passed must be JSON true or false"),
    ({"rule_notes": "   "}, "rule_notes must be a non-empty string"),
    ({"sources": []}, "sources must be a non-empty list"),
    ({"sources": "https://example.com"}, "sources must be a non-empty list"),
    ({"sources": [{"url": "ftp://example.com/x", "published_utc": "2026-12-11T10:00:00Z", "summary": "s"}]},
     "sources[0].url must be an http(s) URL"),
    ({"sources": [{"url": "https://example.com/x", "published_utc": "2026-12-11T10:00:00Z"}]},
     "sources[0] is missing summary"),
    ({"sources": [{"url": "https://example.com/x", "published_utc": "2026-12-11T14:30:00Z", "summary": "s"}]},
     "sources[0].published_utc is after the brief's created_utc"),
    ({"created_utc": "2026-12-11T14:00:00+01:00"}, "is not in UTC"),
    ({"created_utc": "2026-12-11T14:00:00"}, "is not in UTC"),
    ({"created_utc": "yesterday"}, "is not an ISO-8601 timestamp"),
    ({"created_utc": "2026-12-11T15:30:00Z"}, "created_utc is in the future"),
    ({"schema": "pmpe.evidence-brief/2"}, "schema must be"),
    ({"brief_id": "has space"}, "brief_id must be"),
    ({"close_time": "2026-12-31"}, "close_time"),
])
def test_bad_values_are_rejected(over, expected):
    assert expected in reasons(brief_dict(NOW, **over))


def test_failed_rule_audit_is_rejected():
    assert "rule_audit_passed is false" in reasons(brief_dict(NOW, rule_audit_passed=False))


def aged(hours: float) -> dict:
    d = brief_dict(NOW, created_utc=iso(NOW - dt.timedelta(hours=hours)))
    d["sources"][0]["published_utc"] = iso(NOW - dt.timedelta(hours=hours + 1))
    return d


def test_stale_briefs_are_rejected_with_a_configurable_max_age():
    assert "stale: created 25.0 h ago, more than the 24 h maximum" in reasons(aged(25))
    assert validate_brief(aged(23), now=NOW).ticker == TICKER
    assert "stale" in reasons(aged(3), max_age_hours=2)
    assert validate_brief(aged(3), now=NOW, max_age_hours=4)
    with pytest.raises(ValueError):
        validate_brief(aged(3), now=NOW, max_age_hours=0)


def test_every_problem_is_reported_at_once():
    msg = reasons(brief_dict(NOW, p_estimate=2, domain="X", rule_audit_passed=False))
    assert "p_estimate" in msg and "domain" in msg and "rule_audit_passed is false" in msg


def test_strict_json_parsing(tmp_path):
    with pytest.raises(ValueError):
        parse_brief_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        parse_brief_json('{"p_estimate": NaN}')
    f = tmp_path / "b.json"
    f.write_text('{"ticker": "X", "ticker": "Y"}', encoding="utf-8")
    with pytest.raises(BriefRejected, match="not valid JSON"):
        load_brief(f, now=NOW)
    f.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(BriefRejected, match="must be a JSON object"):
        load_brief(f, now=NOW)
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps(brief_dict(NOW)).encode())       # a byte-order mark is tolerated
    assert load_brief(f, now=NOW).ticker == TICKER


def test_json_schema_file_matches_the_validator():
    s = json.loads((REPO / "schemas" / "evidence-brief.schema.json").read_text(encoding="utf-8"))
    assert s["additionalProperties"] is False and s["properties"]["schema"]["const"] == SCHEMA_ID
    assert tuple(s["required"]) == REQUIRED
    assert set(s["properties"]) == set(REQUIRED) | set(OPTIONAL)
    item = s["properties"]["sources"]["items"]
    assert tuple(item["required"]) == SOURCE_FIELDS and item["additionalProperties"] is False
    assert s["properties"]["ticker"]["pattern"] == TICKER_RE.pattern
    assert s["properties"]["domain"]["pattern"] == DOMAIN_RE.pattern
    assert s["properties"]["brief_id"]["pattern"] == BRIEF_ID_RE.pattern
    assert s["properties"]["rule_audit_passed"]["const"] is True
    utc = re.compile(s["$defs"]["utc"]["pattern"])
    assert utc.match("2026-12-11T15:00:00Z") and utc.match("2026-12-11T15:00:00.25+00:00")
    assert not utc.match("2026-12-11T15:00:00+01:00")


# ------------------------------------------------------------------------------------------------ aggregation
def test_aggregation_counts_shared_evidence_once_by_default():
    one = aggregate_briefs([{"p_estimate": 0.62, "ci_low": 0.52, "ci_high": 0.71}])
    assert one["p"] == pytest.approx(0.62) and one["p_interval"] == pytest.approx([0.52, 0.71])
    two = aggregate_briefs([{"p_estimate": 0.6, "ci_low": 0.5, "ci_high": 0.7},
                            {"p_estimate": 0.7, "ci_low": 0.6, "ci_high": 0.8}], rho=1.0, prior=0.3)
    assert two["p"] == pytest.approx(float(expit((logit(0.6) + logit(0.7)) / 2)))      # prior irrelevant at rho 1
    assert two["k"] == 2 and two["weight_per_brief"] == pytest.approx(0.5)
    lp = float(logit(0.4))
    half = aggregate_briefs([{"p_estimate": 0.6, "ci_low": 0.5, "ci_high": 0.7}] * 2, rho=0.5, prior=0.4)
    assert half["p"] == pytest.approx(float(expit(lp + 2 * (float(logit(0.6)) - lp) / 1.5)))
    assert half["naive_llr"] > half["adjusted_llr"]
    with pytest.raises(ValueError):
        aggregate_briefs([{"p_estimate": 0.6, "ci_low": 0.5, "ci_high": 0.7}], rho=1.5)


# ------------------------------------------------------------------------------------------------ ingestion
def write(inbox, name, obj):
    inbox.mkdir(parents=True, exist_ok=True)
    p = inbox / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def lookup_returning(**kw):
    rec = market_record(**kw)
    return lambda ticker: {**rec, "ticker": ticker}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def test_ingest_records_a_brief_in_a_separate_chain(tmp_path):
    public_before = sha(PUBLIC_LEDGER)
    inbox, ledger = tmp_path / "inbox", tmp_path / "evidence" / "forecasts.jsonl"
    write(inbox, "a.json", brief_dict())
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(), settle_seconds=0)
    assert [a["file"] for a in rep["accepted"]] == ["a.json"] and not rep["rejected"]
    v = Ledger(ledger).verify()
    assert v["ok"] and v["records"] == 1
    r = evidence_forecasts(ledger)[0]
    assert r["event_id"] == TICKER and r["p"] == pytest.approx(0.62) and r["p_interval"] == [0.52, 0.71]
    assert r["extra"]["kind"] == "evidence_brief" and r["extra"]["brief"]["file"] == "a.json"
    assert r["market"]["mid"] == pytest.approx(0.39) and r["settlement"]["rule_audit_passed"] is True
    assert r["sources"][0]["url"] == "https://example.com/release" and r["question"] == "Test market"
    assert (inbox / "processed" / "a.json").exists() and not (inbox / "a.json").exists()
    assert latest_forecasts(ledger)[TICKER]["hash"] == r["hash"]
    assert sha(PUBLIC_LEDGER) == public_before                    # the public ledger is never written


def test_rejected_briefs_are_moved_with_their_reasons(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    stale = brief_dict(created_utc=iso(dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=30)))
    stale["sources"][0]["published_utc"] = iso(dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=31))
    write(inbox, "stale.json", stale)
    write(inbox, "audit.json", brief_dict(rule_audit_passed=False))
    (inbox / "broken.json").write_text("{not json", encoding="utf-8")
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(), settle_seconds=0)
    assert not rep["accepted"] and {r["file"] for r in rep["rejected"]} == {"stale.json", "audit.json", "broken.json"}
    why = json.loads((inbox / "rejected" / "stale.json.reasons.json").read_text(encoding="utf-8"))
    assert "stale" in why["reasons"][0]
    assert "rule_audit_passed is false" in (inbox / "rejected" / "audit.json.reasons.json").read_text(encoding="utf-8")
    assert not ledger.exists() or not Ledger(ledger).records()


def test_duplicate_briefs_are_not_counted_twice(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    b = brief_dict()
    write(inbox, "a.json", b)
    write(inbox, "b.json", b)
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(), settle_seconds=0)
    assert len(rep["accepted"]) == 1 and "duplicate" in rep["rejected"][0]["reasons"][0]
    assert len(Ledger(ledger).records()) == 1


def test_briefs_on_one_ticker_are_combined(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    write(inbox, "a.json", brief_dict(p_estimate=0.6, ci_low=0.5, ci_high=0.7))
    write(inbox, "b.json", brief_dict(p_estimate=0.7, ci_low=0.6, ci_high=0.8, brief_id="second"))
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(), settle_seconds=0)
    assert [a["briefs_combined"] for a in rep["accepted"]] == [1, 2]
    latest = latest_forecasts(ledger)[TICKER]
    assert latest["p"] == pytest.approx(float(expit((logit(0.6) + logit(0.7)) / 2)), abs=1e-6)
    assert len(latest["extra"]["components"]) == 2 and Ledger(ledger).verify()["ok"]


def test_rho_below_one_takes_llrs_relative_to_the_market_mid(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    write(inbox, "a.json", brief_dict(p_estimate=0.6, ci_low=0.5, ci_high=0.7))
    write(inbox, "b.json", brief_dict(p_estimate=0.6, ci_low=0.5, ci_high=0.7, brief_id="b"))
    ingest_inbox(inbox, ledger, market_lookup=lookup_returning(bid="0.38", ask="0.42"), rho=0.5, settle_seconds=0)
    lp = float(logit(0.40))
    expected = float(expit(lp + 2 * (float(logit(0.6)) - lp) / 1.5))
    assert latest_forecasts(ledger)[TICKER]["p"] == pytest.approx(expected, abs=1e-6)


def test_offline_ingestion_needs_close_time(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    future = iso(dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=3))
    write(inbox, "no_close.json", brief_dict())
    write(inbox, "with_close.json", brief_dict(close_time=future, brief_id="c"))
    rep = ingest_inbox(inbox, ledger, market_lookup=None, settle_seconds=0)
    assert [a["file"] for a in rep["accepted"]] == ["with_close.json"]
    assert "close time unknown" in rep["rejected"][0]["reasons"][0]
    assert evidence_forecasts(ledger)[0]["market"] is None and evidence_forecasts(ledger)[0]["close_time"] == future


def test_market_problems(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    write(inbox, "a.json", brief_dict())
    rep = ingest_inbox(inbox, ledger, market_lookup=lambda t: None, settle_seconds=0)
    assert "no market" in rep["rejected"][0]["reasons"][0]
    write(inbox, "b.json", brief_dict(brief_id="b"))
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(status="closed"), settle_seconds=0)
    assert "not open for trading" in rep["rejected"][0]["reasons"][0]
    write(inbox, "c.json", brief_dict(brief_id="c"))
    past = iso(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1))
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(close_time=past), settle_seconds=0)
    assert "market closed" in rep["rejected"][0]["reasons"][0]


def test_unreachable_kalshi_leaves_the_brief_for_the_next_run(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    write(inbox, "a.json", brief_dict())

    def down(ticker):
        raise LookupUnavailable("connection refused")

    rep = ingest_inbox(inbox, ledger, market_lookup=down, settle_seconds=0)
    assert not rep["accepted"] and not rep["rejected"] and "lookup failed" in rep["skipped"][0]["reason"]
    assert (inbox / "a.json").exists()


def test_files_still_being_written_wait_for_the_next_run(tmp_path):
    inbox, ledger = tmp_path / "inbox", tmp_path / "ev.jsonl"
    write(inbox, "a.json", brief_dict())
    write(inbox, "partial.json.tmp", {"not": "picked up"})
    rep = ingest_inbox(inbox, ledger, market_lookup=lookup_returning(), settle_seconds=3600)
    assert rep["skipped"][0]["file"] == "a.json" and (inbox / "a.json").exists()
    assert all(i["file"] != "partial.json.tmp" for k in ("accepted", "rejected", "skipped") for i in rep[k])


def test_the_public_ledger_is_refused(tmp_path):
    with pytest.raises(ValueError, match="public ledger"):
        ingest_inbox(tmp_path, PUBLIC_LEDGER)


def test_cli_ingest_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PMPE_HOME", str(tmp_path))
    inbox = tmp_path / "data" / "evidence_inbox"
    p = write(inbox, "a.json", brief_dict(close_time=iso(dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1))))
    old = p.stat().st_mtime - 60
    os.utime(p, (old, old))
    assert cli_main(["ingest-evidence", str(inbox), "--offline"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["accepted"][0]["ticker"] == TICKER
    assert Ledger(tmp_path / "data" / "evidence" / "forecasts.jsonl").verify()["ok"]

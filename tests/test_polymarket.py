"""Polymarket venue: bracket parsing, settlement, fees, matching to Kalshi and the price rule (no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from pmpe.data.polymarket_collect import event_rows
from pmpe.data.provenance import store_response
from pmpe.markets import polymarket as pm
from pmpe.markets.contracts import PolymarketFee, polymarket_fee_from_market
from pmpe.research import venues as v

HIGHER = ("If the reported value falls exactly between two brackets, then this market will resolve to the higher "
          "range bracket.")


def mk(label, i=0, desc="", prices=("0.5", "0.5"), statuses=()):
    return {"id": str(100 + i), "groupItemTitle": label, "description": desc, "question": label,
            "outcomes": json.dumps(["Yes", "No"]), "clobTokenIds": json.dumps([f"y{i}", f"n{i}"]),
            "outcomePrices": json.dumps(list(prices)), "umaResolutionStatuses": json.dumps(list(statuses))}


def event(labels, desc="", title="t", eid="1", end="2026-01-01T00:00:00Z"):
    return {"id": eid, "title": title, "description": desc, "endDate": end,
            "markets": [mk(lab, i, desc) for i, lab in enumerate(labels)]}


def grid(brs):
    return [(b.a, b.b) for b in brs]


# ----------------------------------------------------------------------------------------------- brackets
def test_cpi_point_brackets_and_tails():
    brs, why = pm.parse_brackets(event(["≥0.4%", "0.1%", "≤-0.1%", "0.0%", "0.2%", "0.3%"]), "cpi_mom")
    assert why is None
    assert grid(brs) == [(None, -1), (0, 0), (1, 1), (2, 2), (3, 3), (4, None)]
    assert brs[-1].yes_token == "y0"


def test_payroll_ranges_use_the_higher_bracket_rule():
    labels = ["<0k", "0k to 50k", "50k to 100k", "100k+"]
    brs, why = pm.parse_brackets(event(labels, HIGHER), "payrolls")
    assert why is None
    assert grid(brs) == [(None, -1), (0, 49), (50, 99), (100, None)]
    _, why = pm.parse_brackets(event(labels), "payrolls")          # no clause: the shared edge is ambiguous
    assert why.startswith("ambiguous boundary")


def test_gdp_ranges_with_unicode_dashes_and_negative_ranges():
    brs, why = pm.parse_brackets(event(["<1.0%", "1.0–1.5%", "1.5–2.0%", ">2.0%"], HIGHER), "gdp")
    assert why is None and grid(brs) == [(None, 9), (10, 14), (15, 19), (20, None)]
    brs, why = pm.parse_brackets(event(["<-2%", "-1% - (-2%)", "0% - (-1%)", ">0%"], HIGHER), "gdp")
    assert why is None and grid(brs) == [(None, -21), (-20, -11), (-10, -1), (0, None)]


def test_fed_buckets():
    brs, why = pm.parse_brackets(event(["No change", "25 bps decrease", "50+ bps decrease", "25 bps increase",
                                        "50+ bps increase"]), "fed")
    assert why is None and grid(brs) == [(None, -2), (-1, -1), (0, 0), (1, 1), (2, None)]


def test_incomplete_partitions_are_rejected():
    assert pm.parse_brackets(event(["0.1%", "0.3%", "≥0.4%", "≤0.0%"]), "cpi_mom")[1] == \
        "brackets do not tile the published grid"
    assert pm.parse_brackets(event(["0.1%", "0.2%"]), "cpi_mom")[1] == "brackets do not cover both tails"
    assert pm.parse_brackets(event(["Other", "0.2%"]), "cpi_mom")[1].startswith("unparseable label")


# ----------------------------------------------------------------------------------------------- Kalshi propositions
@pytest.mark.parametrize("fam,strike,expect", [("cpi_mom", 0.2, (3, None)), ("cpi_yoy", 4.099999, (42, None)),
                                               ("u3", 4.3, (44, None)), ("payrolls", 200.0, (201, None)),
                                               ("payrolls", 199.999, (200, None)), ("gdp", -0.5, (-4, None))])
def test_kalshi_threshold_propositions(fam, strike, expect):
    assert pm.kalshi_proposition(fam, strike=strike) == expect


@pytest.mark.parametrize("label,expect", [("Fed maintains rate", (0, 0)), ("No change", (0, 0)),
                                          ("Cut 25bps", (-1, -1)), ("Cut >25bps", (None, -2)),
                                          ("Hike 25bps", (1, 1)), ("Hike >25bps", (2, None)), ("Emergency", None)])
def test_kalshi_fed_propositions(label, expect):
    assert pm.kalshi_proposition("fed", label=label) == expect


def test_replicate_exact_edge1_straddle_empty():
    brs, _ = pm.parse_brackets(event(["≤-0.1%", "0.0%", "0.1%", "0.2%", "0.3%", "≥0.4%"]), "cpi_mom")
    u, why = pm.replicate(brs, (3, None))
    assert why == "exact" and [b.label for b in u] == ["0.3%", "≥0.4%"]
    assert pm.replicate(brs, (5, None)) == (None, "edge1")
    assert pm.replicate(brs, (6, None)) == (None, "straddle")
    fed, _ = pm.parse_brackets(event(["50+ bps decrease", "25 bps decrease", "No change", "25+ bps increase"]), "fed")
    assert pm.replicate(fed, (None, -2))[1] == "exact"
    assert pm.replicate(fed, (1, 1))[1] == "straddle"                   # "25+" holds hikes above 25 bp too
    assert pm.replicate(fed, (3, 3))[1] == "straddle"


def test_near_union_for_payrolls():
    brs, _ = pm.parse_brackets(event(["<0k", "0k to 50k", "50k to 100k", "100k+"], HIGHER), "payrolls")
    assert pm.replicate(brs, (101, None)) == (None, "edge1")
    assert [b.label for b in v.near_union(brs, (101, None))] == ["100k+"]
    assert [b.label for b in v.near_union(brs, (51, None))] == ["50k to 100k", "100k+"]
    assert v.near_union(brs, (60, None)) is None
    assert v.near_union(brs, (None, 10)) is None


# ----------------------------------------------------------------------------------------------- settlement, fees
@pytest.mark.parametrize("prices,statuses,status,value", [
    (("1", "0"), ("proposed", "resolved"), "yes", 1.0),
    (("0", "1"), ("resolved",), "no", 0.0),
    (("0.5", "0.5"), ("resolved",), "fifty_fifty", 0.5),
    (("0.37", "0.63"), ("resolved",), "price", 0.37),
    (("0.8", "0.2"), ("proposed",), "unresolved", None),
    (("0.6", "0.6"), ("resolved",), "unresolved", None),
    (("1", "0"), (), "unresolved", None)])
def test_settlement(prices, statuses, status, value):
    s = pm.settlement(mk("x", prices=prices, statuses=statuses))
    assert s["status"] == status and s["yes_value"] == value


def test_settlement_reads_the_single_status_field():
    m = mk("x", prices=("0", "1"), statuses=("proposed",))
    assert pm.settlement(m)["status"] == "unresolved"
    m["umaResolutionStatus"] = "resolved"                               # automatically resolved market
    assert pm.settlement(m) == {"status": "no", "yes_value": 0.0}


def test_polymarket_fee():
    f = PolymarketFee(rate=0.01)
    assert f.taker(0.5, 100) == pytest.approx(0.25)
    assert f.taker(0.03, 1) == pytest.approx(0.00029)                  # 0.000291 rounded to 5 decimals
    assert f.taker(0.0004, 1) == 0.0                                    # below the smallest USDC unit
    assert PolymarketFee(rate=0.0).taker(0.5, 100) == 0.0
    assert polymarket_fee_from_market({"feesEnabled": True, "feeSchedule": {"rate": 0.01, "exponent": 1}}).rate == 0.01
    assert polymarket_fee_from_market({"feesEnabled": False, "feeSchedule": {"rate": 0.05}}).rate == 0.0
    assert polymarket_fee_from_market({}).rate == 0.0


# ----------------------------------------------------------------------------------------------- events
def test_event_period_uses_title_then_end_date():
    assert pm.event_period({"title": "How many jobs added in November?", "endDate": "2024-12-06T12:00:00Z",
                            "description": "jobs added in November 2025"}, "payrolls") == "2024-11"
    assert pm.event_period({"title": "December Inflation US - Monthly", "endDate": "2027-01-13T00:00:00Z"},
                           "cpi_mom") == "2026-12"
    assert pm.event_period({"title": "Fed Decision in January?", "endDate": "2027-01-27T00:00:00Z"}, "fed") == "2027-01"
    assert pm.event_period({"title": "March 2025 Unemployment Rate", "endDate": "2025-04-04T00:00:00Z"}, "u3") == "2025-03"
    assert pm.event_period({"title": "US GDP growth in Q3 2026?"}, "gdp") == "2026Q3"
    assert pm.event_period({"title": "GDP growth in 2026?"}, "gdp") is None


def test_classify_event():
    assert pm.classify_event({"title": "Fed decision in March?"}, "fomc") == "fed"
    assert pm.classify_event({"title": "Fed dissent in March?"}, "fomc") is None
    assert pm.classify_event({"title": "US GDP growth in Q3 2026?"}, "gdp-quarterly") == "gdp"
    assert pm.classify_event({"title": "US GDP growth in 2026?"}, "gdp-quarterly") is None
    assert pm.classify_event({"title": "November Inflation", "description": "the 12 month change"},
                             "us-monthly-inflation") == "cpi_yoy"
    assert pm.classify_event({"title": "Core CPI MoM December"}, "core-cpi-mom") == "core_mom"
    assert pm.classify_event({"title": "Canada unemployment rate in May?"}, "unemployment") is None
    assert pm.classify_event({"title": "May Unemployment Rate"}, "unemployment") == "u3"


def test_event_rows_flags_partitions_and_companions():
    good = event(["≤-0.1%", "0.0%", "≥0.1%"], title="May Inflation US - Monthly (Higher Brackets)",
                 end="2026-06-10T00:00:00Z")
    good["description"] = "the one-month change"
    bad = event(["0.1%", "0.2%"], title="June Inflation US - Monthly", eid="2", end="2026-07-14T00:00:00Z")
    ev, br = event_rows([good, bad], "us-monthly-inflation")
    assert [e["partition_ok"] for e in ev] == [True, False]
    assert ev[0]["companion"] and ev[0]["period"] == "2026-05" and ev[0]["family"] == "cpi_mom"
    assert len(br) == 3 and {b["settlement_status"] for b in br} == {"unresolved"}


# ----------------------------------------------------------------------------------------------- client, provenance
def test_store_response_writes_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("PMPE_DATA", str(tmp_path))
    p = store_response(b'{"a": 1}', "https://example.org/x", "polymarket", "gamma/x.json")
    assert p.read_bytes() == b'{"a": 1}'
    prov = json.loads((tmp_path / "raw" / "polymarket" / "gamma" / "x.json.prov.json").read_text(encoding="utf-8"))
    import hashlib
    assert prov["sha256"] == hashlib.sha256(b'{"a": 1}').hexdigest() and prov["bytes"] == 8
    log = (tmp_path / "raw" / "FETCH_LOG.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["url"] == "https://example.org/x"


def test_price_history_pages_and_windows(monkeypatch):
    c = pm.PolymarketClient()
    calls = []

    def fake_get(base, path, params, name, retries=6):
        calls.append(dict(params))
        if params.get("cursor"):
            return {"data": [{"timestamp": 2_000_000_000_000, "price": 0.2, "resolution_seconds": 10800},
                             {"timestamp": 2_000_010_800_000, "price": 1.0, "resolution_seconds": 0}],
                    "pagination": {"has_more": False}}, name
        return ({"data": [{"timestamp": params["start"], "price": 0.1}],
                 "pagination": {"has_more": params["start"] == 0, "next_cursor": "c1"}}, name)

    monkeypatch.setattr(c, "get", fake_get)
    pts, paths = c.price_history("tok", 0, 20 * 86400)
    assert (0, 0.1) in pts and (2_000_000_000, 0.2) in pts             # millisecond stamps become seconds
    assert all(p != 1.0 for _, p in pts)                                # the final observation is dropped
    assert calls[1]["cursor"] == "c1"
    assert all(cl["end"] - cl["start"] <= pm.MAX_HISTORY_WINDOW_S for cl in calls)
    assert calls[-1]["end"] == 20 * 86400 + 1                           # end is exclusive on the API
    assert len(paths) == len(calls) == 3


def test_price_at():
    pts = [(100, 0.1), (200, 0.2), (300, 0.3)]
    assert pm.price_at(pts, 250, 100) == (0.2, 50)
    assert pm.price_at(pts, 250, 40) == (None, None)
    assert pm.price_at(pts, 50, 100) == (None, None)
    assert pm.price_at(pts, 300, 0) == (0.3, 0)


# ----------------------------------------------------------------------------------------------- study V pieces
def test_gdp_quarter():
    q = [v.gdp_quarter(pd.Timestamp(d, tz="UTC")) for d in ("2026-01-29", "2026-04-30", "2025-12-23", "2026-07-30")]
    assert q == ["2025Q4", "2026Q1", "2025Q3", "2026Q2"]


def _brackets(prices_yes=None):
    brs, _ = pm.parse_brackets(event(["≤0.1%", "0.2%", "≥0.3%"]), "cpi_mom")
    for b in brs:
        b.market = {"yes_token": b.yes_token, "settlement_status": "no", "settlement_yes_value": 0.0}
    return brs


def test_poly_prob_normalises_and_filters():
    brs = _brackets()
    T = 1000
    px = {(b.market["yes_token"], T): [(T - 3600, p)] for b, p in zip(brs, (0.2, 0.3, 0.55))}
    r = v.poly_prob(brs, ["≥0.3%"], T, px)
    assert r["poly_status"] == "ok" and r["p_poly"] == pytest.approx(0.55 / 1.05) and r["poly_age_h"] == 1.0
    px2 = dict(px)
    px2[(brs[0].market["yes_token"], T)] = [(T - 80 * 3600, 0.2)]      # older than 72 h
    assert v.poly_prob(brs, ["≥0.3%"], T, px2)["poly_status"] == "missing price"
    px3 = {k: [(T, 0.5)] for k in px}
    assert v.poly_prob(brs, ["≥0.3%"], T, px3)["poly_status"] == "bracket sum outside band"


def test_union_settlement():
    brs = _brackets()
    brs[2].market.update(settlement_status="yes", settlement_yes_value=1.0)
    assert v.union_settlement(brs, ["0.2%", "≥0.3%"]) == ("resolved", 1.0)
    assert v.union_settlement(brs, ["≤0.1%"]) == ("resolved", 0.0)
    for b in brs:
        b.market.update(settlement_status="fifty_fifty", settlement_yes_value=0.5)
    assert v.union_settlement(brs, ["0.2%", "≥0.3%"]) == ("fractional", 1.0)
    brs[0].market["settlement_status"] = "unresolved"
    assert v.union_settlement(brs, ["≤0.1%"]) == ("unresolved", None)


def test_match_prefers_main_event_and_limits_near_matches():
    main, _ = pm.parse_brackets(event(["≤0.1%", "0.2%", "≥0.3%"]), "cpi_mom")
    comp, _ = pm.parse_brackets(event(["≤0.3%", "0.4%", "≥0.5%"]), "cpi_mom")
    pay, _ = pm.parse_brackets(event(["<0k", "0k to 50k", "50k+"], HIGHER), "payrolls")
    gdp, _ = pm.parse_brackets(event(["<1.0%", "1.0–1.5%", ">1.5%"], HIGHER), "gdp")
    groups = {"m": main, "c": comp, "p": pay, "g": gdp}
    ev = pd.DataFrame([
        {"event_id": "c", "family": "cpi_mom", "period": "2026-05", "companion": True, "title": "C", "end_date": None},
        {"event_id": "m", "family": "cpi_mom", "period": "2026-05", "companion": False, "title": "M", "end_date": None},
        {"event_id": "p", "family": "payrolls", "period": "2026-05", "companion": False, "title": "P",
         "end_date": None},
        {"event_id": "g", "family": "gdp", "period": "2026Q1", "companion": False, "title": "G", "end_date": None}])
    close = pd.Timestamp("2026-06-10 12:29", tz="UTC")
    rows = [("a", "cpi_mom", "2026-05", (3, None)), ("b", "cpi_mom", "2026-05", (5, None)),
            ("c", "cpi_mom", "2026-05", (2, None)), ("d", "payrolls", "2026-05", (51, None)),
            ("e", "gdp", "2026Q1", (11, None)), ("f", "u3", "2026-05", (40, None))]
    k = pd.DataFrame([{"ticker": t, "event_ticker": t, "series": "S", "family": f, "period": p, "close": close,
                       "T": close - pd.Timedelta(hours=24), "y": 1.0, "strike": np.nan, "prop": prop}
                      for t, f, p, prop in rows])
    m = v.match(k, ev, groups).set_index("ticker")
    assert m.loc["a", "pm_event_id"] == "m" and m.loc["a", "match"] == "exact"
    assert m.loc["b", "pm_event_id"] == "c" and json.loads(m.loc["b", "union"]) == ["≥0.5%"]   # companion only here
    assert m.loc["c", "match"] == "exact" and m.loc["c", "pm_event_id"] == "m"
    assert m.loc["d", "match"] == "edge1" and json.loads(m.loc["d", "union"]) == ["50k+"]
    assert pd.isna(m.loc["e", "match"]) and m.loc["e", "reason"] == "edge1"                  # GDP: no near-matches
    assert m.loc["f", "reason"] == "no Polymarket event"


def test_hypothesis_tests_run_on_synthetic_pairs():
    rng = np.random.default_rng(0)
    n = 400
    pk = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < pk).astype(float)
    pp = np.clip(pk + rng.normal(0, 0.15, n), 0.01, 0.99)
    rel = rng.integers(0, 60, n)
    d = pd.DataFrame({"y": y, "pk": pk, "pp": pp, "release": [f"r{r:02d}" for r in rel],
                      "close": pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(rel, unit="D")})
    h = v.hypothesis_tests(d)
    assert [x["id"] for x in h] == ["V-H1", "V-H2", "V-H3"]
    assert all(0 <= x["p_holm"] <= 1 for x in h)
    assert h[0]["mean_diff_kalshi_minus_polymarket"] < 0               # the noisier venue loses on log loss
    assert h[2]["p_one_sided"] < 0.05                                   # the true probabilities carry information

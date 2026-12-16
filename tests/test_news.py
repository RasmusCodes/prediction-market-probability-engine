"""Public news as evidence: parsing, point in time, stories and every discount (no network)."""
import json
import math
from pathlib import Path

import pytest

from pmpe import news
from pmpe.core.aggregation import grouped_evidence_llr
from pmpe.core.special import expit, logit

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
<item><title>Fed holds rates steady</title><link>https://www.example.org/a</link>
<pubDate>Tue, 08 Dec 2026 19:00:00 GMT</pubDate></item>
<item><title>Undated item</title><link>https://example.org/b</link></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom</title>
<entry><title>CPI preview: economists expect 0.2%</title><link rel="alternate" href="https://news.example.com/x"/>
<published>2026-12-08T12:30:00-05:00</published></entry></feed>"""

GDELT = json.dumps({"articles": [
    {"url": "https://a.example/1", "title": "Prices Dip In November , Still Higher For Year | Station One",
     "seendate": "20261210T150000Z", "domain": "a.example"},
    {"url": "https://b.example/2", "title": "Prices Dip In November , Still Higher For Year",
     "seendate": "20261210T150000Z", "domain": "b.example"},
    {"url": "https://c.example/3", "title": "Economists expect November CPI to rise 0.2%",
     "seendate": "20261208T140000Z", "domain": "c.example"}]}).encode()


def _items(*specs):
    """(title, lr, published) triples -> items."""
    return [{"id": str(i), "title": t, "lr": lr, "published_utc": p} for i, (t, lr, p) in enumerate(specs)]


def test_parse_time_formats():
    want = "2026-12-08T17:30:00Z"
    for s in ["2026-12-08T17:30:00Z", "2026-12-08T12:30:00-05:00", "Tue, 08 Dec 2026 17:30:00 GMT",
              "20261208T173000Z", "2026-12-08T17:30:00"]:
        assert news._iso(news.parse_time(s)) == want, s
    assert news.parse_time("not a date") is None and news.parse_time(None) is None and news.parse_time("") is None


def test_parse_rss_and_atom():
    r = news.parse_rss(RSS, "https://example.org/feed")
    assert [x["title"] for x in r] == ["Fed holds rates steady", "Undated item"]
    assert r[0]["published_utc"] == "2026-12-08T19:00:00Z" and r[0]["publisher"] == "example.org"
    assert r[1]["published_utc"] is None and len(r[0]["raw_sha256"]) == 64
    a = news.parse_rss(ATOM)
    assert len(a) == 1 and a[0]["url"] == "https://news.example.com/x"
    assert a[0]["published_utc"] == "2026-12-08T17:30:00Z"


def test_parse_gdelt_and_non_json_errors():
    g = news.parse_gdelt(GDELT, "q")
    assert len(g) == 3 and g[0]["publisher"] == "a.example" and g[2]["published_utc"] == "2026-12-08T14:00:00Z"
    with pytest.raises(ValueError, match="did not return JSON"):
        news.parse_gdelt(b"Please limit requests to one every 5 seconds", "q")


def test_gdelt_url_window_checks():
    u = news.gdelt_url('"consumer price index"', "2026-12-02T00:00Z", "2026-12-09T15:30Z", 999)
    assert "startdatetime=20261202000000" in u and "enddatetime=20261209153000" in u and "maxrecords=250" in u
    with pytest.raises(ValueError):
        news.gdelt_url("q", "2026-12-09", "2026-12-02")


def test_point_in_time_is_strict_and_drops_undated():
    items = news.parse_gdelt(GDELT, "q") + news.parse_rss(RSS)
    kept, info = news.point_in_time(items, "2026-12-10T15:00:00Z")
    # the two articles seen exactly at the forecast time report the outcome and must go
    assert info == {"as_of": "2026-12-10T15:00:00Z", "kept": 2, "dropped_published_at_or_after": 2,
                    "dropped_undated": 1}
    assert {x["title"] for x in kept} == {"Economists expect November CPI to rise 0.2%", "Fed holds rates steady"}
    with pytest.raises(ValueError):
        news.point_in_time(items, "yesterday")


def test_title_words_drop_site_names_and_stop_words():
    w = news.title_words("Prices Dip In November , Still Higher For Year | Newstalk 1400")
    assert w == frozenset({"prices", "dip", "november", "still", "higher", "year"})
    assert news.title_words("Fed holds rates - Reuters") == news.title_words("Fed holds rates")
    assert news.jaccard(frozenset(), frozenset()) == 0.0


def test_syndicated_copies_form_one_story():
    g = news.parse_gdelt(GDELT, "q")
    assert news.cluster_stories(g) == [0, 0, 1]
    assert news.cluster_stories(g, threshold=1.01) == [0, 1, 2]  # nothing joins above a similarity of 1


def test_copies_of_one_story_count_once_when_rho_is_one():
    items = _items(*[("Prices dip in November", 2.0, "2026-12-08T10:00:00Z")] * 3)
    ev = news.news_evidence(items, rho_story=1.0)
    assert ev["n_stories"] == 1 and ev["stories"][0]["k"] == 3
    assert ev["naive_llr"] == pytest.approx(3 * math.log(2))
    assert ev["news_llr"] == pytest.approx(math.log(2))
    assert ev["double_count"] == pytest.approx(2 * math.log(2))
    assert ev["stories"][0]["effective_items"] == pytest.approx(1.0)


def test_story_discount_is_grouped_evidence():
    items = _items(*[("Prices dip in November", 2.0, None)] * 3)
    ev = news.news_evidence(items, rho_story=0.9)
    ref = grouped_evidence_llr([{"llr": math.log(2), "group": "s", "rho": 0.9}] * 3)
    assert ev["news_llr"] == pytest.approx(ref["total_llr"]) == pytest.approx(3 * math.log(2) / 2.8)


def test_independent_stories_add_and_rho_between_discounts_them():
    items = _items(("Prices dip in November", 2.0, None), ("Fed signals a pause in January", 3.0, None))
    assert news.news_evidence(items)["news_llr"] == pytest.approx(math.log(6))
    ev = news.news_evidence(items, rho_between=1.0)
    assert ev["n_stories_assessed"] == 2 and ev["news_llr"] == pytest.approx(math.log(6) / 2)


def test_unassessed_items_carry_no_weight():
    items = [{"id": "a", "title": "Prices dip in November"}, {"id": "b", "title": "Fed signals a pause"}]
    ev = news.news_evidence(items)
    assert ev["assessed"] == 0 and ev["n_stories"] == 2 and ev["news_llr"] == 0.0 and ev["naive_llr"] == 0.0


def test_item_llr_variants_and_errors():
    assert news.item_llr({"lr": 4}) == pytest.approx(math.log(4))
    assert news.item_llr({"llr": -0.5}) == -0.5
    assert news.item_llr({"p_e_yes": 0.6, "p_e_no": 0.3}) == pytest.approx(math.log(2))
    assert news.item_llr({"title": "x"}) is None
    for bad in ({"lr": 0}, {"p_e_yes": 0.0, "p_e_no": 0.5}, {"llr": float("inf")}):
        with pytest.raises(ValueError):
            news.item_llr(bad)
    with pytest.raises(ValueError):
        news.news_evidence([], rho_story=1.5)


def test_market_overlap_discount_and_starting_points():
    items = _items(("Prices dip in November", 4.0, "2026-12-08T10:00:00Z"))
    res = news.combine(items, as_of="2026-12-09T15:30:00Z", market_mid=0.4)
    assert res["already_priced"] == news.ALREADY_PRICED_DEFAULT == 0.95
    assert res["posterior"] == pytest.approx(float(expit(logit(0.4) + 0.05 * math.log(4))))
    assert news.combine(items, market_mid=0.4, already_priced=1.0)["posterior"] == pytest.approx(0.4)
    full = news.combine(items, prior=0.4)
    assert full["already_priced"] == 0.0 and full["posterior"] == pytest.approx(float(expit(logit(0.4) + math.log(4))))
    late = news.combine(items, as_of="2026-12-08T10:00:00Z", prior=0.4)  # published at the forecast time: dropped
    assert late["point_in_time"]["kept"] == 0 and late["posterior"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        news.combine(items)


def test_cli_combine(tmp_path, capsys):
    p = tmp_path / "items.json"
    p.write_text(json.dumps(_items(*[("Prices dip in November", 2.0, "2026-12-08T10:00:00Z")] * 2)),
                 encoding="utf-8")
    assert news.main(["combine", str(p), "--as-of", "2026-12-09T15:30Z", "--prior", "0.5", "--rho-story", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["point_in_time"]["kept"] == 2 and out["posterior"] == pytest.approx(2 / 3)
    assert out["posterior_naive"] == pytest.approx(0.8)


def test_api_news_combine():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from pmpe.api.app import app
    c = TestClient(app)
    body = {"items": _items(("Prices dip in November", 2.0, "2026-12-08T10:00:00Z")), "prior": 0.5,
            "as_of": "2026-12-09T15:30:00Z"}
    r = c.post("/news/combine", json=body)
    assert r.status_code == 200 and r.json()["posterior"] == pytest.approx(2 / 3)
    assert c.post("/news/combine", json={"items": []}).status_code == 422


def test_shipped_example_is_point_in_time_and_clustered():
    """results/news/example.json, shown in the terminal: kept items predate the forecast, dropped ones do not, the
    stories are what cluster_stories gives, and the counts add up."""
    path = Path(__file__).resolve().parents[1] / "results" / "news" / "example.json"
    if not path.exists():
        pytest.skip("example not built")
    ex = json.loads(path.read_text(encoding="utf-8"))
    as_of = news.parse_time(ex["event"]["as_of"])
    assert all(news.parse_time(it["published_utc"]) < as_of for it in ex["items"])
    assert all(news.parse_time(d["published_utc"]) >= as_of for d in ex["dropped_examples"])
    assert [it["story"] for it in ex["items"]] == news.cluster_stories(ex["items"], ex["threshold"])
    pit = ex["point_in_time"]
    assert pit["kept"] == len(ex["items"])
    assert pit["kept"] + pit["dropped_published_at_or_after"] + pit["dropped_undated"] == pit["n_fetched"]
    assert len(ex["stories"]) == max(it["story"] for it in ex["items"]) + 1

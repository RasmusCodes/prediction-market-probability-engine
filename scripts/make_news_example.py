"""Build results/news/example.json: real headlines from before one live-ledger forecast, filtered and clustered.

The terminal's news panel uses it to show the point-in-time filter and story clustering on real data. The event is the
November 2026 headline-CPI market (month on month) whose quote was nearest 50% when the ledger recorded its forecasts;
the news is GDELT's article list for "consumer price index" from 2 December up to that moment. Only titles, links,
publishers and times are kept. Re-running reuses the cached download in data/raw/news/ (provenance beside it).

    python scripts/make_news_example.py
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from pmpe import news
from pmpe.ledger import Ledger

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "news" / "example.json"
QUERY = '"consumer price index" sourcelang:english'
START = "2026-12-02T00:00:00Z"
SERIES = "KXCPI-26NOV-"
THRESHOLD = 0.6


def pick_event() -> dict:
    recs = Ledger(REPO / "ledger" / "forecasts.jsonl").records()
    res = {r["event_id"]: r for r in recs if r["type"] == "resolution"}
    cands = [r for r in recs if r["type"] == "forecast" and r["event_id"].startswith(SERIES)
             and (r.get("market") or {}).get("mid") is not None]
    if not cands:
        raise SystemExit(f"no quoted {SERIES} forecast in the ledger")
    r = min(cands, key=lambda x: (abs(x["market"]["mid"] - 0.5), x["event_id"]))
    out = {"ticker": r["event_id"], "question": r.get("question"), "close_time": r["close_time"], "as_of": r["ts"],
           "seq": r["seq"], "model_p": r["p"], "market_mid": r["market"]["mid"], "bid": r["market"].get("bid"),
           "ask": r["market"].get("ask")}
    if r["event_id"] in res:
        out |= {"outcome": res[r["event_id"]]["outcome"], "settlement": res[r["event_id"]].get("detail")}
    return out


def main():
    ev = pick_event()
    env = news.fetch_gdelt(QUERY, START, ev["as_of"], max_records=250)
    items = sorted(env["items"], key=lambda x: (x.get("published_utc") or "", x["id"]))
    kept, pit = news.point_in_time(items, ev["as_of"])
    late = [x for x in items if x.get("published_utc") and x["published_utc"] >= pit["as_of"]]
    story = news.cluster_stories(kept, THRESHOLD)
    for it, s in zip(kept, story):
        it["story"] = s
    stories = []
    for s in range(max(story) + 1 if story else 0):
        mem = [it for it in kept if it["story"] == s]
        stories.append({"story": s, "k": len(mem), "first_published": mem[0]["published_utc"],
                        "titles": [m["title"] for m in mem], "publishers": [m["publisher"] for m in mem]})
    out = {"schema": "pmpe.news-example/1",
           "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "event": ev, "source": "GDELT DOC 2.0 API (article list)", "query": QUERY, "window": [START, ev["as_of"]],
           "fetched": env["fetched"], "point_in_time": {**pit, "n_fetched": env["n_fetched"]},
           "dropped_examples": [{k: x[k] for k in ("title", "publisher", "published_utc", "url")} for x in late[-6:]],
           "threshold": THRESHOLD, "already_priced_default": news.ALREADY_PRICED_DEFAULT,
           "items": [{k: it.get(k) for k in ("id", "title", "url", "publisher", "published_utc", "story")}
                     for it in kept],
           "stories": stories}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {env['n_fetched']} fetched, {pit['kept']} before {pit['as_of']}, "
          f"{pit['dropped_published_at_or_after']} at or after it, {pit['dropped_undated']} undated; "
          f"{len(stories)} stories, largest {max((s['k'] for s in stories), default=0)} copies; event {ev['ticker']}")


if __name__ == "__main__":
    main()

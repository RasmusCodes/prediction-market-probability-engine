"""Public news as an evidence input: fetch, keep only what was public in time, merge copies, count it once.

    python -m pmpe.news fetch gdelt --query '"consumer price index"' --start 2026-12-02T00:00Z --end 2026-12-09T15:30Z \
        --out news.json
    python -m pmpe.news fetch rss --url https://www.federalreserve.gov/feeds/press_all.xml --out fed.json
    python -m pmpe.news combine news.json --as-of 2026-12-09T15:30Z --market-mid 0.35

The pipeline, with the reasoning in docs/tutorial/07_correlated_sources.md:

1. Sources that need no key: any RSS 2.0 or Atom feed (agency press releases, publishers' feeds) and the GDELT DOC 2.0
   article list, which indexes worldwide online news. Each download goes through ``data.provenance.fetch`` (URL,
   retrieval time, SHA-256). Only titles, links, publishers and times are kept, never article text. Items collected
   by hand can be given as a JSON file instead (the functional alternative when no network is available).
2. Point in time: an item counts only if it was published strictly before the forecast time ``as_of``. Search APIs
   do not guarantee their date windows (GDELT returned articles published after the requested end, some reporting the
   outcome), so the filter is applied here, and items without a readable time are dropped.
3. Stories: syndicated copies of one report are one piece of evidence. A title is reduced to its set of content words,
   and titles whose Jaccard similarity is at least ``threshold`` join one story (single linkage).
4. Evidence: a reader gives an item a likelihood ratio LR = P(item | YES) / P(item | NO), as ``lr``, ``llr`` = ln LR,
   or ``p_e_yes`` and ``p_e_no``; unassessed items are listed but carry no weight. The assessed copies of one story
   form a dependence group with correlation ``rho_story``, so k copies count as k / (1 + (k - 1) rho) items, and the
   stories form one group with correlation ``rho_between`` (``core.aggregation.grouped_evidence_llr`` at both levels).
5. Overlap with the market: news is public, and a market price already reflects public information. When the market
   mid is the starting point, only the share 1 - ``already_priced`` of the news log-likelihood ratio is added. The
   default 0.95 comes from study M, where public nowcasts kept a weight of 0.049 next to Kalshi prices; no study here
   measures that share for news.
"""
from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode, urlparse

from .core.aggregation import grouped_evidence_llr
from .core.special import expit, logit

__all__ = ["SCHEMA_ID", "ALREADY_PRICED_DEFAULT", "GDELT_DOC", "parse_time", "parse_rss", "parse_gdelt", "fetch_rss",
           "fetch_gdelt", "load_items", "point_in_time", "title_words", "jaccard", "cluster_stories", "item_llr",
           "news_evidence", "combine", "main"]

SCHEMA_ID = "pmpe.news-items/1"
ALREADY_PRICED_DEFAULT = 0.95  # 1 - 0.049, the weight public nowcasts kept next to Kalshi prices in study M
GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_TERMS = "GDELT Project DOC 2.0 API: free for any use with attribution; titles, URLs and times kept, no text"
RSS_TERMS = "public RSS/Atom feed; titles, links and times kept for research, no article text"
STOPWORDS = frozenset(
    "a an and are as at be been but by for from has have he her his how in into is it its new not of on or our out "
    "over says said she so than that the their them they this to up us was we were what when who why will with you "
    "after amid before vs".split())
_ATOM = "{http://www.w3.org/2005/Atom}"


# ------------------------------------------------------------------------------------------------ time and parsing
def parse_time(s) -> dt.datetime | None:
    """UTC datetime from ISO 8601 (Z or offset), RFC 822 (RSS pubDate) or GDELT's YYYYMMDDTHHMMSSZ; None if unreadable.

    A time without a zone is read as UTC."""
    if s is None:
        return None
    if isinstance(s, dt.datetime):
        d = s
    else:
        s = str(s).strip()
        if not s:
            return None
        d = None
        if re.fullmatch(r"\d{8}T\d{6}Z", s):
            d = dt.datetime.strptime(s, "%Y%m%dT%H%M%SZ")
        if d is None:
            try:
                d = dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace("z", "+00:00"))
            except ValueError:
                d = None
        if d is None:
            try:
                d = email.utils.parsedate_to_datetime(s)
            except (TypeError, ValueError, IndexError):
                return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.astimezone(dt.timezone.utc)


def _iso(d: dt.datetime | None) -> str | None:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ") if d else None


def _item(title, url, published, source, *, publisher=None, query=None, raw_sha256=None) -> dict:
    title = " ".join(str(title or "").split())
    url = str(url or "").strip()
    host = urlparse(url).netloc.lower()
    return {"id": hashlib.sha1(f"{url}|{title}".encode("utf-8")).hexdigest()[:12], "title": title, "url": url,
            "publisher": publisher or (host[4:] if host.startswith("www.") else host) or None,
            "published_utc": _iso(parse_time(published)), "source": source, "query": query, "raw_sha256": raw_sha256}


def parse_rss(content: bytes, feed_url: str = "") -> list[dict]:
    """Items of an RSS 2.0 or Atom feed: title, link, publication time (pubDate / published / updated)."""
    sha = hashlib.sha256(content).hexdigest()
    root = ET.fromstring(content)
    out = []
    for it in root.iter("item"):  # RSS 2.0
        out.append(_item(it.findtext("title"), it.findtext("link"), it.findtext("pubDate") or it.findtext(
            "{http://purl.org/dc/elements/1.1/}date"), "rss", query=feed_url or None, raw_sha256=sha))
    for en in root.iter(f"{_ATOM}entry"):  # Atom
        link = next((ln.get("href") for ln in en.findall(f"{_ATOM}link") if ln.get("rel", "alternate") == "alternate"),
                    None) or next((ln.get("href") for ln in en.findall(f"{_ATOM}link")), None)
        out.append(_item(en.findtext(f"{_ATOM}title"), link, en.findtext(f"{_ATOM}published") or en.findtext(
            f"{_ATOM}updated"), "rss", query=feed_url or None, raw_sha256=sha))
    return out


def parse_gdelt(content: bytes, query: str = "") -> list[dict]:
    """Articles of a GDELT DOC 2.0 ``mode=artlist`` JSON response (seendate = when GDELT first saw the article)."""
    text = content.decode("utf-8", "replace").strip()
    if not text.startswith("{"):
        raise ValueError(f"GDELT did not return JSON: {text[:200]!r}")
    js = json.loads(text)
    sha = hashlib.sha256(content).hexdigest()
    return [_item(a.get("title"), a.get("url"), a.get("seendate"), "gdelt", publisher=a.get("domain"), query=query,
                  raw_sha256=sha) for a in js.get("articles", [])]


# ------------------------------------------------------------------------------------------------------- fetching
def _envelope(items, *, source, query=None, window=None, raw: Path | None = None) -> dict:
    prov = None
    if raw is not None:
        from .data.provenance import provenance_of
        prov = provenance_of(raw)
    return {"schema": SCHEMA_ID, "source": source, "query": query, "window": window,
            "fetched": ({k: prov.get(k) for k in ("url", "retrieved_utc", "sha256", "bytes", "terms")} if prov
                        else None), "n_fetched": len(items), "items": items}


def fetch_rss(url: str, *, name: str | None = None) -> dict:
    """Download a feed (always fresh: a feed changes) and parse it; returns the items envelope."""
    from .data.provenance import fetch
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw = fetch(url, "news", name or f"rss_{hashlib.sha1(url.encode()).hexdigest()[:12]}_{stamp}.xml",
                terms=RSS_TERMS)
    items = parse_rss(raw.read_bytes(), url)
    return _envelope(items, source="rss", query=url, raw=raw)


def gdelt_url(query: str, start, end, max_records: int = 250) -> str:
    s, e = parse_time(start), parse_time(end)
    if s is None or e is None or s >= e:
        raise ValueError("start and end must be readable times with start < end")
    return GDELT_DOC + "?" + urlencode({"query": query, "mode": "artlist", "maxrecords": int(min(max(max_records, 1),
                                        250)), "format": "json", "sort": "datedesc",
                                        "startdatetime": s.strftime("%Y%m%d%H%M%S"),
                                        "enddatetime": e.strftime("%Y%m%d%H%M%S")})


def fetch_gdelt(query: str, start, end, *, max_records: int = 250) -> dict:
    """GDELT DOC 2.0 article list for ``query`` between ``start`` and ``end`` (cached by query and window).

    GDELT asks for at most one request every five seconds; ``data.provenance.fetch`` retries with backoff."""
    from .data.provenance import fetch
    url = gdelt_url(query, start, end, max_records)
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    raw = fetch(url, "news", f"gdelt_{key}.json", terms=GDELT_TERMS, timeout=120.0)
    items = parse_gdelt(raw.read_bytes(), query)
    return _envelope(items, source="gdelt", query=query, window=[_iso(parse_time(start)), _iso(parse_time(end))],
                     raw=raw)


def load_items(path: str | Path) -> dict:
    """Read an items file: the envelope written by ``fetch`` or a bare JSON list of items (hand-collected)."""
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(js, list):
        js = {"schema": SCHEMA_ID, "source": "file", "items": js, "n_fetched": len(js)}
    for it in js["items"]:
        it.setdefault("published_utc", None)
        it.setdefault("title", "")
    return js


# ----------------------------------------------------------------------------------------------- point in time
def point_in_time(items: list[dict], as_of) -> tuple[list[dict], dict]:
    """Keep items published strictly before ``as_of``; count what was dropped and why."""
    t = parse_time(as_of)
    if t is None:
        raise ValueError(f"unreadable as_of: {as_of!r}")
    kept, after, undated = [], 0, 0
    for it in items:
        p = parse_time(it.get("published_utc"))
        if p is None:
            undated += 1
        elif p >= t:
            after += 1
        else:
            kept.append(it)
    return kept, {"as_of": _iso(t), "kept": len(kept), "dropped_published_at_or_after": after,
                  "dropped_undated": undated}


# ------------------------------------------------------------------------------------------------------ stories
def title_words(title: str) -> frozenset[str]:
    """Content words of a headline: lower case, letters and digits only, without stop words and the site name that
    many feeds append after ' | ' or ' - '."""
    t = str(title or "")
    t = re.split(r"\s+\|\s+", t)[0]
    parts = re.split(r"\s+[-–—]\s+", t)
    if len(parts) > 1 and len(parts[-1].split()) <= 4:
        t = " ".join(parts[:-1])
    words = re.findall(r"[^\W_]+", t.lower())
    return frozenset(w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit()))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def cluster_stories(items: list[dict], threshold: float = 0.6) -> list[int]:
    """Story index of each item: titles with Jaccard similarity >= threshold are joined (union-find, single linkage).

    Stories are numbered in order of first appearance."""
    n = len(items)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    words = [title_words(it.get("title", "")) for it in items]
    for i in range(n):
        for j in range(i + 1, n):
            if words[i] and words[j] and jaccard(words[i], words[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    label, out = {}, []
    for i in range(n):
        out.append(label.setdefault(find(i), len(label)))
    return out


# ----------------------------------------------------------------------------------------------------- evidence
def item_llr(item: dict) -> float | None:
    """ln LR from ``llr``, ``lr`` or ``p_e_yes``/``p_e_no``; None for an unassessed item."""
    if item.get("llr") is not None:
        x = float(item["llr"])
    elif item.get("lr") is not None:
        lr = float(item["lr"])
        if not lr > 0:
            raise ValueError(f"item {item.get('id')}: lr must be positive")
        x = math.log(lr)
    elif item.get("p_e_yes") is not None and item.get("p_e_no") is not None:
        a, b = float(item["p_e_yes"]), float(item["p_e_no"])
        if not (0 < a <= 1 and 0 < b <= 1):
            raise ValueError(f"item {item.get('id')}: p_e_yes and p_e_no must be in (0, 1]")
        x = math.log(a / b)
    else:
        return None
    if not math.isfinite(x):
        raise ValueError(f"item {item.get('id')}: log-likelihood ratio is not finite")
    return x


def news_evidence(items: list[dict], *, rho_story: float = 0.9, rho_between: float = 0.0, threshold: float = 0.6,
                  already_priced: float = 0.0) -> dict:
    """Turn assessed news items into one evidence input, with every discount visible.

    naive_llr       every assessed copy counted in full (what adding the items up would give)
    story_llr       copies of one story counted as k / (1 + (k - 1) rho_story) items
    news_llr        stories discounted as one group with correlation rho_between
    incremental_llr (1 - already_priced) * news_llr: what the news adds to a starting point that already holds it
    """
    for name, v in (("rho_story", rho_story), ("rho_between", rho_between), ("already_priced", already_priced)):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    story = cluster_stories(items, threshold)
    m = max(story) + 1 if story else 0
    groups: list[list[tuple[dict, float | None]]] = [[] for _ in range(m)]
    for it, s in zip(items, story):
        groups[s].append((it, item_llr(it)))
    stories, level2 = [], []
    for s, members in enumerate(groups):
        assessed = [x for _, x in members if x is not None]
        res = grouped_evidence_llr([{"llr": x, "group": "story", "rho": rho_story} for x in assessed]) if assessed \
            else {"total_llr": 0.0, "naive_llr": 0.0}
        times = sorted(t for t in (it.get("published_utc") for it, _ in members) if t)
        stories.append({"story": s, "k": len(members), "k_assessed": len(assessed),
                        "titles": [it.get("title", "") for it, _ in members],
                        "publishers": [it.get("publisher") for it, _ in members],
                        "item_ids": [it.get("id") for it, _ in members],
                        "first_published": times[0] if times else None,
                        "sum_llr": res["naive_llr"], "adjusted_llr": res["total_llr"],
                        "effective_items": (len(assessed) / (1 + (len(assessed) - 1) * rho_story)) if assessed else 0})
        if assessed:
            level2.append({"llr": res["total_llr"], "group": "news", "rho": rho_between})
    top = grouped_evidence_llr(level2) if level2 else {"total_llr": 0.0, "naive_llr": 0.0}
    naive = float(sum(x for g in groups for _, x in g if x is not None))
    news = float(top["total_llr"])
    return {"items": len(items), "assessed": sum(st["k_assessed"] for st in stories), "stories": stories,
            "n_stories": m, "n_stories_assessed": len(level2), "naive_llr": naive,
            "story_llr": float(top["naive_llr"]), "news_llr": news, "double_count": naive - news,
            "already_priced": already_priced, "incremental_llr": (1.0 - already_priced) * news,
            "rho_story": rho_story, "rho_between": rho_between, "threshold": threshold}


def combine(items: list[dict], *, as_of=None, prior: float | None = None, market_mid: float | None = None,
            already_priced: float | None = None, rho_story: float = 0.9, rho_between: float = 0.0,
            threshold: float = 0.6) -> dict:
    """Point-in-time filter, stories, evidence, and the posterior.

    With ``market_mid`` the market price is the starting point and ``already_priced`` (default 0.95) of the news is
    taken as already in it; otherwise ``prior`` is the starting point and the full news LLR is added."""
    pit = None
    if as_of is not None:
        items, pit = point_in_time(items, as_of)
    if market_mid is not None:
        base, base_kind = float(market_mid), "market mid"
        phi = ALREADY_PRICED_DEFAULT if already_priced is None else float(already_priced)
    elif prior is not None:
        base, base_kind = float(prior), "prior"
        phi = 0.0 if already_priced is None else float(already_priced)
    else:
        raise ValueError("give a prior or a market mid as the starting point")
    if not 0.0 < base < 1.0:
        raise ValueError("the starting probability must be strictly between 0 and 1")
    ev = news_evidence(items, rho_story=rho_story, rho_between=rho_between, threshold=threshold,
                       already_priced=phi)
    lb = float(logit(base))
    return {"point_in_time": pit, "start": base, "start_kind": base_kind, **ev,
            "posterior": float(expit(lb + ev["incremental_llr"])),
            "posterior_naive": float(expit(lb + ev["naive_llr"])),
            "posterior_without_market_discount": float(expit(lb + ev["news_llr"]))}


# ------------------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pmpe.news", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download news items (titles, links, times) with provenance")
    f.add_argument("source", choices=["gdelt", "rss"])
    f.add_argument("--query", help="GDELT query, e.g. '\"consumer price index\" sourcelang:english'")
    f.add_argument("--start", help="GDELT window start (UTC)")
    f.add_argument("--end", help="GDELT window end (UTC)")
    f.add_argument("--max", type=int, default=250, help="GDELT maximum records (1-250)")
    f.add_argument("--url", help="RSS or Atom feed URL")
    f.add_argument("--out", required=True, help="items file to write (JSON)")
    c = sub.add_parser("combine", help="point-in-time filter, stories and the posterior for an items file")
    c.add_argument("items", help="items file from `fetch`, or a JSON list of items with lr / llr / p_e_yes+p_e_no")
    c.add_argument("--as-of", help="forecast time (UTC); items published at or after it are dropped")
    c.add_argument("--prior", type=float)
    c.add_argument("--market-mid", type=float)
    c.add_argument("--already-priced", type=float)
    c.add_argument("--rho-story", type=float, default=0.9)
    c.add_argument("--rho-between", type=float, default=0.0)
    c.add_argument("--threshold", type=float, default=0.6)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        if a.source == "gdelt":
            if not (a.query and a.start and a.end):
                ap.error("gdelt needs --query, --start and --end")
            env = fetch_gdelt(a.query, a.start, a.end, max_records=a.max)
        else:
            if not a.url:
                ap.error("rss needs --url")
            env = fetch_rss(a.url)
        Path(a.out).write_text(json.dumps(env, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"items": env["n_fetched"], "out": a.out, "fetched": env["fetched"]}, indent=1))
        return 0
    env = load_items(a.items)
    res = combine(env["items"], as_of=a.as_of, prior=a.prior, market_mid=a.market_mid,
                  already_priced=a.already_priced, rho_story=a.rho_story, rho_between=a.rho_between,
                  threshold=a.threshold)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

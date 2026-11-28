"""Which Kalshi series belong to which forecasting domain.

Explicit lists keep the sample reproducible; prefix rules add the members of large families (earnings-call
"mention" markets, IPO timing, acquisition markets, Supreme Court cases) that exist on the day of collection.
The resolved universe is written to ``data/kalshi/universe.json`` and copied to ``results/`` so a reader can see
exactly which series each domain contains.
"""
from __future__ import annotations

DOMAINS = {
    "macro": {
        "label": "Macroeconomic releases",
        "series": ["KXCPI", "KXCPICORE", "KXCPIYOY", "KXCPICOREYOY", "KXPAYROLLS", "KXU3", "KXGDP", "KXFED",
                   "KXFEDDECISION", "KXJOBLESSCLAIMS"],
        "prefixes": [],
    },
    "recession": {
        "label": "Economic recessions",
        "series": ["KXRECSSNBER", "KXGDPUSMIN", "KXRECSS", "KXWRECSS", "KXCANRECESSION"],
        "prefixes": [],
    },
    "earnings": {
        "label": "Corporate earnings and KPIs",
        "series": ["KXTESLA", "KXTESLAPROD", "KXNETFLIXSUBS", "KXSPOTIFYSUBS", "KXSPOTIFYMAU", "KXMETADAP",
                   "KXNYTSUBS", "KXSOFIMEMBERS", "KXCBVOLUME", "KXRHGOLD", "KXUBERTRIPS", "KXTSLA", "KXSBUXA", "KXLUV",
                   "KXMETAHEADCOUNT", "KXPEPSIPOS", "KXALANIPOS"],
        "prefixes": ["KXEARNINGSMENTION"],
        "max_markets": 2500,
    },
    "mna": {
        "label": "M&A outcomes",
        "series": ["KXCOMPANYACTIONMERGER", "KXOAIPROFIT"],
        "prefixes": ["KXACQUIRE"],
        "exclude": ["KXACQUIREREALMADRID", "KXACQUIREMANU", "KXACQUIRELADSKENES", "KXACQUIREBARCA"],
    },
    "regulatory": {
        "label": "Regulatory and legal decisions",
        "series": ["KXFDAAPPROVE", "KXFDAAPPROVAL", "KXFDAAPPROVALDATELLY", "KXFDAANNOUNCE", "KXFDABANS",
                   "KXVACCINEW", "KXTIKTOKBAN", "KXTIKTOKSCOTUS", "KXFTCANTITRUST", "KXAXONFTC", "KXFDAVAPE",
                   "KXDISAPPROVETARIFF", "KXOZEMPICSHORT", "KXTRUMPSCOTUSVOTE", "KXVRASCOTUSVOTE"],
        "prefixes": ["KXSCOTUS"],
        "exclude": ["KXSCOTUSMENTION", "KXSCOTUSN"],
    },
    "product": {
        "label": "Product launches and IPOs",
        "series": ["KXIPHONERELEASE", "KXSWITCH2", "KXSWITCH2RELEASE", "KXGAMERELEASE", "KXSORA", "KXVINE",
                   "KXWWDC25LAUNCH", "KXSTARSHIPLAUNCH", "KXSPCXLAUNCH", "KXSPACEXSTARSHIP", "KXSPACEXCOUNT",
                   "KXLAUNCHES", "KXRKLBLAUNCH", "KXVERARELEASE"],
        "prefixes": ["KXIPO"],
        "exclude": [],
    },
    "political": {
        "label": "Political events",
        "series": ["KX538APPROVE", "KXTRUMPAPPROVE", "KX538APPROVEMIN", "KX538APPROVEMAX"],
        "categories": ["Politics", "Elections"],
        "sample_series": 120,
        "max_markets": 3000,
    },
}

SEED = 20261127


def resolve_universe(all_series: list[dict]) -> dict:
    """Expand the prefix and category rules against the live series list (deterministic sampling)."""
    import random

    tickers = {s["ticker"]: s for s in all_series}
    out = {}
    for dom, spec in DOMAINS.items():
        chosen = [t for t in spec.get("series", [])]
        for pre in spec.get("prefixes", []):
            chosen += sorted(t for t in tickers if t.startswith(pre))
        excl = set(spec.get("exclude", []))
        if spec.get("categories"):
            pool = sorted(t for t, s in tickers.items()
                          if s.get("category") in spec["categories"] and t not in chosen and t not in excl)
            rng = random.Random(SEED)
            chosen += rng.sample(pool, min(spec.get("sample_series", 0), len(pool)))
        seen, final = set(), []
        for t in chosen:
            if t not in seen and t not in excl:
                seen.add(t)
                final.append(t)
        out[dom] = {"label": spec["label"], "series": final, "max_markets": spec.get("max_markets"),
                    "rule": {k: v for k, v in spec.items() if k not in ("label",)}}
    return out

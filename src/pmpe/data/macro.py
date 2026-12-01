"""Loaders for the public macro datasets, returning tidy pandas frames with explicit availability dates.

Point-in-time discipline: every series carries the date on which a forecaster could first have known each value
(release date), and the research code only joins values released before the forecast origin.
"""
from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd

from . import sources
from .provenance import fetch, file_sha256

__all__ = ["nber_monthly", "nber_quarterly", "nyfed_spread", "spf_anxious", "spf_release_dates", "sahm_realtime",
           "claims_icnsa", "cleveland_nowcasts", "gdpnow_history", "quarter_start", "quarter_label", "input_hashes"]

_INPUTS: dict[str, str] = {}


def _track(key: str, path) -> None:
    _INPUTS[key] = file_sha256(path)


def input_hashes() -> dict:
    """SHA-256 of every raw file loaded in this process (written into result manifests)."""
    return dict(_INPUTS)


def quarter_start(year: int, q: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=3 * (q - 1) + 1, day=1)


def quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def nber_monthly() -> pd.DataFrame:
    """rec = 1 for months after a peak through the trough (NBER convention for recession months)."""
    p = sources.get("nber_cycles")
    _track("nber_cycles", p)
    cycles = json.loads(p.read_text(encoding="utf-8"))
    months = pd.date_range("1854-12-01", pd.Timestamp.today().normalize().replace(day=1), freq="MS")
    rec = pd.Series(0, index=months)
    for c in cycles:
        if not c.get("peak"):
            continue
        peak = pd.Timestamp(c["peak"])
        trough = pd.Timestamp(c["trough"]) if c.get("trough") else months[-1]
        rec[(rec.index > peak) & (rec.index <= trough)] = 1
    return pd.DataFrame({"month": months, "rec": rec.values})


def nber_quarterly() -> pd.DataFrame:
    """rec_any = 1 if any month of the quarter is a recession month."""
    m = nber_monthly()
    m["quarter"] = m["month"].dt.to_period("Q")
    q = m.groupby("quarter")["rec"].max().reset_index().rename(columns={"rec": "rec_any"})
    q["qstart"] = q["quarter"].dt.start_time
    return q


def nyfed_spread() -> pd.DataFrame:
    """Monthly 10-year minus 3-month (bond-equivalent) Treasury spread from the NY Fed recession-model file."""
    p = sources.get("nyfed_yield_curve")
    _track("nyfed_yield_curve", p)
    df = pd.read_excel(p, sheet_name=0)
    df = df.rename(columns={"Date": "month_end", "Spread": "spread", "Rec_prob": "nyfed_prob"})
    df["month_end"] = pd.to_datetime(df["month_end"])
    df["month"] = df["month_end"].dt.to_period("M").dt.start_time
    return df[["month", "spread", "nyfed_prob"]].dropna(subset=["spread"])


def spf_anxious() -> pd.DataFrame:
    """Anxious index aligned to the SURVEY quarter t: column ``anxious`` = P(real GDP declines in t+1).

    The Philadelphia Fed file labels each probability with the quarter of the decline (t+1); we shift it back
    by one quarter so that the value sits at the origin where it was known.
    """
    p = sources.get("spf_anxious")
    _track("spf_anxious", p)
    df = pd.read_excel(p, sheet_name="Data", header=3)
    df = df.rename(columns={"Obs Year": "year", "Obs Quarter": "q", "Anxious Index": "anxious"})
    df = df.dropna(subset=["anxious", "q"])
    df["target_q"] = pd.PeriodIndex([f"{int(y)}Q{int(q)}" for y, q in zip(df["year"], df["q"])], freq="Q")
    df["survey_q"] = df["target_q"] - 1
    df["anxious"] = df["anxious"].astype(float) / 100.0
    return df[["survey_q", "target_q", "anxious"]].reset_index(drop=True)


def spf_release_dates() -> pd.DataFrame:
    """News release date per survey quarter; before 1990Q2 (unknown) approximated by the 15th of the quarter's
    second month, flagged ``approx``."""
    p = sources.get("spf_release_dates")
    _track("spf_release_dates", p)
    text = p.read_text(encoding="latin-1")
    rows = []
    year = None
    for line in text.splitlines():
        m = re.match(r"^\s*(\d{4})?\s+Q([1-4])\s+(\d{1,2}/\d{1,2}/\d{2})\S*\s+(\d{1,2}/\d{1,2}/\d{2})", line)
        if not m:
            continue
        if m.group(1):
            year = int(m.group(1))
        q = int(m.group(2))
        rel = dt.datetime.strptime(m.group(4), "%m/%d/%y")
        rows.append({"survey_q": pd.Period(f"{year}Q{q}", freq="Q"), "release": pd.Timestamp(rel), "approx": False})
    known = pd.DataFrame(rows).drop_duplicates("survey_q", keep="last")
    allq = pd.period_range("1968Q4", pd.Timestamp.today().to_period("Q"), freq="Q")
    out = pd.DataFrame({"survey_q": allq})
    out = out.merge(known, on="survey_q", how="left")
    miss = out["release"].isna()
    out.loc[miss, "release"] = [pd.Timestamp(year=q.year, month=3 * (q.quarter - 1) + 2, day=15)
                                for q in out.loc[miss, "survey_q"]]
    out.loc[miss, "approx"] = True
    return out


def sahm_realtime() -> pd.DataFrame:
    p = sources.get("sahm_realtime")
    _track("sahm_realtime", p)
    df = pd.read_csv(p).rename(columns={"observation_date": "month", "SAHMREALTIME": "sahm"})
    df["month"] = pd.to_datetime(df["month"])
    df["sahm"] = pd.to_numeric(df["sahm"], errors="coerce")
    return df.dropna()


def claims_icnsa() -> pd.DataFrame:
    """Weekly initial claims, not seasonally adjusted (DOL via FRED, 1967+). ``week_end`` is the Saturday."""
    p = fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=ICNSA", "fred", "ICNSA.csv",
              terms="FRED; US Department of Labor initial claims, not seasonally adjusted")
    _track("claims_icnsa", p)
    df = pd.read_csv(p).rename(columns={"observation_date": "week_end", "ICNSA": "claims"})
    df["week_end"] = pd.to_datetime(df["week_end"])
    df["claims"] = pd.to_numeric(df["claims"], errors="coerce")
    return df.dropna()


def cleveland_nowcasts(kind: str = "month") -> pd.DataFrame:
    """Daily Cleveland Fed nowcast paths, one row per (target period, nowcast date, measure).

    The JSON holds one chart per target period: ``chart.subcaption`` is the target (e.g. "2013-7"), the category
    labels are nowcast dates ("08/20") and each dataset is a measure (CPI Inflation, Core CPI Inflation, ...),
    with the published actual shown as a separate series once released.
    """
    key = "cleveland_nowcast_month" if kind == "month" else "cleveland_nowcast_year"
    p = sources.get(key)
    _track(key, p)
    charts = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for ch in charts:
        target = ch["chart"].get("subcaption", "")
        m = re.match(r"(\d{4})-(\d{1,2})", target)
        if not m:
            continue
        ty, tm = int(m.group(1)), int(m.group(2))
        # vertical-line markers ("PCE Jul") are drawn between categories and own no data slot
        labels = [c.get("label", "") for c in ch["categories"][0]["category"]
                  if str(c.get("vline", "")).lower() != "true"]
        for ds in ch.get("dataset", []):
            name = ds.get("seriesname", "")
            for lab, pt in zip(labels, ds.get("data", [])):
                v = pt.get("value", "")
                if v in ("", None) or not re.match(r"^\d{2}/\d{2}$", lab):
                    continue
                mm, dd = int(lab[:2]), int(lab[3:])
                # nowcast dates run from the target month into the following months; infer the year
                year = ty if mm >= tm else ty + 1
                try:
                    d = pd.Timestamp(year=year, month=mm, day=dd)
                except ValueError:
                    continue
                rows.append({"target": pd.Period(f"{ty}-{tm:02d}", freq="M"), "date": d, "measure": name,
                             "value": float(v)})
    return pd.DataFrame(rows)


def gdpnow_history() -> dict:
    """GDPNow daily nowcasts of real GDP growth (SAAR, %) per quarter, and the BEA advance estimates.

    Returns {"nowcasts": frame(date, quarter_end, gdp), "track": frame(quarter_end, final_nowcast, advance)}.
    The GDP column of the tracking archives is the one headed "GDP" (components precede it).
    """
    p = sources.get("gdpnow")
    _track("gdpnow", p)
    parts = []
    for sh in ("TrackingDeepArchives", "TrackingArchives"):
        df = pd.read_excel(p, sheet_name=sh)
        gcol = [c for c in df.columns if str(c).strip().upper() == "GDP"]
        if not gcol:
            gcol = [c for c in df.columns if "GDP" in str(c).upper() and "NOMINAL" not in str(c).upper()]
        parts.append(pd.DataFrame({"date": pd.to_datetime(df["Forecast Date"]),
                                   "quarter_end": pd.to_datetime(df["Quarter being forecasted"]),
                                   "gdp": pd.to_numeric(df[gcol[0]], errors="coerce")}))
    now = pd.concat(parts).dropna().drop_duplicates(["date", "quarter_end"], keep="last")
    tr = pd.read_excel(p, sheet_name="TrackRecord")
    tr = tr.rename(columns={tr.columns[0]: "quarter_end", tr.columns[1]: "final_nowcast", tr.columns[2]: "advance"})
    tr["quarter_end"] = pd.to_datetime(tr["quarter_end"], errors="coerce")
    tr = tr.dropna(subset=["quarter_end", "advance"])[["quarter_end", "final_nowcast", "advance"]]
    return {"nowcasts": now.sort_values(["quarter_end", "date"]).reset_index(drop=True),
            "track": tr.sort_values("quarter_end").reset_index(drop=True)}


def bls_series(series_ids: list[str], start_year: int = 2006) -> pd.DataFrame:
    """Monthly values from the BLS public API v1 (no key; latest vintage, i.e. revised data)."""
    import requests

    from .provenance import USER_AGENT, data_root, utcnow
    end_year = pd.Timestamp.today().year
    rows = []
    raw_dir = data_root() / "raw" / "bls"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for y0 in range(start_year, end_year + 1, 10):
        y1 = min(y0 + 9, end_year)
        cache = raw_dir / f"{'_'.join(series_ids)}_{y0}_{y1}.json"
        if not cache.exists():
            r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/",
                              json={"seriesid": series_ids, "startyear": str(y0), "endyear": str(y1)},
                              headers={"User-Agent": USER_AGENT}, timeout=60)
            r.raise_for_status()
            cache.write_text(r.text, encoding="utf-8")
            (raw_dir / (cache.name + ".prov.json")).write_text(json.dumps(
                {"url": "https://api.bls.gov/publicAPI/v1/timeseries/data/", "series": series_ids,
                 "years": [y0, y1], "retrieved_utc": utcnow(), "terms": "BLS public data"}), encoding="utf-8")
        _track(f"bls_{cache.name}", cache)
        d = json.loads(cache.read_text(encoding="utf-8"))
        for s in d.get("Results", {}).get("series", []):
            for o in s.get("data", []):
                if not str(o.get("period", "")).startswith("M") or o["period"] == "M13":
                    continue
                try:
                    val = float(o["value"])
                except (TypeError, ValueError):  # "-" = not collected (e.g. October 2025 shutdown)
                    continue
                rows.append({"series": s["seriesID"], "month": pd.Timestamp(int(o["year"]), int(o["period"][1:]), 1),
                             "value": val})
    return pd.DataFrame(rows).drop_duplicates(["series", "month"]).sort_values(["series", "month"])


_ = np

"""I/B/E/S earnings-beat panel (licensed WRDS data; read locally, never redistributed row by row).

Inputs (parquet files in the folder named by the environment variable PMPE_IBES_DIR):
    ibes_statsumu.parquet  unadjusted summary statistics (ticker, statpers, fpi, fpedats, numest, numup, numdown,
                           meanest, medest, stdev, ...), fpi '6' = next fiscal quarter
    ibes_actu.parquet      unadjusted quarterly actuals (ticker, pends, anndats, value)
A WRDS user can rebuild them with scripts/pull_ibes.sql (the queries are listed in docs/DATA.md).

Point-in-time construction (pre-registered):
    decision time  tau = announcement date - 1 day
    consensus      latest summary for the same fiscal period with statpers in [anndats - 45d, anndats - 2d]
    beat           actual > consensus mean (strict)
    screen         drop |actual - mean| > 10 x max(stdev, 0.02, 0.1 |mean|): unadjusted actuals and estimates can
                   sit on different share bases around splits, and a few records are plainly wrong
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import file_sha256

__all__ = ["ibes_dir", "load_beat_panel", "IBES_INPUTS"]

IBES_INPUTS: dict[str, str] = {}


def ibes_dir() -> Path | None:
    d = os.environ.get("PMPE_IBES_DIR")
    return Path(d) if d and Path(d).exists() else None


def load_beat_panel(start: str = "1990-01-01") -> tuple[pd.DataFrame, dict]:
    d = ibes_dir()
    if d is None:
        raise FileNotFoundError("set PMPE_IBES_DIR to a folder with ibes_statsumu.parquet and ibes_actu.parquet")
    for name in ("ibes_statsumu.parquet", "ibes_actu.parquet"):
        IBES_INPUTS[name] = file_sha256(d / name)
    est = pd.read_parquet(d / "ibes_statsumu.parquet",
                          columns=["ticker", "statpers", "fpi", "fpedats", "numest", "numup", "numdown", "meanest",
                                   "stdev"])
    est = est[est["fpi"].astype(str) == "6"].drop(columns="fpi")
    act = pd.read_parquet(d / "ibes_actu.parquet", columns=["ticker", "pends", "anndats", "value"])
    act = act.dropna(subset=["anndats", "value", "pends"])
    act = act[act["anndats"] >= pd.Timestamp(start)]
    act = act.drop_duplicates(["ticker", "pends"], keep="last")
    m = act.merge(est, left_on=["ticker", "pends"], right_on=["ticker", "fpedats"], how="inner")
    lag = (m["anndats"] - m["statpers"]).dt.days
    m = m[(lag >= 2) & (lag <= 45)]
    m = m.sort_values(["ticker", "pends", "statpers"]).groupby(["ticker", "pends"], as_index=False).tail(1)
    stats = {"actuals": int(len(act)), "matched_with_consensus": int(len(m))}
    sd = m["stdev"].fillna(0.0)
    bound = 10.0 * np.maximum.reduce([sd.to_numpy(), np.full(len(m), 0.02), 0.1 * m["meanest"].abs().to_numpy()])
    bad = (m["value"] - m["meanest"]).abs().to_numpy() > bound
    stats["screened_out"] = int(bad.sum())
    m = m[~bad].copy()
    m["beat"] = (m["value"] > m["meanest"] + 1e-9).astype(float)
    m["meet"] = (np.abs(m["value"] - m["meanest"]) <= 1e-9).astype(float)
    m["tau"] = m["anndats"] - pd.Timedelta(days=1)
    m["revisions"] = (m["numup"].fillna(0) - m["numdown"].fillna(0)) / m["numest"].clip(lower=1)
    m["dispersion"] = np.log1p(sd.loc[m.index] / np.maximum(m["meanest"].abs(), 0.05))
    m = m.sort_values(["anndats", "ticker"]).reset_index(drop=True)
    stats["panel"] = int(len(m))
    return m, stats

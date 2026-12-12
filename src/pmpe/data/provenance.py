"""Downloads with provenance records.

Every file fetched from the web is written to ``data/raw/<source>/<name>`` together with ``<name>.prov.json``:
URL, UTC retrieval time, HTTP status, byte count, SHA-256 and the dataset's terms note. An append-only
``data/raw/FETCH_LOG.jsonl`` lists every download. Results files cite the SHA-256 of the inputs they used, so a
reader can tell exactly which vintage of a dataset produced a number.

The user agent names the project and its public repository; no personal contact details are sent.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import requests

__all__ = ["USER_AGENT", "data_root", "fetch", "file_sha256", "provenance_of", "store_response", "utcnow"]

USER_AGENT = "pmpe-research/1.0 (+https://github.com/RasmusCodes/prediction-market-probability-engine)"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def data_root() -> Path:
    """``PMPE_DATA`` if set, else ``./data`` relative to the repository root."""
    env = os.environ.get("PMPE_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "data"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_of(path: str | Path) -> dict | None:
    p = Path(str(path) + ".prov.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def store_response(content: bytes, url: str, source: str, name: str, *, status: int = 200,
                   terms: str = "") -> Path:
    """Write downloaded bytes to data/raw/<source>/<name> with its .prov.json and a FETCH_LOG.jsonl line.

    The record holds the final URL (with query string), UTC retrieval time, HTTP status, byte count, SHA-256 and the
    terms note. ``name`` may contain sub-folders (``gamma/events_10008_0.json``).
    """
    dest = data_root() / "raw" / source / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(content)
    os.replace(tmp, dest)
    rec = {"url": url, "source": source, "name": name, "retrieved_utc": utcnow(), "status": status,
           "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "terms": terms}
    Path(str(dest) + ".prov.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log = data_root() / "raw" / "FETCH_LOG.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return dest


def fetch(url: str, source: str, name: str, *, terms: str = "", params: dict | None = None,
          max_age_hours: float | None = None, timeout: float = 60.0, retries: int = 3) -> Path:
    """Download ``url`` to data/raw/<source>/<name> unless a fresh enough copy exists; return the path."""
    dest = data_root() / "raw" / source / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance_of(dest)
    if dest.exists() and prov is not None:
        if max_age_hours is None:
            return dest
        age = (dt.datetime.now(dt.timezone.utc) -
               dt.datetime.fromisoformat(prov["retrieved_utc"].replace("Z", "+00:00"))).total_seconds() / 3600
        if age < max_age_hours:
            return dest
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            r.raise_for_status()
            return store_response(r.content, r.url, source, name, status=r.status_code, terms=terms)
        except Exception as e:  # network errors are retried with backoff
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_err}")

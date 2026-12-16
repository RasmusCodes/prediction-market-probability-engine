"""HTTP API over the engine: study results, the forecast ledger, and the core calculations.

Read-only with respect to markets (no order endpoints exist). Start with `pmpe serve` (default port 8823) and see
the interactive documentation at /docs. Endpoint reference and response shapes: docs/API.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .. import MODEL_VERSION, __version__, news
from ..core import aggregation as ag
from ..core.bayes import BetaBinomial
from ..core.sizing import RiskLimits
from ..core.special import expit, logit, norm_cdf
from ..ledger import Ledger
from ..markets.compare import compare_model_to_market
from ..markets.contracts import KalshiFee
from ..markets.implied import Quote
from ..research.macro_markets import payout_threshold

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results"
STUDIES = {"R": "recession", "E": "earnings", "M": "macro_markets", "V": "venues", "I": "market_info",
           "S": "synthetic"}

app = FastAPI(title="Prediction-market probability engine", version=__version__,
              description="Bayesian evidence aggregation, calibration tracking and model-versus-market comparison. "
                          "Read-only: no trading endpoints.")


def _json(path: Path):
    if not path.exists():
        raise HTTPException(404, f"{path.relative_to(REPO)} not found; run the study first")
    return json.loads(path.read_text(encoding="utf-8"))


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "model_version": MODEL_VERSION}


@app.get("/studies")
def studies():
    out = []
    for sid, folder in STUDIES.items():
        man = RESULTS / folder / "manifest.json"
        m = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
        out.append({"study": sid, "folder": f"results/{folder}", "experiment_id": m.get("experiment_id"),
                    "created_utc": m.get("created_utc"), "code_commit": (m.get("code") or {}).get("git_commit")})
    return out


@app.get("/studies/{study}")
def study_summary(study: str):
    folder = STUDIES.get(study.upper())
    if not folder:
        raise HTTPException(404, f"unknown study {study}; one of {sorted(STUDIES)}")
    return {"summary": _json(RESULTS / folder / "summary.json"), "manifest": _json(RESULTS / folder / "manifest.json")}


@app.get("/ledger")
def ledger_records():
    led = Ledger(REPO / "ledger" / "forecasts.jsonl")
    return {"records": led.records(), "verify": led.verify(), "summary": led.summary()}


@app.get("/ledger/verify")
def ledger_verify():
    return Ledger(REPO / "ledger" / "forecasts.jsonl").verify()


class AggregateRequest(BaseModel):
    probabilities: list[float] = Field(..., min_length=1, description="each source's probability for the same event")
    prior: float = Field(0.5, gt=0, lt=1, description="shared base rate used as the prior")
    method: str = Field("naive_bayes", description="linear_pool | log_pool | naive_bayes | dependence_adjusted | extremized")
    covariance: list[list[float]] | None = Field(None, description="LLR covariance for dependence_adjusted")
    rho: float | None = Field(None, ge=0, le=1, description="equicorrelation shortcut for dependence_adjusted")
    d: float = Field(1.5, gt=0, description="exponent for extremized")


@app.post("/aggregate")
def aggregate(req: AggregateRequest):
    P = np.array([req.probabilities])
    k = P.shape[1]
    llr = ag.llrs(P, req.prior)[0]
    out = {"method": req.method, "llrs": llr.tolist(), "prior": req.prior}
    if req.method == "linear_pool":
        p = float(ag.linear_pool(P)[0])
    elif req.method == "log_pool":
        p = float(ag.log_pool(P)[0])
    elif req.method == "extremized":
        p = float(expit(req.d * logit(P).mean()))
    elif req.method == "naive_bayes":
        p = float(ag.naive_bayes_pool(P, req.prior)[0])
    elif req.method == "dependence_adjusted":
        if req.covariance is not None:
            C = np.array(req.covariance, dtype=float)
        elif req.rho is not None:
            C = np.full((k, k), req.rho) + (1 - req.rho) * np.eye(k)
        else:
            raise HTTPException(422, "dependence_adjusted needs covariance or rho")
        w = ag.dependence_adjusted_weights(C)
        p = float(expit(logit(req.prior) + llr @ w))
        out.update({"weights": w.tolist(), "effective_sources": ag.effective_number_of_sources(C)})
    else:
        raise HTTPException(422, f"unknown method {req.method}")
    out["probability"] = p
    return _clean(out)


class EvidenceItem(BaseModel):
    llr: float
    group: str | None = None
    rho: float = Field(0.5, ge=0, le=1)


class EvidenceRequest(BaseModel):
    prior: float = Field(..., gt=0, lt=1)
    items: list[EvidenceItem]


@app.post("/evidence")
def evidence(req: EvidenceRequest):
    res = ag.grouped_evidence_llr([i.model_dump() for i in req.items])
    lp = logit(req.prior)
    res["posterior_adjusted"] = float(expit(lp + res["total_llr"]))
    res["posterior_naive"] = float(expit(lp + res["naive_llr"]))
    return _clean(res)


class NewsRequest(BaseModel):
    items: list[dict]
    as_of: str | None = None
    prior: float | None = Field(None, gt=0, lt=1)
    market_mid: float | None = Field(None, gt=0, lt=1)
    already_priced: float | None = Field(None, ge=0, le=1)
    rho_story: float = Field(0.9, ge=0, le=1)
    rho_between: float = Field(0.0, ge=0, le=1)
    threshold: float = Field(0.6, gt=0, le=1)


@app.post("/news/combine")
def news_combine(req: NewsRequest):
    """News items (title, published_utc, lr / llr / p_e_yes+p_e_no) -> point-in-time filter, stories, posterior."""
    try:
        res = news.combine(req.items, as_of=req.as_of, prior=req.prior, market_mid=req.market_mid,
                           already_priced=req.already_priced, rho_story=req.rho_story, rho_between=req.rho_between,
                           threshold=req.threshold)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return _clean(res)


class BetaRequest(BaseModel):
    a: float = Field(..., gt=0)
    b: float = Field(..., gt=0)
    successes: float = Field(..., ge=0)
    trials: float = Field(..., ge=0)


@app.post("/bayes/beta")
def beta_update(req: BetaRequest):
    if req.successes > req.trials:
        raise HTTPException(422, "successes cannot exceed trials")
    post = BetaBinomial(req.a, req.b).update(req.successes, req.trials)
    lo, hi = post.interval(0.9)
    w = (req.a + req.b) / (req.a + req.b + req.trials)
    return {"a": post.a, "b": post.b, "mean": post.mean, "sd": post.var ** 0.5, "interval_90": [lo, hi],
            "weight_on_prior_mean": w}


@app.get("/threshold")
def threshold(mu: float, sd: float, strike: float, decimals: int = 1):
    """P(published value > strike) for a normal forecast of the unrounded value, honouring the rounding rule."""
    if sd <= 0:
        raise HTTPException(422, "sd must be positive")
    thr = payout_threshold(strike, decimals)
    return {"payout_if_unrounded_at_least": thr, "probability": 1 - float(norm_cdf((thr - mu) / sd))}


class CompareRequest(BaseModel):
    q: float = Field(..., gt=0, lt=1, description="model probability of YES")
    bid: float = Field(..., gt=0, lt=1)
    ask: float = Field(..., gt=0, lt=1)
    bid_size: float | None = None
    ask_size: float | None = None
    q_sd_logit: float = 0.0
    taker_rate: float = 0.07
    bankroll: float = 1000.0
    kelly_multiplier: float = 0.25
    max_fraction: float = 0.05
    min_edge: float = 0.01
    max_loss: float | None = None


@app.post("/compare")
def compare(req: CompareRequest):
    if req.bid >= req.ask:
        raise HTTPException(422, "bid must be below ask")
    lim = RiskLimits(bankroll=req.bankroll, kelly_multiplier=req.kelly_multiplier,
                     max_fraction_per_position=req.max_fraction, min_edge_per_contract=req.min_edge,
                     max_loss_per_position=req.max_loss)
    res = compare_model_to_market(req.q, Quote(bid=req.bid, ask=req.ask, bid_size=req.bid_size, ask_size=req.ask_size),
                                  KalshiFee(taker_rate=req.taker_rate), q_sd_logit=req.q_sd_logit, limits=lim)
    return _clean(res)

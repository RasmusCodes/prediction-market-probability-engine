"""Shared machinery for the studies: calibrated sources, out-of-fold aggregation, scoring, tests, manifests.

Leakage rules enforced here
* A source's calibration map at origin t is fitted only on rows whose OUTCOME was known at t (``usable``).
* Aggregators that learn weights are fitted on OUT-OF-FOLD source probabilities - each training row's source
  probabilities come from maps fitted before that row's own origin - so the aggregator never sees in-sample
  (over-confident) source fits.
* The test window is scored once; manifests record the code hash, inputs and parameters of the run.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .. import MODEL_VERSION
from ..core.aggregation import (BaseRate, BestSingle, BMAPool, DependenceAdjustedBayes, ExtremizedLogPool,
                                LinearPool, LogPool, MedianPool, NaiveBayes, OptimalLinearPool, StackingPool)
from ..core.calibration import calibration_slope_intercept
from ..core.scoring import murphy_decomposition, pointwise_brier, pointwise_log_loss
from ..core.special import expit, logit
from ..core.stats import diebold_mariano, holm, logistic_irls

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results"

__all__ = ["SourceMap", "aggregator_suite", "score_table", "dm_table", "write_manifest", "code_fingerprint",
           "RESULTS", "REPO", "to_jsonable", "fit_predict_aggregators"]


@dataclass
class SourceMap:
    """A source's own calibration map for the study's target event.

    Without an offset: P(Y = 1 | x) = expit(a + b g(x)).
    With the prior's log-odds as an offset: logit P = logit(prior_t) + a + b g(x), i.e. the source is modelled as a
    log-likelihood ratio a + b g(x) RELATIVE to the time-varying base rate. That keeps the source calibrated when
    the base rate drifts (its intercept no longer remembers the training-period base rate).
    """
    name: str
    transform: Callable = field(default=lambda x: x)
    l2: float = 0.01

    def fit(self, x, y, offset=None):
        g = self.transform(np.asarray(x, dtype=float))
        X = np.column_stack([np.ones_like(g), g])
        self.fit_ = logistic_irls(X, np.asarray(y, dtype=float), l2=self.l2, offset=offset)
        return self

    def predict(self, x, offset=None):
        g = self.transform(np.asarray(x, dtype=float))
        z = self.fit_.coef[0] + self.fit_.coef[1] * g
        if offset is not None:
            z = z + np.asarray(offset, dtype=float)
        return np.clip(expit(z), 1e-6, 1 - 1e-6)

    @property
    def coef(self):
        return self.fit_.coef.tolist()


def aggregator_suite(dab_shrinkage="cv") -> dict:
    """The pre-registered set of aggregators (same in every study)."""
    return {
        "base_rate": BaseRate(),
        "best_single": BestSingle(),
        "linear_pool": LinearPool(),
        "median": MedianPool(),
        "log_pool": LogPool(),
        "extremized": ExtremizedLogPool(),
        "naive_bayes": NaiveBayes(),
        "dependence_adjusted_bayes": DependenceAdjustedBayes(shrinkage=dab_shrinkage),
        "stacking": StackingPool(l2=1.0),
        "bma": BMAPool(),
        "optimal_linear": OptimalLinearPool(steps=800),
    }


def fit_predict_aggregators(P_train, y_train, prior_train, P_test, prior_test, suite=None,
                            min_train: int = 16, min_pos: int = 3) -> tuple[dict, dict]:
    """Fit every aggregator on out-of-fold training rows and predict the test rows.

    With too little training data (fewer than ``min_train`` rows or ``min_pos`` events) the learned aggregators
    fall back to the equal-weight log pool; the fallback is reported.
    """
    suite = suite or aggregator_suite()
    preds, info = {}, {}
    enough = len(y_train) >= min_train and np.sum(y_train) >= min_pos and np.sum(1 - np.asarray(y_train)) >= min_pos
    for name, agg in suite.items():
        try:
            if not enough and name not in ("base_rate", "linear_pool", "median", "log_pool", "naive_bayes"):
                preds[name] = LogPool().predict(P_test, prior_test)
                info[name] = {"fallback": "log_pool"}
                continue
            agg.fit(P_train, y_train, prior_train)
            preds[name] = np.clip(agg.predict(P_test, prior_test), 1e-6, 1 - 1e-6)
            info[name] = agg.describe() if hasattr(agg, "describe") else {}
        except Exception as e:  # recorded, never silently dropped
            preds[name] = LogPool().predict(P_test, prior_test)
            info[name] = {"fallback": "log_pool", "error": f"{type(e).__name__}: {e}"}
    return preds, info


def score_table(df: pd.DataFrame, cols: list[str], y_col: str = "y") -> pd.DataFrame:
    rows = []
    y = df[y_col].to_numpy(dtype=float)
    for c in cols:
        p = df[c].to_numpy(dtype=float)
        m = np.isfinite(p)
        if m.sum() == 0:
            continue
        d = murphy_decomposition(p[m], y[m], n_bins=10)
        try:
            cs = calibration_slope_intercept(np.clip(p[m], 1e-6, 1 - 1e-6), y[m])
        except Exception:
            cs = {"slope": np.nan, "intercept": np.nan}
        rows.append({"forecast": c, "n": int(m.sum()), "events": int(y[m].sum()),
                     "log_loss": float(np.mean(pointwise_log_loss(p[m], y[m]))),
                     "brier": float(np.mean(pointwise_brier(p[m], y[m]))),
                     "reliability": d["reliability"], "resolution": d["resolution"], "uncertainty": d["uncertainty"],
                     "cal_slope": cs["slope"], "cal_intercept": cs["intercept"], "mean_p": float(np.mean(p[m])),
                     "base_rate": float(np.mean(y[m]))})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def dm_table(df: pd.DataFrame, pairs: list[tuple[str, str]], y_col: str = "y", time_col: str | None = None,
             lags: int = 4, one_sided: bool = True) -> pd.DataFrame:
    """Diebold-Mariano tests of log-loss differences A - B (negative mean = A better).

    If ``time_col`` is given, losses are first averaged within each time unit (e.g. calendar quarter), which
    turns a cross-section of correlated outcomes into a time series of independent-ish averages.
    """
    rows = []
    for a, b in pairs:
        la = pointwise_log_loss(df[a].to_numpy(float), df[y_col].to_numpy(float))
        lb = pointwise_log_loss(df[b].to_numpy(float), df[y_col].to_numpy(float))
        if time_col:
            g = pd.DataFrame({"t": df[time_col].to_numpy(), "a": la, "b": lb}).groupby("t")[["a", "b"]].mean()
            la, lb = g["a"].to_numpy(), g["b"].to_numpy()
        res = diebold_mariano(la, lb, lags=lags)
        p_two = res["p_value"]
        p = p_two / 2 if (one_sided and res["stat"] < 0) else (1 - p_two / 2 if one_sided else p_two)
        rows.append({"a": a, "b": b, "units": res["n"], "mean_diff": res["mean_diff"], "dm_stat": res["stat"],
                     "p_value": float(p), "one_sided": one_sided})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_value"].to_numpy())
    return out


def code_fingerprint() -> dict:
    """Git commit, dirty flag and a SHA-256 over the package's source files (line endings normalised)."""
    h = hashlib.sha256()
    for p in sorted((REPO / "src" / "pmpe").rglob("*.py")):
        h.update(p.relative_to(REPO).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    out = {"source_sha256": h.hexdigest()}
    try:
        out["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                           timeout=10).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=REPO, capture_output=True,
                                text=True, timeout=10).stdout.strip()
        out["git_dirty_src"] = bool(status)
    except Exception:
        out["git_commit"] = None
    return out


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (pd.Timestamp, dt.date, dt.datetime)):
        return o.isoformat()
    if isinstance(o, pd.Period):
        return str(o)
    return o


def write_manifest(study_dir: Path, study: str, params: dict, inputs: dict, extra: dict | None = None) -> dict:
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fp = code_fingerprint()
    exp_id = f"{study}-{created[:10]}-{hashlib.sha256((created + fp['source_sha256']).encode()).hexdigest()[:8]}"
    man = {"schema": "pmpe.experiment-manifest/1", "experiment_id": exp_id, "study": study, "created_utc": created,
           "model_version": MODEL_VERSION, "code": fp, "params": params, "data_inputs": inputs,
           "preregistration": "docs/PREREGISTRATION.md (first commit aa789fc)"}
    if extra:
        man.update(extra)
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "manifest.json").write_text(json.dumps(to_jsonable(man), indent=1), encoding="utf-8")
    return man


_ = logit

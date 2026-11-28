"""Model versus market: is a probability difference worth anything after costs?

For a YES ask a, YES bid b, model probability q and taker fee f(price):

    EV(buy YES)  = q - a - f(a)                 per contract
    EV(buy NO)   = (1 - q) - (1 - b) - f(1 - b) = b - q - f(1 - b)

A trade needs EV > 0 on one side; the difference q - mid is not enough, because half the spread plus the fee must
be overcome first. Uncertainty about q matters twice: P(edge > 0) under the model's own error distribution, and the
selection effect - among many markets, the ones with the largest apparent edges are disproportionately the ones
where the MODEL is wrong (winner's curse), so realised edges are smaller than apparent ones. The research study
``pmpe.research.macro_markets`` measures that shrinkage on resolved markets.
"""
from __future__ import annotations

import math

from ..core.sizing import RiskLimits, prob_edge_positive, size_binary_position
from ..core.special import logit
from .contracts import FeeModel
from .implied import MarketCalibrator, Quote, market_probability, no_trade_band

__all__ = ["compare_model_to_market"]


def compare_model_to_market(q_model: float, quote: Quote, fee: FeeModel, *, q_sd_logit: float = 0.0,
                            limits: RiskLimits | None = None, calibrator: MarketCalibrator | None = None,
                            hours_to_close: float | None = None) -> dict:
    limits = limits or RiskLimits()
    mp = market_probability(quote, calibrator)
    out: dict = {"q_model": q_model, "q_sd_logit": q_sd_logit, "market": mp, "quote": quote.to_dict(),
                 "fee_model": fee.to_dict(), "warnings": []}
    if mp["raw"] is None:
        out["warnings"].append("no two-sided quote and no last price")
        return out
    out["difference"] = q_model - mp["raw"]
    out["difference_vs_calibrated"] = q_model - mp["calibrated"]
    out["logit_difference"] = float(logit(q_model) - logit(mp["raw"]))
    if quote.two_sided:
        a, b = quote.ask, quote.bid
        fee_yes = fee.taker(a, 100) / 100.0
        fee_no = fee.taker(1 - b, 100) / 100.0
        ev_yes = q_model - a - fee_yes
        ev_no = b - q_model - fee_no
        out.update({"spread": a - b, "half_spread": (a - b) / 2, "fee_yes_per_contract": fee_yes,
                    "fee_no_per_contract": fee_no, "ev_buy_yes": ev_yes, "ev_buy_no": ev_no,
                    "breakeven_yes": a + fee_yes, "breakeven_no": b - fee_no,
                    "no_trade_band": no_trade_band(quote, fee)})
        side = "yes" if ev_yes >= ev_no else "no"
        best = max(ev_yes, ev_no)
        out["best_side"] = side if best > 0 else None
        out["best_ev"] = best
        if side == "yes":
            out["p_edge_positive"] = prob_edge_positive(q_model, q_sd_logit, a + fee_yes)
            sizing = size_binary_position(q_model, a, fee.taker, limits, depth=quote.ask_size, side="yes")
        else:
            out["p_edge_positive"] = 1.0 - prob_edge_positive(q_model, q_sd_logit, b - fee_no)
            sizing = size_binary_position(1 - q_model, 1 - b, fee.taker, limits, depth=quote.bid_size, side="no")
        out["sizing"] = sizing
        if a - b > 0.10:
            out["warnings"].append("spread wider than 10c: the price pins the probability down only loosely")
    else:
        out["warnings"].append("one-sided book: no executable comparison")
    if quote.volume_24h is not None and quote.volume_24h < 100:
        out["warnings"].append("thin market: under 100 contracts traded in 24h")
    if hours_to_close is not None and hours_to_close < 1:
        out["warnings"].append("under one hour to close: information may arrive faster than you can trade")
    out["liquidity"] = {"bid_size": quote.bid_size, "ask_size": quote.ask_size, "volume_24h": quote.volume_24h,
                        "open_interest": quote.open_interest}
    if out.get("best_side") is None and "best_ev" in out:
        out["verdict"] = "no trade: the difference does not cover half the spread plus fees"
    elif "best_ev" in out:
        sz = out["sizing"]
        out["verdict"] = (f"positive EV on {out['best_side'].upper()} ({out['best_ev'] * 100:.1f}c per contract); "
                          f"size {sz['contracts']} contracts (bound by {sz['binding']})")
    _ = math
    return out

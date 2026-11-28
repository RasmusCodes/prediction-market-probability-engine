"""Position sizing for binary contracts: Kelly with costs, and hard risk constraints on top.

Kelly for one binary contract
    A YES contract pays 1 if the event happens. With all-in cost c per contract (price plus fee) and belief q,
    spending a fraction s of wealth W buys sW/c contracts, and wealth becomes W(1 + s(1-c)/c) or W(1 - s).
    Expected log growth g(s) = q log(1 + s b) + (1 - q) log(1 - s), with net odds b = (1 - c)/c.
    Setting g'(s) = 0:  s* = q - (1 - q)/b = (q - c) / (1 - c)   (bet only if q > c).
    The growth at s* is KL(Bern(q) || Bern(c)): the information-theoretic edge over the price, after costs.

Why the result needs constraints
    * q is an estimate. The log-growth objective is linear in q for a fixed s, so a posterior distribution for q
      leads to the same s* as its mean: uncertainty enters only through how far the mean is shrunk toward the
      market. Over-estimating q by a few points can turn a positive-growth bet into a negative-growth one (full
      Kelly at twice the true edge has zero growth). Fractional Kelly (lambda < 1) is the standard hedge.
    * Liquidity: the quoted ask is good only for the displayed size; beyond it the average price walks the book.
    * Hard limits: per-position loss cap, total exposure cap, minimum edge after fees, integer contracts.

Correlated portfolio Kelly
    For several contracts with dependent outcomes, maximise E log(1 + sum_j s_j r_j) over Monte Carlo outcome
    scenarios, s_j >= 0, sum s_j <= budget, s_j <= cap_j. The objective is concave; projected gradient ascent
    (from scratch) finds the optimum, checked against SciPy's SLSQP in the tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

__all__ = [
    "kelly_fraction", "kelly_growth", "fractional_kelly", "walk_book", "RiskLimits", "size_binary_position",
    "portfolio_kelly", "shrink_to_market", "prob_edge_positive",
]


def kelly_fraction(q: float, cost: float) -> float:
    """Fraction of wealth to spend on YES contracts with all-in cost ``cost`` per contract; 0 if no edge."""
    if cost <= 0.0 or cost >= 1.0:
        return 0.0
    return max(0.0, (q - cost) / (1.0 - cost))


def kelly_growth(q: float, cost: float, s: float) -> float:
    """Expected log growth of spending fraction s of wealth at all-in cost ``cost`` with true probability q."""
    if s <= 0:
        return 0.0
    if s >= 1:
        return -math.inf
    b = (1.0 - cost) / cost
    return q * math.log1p(s * b) + (1.0 - q) * math.log1p(-s)


def fractional_kelly(q: float, cost: float, lam: float = 0.25) -> float:
    return lam * kelly_fraction(q, cost)


def shrink_to_market(q: float, p_market: float, model_weight: float) -> float:
    """Logit-space precision weighting of model and market: weight 1 = trust the model fully, 0 = the market."""
    lq = math.log(q / (1 - q))
    lm = math.log(p_market / (1 - p_market))
    z = model_weight * lq + (1 - model_weight) * lm
    return 1.0 / (1.0 + math.exp(-z))


def prob_edge_positive(q_mean: float, q_sd_logit: float, cost: float) -> float:
    """P(q > cost) if logit q ~ N(logit q_mean, q_sd_logit^2): the uncertainty of an apparent edge."""
    from .special import norm_cdf
    if q_sd_logit <= 0:
        return float(q_mean > cost)
    z = (math.log(q_mean / (1 - q_mean)) - math.log(cost / (1 - cost))) / q_sd_logit
    return float(norm_cdf(z))


def walk_book(levels: list[tuple[float, float]], contracts: float) -> dict:
    """Average fill price when buying ``contracts`` against ask levels [(price, size), ...] sorted best first."""
    remaining = contracts
    cost = 0.0
    filled = 0.0
    for price, size in levels:
        take = min(size, remaining)
        cost += take * price
        filled += take
        remaining -= take
        if remaining <= 1e-12:
            break
    return {"filled": filled, "avg_price": cost / filled if filled > 0 else float("nan"), "notional": cost,
            "unfilled": max(remaining, 0.0)}


@dataclass
class RiskLimits:
    bankroll: float = 1000.0
    kelly_multiplier: float = 0.25        # fractional Kelly
    max_fraction_per_position: float = 0.05  # cap on money at risk in one contract, as a share of bankroll
    max_loss_per_position: float | None = None  # absolute dollar cap on the worst-case loss
    min_edge_per_contract: float = 0.01   # required EV after fees, in dollars per contract
    max_share_of_depth: float = 1.0       # never take more than this share of the displayed size
    max_contracts: int | None = None      # venue or self-imposed position limit

    def to_dict(self) -> dict:
        return asdict(self)


def size_binary_position(q: float, price: float, fee_per_contract_fn, limits: RiskLimits,
                         depth: float | None = None, side: str = "yes") -> dict:
    """Contracts to buy on one side at ``price`` (the ask of that side), and why.

    fee_per_contract_fn(price, n) -> total fee in dollars for n contracts (rounding included).
    For side == "no", pass q = P(NO) and price = NO ask (= 1 - YES bid).
    Returns the size, the Kelly fraction, expected value, worst-case loss and which limit bound.
    """
    unit_fee = fee_per_contract_fn(price, 100) / 100.0
    cost = price + unit_fee
    ev = q - cost
    out = {"side": side, "q": q, "price": price, "fee_per_contract": unit_fee, "all_in_cost": cost,
           "ev_per_contract": ev, "kelly_full": kelly_fraction(q, cost), "contracts": 0, "binding": None}
    if ev < limits.min_edge_per_contract:
        out["binding"] = "min_edge"
        return out
    frac = limits.kelly_multiplier * out["kelly_full"]
    caps = {"kelly": frac * limits.bankroll / cost,
            "max_fraction": limits.max_fraction_per_position * limits.bankroll / cost}
    if limits.max_loss_per_position is not None:
        caps["max_loss"] = limits.max_loss_per_position / cost
    if depth is not None:
        caps["depth"] = limits.max_share_of_depth * depth
    if limits.max_contracts is not None:
        caps["position_limit"] = float(limits.max_contracts)
    binding = min(caps, key=caps.get)
    n = int(math.floor(caps[binding] + 1e-9))
    # exact fee with rounding for the final size; drop size if rounding destroys the edge
    while n > 0 and q * n - (price * n + fee_per_contract_fn(price, n)) < limits.min_edge_per_contract * n:
        n -= 1
    fee = fee_per_contract_fn(price, n) if n > 0 else 0.0
    out.update({"contracts": n, "binding": binding, "caps": caps, "fee_total": fee,
                "expected_profit": q * n - price * n - fee, "max_loss": price * n + fee,
                "max_gain": (1 - price) * n - fee, "kelly_used": frac})
    return out


def portfolio_kelly(returns_scenarios, budget: float = 1.0, caps=None, steps: int = 3000, lr: float = 0.05,
                    weights=None) -> dict:
    """Maximise mean log(1 + R s) over scenarios by projected gradient ascent.

    returns_scenarios: (S, k) matrix, entry = return per unit of wealth put in position j under scenario s
    (for a YES contract bought at all-in cost c: (Y - c) / c). Constraints: s >= 0, sum s <= budget, s <= caps.
    """
    R = np.asarray(returns_scenarios, dtype=float)
    S, k = R.shape
    w = np.full(S, 1.0 / S) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    caps = np.full(k, budget) if caps is None else np.asarray(caps, dtype=float)
    s = np.zeros(k)

    def project(v):
        v = np.clip(v, 0.0, caps)
        if v.sum() <= budget:
            return v
        # bisection on a shift tau so that sum clip(v - tau, 0, caps) = budget
        lo, hi = 0.0, float(v.max())
        for _ in range(100):
            tau = 0.5 * (lo + hi)
            if np.clip(v - tau, 0.0, caps).sum() > budget:
                lo = tau
            else:
                hi = tau
        return np.clip(v - hi, 0.0, caps)

    def objective(v):
        g = 1.0 + R @ v
        if np.any(g <= 0):
            return -np.inf
        return float(w @ np.log(g))

    f = objective(s)
    for _ in range(steps):
        g = 1.0 + R @ s
        grad = R.T @ (w / g)
        step = lr
        while step > 1e-12:
            cand = project(s + step * grad)
            fc = objective(cand)
            if fc >= f:
                s, f = cand, fc
                break
            step *= 0.5
        else:
            break
    return {"fractions": s, "growth": f, "budget_used": float(s.sum())}

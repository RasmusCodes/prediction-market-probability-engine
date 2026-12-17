"""Capped Kalshi execution: risk guard, signed adapter (dry-run / semi / auto), reconciliation and the daemon.

Dry-run and Kalshi's demo exchange are the defaults. Nothing here can send an order without passing
``risk.RiskGuard``; the limits it enforces are hard ceilings that config/risk_limits.yaml can only tighten.
"""
from .risk import AccountState, OrderIntent, RiskDecision, RiskGuard, RiskLimits, load_limits

__all__ = ["AccountState", "OrderIntent", "RiskDecision", "RiskGuard", "RiskLimits", "load_limits"]

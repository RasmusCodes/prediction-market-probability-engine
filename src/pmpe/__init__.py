"""pmpe - prediction-market probability engine.

Every important algorithm is implemented from first principles with NumPy (see ``pmpe.core``) and checked against a
trusted library in the test suite. Market access is read-only everywhere except the opt-in ``pmpe.execution`` layer,
which places capped limit orders on Kalshi behind a deterministic risk guard (dry-run and the demo exchange by default).
"""
__version__ = "1.0.0"
MODEL_VERSION = "pmpe-1.0.0"

__all__ = ["__version__", "MODEL_VERSION"]

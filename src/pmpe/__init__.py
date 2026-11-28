"""pmpe - prediction-market probability engine.

Every important algorithm is implemented from first principles with NumPy (see ``pmpe.core``) and checked against a
trusted library in the test suite. The package never places orders: market access is read-only.
"""
__version__ = "1.0.0"
MODEL_VERSION = "pmpe-1.0.0"

__all__ = ["__version__", "MODEL_VERSION"]

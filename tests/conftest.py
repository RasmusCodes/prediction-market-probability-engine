"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """No test reads a real .env: pmpe daemon and pmpe reconcile load the KALSHI_* settings from it at start."""
    monkeypatch.setenv("PMPE_NO_DOTENV", "1")

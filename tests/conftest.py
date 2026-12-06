import pytest


@pytest.fixture(autouse=True)
def _default_thresholds(monkeypatch):
    """Prevent .env runtime thresholds from leaking across unit tests."""
    monkeypatch.setenv("SHIELD_ANNOTATE_THRESHOLD", "0.5")
    monkeypatch.setenv("SHIELD_QUARANTINE_THRESHOLD", "0.9")
    # Tests never call a live provider; verifier tests enable it explicitly.
    monkeypatch.setenv("SHIELD_CONTEXTUAL_VERIFIER", "false")

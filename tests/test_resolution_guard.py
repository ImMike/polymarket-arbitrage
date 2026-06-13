"""Tests for the optional, advisory, fail-open resolution guard.

These prove the two load-bearing claims:
  1. Fail-open: if the gate is unreachable/errors/unauthenticated, a trade is
     still allowed (the guard never takes the bot down with it).
  2. Block path: a real divergence verdict makes the guard skip the trade.

The response bodies use the live Crosswire FSAO field names
(execution_verdict, semantically_fungible, findings[].severity/detail).
"""
import httpx
import pytest

from core.resolution_guard import (
    check_resolution_risk,
    allows_trade,
    ResolutionCheck,
)


class _FakeResp:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


# --- a real-shaped BLOCK body (captured from a live WC void-rule pair) ---
BLOCK_BODY = {
    "execution_verdict": "block",
    "semantically_fungible": False,
    "matching_confidence": 0.98,
    "void_rule_divergence_flag": True,
    "findings": [
        {
            "code": "void_rule",
            "severity": "fatal",
            "detail": "Void conditions differ: one leg resolves \"No\" on "
                      "cancellation while the other settles to a fair price.",
            "affects_fungibility": True,
        }
    ],
}

SAFE_BODY = {
    "execution_verdict": "safe",
    "semantically_fungible": True,
    "findings": [],
}


def test_fail_open_when_gate_raises(monkeypatch):
    """Network error -> degraded -> trade still allowed (advisory)."""
    def boom(*a, **k):
        raise httpx.ConnectError("gate down")
    monkeypatch.setattr(httpx, "post", boom)

    check = check_resolution_risk("0xabc", "KX-TEST", api_key="k")
    assert check.degraded is True
    assert check.verdict == "degraded"
    assert allows_trade(check) is True


def test_fail_open_on_non_200(monkeypatch):
    """401 (no/invalid key) or 5xx -> degraded -> trade still allowed."""
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _FakeResp(401, {"detail": "invalid_or_missing_api_key"}))

    check = check_resolution_risk("0xabc", "KX-TEST")  # no key
    assert check.degraded is True
    assert allows_trade(check) is True


def test_block_path_skips_trade(monkeypatch):
    """A live BLOCK verdict -> trade is not allowed, and the fatal finding surfaces."""
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _FakeResp(200, BLOCK_BODY))

    check = check_resolution_risk("0xabc", "KX-TEST", api_key="k")
    assert check.degraded is False
    assert check.verdict == "block"
    assert check.fungible is False
    assert "Void conditions differ" in (check.finding or "")
    assert allows_trade(check) is False


def test_safe_path_allows_trade(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _FakeResp(200, SAFE_BODY))

    check = check_resolution_risk("0xabc", "KX-TEST", api_key="k")
    assert check.verdict == "safe"
    assert allows_trade(check) is True
    assert allows_trade(check, strict=True) is True


def test_strict_mode_halts_on_uncertainty():
    """Strict: anything other than a confirmed SAFE stops the trade,
    including a degraded (unreachable-gate) verdict."""
    degraded = ResolutionCheck("degraded", True, None, True)
    caution = ResolutionCheck("caution", True, None, False)
    assert allows_trade(degraded, strict=True) is False
    assert allows_trade(caution, strict=True) is False
    assert allows_trade(degraded, strict=False) is True   # advisory still proceeds

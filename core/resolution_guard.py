"""Optional, advisory, fail-open pre-trade resolution-risk check (Crosswire).

OFF by default. When enabled, asks the Crosswire gate whether the two contracts
in a cross-platform pair actually settle on the same thing -- catching
void-rule / scope / settlement-source / settlement-timing divergence that the
text-similarity matcher in ``cross_platform_arb.py`` cannot see. It never blocks
the bot on its own failure: if the gate is unreachable, slow, errors, or is not
authenticated, it returns a pass-through ``degraded`` verdict and the bot
proceeds exactly as if the guard were absent.

Sends ONLY the two market references and the outcome leg. Never positions,
sizes, or strategy.

Endpoint notes (verified against the live API, 2026-06-13):
  * REST ``POST /v1/audit`` returns the full FSAO object but REQUIRES a free
    ``X-API-Key`` (a request with no key returns 401 -> this guard fails open,
    i.e. does nothing). Get a free key at https://crosswire-api.com .
  * A fully keyless path exists via the MCP tool ``check_resolution_risk`` at
    ``/mcp`` (JSON-RPC). It is not used here to keep this a single dependency-free
    ``httpx`` call; operators who prefer zero key management can wire that route.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal, Optional

import httpx

log = logging.getLogger(__name__)

Verdict = Literal["safe", "caution", "block", "degraded"]

# Free, public endpoint.
DEFAULT_BASE_URL = "https://api.crosswire-api.com"


@dataclass(frozen=True)
class ResolutionCheck:
    verdict: Verdict
    fungible: bool          # do the two legs settle on the same thing?
    finding: Optional[str]  # the fatal divergence, if any (human-readable)
    degraded: bool          # True => the gate could not answer; fail-open


def check_resolution_risk(
    polymarket_condition_id: str,
    kalshi_ticker: str,
    *,
    outcome: str = "YES",
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    timeout_s: float = 1.5,
    strict: bool = False,
) -> ResolutionCheck:
    """Advisory pre-trade check for one cross-venue pair. Fail-open by design.

    ``outcome`` labels which leg of the two markets is being compared (e.g. the
    traded token, ``"YES"``/``"NO"``, or a team label). The API requires it; the
    fatal void-rule / settlement divergences are market-level properties, so they
    surface regardless of the exact outcome label supplied.
    """
    headers = {"X-API-Key": api_key} if api_key else {}
    leg = lambda venue, mid: {"venue": venue, "market_id": mid, "outcome": outcome}
    payload = {
        "market_a": leg("polymarket", polymarket_condition_id),
        "market_b": leg("kalshi", kalshi_ticker),
        "mode": "strict" if strict else "advisory",
    }
    try:
        resp = httpx.post(
            f"{base_url}/v1/audit", json=payload, headers=headers, timeout=timeout_s
        )
        if resp.status_code != 200:
            # 401 (no/invalid key) / 402 / 422 / 5xx / rate-limited => never block.
            log.debug("resolution_guard: gate returned %s; failing open", resp.status_code)
            return ResolutionCheck("degraded", True, None, True)
        body = resp.json()
        verdict: Verdict = body.get("execution_verdict", "degraded")
        fungible = bool(body.get("semantically_fungible", verdict != "block"))
        fatal = next(
            (f for f in body.get("findings", []) if f.get("severity") == "fatal"), None
        )
        finding = fatal.get("detail") if fatal else None
        return ResolutionCheck(verdict, fungible, finding, False)
    except Exception as exc:  # network, timeout, malformed body -- all fail-open
        log.debug("resolution_guard: %s; failing open", exc)
        return ResolutionCheck("degraded", True, None, True)


def allows_trade(check: ResolutionCheck, *, strict: bool = False) -> bool:
    """Advisory (default): only a live BLOCK stops the trade; degraded/caution/safe
    proceed. Strict (opt-in): anything other than a confirmed SAFE stops the trade
    (so an unreachable gate also stops the trade -- halt-on-uncertainty)."""
    if strict:
        return check.verdict == "safe"
    return check.verdict != "block"

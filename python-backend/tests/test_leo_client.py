"""Tests for the shared Leo infrastructure: token cache, rate limiter, retry-on-401.

The classifier / planner tests already cover the structured() happy path via
ScriptedLLM. This module focuses on the three production behaviours that the
``docs/leo-api.md`` contract guarantees:

  1. Concurrent 401s collapse to ONE token refresh (epoch dedup).
  2. ``acquire()`` enforces a minimum gap between successive calls.
  3. ``LeoAgentClient.structured()`` retries exactly once on 401 and surfaces
     the success of the retry.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest

from techathon.llm import LeoAgentClient, _LeoRateLimiter, _LeoTokenManager


# ---------------------------------------------------------------------------
# _LeoTokenManager: epoch-based refresh dedup
# ---------------------------------------------------------------------------


def test_token_manager_caches_first_fetch():
    """A second get_with_epoch() must NOT refetch."""
    call_count = {"n": 0}

    async def fetch() -> str:
        call_count["n"] += 1
        return f"token-{call_count['n']}"

    async def go() -> None:
        mgr = _LeoTokenManager(fetch)
        e1, t1 = await mgr.get_with_epoch()
        e2, t2 = await mgr.get_with_epoch()
        assert (e1, t1) == (1, "token-1")
        assert (e2, t2) == (1, "token-1")
        assert call_count["n"] == 1

    asyncio.run(go())


def test_token_manager_concurrent_refresh_collapses_to_one_fetch():
    """Five coroutines that all see the same stale epoch must trigger ONE refresh."""
    call_count = {"n": 0}

    async def fetch() -> str:
        call_count["n"] += 1
        # Tiny delay so the lock contention is observable.
        await asyncio.sleep(0.01)
        return f"token-{call_count['n']}"

    async def go() -> None:
        mgr = _LeoTokenManager(fetch)

        # Seed the cache.
        epoch, _ = await mgr.get_with_epoch()
        assert epoch == 1
        assert call_count["n"] == 1

        # Five concurrent refreshes, all claiming they saw epoch=1.
        results = await asyncio.gather(
            *[mgr.refresh_if_stale(epoch) for _ in range(5)]
        )

        # Exactly ONE additional fetch should have run (epoch went 1 -> 2),
        # and every caller must see the same new (epoch, token).
        assert call_count["n"] == 2, f"expected 2 total fetches, got {call_count['n']}"
        epochs = {e for e, _ in results}
        tokens = {t for _, t in results}
        assert epochs == {2}
        assert tokens == {"token-2"}

    asyncio.run(go())


def test_token_manager_stale_epoch_ignored():
    """A caller passing a NEW epoch should not trigger a redundant refresh."""
    call_count = {"n": 0}

    async def fetch() -> str:
        call_count["n"] += 1
        return f"token-{call_count['n']}"

    async def go() -> None:
        mgr = _LeoTokenManager(fetch)
        epoch_1, _ = await mgr.get_with_epoch()                # epoch=1, fetch #1
        epoch_2, _ = await mgr.refresh_if_stale(epoch_1)       # epoch=2, fetch #2
        # Pass the now-stale epoch_1 again: refresh should NOT run.
        epoch_3, _ = await mgr.refresh_if_stale(epoch_1)       # no-op
        assert (epoch_2, epoch_3) == (2, 2)
        assert call_count["n"] == 2

    asyncio.run(go())


# ---------------------------------------------------------------------------
# _LeoRateLimiter: >=N-second gap between successive calls
# ---------------------------------------------------------------------------


def test_rate_limiter_enforces_minimum_gap():
    """Three back-to-back acquires must span >= 2 * min_interval wall time."""

    async def go() -> float:
        limiter = _LeoRateLimiter(min_interval_seconds=0.05)
        start = time.monotonic()
        await limiter.acquire()
        await limiter.acquire()
        await limiter.acquire()
        return time.monotonic() - start

    elapsed = asyncio.run(go())
    # 3 acquires => first is free, next two must wait 0.05s each.
    # Allow a tiny slack below the theoretical 0.1 to absorb scheduler jitter,
    # but the test must still prove the limiter is enforcing some gap.
    assert elapsed >= 0.09, f"expected >= 0.09s wall time, got {elapsed:.3f}s"


def test_rate_limiter_serializes_concurrent_acquires():
    """5 concurrent acquires must serialize through the gate.

    Cumulative wait should be at least 4 * min_interval (the first call goes
    immediately, the others wait progressively).
    """

    async def go() -> float:
        limiter = _LeoRateLimiter(min_interval_seconds=0.05)
        start = time.monotonic()
        await asyncio.gather(*[limiter.acquire() for _ in range(5)])
        return time.monotonic() - start

    elapsed = asyncio.run(go())
    # First is free, next four wait 0.05, 0.10, 0.15, 0.20 -> last finishes at 0.20.
    # Allow some slack.
    assert elapsed >= 0.18, f"expected >= 0.18s wall time, got {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# LeoAgentClient: retry-on-401
# ---------------------------------------------------------------------------


def _fake_response(status_code: int) -> httpx.Response:
    """Build a minimal httpx.Response wired to a request, so raise_for_status() works."""
    req = httpx.Request("POST", "https://example.invalid/api")
    return httpx.Response(status_code, request=req)


def test_structured_refreshes_and_retries_on_401(monkeypatch: pytest.MonkeyPatch):
    """First _post_once raises 401 -> client must refresh the bearer and retry.

    We patch ``_post_once`` directly so the test stays network-free, and we
    swap the module-level token manager for a counting fake so we can also
    assert that the refresh hit the cache (and only once).
    """
    from techathon import llm as llm_mod

    # --- Fake token manager (counts fetches; returns "fresh"/"stale" tokens) ---
    fetches = {"n": 0}

    async def fake_fetch() -> str:
        fetches["n"] += 1
        return f"bearer-{fetches['n']}"

    fake_mgr = _LeoTokenManager(fake_fetch)
    monkeypatch.setattr(llm_mod, "_TOKEN_MANAGER", fake_mgr)
    # Force the rate limiter to be near-instant so the test stays fast.
    monkeypatch.setattr(llm_mod, "_RATE_LIMITER", _LeoRateLimiter(0.0))

    # --- Stub LeoAgentClient.structured-time dependencies ---
    monkeypatch.setenv("LEO_SUBSCRIPTION_KEY", "fake-subkey")
    # Make sure no static bearer leaks in from the user's real .env.
    monkeypatch.delenv("LEO_BEARER_TOKEN", raising=False)

    client = LeoAgentClient(agent_id="fake-agent")

    call_log: list[str] = []

    async def fake_post_once(self: LeoAgentClient, body: dict, bearer: str) -> dict:
        call_log.append(bearer)
        if len(call_log) == 1:
            raise httpx.HTTPStatusError(
                "401 Unauthorized",
                request=_fake_response(401).request,
                response=_fake_response(401),
            )
        return {"ok": True, "bearer_used": bearer}

    monkeypatch.setattr(LeoAgentClient, "_post_once", fake_post_once)

    result = asyncio.run(client.structured("hello", {}))

    # Two attempts, second one succeeded.
    assert len(call_log) == 2, f"expected 2 POST attempts, got {len(call_log)}"
    # First call used bearer-1 (the cached one). Second call used bearer-2
    # (the freshly-refreshed one).
    assert call_log == ["bearer-1", "bearer-2"], call_log
    assert result == {"ok": True, "bearer_used": "bearer-2"}
    # Token cache: one fetch to seed the cache, one to refresh on 401.
    assert fetches["n"] == 2


def test_structured_does_not_retry_on_non_401(monkeypatch: pytest.MonkeyPatch):
    """Non-401 errors must bubble up immediately (no token refresh, no retry)."""
    from techathon import llm as llm_mod

    fetches = {"n": 0}

    async def fake_fetch() -> str:
        fetches["n"] += 1
        return "bearer"

    monkeypatch.setattr(llm_mod, "_TOKEN_MANAGER", _LeoTokenManager(fake_fetch))
    monkeypatch.setattr(llm_mod, "_RATE_LIMITER", _LeoRateLimiter(0.0))
    monkeypatch.setenv("LEO_SUBSCRIPTION_KEY", "fake-subkey")
    monkeypatch.delenv("LEO_BEARER_TOKEN", raising=False)

    client = LeoAgentClient(agent_id="fake-agent")

    call_log: list[str] = []

    async def fake_post_once(self: LeoAgentClient, body: dict, bearer: str) -> dict:
        call_log.append(bearer)
        raise httpx.HTTPStatusError(
            "500 Server Error",
            request=_fake_response(500).request,
            response=_fake_response(500),
        )

    monkeypatch.setattr(LeoAgentClient, "_post_once", fake_post_once)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.structured("hello", {}))

    # Single attempt: no retry, no extra token fetch.
    assert len(call_log) == 1, call_log
    assert fetches["n"] == 1


def test_structured_with_static_bearer_does_not_refresh_on_401(monkeypatch: pytest.MonkeyPatch):
    """If a static bearer is configured, 401 must raise -- never touch the cache."""
    from techathon import llm as llm_mod

    fetches = {"n": 0}

    async def fake_fetch() -> str:
        fetches["n"] += 1
        return "should-never-be-fetched"

    monkeypatch.setattr(llm_mod, "_TOKEN_MANAGER", _LeoTokenManager(fake_fetch))
    monkeypatch.setattr(llm_mod, "_RATE_LIMITER", _LeoRateLimiter(0.0))
    monkeypatch.setenv("LEO_SUBSCRIPTION_KEY", "fake-subkey")
    monkeypatch.setenv("LEO_BEARER_TOKEN", "static-bearer-from-env")

    client = LeoAgentClient(agent_id="fake-agent")

    async def fake_post_once(self: LeoAgentClient, body: dict, bearer: str) -> dict:
        raise httpx.HTTPStatusError(
            "401 Unauthorized",
            request=_fake_response(401).request,
            response=_fake_response(401),
        )

    monkeypatch.setattr(LeoAgentClient, "_post_once", fake_post_once)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.structured("hello", {}))

    # Token manager must NOT have been consulted at all.
    assert fetches["n"] == 0

"""LLM abstraction layer — the ONLY file that talks to a real LLM endpoint.

All LLM calls in the system go through this module. No other file may import
`httpx` for LLM use or call an LLM endpoint directly. Grep for raw HTTP /
SDK imports outside this file to verify the constraint.

Two backends:
  - LeoAgentClient: production. Calls the internal GEP Leo agentic-orchestration
    API. Each agent (judge, planner, per-domain subagents) is a separate
    `agent_id`; system prompt and output schema are configured on the platform.
  - ScriptedLLM:    dev / test stub, no network calls.

Usage:
    from techathon.llm import LeoAgentClient, ScriptedLLM

    # Production:
    llm = LeoAgentClient(agent_id="913cd6ce-08a8-4263-852d-41071e7266cf")
    result = await llm.structured(prompt, schema)   # schema lives on platform

    # Tests / offline dev:
    llm = ScriptedLLM({"domain": "GENERAL", "confidence": 0.5, "rationale": "stub"})
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Minimal interface every LLM backend must satisfy.

    Keeping this narrow means swapping providers (Anthropic → OpenAI → local)
    only requires changing one file.
    """

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        """Call the model and return a dict that validates against `schema`.

        The implementation must guarantee schema-valid JSON (via constrained
        decoding, tool-use, or post-parse validation). Callers can rely on
        the returned dict being safe to pass to ``Model.model_validate()``.

        ``system`` is an optional system prompt. Keep router-side system prompts
        SHORT and task-specific (see techathon.intent.judge for the canonical
        example) — long generic system prompts violate the rubric constraint
        that the router must not be "a generic LLM call".
        """
        ...


class ScriptedLLM:
    """Dev / test stub that returns a preset response without any API call.

    Identical to the stub in the sample planner.py. Counts how many times
    ``structured()`` was called so tests can assert the short-circuit path
    makes zero LLM calls.

    Example::

        llm = ScriptedLLM({"nodes": [
            {"id": "t1", "agent": "data_query", "task": "find top albums", "deps": [], "complexity": "low"},
        ]})
        plan = await planner.plan(classification, agents, llm=llm)
        assert llm.calls == 1
    """

    def __init__(self, response: dict[str, Any] | None = None, *, label: str = "scripted"):
        self.response: dict[str, Any] = response if response is not None else {"nodes": []}
        self.calls: int = 0
        self._label = label

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        self.calls += 1
        print(
            f"[mock-llm] calling {self._label} (call #{self.calls})",
            file=sys.stderr,
        )
        return self.response


# ---------------------------------------------------------------------------
# GEP Leo agentic-orchestration client
# ---------------------------------------------------------------------------

# Default env-var names. Override via constructor args if needed.
_LEO_BASE_URL_ENV = "LEO_BASE_URL"
_LEO_BEARER_ENV = "LEO_BEARER_TOKEN"
_LEO_SUBKEY_ENV = "LEO_SUBSCRIPTION_KEY"
_LEO_TOKEN_URL_ENV = "LEO_TOKEN_URL"
_LEO_BPC_ENV = "LEO_BPC"
_LEO_TIMEOUT_ENV = "LEO_TIMEOUT_SECONDS"
_LEO_DEFAULT_BASE = "https://api-leodev.gep.com/leo-agentic-runtime-node-api/v1/workflow-engine"
_LEO_DEFAULT_TOKEN_URL = (
    "https://internal-leoaksdev.gep.com/leo-portal-tokenproxy-api"
    "/api/v1/TokenProxy/BpcSpecificToken"
)
_LEO_DEFAULT_BPC = "20210511"
_LEO_DEFAULT_TIMEOUT_S = 120.0


def _leo_timeout_seconds(override: float | None = None) -> float:
    if override is not None:
        return override
    raw = os.getenv(_LEO_TIMEOUT_ENV)
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return _LEO_DEFAULT_TIMEOUT_S

# Minimum gap between any two Leo API calls coming out of this process. APIM
# rate-limits tight bursts and we've also seen packet loss at sub-300ms
# pacing against the Leo backend. Tune via tests if APIM proves more lenient.
_LEO_MIN_REQUEST_INTERVAL_S = 0.30


async def _fetch_leo_bearer(token_url: str, bpc: str, timeout: float) -> str:
    """GET the BPC-specific bearer token from the Leo token-proxy.

    The proxy returns the raw opaque token as ``text/plain`` (no JSON envelope,
    no expiry metadata). Cheap unauthenticated intranet GET. Cached in-process
    by ``_LeoTokenManager`` -- this function is the slow path it falls back to.
    """
    import httpx

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(token_url, params={"bpc": bpc})
        response.raise_for_status()
        token = response.text.strip()
    if not token:
        raise RuntimeError(
            f"Leo token-proxy returned an empty body (status={response.status_code})."
        )
    return token


# ---------------------------------------------------------------------------
# Shared infrastructure: token cache + rate limiter
#
# Every Leo API call in the process goes through ONE token cache and ONE
# rate limiter. That gives us:
#   * a single bearer-token refresh on 401 even when N agents fail in parallel
#   * a hard >=300ms gap between API calls regardless of how many subagents
#     the dispatcher fans out concurrently
#
# See ``docs/leo-api.md`` for the design rationale and the contract the
# dispatcher / merger teams should follow when they add their own agents.
# ---------------------------------------------------------------------------


class _LeoTokenManager:
    """Process-wide bearer-token cache with epoch-based refresh dedup.

    Tokens last a while (no expiry header but observed validity is minutes),
    so we cache the bearer in-process and only refresh when an API call
    actually returns 401. The epoch counter lets concurrent callers tell
    "I saw the now-stale token" apart from "I already see a freshly-refreshed
    token" so we never fire two parallel refresh requests for the same
    invalidation event.

    Usage::

        epoch, bearer = await manager.get_with_epoch()
        try:
            await call_api(bearer)
        except HTTPStatusError as e:
            if e.response.status_code == 401:
                _, bearer = await manager.refresh_if_stale(epoch)
                await call_api(bearer)  # retry once
    """

    def __init__(self, fetch: Callable[[], Awaitable[str]]):
        self._fetch = fetch
        self._lock = asyncio.Lock()
        self._token: str | None = None
        self._epoch: int = 0   # bumped on each successful fetch

    async def get_with_epoch(self) -> tuple[int, str]:
        """Return the cached (epoch, bearer); fetch one if the cache is empty."""
        if self._token is not None:
            return self._epoch, self._token
        async with self._lock:
            if self._token is None:
                self._token = await self._fetch()
                self._epoch += 1
            return self._epoch, self._token  # type: ignore[return-value]

    async def refresh_if_stale(self, seen_epoch: int) -> tuple[int, str]:
        """Refresh only if no concurrent caller has already refreshed.

        Pass the epoch you saw when you made the request that 401'd. If the
        cache epoch is still that, you're the first to notice -- go fetch.
        If somebody else already advanced the epoch, return their new token.
        """
        async with self._lock:
            if self._epoch != seen_epoch and self._token is not None:
                return self._epoch, self._token
            self._token = await self._fetch()
            self._epoch += 1
            return self._epoch, self._token  # type: ignore[return-value]


class _LeoRateLimiter:
    """Async ticket-based >=N-seconds-between-calls gate.

    Each ``acquire()`` reserves the next available slot (under a brief lock),
    releases the lock, then sleeps until that slot. So N concurrent callers
    serialize through the limiter (cumulative wait ~ N * min_interval) but
    their HTTP work runs in parallel after the gate.
    """

    def __init__(self, min_interval_seconds: float):
        self._lock = asyncio.Lock()
        self._next_allowed_monotonic: float = 0.0
        self._min_interval = min_interval_seconds

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed_monotonic)
            self._next_allowed_monotonic = scheduled + self._min_interval
        sleep_for = scheduled - now
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)


# Module-level singletons. Lazily built on first use so importing this module
# never touches the network or creates loop-bound state.
_TOKEN_MANAGER: _LeoTokenManager | None = None
_RATE_LIMITER: _LeoRateLimiter | None = None


def _get_token_manager(token_url: str, bpc: str, timeout: float) -> _LeoTokenManager:
    """One token cache for the whole process; built on first call."""
    global _TOKEN_MANAGER
    if _TOKEN_MANAGER is None:
        async def _fetch() -> str:
            return await _fetch_leo_bearer(token_url, bpc, timeout)
        _TOKEN_MANAGER = _LeoTokenManager(_fetch)
    return _TOKEN_MANAGER


def _get_rate_limiter() -> _LeoRateLimiter:
    """One rate limiter for the whole process; built on first call."""
    global _RATE_LIMITER
    if _RATE_LIMITER is None:
        _RATE_LIMITER = _LeoRateLimiter(_LEO_MIN_REQUEST_INTERVAL_S)
    return _RATE_LIMITER


class LeoAgentClient:
    """HTTP client for the internal GEP Leo agentic-orchestration platform.

    Each Leo agent is a separate URL (`{base}/{agent_id}/invoke`) with its own
    system prompt + output schema configured on the platform. From Python's
    side we POST the user message and unwrap the response envelope. That means
    the ``schema`` and ``system`` args of ``structured()`` are IGNORED here —
    they're owned by the platform. Pydantic re-validates on the calling side.

    Env vars:
      - LEO_SUBSCRIPTION_KEY   required (Azure APIM key)
      - LEO_BASE_URL           optional, defaults to api-leodev.gep.com
      - LEO_TOKEN_URL          optional, defaults to internal-leoaksdev token-proxy
      - LEO_BPC                optional, defaults to 20210511
      - LEO_BEARER_TOKEN       optional override — skips the token-proxy cache
                               (useful for tests or one-off API exploration;
                               static, never refreshed on 401)

    Bearer token + rate limiting: shared process-wide. All ``LeoAgentClient``
    instances reuse a single cached bearer (refreshed lazily on 401, with
    concurrent-call dedup) and a single >=300ms inter-call rate limiter. See
    ``docs/leo-api.md`` for the full contract; this is the layer the
    dispatcher / merger teams must build on top of when they add new agents.


    Response shape (observed):
        {
          "isSuccess": true,
          "returnValue": {
            "messages": [
              {"role": "user",      "content": "..."},
              {"role": "assistant", "content": "<JSON string>"}
            ],
            ...
          }
        }
    We pick the last ``role == "assistant"`` message and ``json.loads`` its
    ``content`` field. The endpoint may stream this as one or more SSE
    ``data:`` events; we concatenate all data lines before parsing.
    """

    def __init__(
        self,
        agent_id: str,
        *,
        base_url: str | None = None,
        bearer_token: str | None = None,
        subscription_key: str | None = None,
        token_url: str | None = None,
        bpc: str | None = None,
        timeout_seconds: float | None = None,
        project: str = "dashboard-landing-page",
        label: str | None = None,
    ):
        self._agent_id = agent_id
        self._label = label or agent_id
        self._base_url = (base_url or os.getenv(_LEO_BASE_URL_ENV) or _LEO_DEFAULT_BASE).rstrip("/")
        # Static override (constructor arg or env var). When set, we never
        # refresh on 401 -- the caller owns this bearer's freshness. Otherwise
        # we read from the process-wide _LeoTokenManager (cached + dedup'd).
        self._static_bearer = bearer_token or os.getenv(_LEO_BEARER_ENV)
        self._subkey = subscription_key or os.getenv(_LEO_SUBKEY_ENV)
        self._token_url = token_url or os.getenv(_LEO_TOKEN_URL_ENV) or _LEO_DEFAULT_TOKEN_URL
        self._bpc = bpc or os.getenv(_LEO_BPC_ENV) or _LEO_DEFAULT_BPC
        self._timeout = _leo_timeout_seconds(timeout_seconds)
        self._project = project
        if not self._subkey:
            raise RuntimeError(
                f"LeoAgentClient needs {_LEO_SUBKEY_ENV} in env (or passed explicitly)."
            )

    def _url(self) -> str:
        return f"{self._base_url}/{self._agent_id}/invoke"

    def _headers(self, bearer: str) -> dict[str, str]:
        return {
            "accept": "text/event-stream",
            "content-type": "application/json",
            "authorization": f"Bearer {bearer}",
            "ocp-apim-subscription-key": self._subkey,
        }

    def _body(self, message: str) -> dict[str, Any]:
        # Mirrors the curl exactly. Per-call fresh body so the agent stays
        # stateless across clauses.
        return {
            "bpc": "",
            "environment": "",
            "version": "",
            "options": {},
            "interface": {
                "inputs": {
                    "partialViewData": "",
                    "message": message,
                    "parameters": {"project": self._project},
                    "lastSelectedAgentId": "",
                    "lastSelectedAgentName": "",
                    "attachments": [],
                }
            },
        }

    @staticmethod
    def _extract_assistant_json(envelope: dict) -> dict:
        """Pull the last assistant message's `content` out of the Leo envelope
        and ``json.loads`` it. Tolerates ```json``` code fences.
        """
        if not envelope.get("isSuccess", True):
            raise RuntimeError(f"Leo agent returned isSuccess=false: {envelope}")
        rv = envelope.get("returnValue") or {}
        messages = rv.get("messages") or []
        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
        if not assistant_msgs:
            raise RuntimeError(f"Leo response had no assistant message: {envelope}")
        content = assistant_msgs[-1].get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Assistant message content was empty: {assistant_msgs[-1]}")

        cleaned = content.strip()
        if cleaned.startswith("```"):
            # strip ```json ... ``` fences if the agent decided to wrap.
            cleaned = cleaned[3:]  # remove opening ```
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3]
            cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            # Some Leo agents prepend text such as
            # "Returning structured response: {...}" even though the payload
            # contains valid JSON. Extract the outer JSON object and validate
            # it downstream instead of failing the whole dispatcher path.
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
            raise RuntimeError(
                f"Assistant content was not valid JSON: {content[:300]}"
            ) from e

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        """POST to the Leo agent; on 401 refresh the bearer and retry ONCE.

        Pipeline per call:
          1. Wait at the rate-limit gate (>=300ms since the previous Leo call).
          2. Read the current (epoch, bearer) from the process-wide cache.
          3. POST. On 401, ask the cache to refresh_if_stale(epoch) -- which
             dedupes against any other coroutine that already noticed the same
             401 -- then retry exactly once.

        ``schema`` and ``system`` are ignored: both are configured on the Leo
        platform side. The caller validates the returned dict with Pydantic.

        See ``docs/leo-api.md`` for the contract this method implements and
        the rationale behind each step.
        """
        import httpx

        preview = " ".join(prompt.split())
        if len(preview) > 80:
            preview = preview[:77] + "..."
        print(
            f"[leo] calling {self._label} (agent_id={self._agent_id}): {preview!r}",
            file=sys.stderr,
        )

        body = self._body(prompt)
        last_exc: httpx.HTTPStatusError | None = None

        for attempt in range(2):
            # 1. rate-limit gate
            await _get_rate_limiter().acquire()

            # 2. obtain a bearer. Static override (env / constructor) wins and
            #    is never refreshed -- callers using it own its freshness.
            if self._static_bearer is not None:
                epoch = -1
                bearer = self._static_bearer
            else:
                epoch, bearer = await _get_token_manager(
                    self._token_url, self._bpc, self._timeout
                ).get_with_epoch()

            # 3. try the POST.
            try:
                return await self._post_once(body, bearer)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if (
                    attempt == 0
                    and exc.response.status_code == 401
                    and self._static_bearer is None
                ):
                    print(
                        f"[leo] 401 from agent {self._agent_id} -- "
                        f"refreshing bearer (epoch {epoch}) and retrying once",
                        file=sys.stderr,
                    )
                    await _get_token_manager(
                        self._token_url, self._bpc, self._timeout
                    ).refresh_if_stale(epoch)
                    continue
                raise

        # Defensive: the loop above either returns or raises.
        assert last_exc is not None  # pragma: no cover
        raise last_exc                # pragma: no cover

    async def _post_once(self, body: dict, bearer: str) -> dict:
        """Single streaming POST + parse. Raises ``httpx.HTTPStatusError`` on
        non-2xx so ``structured()`` can decide whether to retry on 401.

        The endpoint accepts ``text/event-stream`` and may emit one or more
        ``data: {...}`` lines OR just return the full JSON body. We collect
        all data lines into a buffer and parse at the end.
        """
        import httpx

        raw_buffer = ""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST", self._url(), headers=self._headers(bearer), json=body
            ) as response:
                response.raise_for_status()
                async for raw_line in response.aiter_lines():
                    if raw_line is None:
                        continue
                    line = raw_line.strip()
                    if not line or line == "[DONE]":
                        continue
                    if line.startswith("data:"):
                        line = line[len("data:"):].strip()
                        if not line or line == "[DONE]":
                            continue
                    raw_buffer += line

        if not raw_buffer:
            raise RuntimeError(f"LeoAgentClient({self._agent_id}): empty response body")

        # Try parsing the buffer as a single envelope first (the common case).
        try:
            envelope = json.loads(raw_buffer)
            return self._extract_assistant_json(envelope)
        except json.JSONDecodeError:
            pass

        # Fallback: multiple JSON events concatenated. Try parsing each
        # whitespace-separated chunk and use the last successful envelope.
        last_envelope: dict | None = None
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(raw_buffer):
            try:
                obj, end = decoder.raw_decode(raw_buffer, idx)
                if isinstance(obj, dict):
                    last_envelope = obj
                idx = end
                while idx < len(raw_buffer) and raw_buffer[idx].isspace():
                    idx += 1
            except json.JSONDecodeError:
                break

        if last_envelope is None:
            raise RuntimeError(
                f"LeoAgentClient({self._agent_id}): could not parse response.\n"
                f"First 500 chars: {raw_buffer[:500]}"
            )
        return self._extract_assistant_json(last_envelope)
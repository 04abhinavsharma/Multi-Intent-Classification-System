# Calling the Leo Agentic Orchestration API

> Read this before you write any code that hits `api-leodev.gep.com`.
> The pattern documented here is **mandatory** for every Leo API call this
> project makes — including the planner agent and every dispatcher subagent.

---

## TL;DR

All Leo API calls go through [`LeoAgentClient.structured()`](../src/techathon/llm.py).
It already gives you, for free:

1. **One bearer-token cache for the whole process** — not one fetch per call.
2. **Lazy refresh on 401** — try the call, and only refresh when the API
   says "stale".
3. **Concurrent-401 dedup** — 5 parallel agent calls that all see 401
   trigger **one** token refresh, not five.
4. *~300 ms gap between any two Leo calls** — APIM rate-limit safety.

If you're adding a new subagent, do exactly this:

```python
from techathon.llm import LeoAgentClient

client = LeoAgentClient(agent_id="<your-leo-agent-uuid>")
result = await client.structured(user_message, schema={})  # schema/system live on Leo
```

That's it. Don't write your own `httpx` calls to Leo — you'll bypass all
four behaviours above.

---

## Why each behaviour exists

### 1. Token cache (not per-call refresh)

The token-proxy gives us long-lived opaque bearers. There's no expiry header
but observed validity is on the order of minutes. Refreshing on every call
wastes ~100 ms per request on a redundant intranet hop.

Current behaviour: one bearer cached in process memory. First call fetches,
all subsequent calls reuse — until a 401 invalidates it.

### 2. Lazy refresh on 401

The Leo API returns 401 in ~100 ms when the token is stale. That is **far
cheaper** than refreshing eagerly on every call. So our strategy is:

```
try POST -> if 401 -> refresh bearer -> retry once
```

One extra ~100 ms hop on the rare invalidation event, zero overhead on the
hot path.

### 3. Concurrent-401 dedup (the dispatcher concern)

This is the failure mode the dispatcher team specifically asked about:

> "If we launch 5 tasks in parallel and the token has just expired,
> all 5 will hit 401. We must not refresh the token 5 times."

Our fix is an **epoch counter** in the token cache:

| Step | Caller A | Caller B | Caller C | Cache state         |
| ---- | -------- | -------- | -------- | ------------------- |
| 1    | reads (epoch=7, T_old) | reads (7, T_old) | reads (7, T_old) | epoch=7, token=T_old |
| 2    | POST → 401 | POST → 401 | POST → 401 |                     |
| 3    | `refresh_if_stale(7)` acquires lock; epoch still 7 → fetches T_new; sets epoch=8 | (waiting on lock) | (waiting on lock) | epoch=8, token=T_new |
| 4    | returns (8, T_new) | acquires lock; epoch ≠ 7 → returns cached (8, T_new) | acquires lock; epoch ≠ 7 → returns cached (8, T_new) | epoch=8, token=T_new |
| 5    | retry POST with T_new ✅ | retry POST with T_new ✅ | retry POST with T_new ✅ | |

**Net result:** one network refresh, three successful retries. See the
`_LeoTokenManager` class in [`llm.py`](../src/techathon/llm.py) for the
~30-line implementation.

### 4. ≥300 ms inter-call spacing

APIM rate-limits aggressive callers. We've also observed packet-loss-like
behaviour against the Leo backend at sub-300 ms pacing. The constant
`_LEO_MIN_REQUEST_INTERVAL_S = 0.30` in [`llm.py`](../src/techathon/llm.py)
gates this.

The limiter is a **ticket-based async gate**:

- Each `acquire()` reserves the next available slot under a brief lock.
- Then it releases the lock and `asyncio.sleep`s until its slot.

So if the dispatcher calls 5 agents concurrently with `asyncio.gather`:

```
t=0.0s   call #1 fires
t=0.3s   call #2 fires
t=0.6s   call #3 fires
t=0.9s   call #4 fires
t=1.2s   call #5 fires
```

After they pass the gate, all five HTTP requests run **in parallel** — the
limiter only controls call *spacing*, not concurrency. So a wave of 5 agents
that each take 2 s to respond completes in roughly `1.2s + 2s ≈ 3.2 s`, not
`5 × 2s = 10 s`.

---

## What the dispatcher team needs to do

**Nothing special.** Every `LeoAgentClient` you instantiate plugs into the
same shared cache + limiter automatically.

### Pattern for fan-out

```python
import asyncio

from techathon.llm import LeoAgentClient
from techathon.schemas import Plan

# One client per agent type (cheap; they all share the process-wide state).
clients_by_agent = {
    "web_retrieval": LeoAgentClient(agent_id=os.environ["LEO_WEB_AGENT_ID"]),
    "data_query":    LeoAgentClient(agent_id=os.environ["LEO_DATA_AGENT_ID"]),
    # ...
}

async def run_wave(wave_nodes):
    """Run all nodes in one wave concurrently. The rate limiter and
    token cache do their thing transparently."""
    coros = [
        clients_by_agent[node.agent].structured(node.task, {})
        for node in wave_nodes
    ]
    return await asyncio.gather(*coros)
```

You'll see exactly one `[leo] 401 ... refreshing bearer` line on stderr per
invalidation event, no matter how many concurrent requests hit the stale
token. That's the proof the dedup is working.

### Pattern for sequential dependency edges

The same — `await client.structured(...)` once per node. The rate limiter
already serialises everything to ≥300 ms apart, so you don't need to add
your own sleeps between dependent calls.

### When you should reach for the raw `httpx` client

**Never, for Leo.** If you find yourself wanting to, instead:

1. Add a method to `LeoAgentClient` if the new shape is generic.
2. Or subclass it if the new shape is agent-specific.

Either way, the new code path must call `await _get_rate_limiter().acquire()`
before the HTTP request and use `_get_token_manager(...)` for the bearer.
That keeps the single-seam constraint intact (rubric requirement).

For **non-Leo** services (Tavily, OpenAI, whatever the merger team picks),
build an analogous helper module with its own rate limiter + token cache.
Don't reuse the Leo singletons — they're keyed to one API gateway.

---

## Edge cases & gotchas

### Static bearer override (`LEO_BEARER_TOKEN`)

If `LEO_BEARER_TOKEN` is set in the environment, the cache is bypassed and
that literal value is used for every request. **The 401 retry is disabled**
in this mode — a 401 just propagates. This is intentional: the static path
is for one-off debugging where the developer is supplying their own bearer.

### `RuntimeError: Event loop is closed` between tests

The token manager and rate limiter hold an `asyncio.Lock`. In Python 3.10+
locks lazily attach to the current running loop, so reusing the same
singleton across multiple `asyncio.run()` calls in a test suite can flake
on some platforms.

The test suite avoids this by **always constructing fresh instances**
(`_LeoTokenManager(fetch)` / `_LeoRateLimiter(0.0)`) inside each test and
monkey-patching the module singletons when needed. See
[`tests/test_leo_client.py`](../tests/test_leo_client.py) for the pattern.

### Cross-process dedup is NOT solved

Each Python process has its own cache + limiter. If you run uvicorn with
N workers, you'll get N independent caches, each refreshing independently.
That's still bounded (N refreshes worst case, not unbounded), and acceptable
at our scale. If we ever need cross-worker dedup, the next step is a Redis-
backed cache — but don't build that until profiling proves it matters.

### Burst smoothing beyond 300 ms

The limiter is a strict minimum-interval gate, not a token bucket. If
APIM ever exposes a per-minute quota we'd want to layer a true token-bucket
on top. For now, 300 ms is enough.

---

## Implementation pointers

| Symbol | File | What it does |
| ------ | ---- | ------------ |
| `_LeoTokenManager`     | [`llm.py`](../src/techathon/llm.py) | The epoch-dedup bearer cache. |
| `_LeoRateLimiter`      | [`llm.py`](../src/techathon/llm.py) | The ticket-based ≥300 ms gate. |
| `_get_token_manager()` / `_get_rate_limiter()` | [`llm.py`](../src/techathon/llm.py) | Lazy module-level singleton accessors. |
| `LeoAgentClient.structured()` | [`llm.py`](../src/techathon/llm.py) | Public entry point. Glues the cache + limiter together with the retry loop. |
| `LeoAgentClient._post_once()` | [`llm.py`](../src/techathon/llm.py) | Single streaming POST + parse. Raises `httpx.HTTPStatusError` on non-2xx. |

The cache + limiter live as **private symbols** in `llm.py` on purpose: no
caller outside `llm.py` should ever need to touch them. If you think you do,
you're probably reinventing the seam — please add the new behaviour as a
method on `LeoAgentClient` instead.

---

## Tuning knobs

- `_LEO_MIN_REQUEST_INTERVAL_S` (in `llm.py`): currently `0.30`. Lower if APIM
  proves more lenient; raise if you start seeing 429 / packet loss.
- `LEO_BEARER_TOKEN` (env): see "Static bearer override" above.
- `timeout_seconds` (`LeoAgentClient` constructor): currently `60.0`. Default
  applies to both the bearer fetch and the agent invoke.

## Related contracts

- [PS-required single LLM seam](../../CLAUDE.md): `llm.py` is the only file
  that imports `httpx` for LLM transport. Search the repo with `grep` if
  you suspect a violation.
- [Intent classifier README](../src/techathon/intent/README.md): describes
  the upstream consumer of the judge agent, which is the first user of
  this architecture in production.

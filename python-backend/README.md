# Techathon — Multi-Agent Intent Routing

Hackathon project: classify a user prompt into one or more domains, decompose it into a DAG of subtasks, execute each subtask with a specialized Leo agent, and synthesise the results into a single coherent answer.

> **Building a new agent that calls the Leo API?** Read [`docs/leo-api.md`](docs/leo-api.md)
> first — it documents the token-cache / 401-retry / rate-limit contract every
> Leo call must go through.

---

## Pipeline status

```
user prompt
    │
    ▼
[Phase 1 — Intent Classifier]  ✅ done
    │
    ├── needs_clarification ──► ask user once, then [refine] ──┐
    │                                                          │
    ▼                                                          ▼
ClassificationResult
    │
    ├── single intent / GENERAL ──► trivial 1-node Plan (no LLM call)
    │                                        │
    └── multi-intent ──► [Phase 2 — Planner] ✅ done
                                   │
                             Plan (DAG of tasks)
                                   │
                         [Phase 3 — Dispatcher] ✅ done
                                   │
                          DispatchResult { task_outputs }
                                   │
                           [Phase 4 — Merger] ✅ done
                                   │
                              final_answer (str)
```

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
```

First run of the classifier downloads the `all-MiniLM-L6-v2` model (~80MB) under `~/.cache/huggingface/`.

Copy `.env.example` to `.env` and fill in your keys before running live mode.

## Try it

```powershell
# Phase 1 — Classifier only
python examples/run_classifier.py "fetch latest news on Tesla and write a summary email"

# Phases 1–2 — Classifier + Planner (mock — no API key needed)
python examples/run_planner.py

# Phases 1–3 — Classifier + Planner + Dispatcher (mock — no API key needed)
python examples/run_dispatcher.py

# Phases 1–4 — Full pipeline (mock — no API key needed)
python examples/run_merger.py

# Full pipeline live (needs LEO_SUBSCRIPTION_KEY + agent IDs in .env)
python examples/run_merger.py --live "fetch NVDA price and summarise today's earnings call"
```

## Tests

```powershell
pytest -q   # 97 pass, 5 skip (spaCy, optional)
```

---

## Leo API — the LLM endpoint (read this first)

**All LLM calls go through the GEP Leo agentic-orchestration platform.**
The single file that talks to Leo is [`src/techathon/llm.py`](src/techathon/llm.py).
No other file may import `httpx` for LLM use or call Leo directly.

### Base URL

```
https://api-leodev.gep.com/leo-agentic-orchestration-api/v1/workflow-engine/{agent_id}/invoke
```

Override with `LEO_BASE_URL` env var if this changes.

### Auth — bearer token via token proxy

The bearer is fetched once from the internal token proxy and cached in-process:

```
GET https://internal-leoaksdev.gep.com/leo-portal-tokenproxy-api/api/v1/TokenProxy/BpcSpecificToken?bpc=20210511
```

Override token URL with `LEO_TOKEN_URL`, BPC value with `LEO_BPC`. You can also set
`LEO_BEARER_TOKEN` to bypass the proxy entirely (useful for one-off curl debugging; the
401-retry path is disabled in this mode).

### Required env vars

| Variable | Required | Description |
|---|---|---|
| `LEO_SUBSCRIPTION_KEY` | **yes** | Azure APIM subscription key |
| `LEO_BEARER_TOKEN` | no | Static bearer override — skips token proxy, disables 401 retry |
| `LEO_BASE_URL` | no | Override API base URL |
| `LEO_TOKEN_URL` | no | Override token proxy URL |
| `LEO_BPC` | no | Override BPC value (default `20210511`) |

### What `LeoAgentClient` gives you for free

Every call automatically gets:
1. **One bearer-token cache per process** — fetched once, reused; refreshed lazily on 401
2. **Concurrent-401 dedup** — if 5 parallel agents all see 401, only **one** token refresh fires
3. **≥300 ms gap between any two Leo calls** — APIM rate-limit safety; the gate is a ticket-based
   async queue so the HTTP work still runs in parallel after the gate

See [`docs/leo-api.md`](docs/leo-api.md) for the detailed design rationale and the
fan-out / sequential patterns.

### Using `LeoAgentClient`

```python
from techathon.llm import LeoAgentClient, ScriptedLLM

# Production — agent_id is the UUID registered on the Leo platform
client = LeoAgentClient(agent_id="913cd6ce-08a8-4263-852d-41071e7266cf")
result = await client.structured(user_message, schema={})   # schema lives on the platform

# Tests / offline dev — no network calls, no API key needed
client = ScriptedLLM({"output": "mock response"})
result = await client.structured(user_message, schema={})
assert client.calls == 1
```

The `schema` and `system` arguments are **ignored** by `LeoAgentClient` — both are
configured on the platform. Pass `{}` for schema; the returned dict is validated by
the caller using Pydantic.

### Agent IDs — how placeholders work

Each pipeline stage and each domain agent has its own Leo agent UUID. Until an
orchestration is provisioned, the code uses angle-bracket **placeholder strings**
as defaults, read from env vars:

```python
agent_id = os.environ.get("LEO_DATA_QUERY_AGENT_ID", "<DATA_QUERY_AGENT_ID>")
```

**To wire up a real agent:** set the env var in `.env` — no code changes needed.

| Env var | Used by | Status |
|---|---|---|
| `LEO_PLANNER_AGENT_ID` | Planner (live mode) | placeholder |
| `LEO_DATA_QUERY_AGENT_ID` | Dispatcher → `data_query` agent | placeholder |
| `LEO_DOC_QA_AGENT_ID` | Dispatcher → `doc_qa` agent | placeholder |
| `LEO_WEB_RETRIEVAL_AGENT_ID` | Dispatcher → `web_retrieval` agent | placeholder |
| `LEO_CODE_AGENT_ID` | Dispatcher → `code` agent | placeholder |
| `LEO_COMPUTE_REASON_AGENT_ID` | Dispatcher → `compute_reason` agent | placeholder |
| `LEO_CONTENT_GEN_AGENT_ID` | Dispatcher → `content_gen` agent | placeholder |
| `LEO_GENERAL_AGENT_ID` | Dispatcher → `general` agent | placeholder |
| `LEO_MERGER_AGENT_ID` | Merger synthesis agent | placeholder |
| `LEO_JUDGE_AGENT_ID` | Intent classifier LLM judge | required for live judge |

The **LLM judge** (intent classifier fallback) reads `LEO_JUDGE_AGENT_ID`.
If unset, `LowConfidenceJudge()` raises at startup so missing provisioning is
caught immediately.

---

## Phase 1 — Intent Classifier

The Classifier segments the user prompt into clauses, embeds each clause with MiniLM,
and scores against canonical domain examples via cosine similarity. The result is a
`ClassificationResult` listing one `Intent` per detected domain.

### Routing decision

| Condition | Next step |
|---|---|
| `needs_clarification=True` | Ask the user one question, call `classifier.refine()` |
| `is_general_fallback=True` | Route the whole prompt to the `general` agent (trivial plan) |
| `is_single_intent=True` | One domain detected — trivial 1-node plan, skip Planner LLM call |
| multi-intent | Hand `intents` to the Planner |

Clarification is capped at one round. After `refine()`, re-evaluate the routing condition.

---

## Phase 2 — Planner

The Planner takes a `ClassificationResult` and produces a **`Plan`**: a DAG of subtasks.

### When does it run?

| Case | What happens |
|---|---|
| Single intent (`is_single_intent=True`) | Returns a **trivial 1-node plan** — no LLM call, zero cost |
| All-GENERAL fallback | Same — trivial plan routed to the `general` agent |
| Multiple intents | Calls the Leo planner agent once to decompose into a multi-node DAG |

### What is a Plan?

```python
Plan(
    is_trivial=False,
    nodes=[
        PlanNode(id="t1", agent="web_retrieval", task="fetch latest NVDA price",     deps=[],          complexity="low"),
        PlanNode(id="t2", agent="doc_qa",         task="summarise earnings call PDF", deps=[],          complexity="medium"),
        PlanNode(id="t3", agent="content_gen",    task="write summary email using {{t1.output}} and {{t2.output}}",
                                                                                      deps=["t1","t2"], complexity="medium"),
    ]
)
```

- **`deps`** — node IDs that must finish first. Empty = runs immediately in parallel.
- **`{{tN.output}}`** — semantic label: the Dispatcher passes the referenced upstream result in the `upstream_outputs` dict sent to that node's Leo agent (not substituted into the task string at the Python level).
- **`complexity`** — `low` / `medium` / `high` hint for timeout / retry budgets.

### Execution waves

```python
from techathon.planner import execution_waves

waves = execution_waves(plan)
# → [["t1", "t2"], ["t3"]]

for wave in waves:
    await asyncio.gather(*[dispatch(node_id) for node_id in wave])
```

### Guaranteed properties

Every `Plan` from `Planner.plan()` is:
- **Acyclic** — verified with Kahn's topological sort; cyclic output degrades to a 1-node fallback
- **Agent-valid** — unknown names remapped to `general`
- **Dep-complete** — missing dep edges for `{{tX.output}}` refs auto-repaired
- **Size-capped** — max 12 nodes; over-decomposed output degrades to a 1-node fallback

### Using the Planner

```python
from techathon.llm import LeoAgentClient, ScriptedLLM
from techathon.planner import Planner, execution_waves
import os

# Production
planner_llm = LeoAgentClient(agent_id=os.environ.get("LEO_PLANNER_AGENT_ID", "<PLANNER_AGENT_ID>"))

# Tests / offline dev
planner_llm = ScriptedLLM({"nodes": [
    {"id": "t1", "agent": "data_query", "task": "find top albums", "deps": [], "complexity": "low"},
]})

planner = Planner(planner_llm)
plan    = await planner.plan(classification_result)
waves   = execution_waves(plan)
```

---

## Phase 3 — Dispatcher

The Dispatcher receives a `Plan` from the Planner and executes it wave-by-wave,
calling the appropriate Leo subagent for each node.

### How it works

```
Plan
 │
 ├── execution_waves(plan) → [["t1","t2"], ["t3"]]
 │
 │   Wave 1: t1, t2 run concurrently (asyncio.gather)
 │           ↓ outputs stored in task_outputs dict
 │   Wave 2: t3 runs — receives {"task": "...", "upstream_outputs": {"t1": "...", "t2": "..."}}
 │
 └── DispatchResult { task_outputs: {"t1": "...", "t2": "...", "t3": "..."} }
```

### What each Leo specialized agent receives

The Dispatcher sends a **structured JSON payload** to every Leo agent — never a raw prompt
string. The Leo agent's system prompt and output schema live on the GEP Leo platform;
Python only sends data.

**Root node** (no dependencies — runs in the first wave):

```json
{
  "task": "Fetch the current NVDA stock price"
}
```

**Dependent node** (has upstream deps — runs in a later wave after its deps complete):

```json
{
  "task": "Write a summary email using {{t1.output}} and {{t2.output}}",
  "upstream_outputs": {
    "t1": "NVDA: $875.32",
    "t2": "Revenue up 22% YoY, EPS beat by $0.12"
  }
}
```

> **Important for Leo platform system prompt authors:**
>
> `upstream_outputs` is **conditionally present** — root nodes do not receive it.
> Every specialized agent's system prompt must handle **both cases**:
> - `upstream_outputs` absent → fulfil `task` directly (no upstream context)
> - `upstream_outputs` present → use those values as input/context to fulfil `task`
>
> The `{{tN.output}}` markers in `task` are semantic labels identifying which upstream
> output maps to which part of the instruction. They are **not replaced** at the Python
> level — the Leo agent is responsible for reading `upstream_outputs["t1"]` etc.

### AgentOutput contract

Every Leo dispatcher agent **must** return `{"output": "<text>"}`.
This is validated by `AgentOutput(BaseModel)` before the result is stored.

```python
class AgentOutput(BaseModel):
    output: str
```

When you provision a new agent on Leo, configure its output schema to produce
this shape. The rest flows automatically — no Python changes needed.

### Using the Dispatcher

```python
from techathon.dispatcher import Dispatcher
from techathon.schemas import DispatchResult

dispatcher = Dispatcher()                    # live: reads Leo agent IDs from env
result: DispatchResult = await dispatcher.dispatch(plan)

# Access outputs
for node_id, output in result.task_outputs.items():
    print(f"{node_id}: {output[:80]}")
```

**Mock mode (tests / offline dev):**

```python
from techathon.llm import ScriptedLLM

dispatcher = Dispatcher(clients={
    "data_query":    ScriptedLLM({"output": "mock data result"}),
    "web_retrieval": ScriptedLLM({"output": "mock web result"}),
    "doc_qa":        ScriptedLLM({"output": "mock summary"}),
})
result = await dispatcher.dispatch(plan)
```

Unknown agent names fall back to the `general` client automatically.

### DispatchResult — the Merger's input contract

```python
class DispatchResult(BaseModel):
    task_outputs: dict[str, str]   # node_id → agent output string (plain text, fully unwrapped)
    trace_id:     Optional[str]    # propagated from Plan.trace_id
```

`task_outputs` values are always plain strings — the JSON envelope (`{"output": "..."}`) is
fully unwrapped by `AgentOutput.model_validate()` before storage. The Merger combines these
with the original `Plan` (for DAG structure) and the user's prompt to build the JSON payload
sent to the Leo merger agent. See **Phase 4 — Merger** below for the full payload format.

---

## Phase 4 — Merger

The Merger receives `DispatchResult.task_outputs` (plus the original `Plan` and user
prompt) and synthesises all agent outputs into a single `final_answer` string.

### How it works

```
DispatchResult { task_outputs: {"t1": "NVDA at $138", "t2": "Q1 beat by 12%"} }
    │
    ├── single output? ──► return it directly (trivial short-circuit, zero LLM call)
    │
    └── multiple outputs ──► build structured JSON payload ──► Leo merger agent (LLM)
                                                                        │
                                                             MergeResult { final_answer }
```

### What the Leo merger agent receives

Python sends a **structured JSON payload** as the `message` field in the Leo API call.
The synthesis instructions live entirely on the GEP Leo platform as the merger agent's
system prompt — Python sends only data:

```json
{
  "user_request": "fetch NVDA price and write a summary email",
  "task_outputs": {
    "t1": "NVDA: $875.32",
    "t2": "Revenue up 22% YoY, EPS beat by $0.12",
    "t3": "Subject: NVDA Q4 Update\n\nNVDA hit $875.32..."
  },
  "dag": [
    { "id": "t1", "agent": "web_retrieval", "task": "Fetch NVDA stock price",          "deps": [] },
    { "id": "t2", "agent": "doc_qa",         "task": "Summarise earnings call",         "deps": [] },
    { "id": "t3", "agent": "content_gen",    "task": "Write email using price + summary", "deps": ["t1", "t2"] }
  ]
}
```

| Field | Source | Purpose |
|---|---|---|
| `user_request` | `ClassificationResult.refined_prompt` | The original prompt the user submitted |
| `task_outputs` | `DispatchResult.task_outputs` | All per-node agent outputs, keyed by node ID |
| `dag` | `Plan.nodes` (when plan is available) | Full dependency graph — the merger agent uses `deps` to identify leaf nodes (nodes with no downstream dependants) as the primary outputs to present to the user |

When `plan` is not available (e.g. the `/api/merge` endpoint is called without a plan body),
the `dag` field is omitted and the merger agent synthesises from `task_outputs` alone.

### Leo platform system prompt note

The merger agent's **system prompt on Leo** should instruct it to:
- Identify leaf nodes (nodes whose `id` does not appear in any other node's `deps`) as the primary output
- Treat earlier-wave nodes as supporting context
- Synthesise into a single coherent answer for `user_request` without exposing node IDs or agent names

### Single-intent edge case — why the short-circuit is always coherent

When the classifier detects only one intent, the Planner returns a trivial 1-node plan
(no LLM call). The Dispatcher calls exactly one domain agent — for example, the `code`
agent for "write a quicksort". The Merger detects a single output and returns it directly,
skipping the synthesis LLM call.

**Is that output coherent?** Yes, and here is why. Every domain agent (code, data_query,
web_retrieval, etc.) is a **full LLM** on the Leo platform, configured with a
domain-specific system prompt. It generates a human-readable response — not raw structured
data. By the time the value reaches the Merger it is already a plain text string (the
`AgentOutput.output` field), fully unwrapped from the API envelope. There is only one
output and nothing to synthesise, so passing it directly is both correct and cheaper.

```
Leo "code" agent → {"isSuccess": true, "returnValue": {"messages": [
    {"role": "assistant", "content": "{\"output\": \"def quicksort(lst): ...\"}"}
]}}
    │
    LeoAgentClient._extract_assistant_json()  → {"output": "def quicksort(lst): ..."}
    AgentOutput.model_validate()              → output = "def quicksort(lst): ..."  ← plain str
    task_outputs["t1"]                        = "def quicksort(lst): ..."
    Merger._trivial_merge()
    MergeResult.final_answer                  = "def quicksort(lst): ..."  ✓ coherent
```

The synthesis LLM is only needed when **multiple** outputs from different domain agents
must be woven together into one answer.

### Fallback behaviour

If the synthesis LLM call fails for any reason (network error, bad response schema, etc.),
the Merger degrades gracefully: it concatenates all agent outputs under labelled headers and
sets `MergeResult.is_fallback = True`. The pipeline never crashes; the user always gets an
answer.

### MergeResult — the pipeline's final output contract

```python
class MergeResult(BaseModel):
    final_answer: str            # synthesised answer; return this to the user
    is_trivial:   bool           # True when single-node short-circuit fired
    is_fallback:  bool           # True when LLM synthesis failed; outputs concatenated
    trace_id:     Optional[str]  # propagated from DispatchResult.trace_id
```

### Using the Merger

```python
from techathon.merger import Merger
from techathon.llm import LeoAgentClient, ScriptedLLM
import os

# Production
merger_llm = LeoAgentClient(agent_id=os.environ.get("LEO_MERGER_AGENT_ID", "<MERGER_AGENT_ID>"))
merger = Merger(merger_llm)

# Tests / offline dev
merger = Merger(ScriptedLLM({"answer": "Here is your synthesized answer."}))

result = await merger.merge(dispatch_result, original_prompt, plan=plan)
print(result.final_answer)
```

The merger agent must return `{"answer": "<synthesized text>"}` — distinct from the
dispatcher agents' `{"output": "..."}` to keep Leo platform configurations separate.

---

## Integration contract — full pipeline

All data types live in [`src/techathon/schemas.py`](src/techathon/schemas.py).

```python
import asyncio, os
from techathon.intent      import IntentClassifier
from techathon.llm         import LeoAgentClient, ScriptedLLM
from techathon.planner     import Planner, execution_waves
from techathon.dispatcher  import Dispatcher
from techathon.merger      import Merger
from techathon.schemas     import ClassificationResult, Plan, DispatchResult, MergeResult

# Build once at startup
classifier = IntentClassifier()
planner    = Planner(LeoAgentClient(agent_id=os.environ.get("LEO_PLANNER_AGENT_ID", "<PLANNER_AGENT_ID>")))
dispatcher = Dispatcher()          # reads domain agent IDs from env vars
merger     = Merger(LeoAgentClient(agent_id=os.environ.get("LEO_MERGER_AGENT_ID", "<MERGER_AGENT_ID>")))

# Per-request
result: ClassificationResult = classifier.classify(user_prompt)

if result.needs_clarification:
    answer = ask_user(result.clarification_question)   # human-in-the-loop
    result = classifier.refine(result, answer)         # capped at 1 round

plan:     Plan          = await planner.plan(result)
dispatch: DispatchResult = await dispatcher.dispatch(plan)
merged:   MergeResult   = await merger.merge(dispatch, result.refined_prompt, plan=plan)

print(merged.final_answer)   # the user-facing answer
```

### LangGraph drop-in

```python
from techathon.graph import (
    IntentState, make_classify_node, make_refine_async_node,
    make_planner_node, make_dispatcher_node, make_merger_node,
    route_after_classify,
)

g = StateGraph(IntentState)
g.add_node("classify",  make_classify_node(classifier))
g.add_node("refine",    make_refine_async_node(classifier))   # uses LLM judge
g.add_node("plan",      make_planner_node(planner))
g.add_node("dispatch",  make_dispatcher_node(dispatcher))
g.add_node("merge",     make_merger_node(merger))
g.add_node("ask_user",  your_human_in_the_loop_node)
g.add_conditional_edges("classify", route_after_classify, {
    "ask_user":     "ask_user",
    "direct_agent": "your_direct_agent_node",
    "general":      "your_general_agent_node",
    "planner":      "plan",
})
g.add_edge("ask_user", "refine")
g.add_conditional_edges("refine", route_after_classify, {
    "direct_agent": "your_direct_agent_node",
    "general":      "your_general_agent_node",
    "planner":      "plan",
})
g.add_edge("plan",     "dispatch")
g.add_edge("dispatch", "merge")
# IntentState["final_answer"] holds the synthesised answer after "merge" runs
```

### Registered agents

| Agent name | Handles | Leo env var |
|---|---|---|
| `data_query` | SQL, database lookups, data analysis | `LEO_DATA_QUERY_AGENT_ID` |
| `doc_qa` | Document summarisation, RAG over uploaded files | `LEO_DOC_QA_AGENT_ID` |
| `web_retrieval` | Web search, current news, live prices | `LEO_WEB_RETRIEVAL_AGENT_ID` |
| `code` | Code generation, explanation, debugging | `LEO_CODE_AGENT_ID` |
| `compute_reason` | Calculations, mathematical reasoning | `LEO_COMPUTE_REASON_AGENT_ID` |
| `content_gen` | Emails, reports, creative writing | `LEO_CONTENT_GEN_AGENT_ID` |
| `general` | Catch-all fallback | `LEO_GENERAL_AGENT_ID` |

---

## Observability

Every stage emits one structured JSON line to stderr via the `techathon.routing` logger.
All events for one user request share the same `trace_id`.

**Classify event:**
```json
{"ts":"2026-06-24T11:30:01Z","trace_id":"3f2a9c8b1d7e","event":"classify","decision":"planner","n_intents":2,"intents":[{"text":"fetch the latest NVDA price","domain":"WEB_RETRIEVAL","confidence":0.62},...]}
```

**Plan event:**
```json
{"ts":"2026-06-24T11:30:02Z","trace_id":"3f2a9c8b1d7e","event":"plan","is_trivial":false,"n_nodes":2,"nodes":[{"id":"t1","agent":"web_retrieval","deps":[],"complexity":"low","task_preview":"fetch latest NVDA price"},{"id":"t2","agent":"doc_qa","deps":[],"complexity":"medium","task_preview":"summarise earnings call"}]}
```

**Dispatch event:**
```json
{"ts":"2026-06-24T11:30:05Z","trace_id":"3f2a9c8b1d7e","event":"dispatch","n_nodes":2,"nodes":[{"id":"t1","agent":"web_retrieval","complexity":"low","output_preview":"NVDA closed at $131.38..."},{"id":"t2","agent":"doc_qa","complexity":"medium","output_preview":"Q1 earnings beat estimates by 12%..."}]}
```

**Merge event:**
```json
{"ts":"2026-06-24T11:30:06Z","trace_id":"3f2a9c8b1d7e","event":"merge","is_trivial":false,"is_fallback":false,"answer_preview":"NVDA closed at $131.38 on June 24. The Q1 earnings beat estimates by 12%, driven by strong data center demand..."}
```

Disable for clean test output:
```python
IntentClassifier(log_decisions=False)
Planner(llm, log_decisions=False)
Dispatcher(log_decisions=False)
Merger(llm, log_decisions=False)
```

Pipe to `jq` for filtering, or feed to your log aggregator. The `trace_id` threads through all four events.

---

## Tuning (no code changes needed)

- **Add example prompts**: edit [`src/techathon/intent/domain_examples.yaml`](src/techathon/intent/domain_examples.yaml). Reloads on next `IntentClassifier()` instantiation.
- **Thresholds**: `IntentClassifier(confidence_threshold=..., ambiguity_margin=...)`.
- **Segmenter**: switch to spaCy for better Oxford-comma / `or` / `but` handling (see below).

## Clause segmentation backends

| Backend | Activate with | Pros | Cons |
|---|---|---|---|
| `regex` (default) | `IntentClassifier()` | Zero deps, <1 ms, deterministic | Misses Oxford commas, `or`/`but` conjunctions, verbs outside whitelist |
| `spacy` | `IntentClassifier(segmenter="spacy")` | Handles Oxford commas, `or`/`but`, any verb | +~50 MB install, +~50 ms init |

```powershell
python -m spacy download en_core_web_sm   # one-time install
```

---

## Domains

| Domain | Covers | Example |
|---|---|---|
| `DATA_QUERY` | structured / tabular retrieval | "top 3 albums by sales" |
| `DOC_QA` | comprehension over a supplied document | "summarize this PDF" |
| `WEB_RETRIEVAL` | current / external facts | "latest news on Tesla" |
| `CODE` | write, debug, or explain code | "why does this throw" |
| `COMPUTE_REASON` | math, logic, multi-step reasoning | "optimize this route" |
| `CONTENT_GEN` | generation / rewriting, no retrieval | "draft an email" |
| `GENERAL` | unmatched — generalist fallback | anything else |

---

## Design decisions

| Decision | Why |
|---|---|
| **Leo API over Anthropic SDK** | The internal GEP Leo platform provides the LLM agents (planner, judge, domain subagents, merger). Single API gateway with APIM rate limiting and bearer-token auth. All LLM calls go through `llm.py` — the single abstraction boundary. |
| **Sentence-transformers (MiniLM) for classification** | MiniLM gives structured numeric outputs (cosines), runs in <50 ms on CPU, costs nothing, and is fully deterministic. An LLM call is used only as a fallback judge for low-confidence clauses. |
| **Per-example "max" scoring, not centroid** | A query scores against every canonical example per domain; the domain score is the best match. Handles multi-modal domains (e.g. `WEB_RETRIEVAL` covers stock prices and weather — different vector regions). Gives `Intent.matched_example` for explainability. |
| **Softmax-calibrated confidence (T=10)** | Raw cosines compress into ~0.3-0.7 which is unintuitive. Softmax T=10 maps them to probability-like values that sum to 1 across 7 domains. |
| **Trivial plan short-circuit** | Single-intent prompts don't need LLM decomposition. The `is_single_intent` gate produces a 1-node plan directly — ~0 ms, ~0 cost. The one dispatcher agent that executes IS a full LLM, so the output is already coherent and the merger correctly returns it without a synthesis call. |
| **Merger synthesis only for multi-output** | A single agent output is already a complete answer — running "synthesize this one thing" adds latency with no quality benefit. The synthesis LLM adds value only when N > 1 outputs need to be woven together. |
| **Merger fallback to concatenation** | If the synthesis LLM call fails, the raw outputs are joined under node headers. An imperfect answer is better than a crashed pipeline — and `is_fallback=True` lets the caller detect the degraded path. |
| **`{"output": "..."}` vs `{"answer": "..."}` schemas** | Dispatcher agents and the merger agent are distinct roles on the Leo platform. Separate output keys keep their Leo platform configurations independent and make the data-flow boundary explicit in code. |
| **Merger sends structured JSON, not an English prompt** | The merger agent's synthesis instructions (tone, output rules, how to identify leaf nodes) live permanently on the Leo platform as the agent's system prompt. Python sends only a machine-readable JSON payload containing `user_request`, `task_outputs` (from `DispatchResult`), and `dag` (from `Plan.nodes`). Keeping instructions on the platform and data in the payload makes the contract explicit and lets the Leo agent configuration evolve without code changes. |
| **`dag` field exposes dependency structure to the merger** | `DispatchResult.task_outputs` is a flat dict — the merger LLM has no way to know which nodes are intermediate and which are the final leaf outputs. Including the `dag` array (each node's `id`, `agent`, `task`, `deps`) lets the merger agent use `deps` to identify leaves (nodes with no downstream dependants) and weight them appropriately in synthesis. |
| **Validation + repair instead of rejection** | The planner silently repairs missing dep edges and remaps unknown agent names to `general`. Only a genuine cycle triggers a fallback. Re-calling the LLM is expensive; repair is ~1 µs. |
| **Agent IDs as env-var placeholders** | Leo agent UUIDs are provisioned on the platform, not hardcoded. Setting `LEO_<NAME>_AGENT_ID=<uuid>` in `.env` wires up the agent with zero code changes. |
| **`AgentOutput` minimal contract** | Every dispatcher subagent must return `{"output": "..."}`. This is the single handshake between Dispatcher and Merger — easy to provision, easy to test with `ScriptedLLM`. |
| **Pydantic models as the integration contract** | Native JSON serialisation, runtime validation, IDE autocomplete. All phase boundary types live in `schemas.py` — the stable surface downstream teams import from. |
| **Examples in YAML, not Python** | Classifier tuning is a content change, not a code change. |
| **`truststore` injected at package import** | Corporate TLS-intercepting proxies break HuggingFace / Leo downloads. `truststore` routes SSL through the OS cert store. Opt out with `TECHATHON_SKIP_TRUSTSTORE=1`. |

## Known limitations

- **First run requires HuggingFace access** to download MiniLM (~80MB). Cached after that.
- **English-leaning** — MiniLM is multilingual-ish; other languages produce lower confidence scores.
- **Regex segmenter is heuristic** — complex nested clauses may under-split (safer failure mode).
- **Thresholds are starting points** — `confidence_threshold=0.40`, `ambiguity_margin=0.06` are tuned to MiniLM cosines, not a real eval set.
- **No prompt-injection defenses** — adversarial robustness is out of scope.
- **Leo subagent UUIDs are placeholders** — live dispatch requires provisioned agents on the Leo platform and their IDs in `.env`.

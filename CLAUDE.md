# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Techathon 2026** — A multi-agent intent routing system with a 4-stage pipeline:

```
Classifier (done) → Planner (done) → Dispatcher (done) → Merger (done)
```

**All 4 phases are complete.** The system classifies a user prompt into typed domains, decomposes multi-intent prompts into a validated DAG (`Plan`), executes each node wave-by-wave via Leo subagents (`DispatchResult`), and synthesises all agent outputs into a single coherent `final_answer` (`MergeResult`).

The frontend (Next.js + Django bridge) is not yet built — all real code lives in `python-backend/`.

## Setup and Development (PowerShell, from `python-backend/`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
```

First run downloads the `all-MiniLM-L6-v2` model (~80 MB) to `~/.cache/huggingface/`.

Optional spaCy segmenter backend:
```powershell
python -m spacy download en_core_web_sm
```

## Running

```powershell
# Classifier only
python examples/run_classifier.py "fetch latest news on Tesla and write a summary email"
python examples/run_classifier.py   # interactive mode

# Classifier + Planner (mock — no API key needed)
python examples/run_planner.py
python examples/run_planner.py --live "fetch NVDA price and summarise earnings call"  # needs LEO_SUBSCRIPTION_KEY + LEO_PLANNER_AGENT_ID

# Classifier + Planner + Dispatcher (mock — no API key needed)
python examples/run_dispatcher.py
python examples/run_dispatcher.py --live "fetch NVDA price and summarise earnings call"  # needs all Leo agent IDs

# Full pipeline — Classifier + Planner + Dispatcher + Merger (mock — no API key needed)
python examples/run_merger.py
python examples/run_merger.py --live "fetch NVDA price and summarise earnings call"  # needs all Leo agent IDs + LEO_MERGER_AGENT_ID
```

## Testing

```powershell
pytest -q           # from python-backend/ — 97 pass, 5 skip
```

pytest is configured in `pyproject.toml` with `testpaths=["tests"]` and `pythonpath=["src"]`.

## Architecture

```
user prompt
    |
[LLM Segmenter]   → Leo agent splits prompt into self-contained clauses (fallback: regex/spaCy)
    |
[LLM Classifier]  → Leo agent labels each clause: domain + ambiguity_level (low/high)
    |
[IntentClassifier]→ per clause:
    |                 low ambiguity  → trust LLM domain directly (synthetic confidence 0.85)
    |                 high ambiguity → embedder cross-check; mismatch → one-round clarification
    |
ClassificationResult  (used_fallback / used_llm_pipeline flags)
    |
    ├─ is_single_intent / is_general_fallback → trivial 1-node Plan (NO LLM call)
    └─ multi-intent ──────────────────────────→ [Planner] → validated Plan (DAG)
                                                                 |
                                                     [Dispatcher] → DispatchResult
                                                                 |
                                                         [Merger] → MergeResult
                                                                 |
                                                          final_answer (str)
```

**Key source files:**

| File | Role |
|---|---|
| `src/techathon/schemas.py` | All data contracts: `Domain`, `Intent`, `ClassificationResult`, `AgentSpec`, `PlanNode`, `Plan`, `DispatchResult`, `MergeResult` |
| `src/techathon/llm.py` | **Single LLM seam** — only file that calls Leo API. `LeoAgentClient` (production), `ScriptedLLM` (tests/mock) |
| `src/techathon/intent/classifier.py` | `IntentClassifier`: LLM hybrid + fallback embedder path; `classify_async()` |
| `src/techathon/intent/llm_segmenter.py` | `LLMSegmenter`: Leo-hosted clause splitting (`LEO_SEGMENTER_AGENT_ID`) |
| `src/techathon/intent/llm_classifier.py` | `LLMIntentClassifier`: Leo-hosted domain + ambiguity labelling (`LEO_CLASSIFIER_AGENT_ID`) |
| `src/techathon/intent/embedder.py` | `DomainEmbedder`: loads YAML examples, embeds at startup, scores via max cosine sim |
| `src/techathon/intent/segmenter.py` | Regex clause splitter (fallback when Leo IDs unset) |
| `src/techathon/intent/spacy_segmenter.py` | Optional dependency-parse splitter (fallback) |
| `src/techathon/intent/judge.py` | `LowConfidenceJudge`: LLM fallback after clarification (`LEO_JUDGE_AGENT_ID`) |
| `src/techathon/intent/domain_examples.yaml` | Canonical per-domain prompts — **tuning happens here only** |
| `src/techathon/planner/planner.py` | `Planner`: gate → LLM decompose → validate/repair → fallback. `execution_waves()` utility. `DOMAIN_TO_AGENT` map |
| `src/techathon/dispatcher/dispatcher.py` | `Dispatcher`: wave-by-wave execution, structured JSON payload per node, `LeoAgentClient` per domain agent |
| `src/techathon/merger/merger.py` | `Merger`: trivial short-circuit, `{user_request, task_outputs, dag}` JSON to Leo merger agent, concatenation fallback |
| `src/techathon/graph/nodes.py` | LangGraph adapters: `IntentState`, `make_classify_node()`, `make_planner_node()`, `make_dispatcher_node()`, `make_merger_node()`, `route_after_classify()` |
| `src/techathon/instrumentation.py` | Structured JSON logging: `log_classification()`, `log_plan()`, `log_dispatch()`, `log_merger()` |
| `docs/leo-api.md` | **Read before writing any Leo API call.** Token-cache / 401-retry / rate-limit contract |

## LLM Abstraction (PS hard constraint)

All LLM calls go through `src/techathon/llm.py` only. The `LLMClient` Protocol:
```python
async def structured(self, prompt: str, schema: dict) -> dict
```
- `LeoAgentClient(agent_id="<uuid>")` — production. Calls GEP Leo agentic-orchestration API. Handles bearer-token caching, 401-retry dedup, and ≥300 ms rate-limiting automatically.
- `ScriptedLLM(response_dict)` — tests/mock. No network, counts calls via `.calls`.

**Never** import `httpx` for LLM use outside `llm.py`. This is a graded rubric constraint.

## Leo Agent Message Format (Critical)

Every Leo agent call sends **structured JSON** as the `message` field only — `LeoAgentClient.structured(prompt, schema)` ignores both `schema` and `system` args at runtime. Each agent's system prompt, output schema, and synthesis instructions are configured permanently on the GEP Leo platform. Python sends pure data.

| Agent | JSON sent as `message` |
|---|---|
| Planner | `{"user_request": "...", "detected_intents": [{"domain": "WEB_RETRIEVAL", "confidence": 0.62, "text": "..."}]}` |
| Dispatcher — root node | `{"task": "<planner instruction>"}` |
| Dispatcher — dependent node | `{"task": "<planner instruction with {{tN.output}} as labels>", "upstream_outputs": {"t1": "...", "t2": "..."}}` |
| DocQA | `{"context": "<retrieved chunks>", "question": "<question>"}` |
| Merger | `{"user_request": "...", "task_outputs": {"t1": "...", ...}, "dag": [{"id": "t1", "agent": "...", "task": "...", "deps": []},...]}` |
| Judge | English prompt (not yet refactored — intentionally left) |

**`upstream_outputs` is conditionally present** on Dispatcher nodes. Root nodes (no `deps`) omit it entirely. Every specialized Leo agent's system prompt **must handle both cases** — treat absent `upstream_outputs` as "fulfil the task directly" and present `upstream_outputs` as "use those upstream results as input context".

**`dag` is conditionally present** on Merger calls — it's omitted when `/api/merge` is called without a plan body.

## Leo API

Base URL: `https://api-leodev.gep.com/leo-agentic-orchestration-api/v1/workflow-engine/{agent_id}/invoke`

Auth: bearer token fetched from `https://internal-leoaksdev.gep.com/leo-portal-tokenproxy-api/api/v1/TokenProxy/BpcSpecificToken?bpc=20210511`

Required env var: `LEO_SUBSCRIPTION_KEY` (Azure APIM key).

Each Leo agent is a separate UUID on the platform. Agent IDs are read from env vars with angle-bracket placeholder defaults — set the env var in `.env` to wire up a real agent; no code changes needed:

| Env var | Used by | Status |
|---|---|---|
| `LEO_SEGMENTER_AGENT_ID` | LLM clause segmenter | placeholder |
| `LEO_CLASSIFIER_AGENT_ID` | LLM intent classifier (domain + ambiguity) | placeholder |
| `LEO_JUDGE_AGENT_ID` | Post-clarification low-confidence judge | placeholder |
| `LEO_PLANNER_AGENT_ID` | Planner live mode | placeholder |
| `LEO_DATA_QUERY_AGENT_ID` | Dispatcher → data_query | placeholder |
| `LEO_DOC_QA_AGENT_ID` | Dispatcher → doc_qa | placeholder |
| `LEO_WEB_RETRIEVAL_AGENT_ID` | Dispatcher → web_retrieval | placeholder |
| `LEO_CODE_AGENT_ID` | Dispatcher → code | placeholder |
| `LEO_COMPUTE_REASON_AGENT_ID` | Dispatcher → compute_reason | placeholder |
| `LEO_CONTENT_GEN_AGENT_ID` | Dispatcher → content_gen | placeholder |
| `LEO_GENERAL_AGENT_ID` | Dispatcher → general | placeholder |
| `LEO_MERGER_AGENT_ID` | Merger synthesis agent | placeholder |

The LLM judge reads `LEO_JUDGE_AGENT_ID` from env (see `intent/judge.py`).

When `LEO_SEGMENTER_AGENT_ID` and `LEO_CLASSIFIER_AGENT_ID` are unset, the classifier falls back to regex/spaCy + embedder-only and sets `ClassificationResult.used_fallback=True`.

## Integration Contracts

### Classifier → Planner

`ClassificationResult` properties consumed by the Planner:
- `result.is_single_intent` — skips LLM decomposition, returns trivial 1-node plan
- `result.is_general_fallback` — same short-circuit
- `result.refined_prompt` — used as task string for trivial plans and as LLM decomposition prompt
- `result.intents[0].confidence` — drives complexity tier (`≥0.80→low`, `≥0.60→medium`, else `high`)

Clarification flow: call `classifier.classify()` or `await classifier.classify_async()`, check `needs_clarification`, collect user input, call `await classifier.refine_async(result, user_answer)`. Capped at one round. Post-clarification re-runs the LLM segmenter + classifier on the combined prompt (with disambiguation context); embedder mismatches trust the LLM domain. Optional judge pass runs on remaining low-confidence / context-dependent clauses.

### Planner → Dispatcher

The `Plan` object is the Dispatcher's input:
- `plan.is_trivial` — True when single-intent short-circuit (no LLM cost)
- `plan.nodes` — list of `PlanNode`; each has `id`, `agent`, `task`, `deps`, `complexity`
- `plan.nodes[*].deps` — dependency edges; `{{tN.output}}` tokens in `task` are **semantic labels** — the Dispatcher does NOT substitute them into the task string. Instead, it passes the referenced upstream outputs in a separate `upstream_outputs` dict in the JSON payload sent to the Leo agent.
- `execution_waves(plan)` — returns `list[list[str]]` of node IDs grouped for parallel execution

Every `Plan` is guaranteed: schema-valid, acyclic, agent names valid, `{{tX.output}}` refs dep-backed.

### Dispatcher → Merger

`DispatchResult` in `schemas.py` is the Merger's input contract:
- `result.task_outputs` — `dict[str, str]` mapping node id → agent output string
- `result.trace_id` — propagated from `Plan.trace_id` for end-to-end log correlation

**`AgentOutput` contract:** every Leo dispatcher agent must return `{"output": "<text>"}`. The Dispatcher validates this with `AgentOutput(BaseModel)` before storing. When provisioning a Leo orchestration for a domain agent, configure its output schema to produce `{"output": "..."}`.

**Single-intent coherence:** when only one agent ran (trivial plan), the Merger returns its `task_outputs` value directly without calling the synthesis LLM. This is safe because every dispatcher agent is a full LLM on the Leo platform; its `output` field is already a coherent human-readable response. The JSON envelope is fully unwrapped by `LeoAgentClient._extract_assistant_json()` and `AgentOutput.model_validate()` before anything reaches the Merger — `task_outputs["t1"]` is always a plain `str`, not a JSON string.

### Merger output

`MergeResult` in `schemas.py` is the pipeline's terminal output:
- `result.final_answer` — synthesised natural-language answer; return this to the user
- `result.is_trivial` — True when single-node short-circuit fired (no synthesis LLM call)
- `result.is_fallback` — True when the synthesis LLM call failed; outputs were concatenated verbatim
- `result.trace_id` — propagated from `DispatchResult.trace_id`

**`MergerOutput` contract:** the Leo merger agent must return `{"answer": "<text>"}` (distinct from dispatcher agents' `{"output": "..."}` to keep Leo platform configurations independent).

### LangGraph `IntentState` (current fields)

```python
class IntentState(TypedDict, total=False):
    user_prompt:        str
    classification:     Optional[ClassificationResult]   # after classify_node
    user_clarification: Optional[str]                    # HITL input
    plan:               Optional[Plan]                   # after planner_node
    task_outputs:       Optional[dict[str, str]]         # after dispatcher_node
    final_answer:       Optional[str]                    # after merger_node
```

All pipeline node factories are exported from `techathon.graph`:
`make_classify_node`, `make_classify_async_node`, `make_planner_node`, `make_dispatcher_node`, `make_merger_node`.

## What's Next

The backend pipeline is complete end-to-end. Remaining work:
- **Frontend** — Next.js + Django bridge (not yet started). Should consume `MergeResult.final_answer` and display it to the user.
- **Leo agent provisioning** — register real agent UUIDs for each placeholder env var in `.env`.
- **Eval harness** — no evaluation set exists yet; thresholds (`confidence_threshold=0.40`, `ambiguity_margin=0.06`) are heuristic starting points.

## Environment Variables

Copy `.env.example` to `.env`. Set `TECHATHON_SKIP_TRUSTSTORE=1` to disable OS cert store injection (useful outside corporate proxy).

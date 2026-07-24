# Intent Router & Specialized Agent Dispatcher

**Multi-Agent Orchestration Platform** — GEP AI Agentic Hackathon 2026 (Problem Statement 1)

A user sends natural language (and optionally a PDF). The system **classifies** intent(s), **plans** a validated task DAG, **dispatches** specialist Leo agents wave-by-wave, and **merges** outputs into one grounded answer. The Next.js UI shows live pipeline progress, chat history, and debug traces.

---

## Architecture diagrams

### System architecture (component view)

![System architecture — Intent Router & Specialized Agent Dispatcher](docs/images/architecture-system.png)

| Block | Layer | Role |
|-------|--------|------|
| 1 | User / client | Browser; prompt, optional PDF, clarification answers |
| 2 | Frontend (Next.js) | Chat UI, pipeline cards, BFF (`/api/*`), Zod validation |
| 3 | Backend API (FastAPI :8000) | REST endpoints, Pydantic contracts, debug payload |
| 4 | Pipeline core | Classify → Plan → Dispatch → Merge |
| 5 | Specialist agents | Domain → agent registry (`data_query`, `doc_qa`, …) |
| 6 | GEP Leo | Production LLM orchestration (one UUID per agent) |
| 7 | PDF / DocPlus | Ingest → chunk → `DocQAAgent` override |
| 8 | Observability | Structured JSON logs, trace IDs, agent invoke links |

### Execution flow (sequence view)

![Execution flow — classify, plan, dispatch, merge](docs/images/execution-flow-sequence.png)

| Stage | Component | What it does |
|-------|-----------|--------------|
| 1. Classify | `intent/classifier.py` | Segments the prompt, embeds each clause (MiniLM), scores against per-domain examples via cosine similarity, calibrates with softmax. Low-confidence clauses fall back to a structured LLM judge; below threshold → clarification. |
| 2. Plan | `planner/planner.py` | Multi-intent prompts are decomposed into a validated, acyclic DAG of `PlanNode`s. Single-intent prompts short-circuit to a trivial 1-node plan with zero LLM cost. |
| 3. Dispatch | `dispatcher/dispatcher.py` | Executes the DAG wave-by-wave (`asyncio.gather` per wave). Sends each Leo agent a structured JSON payload: root nodes get `{"task": "..."}`, dependent nodes get `{"task": "...", "upstream_outputs": {"t1": "...", ...}}`. Each Leo agent must return `{"output": "..."}`. Produces `DispatchResult { task_outputs: {node_id → str} }`. |
| 4. Merge | `merger/merger.py` | Packages `task_outputs` + the original user prompt + the `Plan` DAG into a structured JSON payload and sends it to the Leo merger agent. The merger agent's system prompt (configured on Leo) handles synthesis — Python sends only data. Single-output results are returned directly with zero LLM cost; synthesis LLM failures fall back to concatenation with `is_fallback=True`. |

Typical live path (frontend may call stages individually for streaming UI):

1. User → Frontend → BFF → FastAPI  
2. **Classify** — segment, embed, score (Leo hybrid or embedder fallback)  
3. **Alt:** low confidence → clarification → **Refine** → re-classify (one round max)  
4. **Plan** — multi-intent only; Leo planner → validated DAG (single-intent skips LLM)  
5. **Dispatch** — parallel waves; each agent returns `{"output": "..."}`  
6. **Merge** — Leo merger → `{"answer": "..."}` (or concatenation fallback)  
7. Response + debug trace → UI  

> **Diagram files:** place exports as `docs/images/architecture-system.png` and `docs/images/execution-flow-sequence.png` (Eraser exports from this repo’s design doc).

---

## Classification schema

All types live in `python-backend/src/techathon/schemas.py` and are mirrored in `frontend/server/validation/intent.schema.ts`.

### Domains (`Domain` enum)

| Domain | Typical use | Dispatcher agent |
|--------|-------------|------------------|
| `DATA_QUERY` | SQL, warehouses, structured data | `data_query` |
| `DOC_QA` | Uploaded docs, RAG / DocPlus | `doc_qa` |
| `WEB_RETRIEVAL` | Live web, news, prices | `web_retrieval` |
| `CODE` | Write / review code | `code` |
| `COMPUTE_REASON` | Math, logic, step-by-step reasoning | `compute_reason` |
| `CONTENT_GEN` | Email, reports, drafting | `content_gen` |
| `GENERAL` | Catch-all / low-confidence bucket | `general` |

Canonical routing examples for tuning: `python-backend/src/techathon/intent/domain_examples.yaml`.

### `Intent` (one clause)

| Field | Type | Meaning |
|-------|------|---------|
| `text` | string | Clause span from segmenter |
| `domain` | `Domain` | Winning label |
| `confidence` | float 0–1 | Softmax-calibrated probability (embedder path) or synthetic 0.85 when LLM says low ambiguity |
| `alternatives` | `DomainScore[]` | Runner-up domains + scores |
| `is_ambiguous` | bool | `(top1 − top2) < ambiguity_margin` |
| `matched_example` | string \| null | Nearest YAML example (explainability) |

### `ClassificationResult` (classifier output)

| Field | Meaning |
|-------|---------|
| `original_prompt` | Raw user input (or full chat transcript when using chat mode) |
| `refined_prompt` | Prompt planner/dispatcher should use (updated after refine) |
| `intents` | List of `Intent` |
| `needs_clarification` | Gate fired — UI must collect one clarification |
| `clarification_question` | User-facing question |
| `used_fallback` | True if regex/spaCy + embedder only (no Leo segmenter/classifier) |
| `used_llm_pipeline` | True if Leo segmenter + classifier ran |

**Derived routing flags:**

| Property | Condition | Next step |
|----------|-----------|-----------|
| `needs_clarification` | Low confidence / ambiguous whole prompt | Ask user once → `refine()` |
| `is_single_intent` | Exactly one intent | Trivial 1-node plan (no planner LLM) |
| `is_general_fallback` | All intents `GENERAL` | Route to general agent |
| else | Multi-intent | Planner builds DAG |

### Planner / dispatch contracts (summary)

- **`PlanNode`:** `id`, `agent`, `task`, `deps[]`, `complexity` (`low` \| `medium` \| `high`)  
- **`Plan`:** `nodes[]`, `is_trivial`, `trace_id`  
- **`DispatchResult`:** `task_outputs: { node_id → string }`, `trace_id`  
- **`MergeResult`:** `final_answer`, `is_trivial`, `is_fallback`, `trace_id`  

Task strings may reference upstream outputs: `{{t1.output}}`, `{{t2.output}}`, etc.

---

## Routing algorithm

The router is **not** a single generic LLM call. Classification and orchestration are separate planes.

### Stage 1 — Classify

```
prompt
  → [LLM Segmenter]  clauses (fallback: regex / spaCy)
  → [LLM Classifier] domain + ambiguity per clause (fallback: DomainEmbedder only)
  → per clause:
        low ambiguity  → trust LLM domain (confidence ≈ 0.85)
        high ambiguity → embedder cross-check; mismatch → clarification or judge
  → ClassificationResult
```

**Embedder path (offline / fallback):**

1. Embed clause with `all-MiniLM-L6-v2`  
2. Cosine similarity vs per-domain example embeddings (max pool per domain)  
3. Softmax over similarities (temperature ≈ 10) → calibrated `confidence`  
4. Mark `is_ambiguous` if `(p1 − p2) < ambiguity_margin` (default 0.10)  
5. Below `confidence_threshold` (default 0.30) → clarification or `GENERAL`  

**Clarification:** max **one** round. `refine_async()` re-runs segmenter + classifier with user answer; optional `LowConfidenceJudge` (Leo) on stubborn low-confidence clauses.

### Stage 2 — Plan

| Input | Action |
|-------|--------|
| Single intent or all GENERAL | Trivial plan: one node, **no planner LLM** |
| Multi-intent | Leo planner → JSON DAG → validate/repair (acyclic, valid agents, dep-backed `{{tN.output}}`) |

`execution_waves(plan)` topologically sorts nodes for parallel execution.

### Stage 3 — Dispatch

For each wave:

1. Substitute `{{tN.output}}` in task text from completed nodes  
2. Resolve agent → `LeoAgentClient(agent_id)` via env map  
3. `asyncio.gather` within wave (parallel)  
4. Validate response as `{"output": "<text>"}`  

Frontend can call `/api/dispatch-wave` per wave for live UI updates; falls back to full `/api/dispatch` if route unavailable.

### Stage 4 — Merge

| Case | Behavior |
|------|----------|
| Single node / trivial | Return agent output directly (no merger LLM) |
| Multi-node | Leo merger with structured payload → `{"answer": "..."}` |
| Merger failure | Concatenate outputs; `is_fallback=True` |

### Domain → agent map

Defined in `planner/planner.py` (`DOMAIN_TO_AGENT`) and `dispatcher/dispatcher.py` (`_AGENT_ID_MAP` + `LEO_*_AGENT_ID` env vars). Names use **snake_case** (`compute_reason`), domains use **SCREAMING_SNAKE** (`COMPUTE_REASON`).

---

## Setup

### Prerequisites

- Python 3.11+  
- Node.js 20+ (Next.js 15 requires modern Node; avoid legacy Volta/old Node on PATH)  
- GEP Leo credentials for live mode (`LEO_SUBSCRIPTION_KEY` + agent UUIDs in `.env`)  

### Backend (`python-backend/`)

```powershell
cd python-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .

# Optional spaCy segmenter fallback
python -m spacy download en_core_web_sm

# Configure secrets
copy .env.example .env   # then edit LEO_* IDs

python server.py         # http://127.0.0.1:8000
```

Health check:

```powershell
curl http://127.0.0.1:8000/api/health
# expect "dispatch_wave": true on current server
```

First classifier run downloads `all-MiniLM-L6-v2` (~80 MB) to `~/.cache/huggingface/`.

**Mock mode:** without `LEO_SUBSCRIPTION_KEY`, planner/dispatcher/merger use `ScriptedLLM` — full UI demo offline.

### Frontend (`frontend/`)

```powershell
cd frontend
npm install
# create .env.local with:
#   PYTHON_API_URL=http://127.0.0.1:8000

npm run dev              # http://localhost:3000
```

On Windows, if `next dev` fails with `Cannot find module 'node:events'`, prepend modern Node to PATH:

```powershell
$env:Path = "C:\Program Files\nodejs;" + $env:Path
npm run dev
```

### CLI examples (backend only)

```powershell
cd python-backend
python examples/run_classifier.py "fetch NVDA price and summarise earnings"
python examples/run_planner.py
python examples/run_dispatcher.py
python examples/run_merger.py
python examples/run_merger.py --live "..."   # needs .env Leo IDs
```

### Tests

```powershell
cd python-backend
pytest -q    # ~88 pass, 4 skip
```

---

## Repository layout

```
.
├── README.md                          # this file
├── docs/images/                       # architecture + sequence PNGs
├── python-backend/
│   ├── server.py                      # FastAPI: classify, plan, dispatch-wave, merge, execute
│   └── src/techathon/
│       ├── intent/                    # Classifier, embedder, segmenter, judge
│       ├── planner/                   # DAG planner + execution_waves()
│       ├── dispatcher/                # Wave executor + dispatch_wave()
│       ├── merger/                    # Synthesis + fallback
│       ├── llm.py                     # ONLY Leo / ScriptedLLM seam
│       ├── schemas.py                 # Pydantic contracts
│       └── graph/                     # LangGraph adapters
└── frontend/
    ├── app/api/                       # BFF routes (Zod in, Zod out)
    ├── components/
    │   ├── IntentRouter.tsx           # Chat + live pipeline UI
    │   ├── PipelineChatFeed.tsx       # Staged API activity
    │   └── AppSidebar.tsx             # Run history (localStorage)
    ├── lib/
    │   ├── api.ts                     # Staged pipeline client
    │   └── chatSession.ts             # In-memory chat + transcript builder
    └── server/validation/             # Zod mirrors of schemas.py
```

---

## Design decisions

| Topic | Decision | Rationale |
|-------|----------|-----------|
| Router vs LLM | Embeddings + softmax for routing; LLM for segment/label/judge only | PS requires structured routing, not “one big prompt” |
| Two planes | Classification separate from orchestration | Honest guarantee; planner only on multi-intent |
| DAG not fan-out | Planner emits dependencies + `{{tN.output}}`; dependent nodes receive structured `upstream_outputs` in JSON payloads | Parallel when independent; sequential when needed; no string-only substitution |
| Single LLM seam | All HTTP LLM via `techathon/llm.py` | Token cache, 401 retry, rate limit, testability |
| BFF not rewrite | Next.js route handlers vs transparent proxy | Validate both ways; hide Python URL; shape errors |
| Staged API + chat UI | classify → plan → dispatch-wave → merge | Real-time progress; no fake timers |
| Chat context | In-memory transcript → concatenated prompt | Same pattern as early API wrappers; no DB yet |
| Agent registry | `@register_agent` + env UUIDs | Add agents without changing router code |
| Degrade everywhere | Planner repair, merger concat, dispatch fallback | Pipeline never hard-crashes the demo |

---

## Decision log

| ID | Date | Decision | Alternatives considered | Outcome |
|----|------|----------|-------------------------|---------|
| D-01 | 2026-03 | MiniLM + YAML examples for embedder routing | Pure LLM classifier; fine-tuned router model | Fast offline path; tunable via YAML only |
| D-02 | 2026-03 | Softmax calibration on cosine scores | Raw cosine threshold | Interpretable 0–1 confidence |
| D-03 | 2026-03 | Leo hybrid segmenter + classifier when IDs set | Embedder-only always | Better multi-clause prompts; fallback flag |
| D-04 | 2026-03 | One-round clarification cap | Multi-turn dialog manager | Simpler UX; avoids infinite loops |
| D-05 | 2026-03 | Trivial plan short-circuit for single intent | Always call planner | Zero planner cost for “what’s 17% of X?” |
| D-06 | 2026-03 | Wave-parallel dispatch (`asyncio.gather`) | Strict serial | Latency win on independent tasks |
| D-07 | 2026-03 | `/api/dispatch-wave` for frontend streaming | SSE from execute only | Simpler infra; wave granularity enough |
| D-08 | 2026-03 | Chat = transcript concatenation | Vector memory; summary agent | Ship fast; MongoDB placeholder in sidebar |
| D-09 | 2026-03 | Run history in `localStorage` | MongoDB (not wired) | Works without backend persistence |
| D-10 | 2026-03 | Zod ↔ Pydantic mirror on BFF | Trust upstream JSON | Catch contract drift at 502, not in UI |

---

## Known limitations

### In our scope

| Area | Limitation |
|------|------------|
| **Persistence** | Chat sessions and run history are in-browser memory / `localStorage` only. MongoDB integration is placeholder UI. |
| **Clarification** | One refine round only; no multi-turn clarification loop. |
| **Chat context** | Full transcript concatenation (~12k char tail cap). No summarization or RAG over past turns. |
| **Streaming** | No token-level SSE from Leo agents; UI streams **stage** completion, not model tokens. |
| **PDF path** | Multipart still uses monolithic `/api/execute`; staged chat path is JSON-only. |
| **Eval harness** | No labeled eval set; thresholds (`confidence_threshold`, `ambiguity_margin`) are heuristics. |
| **Merger** | Falls back to raw concatenation when synthesis LLM fails (`is_fallback=True`). |
| **Node on Windows** | Old Node on PATH breaks Next.js; use Node 20+. |

### External dependencies (outside our control)

These affect live runs but are not bugs in the Intent Router itself:

| Area | Limitation |
|------|------------|
| **QI Studio / Leo agents** | Specialist quality, latency, and availability depend on how each agent is provisioned on GEP Leo (QI Studio). A slow or misconfigured orchestration can cause long waits, 502/504 upstream timeouts, or weak answers — the router still routed correctly. |
| **Leo API & network** | Bearer token proxy, APIM gateway, and Leo invoke endpoints can return 401, 429, or 5xx under load or when off corporate VPN. We retry token refresh once; other upstream failures pass through to the UI. |
| **Agent output schemas** | Dispatcher agents must return `{"output": "..."}` and the merger must return `{"answer": "..."}` as configured on the platform. Schema drift on QI Studio causes validation errors we cannot fix in Python. |
| **Leo provisioning** | Each `LEO_*_AGENT_ID` must exist and be published on the platform. Wrong or placeholder UUIDs → 404 / empty responses at dispatch time. |
| **Tools inside agents** | Web search, SQL, RAG, and other capabilities live inside each Leo agent on QI Studio. If those tools fail or rate-limit, the pipeline completes but the answer may be incomplete. |
| **Model behaviour** | Segmenter, classifier, planner, and specialist prompts/models are configured on Leo — classification and decomposition quality can vary without any code change in this repo. |
| **Corporate network** | Leo token proxy + APIM require VPN/corp access; mock mode works offline but live mode does not. |

---

## API surface (FastAPI ↔ BFF)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | Status + route flags |
| POST | `/api/classify` | `{ prompt }` → `ClassificationResult` |
| POST | `/api/refine` | `{ classification, answer }` |
| POST | `/api/plan` | `{ classification }` → plan + waves |
| POST | `/api/pipeline` | classify + plan (single call) |
| POST | `/api/dispatch` | `{ plan }` → all task outputs |
| POST | `/api/dispatch-wave` | `{ plan, wave_index, task_outputs }` |
| POST | `/api/merge` | `{ task_outputs, prompt, trace_id }` |
| POST | `/api/execute` | Full pipeline (+ multipart PDF) |

Browser calls same paths under Next.js `/api/*` only.

---

## Environment variables (Leo)

Copy `python-backend/.env.example` → `.env`. Key vars:

| Variable | Used by |
|----------|---------|
| `LEO_SUBSCRIPTION_KEY` | All Leo calls (APIM) |
| `LEO_BASE_URL` | Override invoke base (default in `llm.py`) |
| `LEO_SEGMENTER_AGENT_ID` | Clause split |
| `LEO_CLASSIFIER_AGENT_ID` | Domain + ambiguity |
| `LEO_JUDGE_AGENT_ID` | Post-clarification judge |
| `LEO_PLANNER_AGENT_ID` | DAG decomposition |
| `LEO_*_AGENT_ID` per domain | Dispatcher agents |
| `LEO_MERGER_AGENT_ID` | Final synthesis |

Agent names in code (`compute_reason`) map to env vars (`LEO_COMPUTE_REASON_AGENT_ID`). Domains in classifier output are `COMPUTE_REASON`.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `404` on `/api/dispatch-wave` | Old `server.py` still running | Restart backend; check `/api/health` → `dispatch_wave: true` |
| `404` from Leo on agent call | Wrong / unprovisioned UUID | Verify ID in QI Studio / Leo portal; check `.env` |
| `502` / `504` / `UPSTREAM_TIMEOUT` | Leo agent slow or APIM timeout | Retry; increase `PYTHON_API_TIMEOUT_MS` / `LEO_TIMEOUT_SECONDS`; check agent on QI Studio |
| `503` on dispatch wave | One specialist agent failed upstream | Check routing logs for the failing node; fix agent orchestration on platform |
| `401` from Leo | Expired bearer or off VPN | Connect to corporate network; restart backend to refresh token cache |
| `429` from Leo / APIM | Rate limit under parallel waves | Wait and retry; reduce concurrent specialist calls |
| Frontend `node:events` missing | Node too old | Use Node 20+ on PATH |
| Empty classifier with no Leo | Expected fallback | Set segmenter + classifier IDs or use embedder-only mode |
| Clarification every time | Thresholds too aggressive | Tune `domain_examples.yaml`; adjust margins in classifier |
| Plan routes everything to `general` | Planner LLM returned unknown agent names | Check planner agent on QI Studio; domain→slug mapping is repaired in code but bad decomposition still happens |

---

## License / attribution

Built for **Techathon 2026**. Internal GEP Leo integration — see `python-backend/docs/leo-api.md` before adding new Leo calls.

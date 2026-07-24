# Intent Router — Next.js BFF

A **Backend-For-Frontend** (BFF) for the Techathon intent-routing pipeline. The browser
talks only to this Next.js service; this service talks to the Python FastAPI bridge
(`../python-backend/server.py`). The BFF is the single public surface — it validates
every request and response, hides the Python service URL, and isolates the frontend
from upstream contract churn.

```
┌──────────┐  HTTPS    ┌───────────────────┐  HTTP    ┌──────────────────────┐
│ Browser  │──────────▶│ Next.js BFF       │─────────▶│ Python FastAPI       │
│ (UI)     │ /api/*    │ (Node 20, App     │ /api/*   │ (IntentClassifier +  │
│          │◀──────────│  Router routes)   │◀─────────│  Planner)            │
└──────────┘           └───────────────────┘          └──────────────────────┘
                       │ validates with Zod  │        │ validates with Pydantic
                       │ hides upstream URL  │        │ canonical contract
                       │ shapes errors       │        │ (schemas.py)
```

---

## Why a BFF, not a proxy

The previous `next.config.mjs` used `rewrites()` to proxy `/api/*` straight to Python.
That works, but a BFF gives you:

| Concern               | Proxy (rewrites) | BFF (route handlers) |
|-----------------------|------------------|----------------------|
| Validate request body | No               | ✅ Zod at the edge   |
| Validate upstream response | No          | ✅ Schema parse, 502 on drift |
| Hide upstream URL     | Leaks via env    | ✅ Server-only env   |
| Compose multiple calls per request | No   | ✅ Trivial in Node    |
| Add auth, rate limit, caching, retries | No | ✅ One place         |
| Streaming (SSE) per route | Awkward      | ✅ Native fetch streams |
| Same-origin to the browser | ✅           | ✅                    |

---

## Endpoints

| Method | Path             | Forwards to (Python)         | Body                              | Returns                              |
|--------|------------------|------------------------------|-----------------------------------|--------------------------------------|
| `GET`  | `/api/health`    | `GET /api/health`            | —                                 | `{ bff, upstream }`                  |
| `POST` | `/api/classify`  | `POST /api/classify`         | `{ prompt }`                      | `ClassificationResult`               |
| `POST` | `/api/refine`    | `POST /api/refine`           | `{ classification, answer }`      | `ClassificationResult`               |
| `POST` | `/api/pipeline`  | `POST /api/pipeline`         | `{ prompt }`                      | `{ classification, plan, waves }`    |

Full TypeScript shapes live in [lib/api.ts](lib/api.ts). Runtime Zod schemas (mirroring
Pydantic models in `python-backend/src/techathon/schemas.py`) live in
[server/validation/intent.schema.ts](server/validation/intent.schema.ts).

---

## File layout

```
frontend/
├── app/
│   ├── api/                          # ⭐ BFF surface — only thing the browser hits
│   │   ├── health/route.ts
│   │   ├── classify/route.ts
│   │   ├── refine/route.ts
│   │   └── pipeline/route.ts
│   ├── globals.css
│   ├── layout.tsx
│   └── page.tsx
│
├── components/                       # UI (consumes /api/* only)
│   ├── IntentRouter.tsx
│   ├── CardSwap.{jsx,css,d.ts}
│   └── Iridescence.{jsx,css}
│
├── lib/
│   └── api.ts                        # Browser-side fetcher: typed wrapper over /api/*
│
├── server/                           # ⭐ Server-only — `import "server-only"` at top
│   ├── python/
│   │   ├── client.ts                 # fetch wrapper: timeout, abort, error mapping
│   │   ├── endpoints.ts              # Path constants
│   │   └── errors.ts                 # PythonServiceError + toClientError()
│   └── validation/
│       └── intent.schema.ts          # Zod mirrors of Pydantic schemas
│
├── config/
│   └── env.ts                        # Validated server env (PYTHON_API_URL etc.)
│
├── .env.local.example
├── next.config.mjs
├── package.json
└── tsconfig.json
```

**Rule:** anything under `server/` and `config/` starts with `import "server-only";` so
the build fails if it ever leaks into a client component.

---

## Setup

### Prerequisites
- Node 20+ (tested on 24)
- The Python service running on `PYTHON_API_URL` (default `http://127.0.0.1:8000`). See
  `../python-backend/README.md` for that side.

### Install & run

```powershell
# from frontend/
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

Defaults to `http://localhost:3000` (or the next free port). The BFF expects Python at
`PYTHON_API_URL` from `.env.local`.

### One-command smoke test

```powershell
# Health (BFF + upstream)
Invoke-WebRequest http://localhost:3000/api/health | Select-Object -ExpandProperty Content

# Multi-intent pipeline
$body = @{ prompt = "fetch the latest NVDA price and write a summary email" } | ConvertTo-Json
Invoke-WebRequest -Uri http://localhost:3000/api/pipeline `
  -Method POST -ContentType "application/json" -Body $body |
  Select-Object -ExpandProperty Content
```

Expected: `200` with `classification.intents`, a `plan` with nodes, and `waves`.

---

## Environment variables

All are **server-side only** — never prefix with `NEXT_PUBLIC_`. They're read by
[config/env.ts](config/env.ts).

| Variable                 | Default                  | Purpose                                |
|--------------------------|--------------------------|----------------------------------------|
| `PYTHON_API_URL`         | `http://127.0.0.1:8000`  | Base URL of the Python FastAPI service |
| `PYTHON_API_TIMEOUT_MS`  | `30000`                  | Upstream call timeout                  |
| `NODE_ENV`               | (set by Next.js)         | Dev vs prod toggles                    |

---

## Anatomy of a BFF route

Every route follows the same five-step shape (see
[app/api/pipeline/route.ts](app/api/pipeline/route.ts)):

```ts
import { NextResponse } from "next/server";
import { pythonClient }           from "@/server/python/client";
import { PYTHON_ENDPOINTS }       from "@/server/python/endpoints";
import { toClientError }          from "@/server/python/errors";
import {
  PipelineRequestSchema,
  PipelineResponseSchema,
} from "@/server/validation/intent.schema";

export const runtime  = "nodejs";          // 1. Node runtime (fetch + long timeouts)
export const dynamic  = "force-dynamic";   //    never cached

export async function POST(req: Request) {
  // 2. Validate inbound request
  let parsed;
  try {
    parsed = PipelineRequestSchema.parse(await req.json());
  } catch (e) {
    return NextResponse.json(
      { error: "Invalid request body", code: "BAD_REQUEST", detail: (e as Error).message },
      { status: 400 },
    );
  }

  try {
    // 3. Call upstream (server-only client, never reaches the browser)
    const raw = await pythonClient.post(PYTHON_ENDPOINTS.pipeline, { prompt: parsed.prompt });

    // 4. Validate upstream response — drift becomes a 502, not a silent UI bug
    const data = PipelineResponseSchema.parse(raw);

    // 5. Return validated, typed JSON
    return NextResponse.json(data, { status: 200 });
  } catch (e) {
    const { status, body } = toClientError(e);
    return NextResponse.json(body, { status });
  }
}
```

---

## Adding a new endpoint (cookbook)

When the Python team adds, say, `POST /api/dispatch`:

1. Add a path constant in [server/python/endpoints.ts](server/python/endpoints.ts):
   ```ts
   dispatch: "/api/dispatch",
   ```
2. Add request + response Zod schemas in
   [server/validation/intent.schema.ts](server/validation/intent.schema.ts). Mirror
   the new Pydantic models field-for-field.
3. Create `app/api/dispatch/route.ts` using the 5-step template above.
4. Add a typed client function in [lib/api.ts](lib/api.ts):
   ```ts
   export async function runDispatch(plan: ApiPlan): Promise<DispatchResponse> { ... }
   ```
5. (Optional) Add an integration test under `tests/` that hits the BFF with a mocked
   Python service — Zod will catch any shape regression before deploy.

---

## What happens when the **Python backend changes**?

Short answer: **the BFF *pattern* never changes**. Only one file usually needs editing.

| Upstream change                                | Files to update in the BFF                                                    |
|------------------------------------------------|-------------------------------------------------------------------------------|
| New optional field on `ClassificationResult`   | Add it to `ClassificationResultSchema` in `server/validation/intent.schema.ts` (mark `.optional()`). |
| Renamed field (e.g. `answer` → `clarification`)| Update the schema **and** the body builder in the matching route handler.    |
| New endpoint (e.g. `/api/dispatch`)            | Follow the cookbook above (5 small edits, all additive).                     |
| Endpoint moved to a different path             | Just update `PYTHON_ENDPOINTS` in `server/python/endpoints.ts`.              |
| Python moves to a different host / port        | Change `PYTHON_API_URL` in `.env.local` — **no code change.**                |
| Auth added (bearer / mTLS) between BFF↔Python  | Add header injection in `server/python/client.ts`. Browser code is untouched.|
| Python service replaced with Django / Go / etc | Same endpoint contract → no BFF changes. Different contract → update Zod schemas. |
| Streaming responses (SSE) on Python            | The Node runtime route can pipe `response.body` straight through (`return new Response(res.body, { headers: {...} })`). Pattern still holds. |

The contract surface area that the BFF cares about is **exactly the Zod schemas in
`server/validation/`**. Treat that file as the contract; keep it in sync with
`python-backend/src/techathon/schemas.py` whenever Pydantic models change.

### Why the pattern survives
- **The browser only knows about `/api/*`** — internal moves don't reach it.
- **`pythonClient` is one fetch wrapper** — swap it for gRPC, mTLS, signed requests, retries, circuit breaker, etc. without touching the routes.
- **Schemas are the only thing that genuinely depends on the upstream shape** — and they're isolated in one file.

---

## Deployment

`next.config.mjs` already sets `output: "standalone"`, so a Dockerfile is one step away:

```dockerfile
# Dockerfile (sketch — adapt for your registry / base image policy)
FROM node:20-alpine AS deps
WORKDIR /app
COPY package*.json ./
RUN npm ci

FROM node:20-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static
COPY --from=builder /app/public ./public
EXPOSE 3000
CMD ["node", "server.js"]
```

In Azure Container Apps / AWS App Runner / Cloud Run, set `PYTHON_API_URL` to the
internal address of the Python service. The browser never sees it.

---

## Troubleshooting

| Symptom                                                      | Likely cause                                                |
|--------------------------------------------------------------|-------------------------------------------------------------|
| BFF returns `502 UPSTREAM_UNAVAILABLE`                       | Python service is down or `PYTHON_API_URL` is wrong         |
| BFF returns `504 UPSTREAM_TIMEOUT`                           | Increase `PYTHON_API_TIMEOUT_MS` or check Python LLM latency |
| BFF returns `502` but Python returns `200` directly          | Zod schema doesn't match new Python shape — update `intent.schema.ts` |
| `Cannot find module 'server-only'` or `process` in IDE       | Run `npm install`                                           |
| UI shows "Backend unavailable — showing sample data"         | BFF returned non-2xx; check `Network` tab for error code    |
| Multiple Python servers fight for port 8000                  | `Get-NetTCPConnection -LocalPort 8000` → kill the stale PID |

---

## Conventions

- **`import "server-only";`** is required on every file in `server/` and `config/`. Build
  fails if a client component imports them.
- **Never use `NEXT_PUBLIC_` for upstream URLs or tokens.** That env class is bundled
  into the browser.
- **Validate at the boundary, not in the UI.** The route handler is the boundary.
- **Don't add a `rewrites()` proxy.** It bypasses validation and defeats the BFF.
- **One route handler per upstream concept.** Don't multiplex many actions through
  one `/api/router`.

---

## Related

- Python service: `../python-backend/` — see `server.py` for the FastAPI bridge and
  `src/techathon/schemas.py` for the canonical Pydantic contract.
- Repo overview & pipeline architecture: `../CLAUDE.md`.

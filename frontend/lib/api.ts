// Thin client for the Intent Router backend bridge.
// Calls are same-origin (`/api/*`), handled by the BFF route handlers in
// `app/api/` which validate and forward to the Python FastAPI service.

export interface ApiAlternative {
  domain: string;
  score: number;
}

export interface ApiIntent {
  text: string;
  domain: string;
  confidence: number;
  alternatives: ApiAlternative[];
  is_ambiguous: boolean;
  matched_example: string | null;
}

export interface ApiClassification {
  original_prompt: string;
  refined_prompt: string;
  intents: ApiIntent[];
  needs_clarification: boolean;
  clarification_question: string | null;
  clarification_reason?: string | null;
  used_fallback?: boolean;
  used_llm_pipeline?: boolean;
}

export interface ApiPlanNode {
  id: string;
  agent: string;
  task: string;
  deps: string[];
  complexity: "low" | "medium" | "high";
}

export interface ApiPlan {
  nodes: ApiPlanNode[];
  is_trivial: boolean;
  trace_id: string | null;
}

export interface PipelineResponse {
  classification: ApiClassification;
  plan: ApiPlan | null;
  waves: string[][];
}

export async function runPipeline(prompt: string, signal?: AbortSignal): Promise<PipelineResponse> {
  const res = await fetch("/api/pipeline", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
    signal,
  });
  if (!res.ok) {
    const detail = await readErrorDetail(res);
    throw new Error(`pipeline request failed: ${res.status}${detail ? ` - ${detail}` : ""}`);
  }
  return (await res.json()) as PipelineResponse;
}

export interface ApiDispatchResult {
  task_outputs: Record<string, string>;
  trace_id: string | null;
}

export interface ApiMergeResult {
  final_answer: string;
  is_trivial: boolean;
  is_fallback: boolean;
  trace_id: string | null;
}

// Full-pipeline response: classify → plan → dispatch → merge in one call.
export interface ExecuteResponse {
  classification: ApiClassification;
  plan: ApiPlan | null;
  waves: string[][];
  task_outputs: Record<string, string> | null;
  final_answer: string | null;
  debug?: {
    routing_logs: Array<Record<string, unknown>>;
    agent_links: Record<
      string,
      {
        env_var: string;
        agent_id: string | null;
        invoke_url: string | null;
        curl: string | null;
      }
    >;
  };
}

export interface ExecuteRefinementInput {
  classification: ApiClassification;
  clarificationAnswer: string;
}

export interface ApiErrorBody {
  error?: string;
  code?: string;
  detail?: string | unknown;
  trace_id?: string;
}

export class ExecuteApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: string;
  readonly traceId: string;

  constructor(status: number, body: ApiErrorBody, clientTraceId: string) {
    const message = body.error ?? `execute request failed (${status})`;
    super(message);
    this.name = "ExecuteApiError";
    this.status = status;
    this.code = body.code ?? "UNKNOWN";
    this.detail = formatApiDetail(body.detail ?? body.error ?? message);
    this.traceId = body.trace_id ?? clientTraceId;
  }

  toTrace(): string {
    return [
      `trace_id: ${this.traceId}`,
      `status: ${this.status}`,
      `code: ${this.code}`,
      `message: ${this.message}`,
      this.detail ? `detail: ${this.detail}` : null,
    ]
      .filter(Boolean)
      .join("\n");
  }
}

export function isExecuteApiError(err: unknown): err is ExecuteApiError {
  return err instanceof ExecuteApiError;
}

async function apiPost<T>(path: string, body: unknown, traceId: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    const errorBody = await readErrorBody(res);
    throw new ExecuteApiError(res.status, { ...errorBody, trace_id: errorBody.trace_id ?? traceId }, traceId);
  }
  return (await res.json()) as T;
}

export async function runClassify(prompt: string, traceId: string, signal?: AbortSignal): Promise<ApiClassification> {
  return apiPost<ApiClassification>("/api/classify", { prompt }, traceId, signal);
}

export async function runRefine(
  classification: ApiClassification,
  answer: string,
  traceId: string,
  signal?: AbortSignal,
): Promise<ApiClassification> {
  return apiPost<ApiClassification>("/api/refine", { classification, answer }, traceId, signal);
}

export async function runPlan(
  classification: ApiClassification,
  traceId: string,
  signal?: AbortSignal,
): Promise<{ plan: ApiPlan; waves: string[][] }> {
  return apiPost<{ plan: ApiPlan; waves: string[][] }>("/api/plan", { classification }, traceId, signal);
}

export async function runDispatchWave(
  plan: ApiPlan,
  waveIndex: number,
  taskOutputs: Record<string, string>,
  traceId: string,
  signal?: AbortSignal,
): Promise<{ task_outputs: Record<string, string>; wave_index: number; done: boolean; trace_id: string | null }> {
  try {
    return await apiPost("/api/dispatch-wave", { plan, wave_index: waveIndex, task_outputs: taskOutputs }, traceId, signal);
  } catch (err) {
    if (isExecuteApiError(err) && err.status === 404) {
      const full = await apiPost<ApiDispatchResult>("/api/dispatch", { plan }, traceId, signal);
      return {
        task_outputs: full.task_outputs,
        wave_index: waveIndex,
        done: true,
        trace_id: full.trace_id ?? plan.trace_id,
      };
    }
    throw err;
  }
}

export async function runMerge(
  taskOutputs: Record<string, string>,
  prompt: string,
  traceId: string | null,
  signal?: AbortSignal,
): Promise<ApiMergeResult> {
  return apiPost<ApiMergeResult>("/api/merge", { task_outputs: taskOutputs, prompt, trace_id: traceId }, traceId ?? createClientTraceId(), signal);
}

export async function runExecute(
  prompt: string,
  signal?: AbortSignal,
  pdfFile?: File | null,
  refinement?: ExecuteRefinementInput,
  clientTraceId?: string,
): Promise<ExecuteResponse> {
  const traceId = clientTraceId ?? createClientTraceId();
  const body = pdfFile
    ? (() => {
        const fd = new FormData();
        fd.append("prompt", prompt);
        fd.append("file", pdfFile);
        if (refinement) {
          fd.append("classification", JSON.stringify(refinement.classification));
          fd.append("clarification_answer", refinement.clarificationAnswer);
        }
        return fd;
      })()
    : JSON.stringify({
        prompt,
        classification: refinement?.classification,
        clarification_answer: refinement?.clarificationAnswer,
      });

  const res = await fetch("/api/execute", {
    method: "POST",
    headers: pdfFile ? undefined : { "Content-Type": "application/json" },
    body,
    signal,
  });
  if (!res.ok) {
    const errorBody = await readErrorBody(res);
    throw new ExecuteApiError(res.status, { ...errorBody, trace_id: errorBody.trace_id ?? traceId }, traceId);
  }
  return (await res.json()) as ExecuteResponse;
}

function createClientTraceId(): string {
  return `fe_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function formatApiDetail(detail: unknown): string {
  if (typeof detail === "string") return detail.slice(0, 1200);
  if (detail == null) return "";
  try {
    return JSON.stringify(detail, null, 2).slice(0, 1200);
  } catch {
    return String(detail).slice(0, 1200);
  }
}

async function readErrorBody(res: Response): Promise<ApiErrorBody> {
  try {
    const body = (await res.json()) as ApiErrorBody;
    return body ?? {};
  } catch {
    try {
      const text = (await res.text()).slice(0, 1200);
      return { error: text || res.statusText, detail: text };
    } catch {
      return { error: res.statusText || "Request failed" };
    }
  }
}

async function readErrorDetail(res: Response): Promise<string> {
  const body = await readErrorBody(res);
  if (typeof body.detail === "string") return body.detail;
  if (typeof body.error === "string") return body.error;
  return formatApiDetail(body.detail ?? body);
}

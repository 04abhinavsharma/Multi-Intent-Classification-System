import "server-only";

export class PythonServiceError extends Error {
  constructor(
    public readonly status: number,
    public readonly code: string,
    message: string,
    public readonly detail?: unknown,
  ) {
    super(message);
    this.name = "PythonServiceError";
  }
}

export function isPythonServiceError(e: unknown): e is PythonServiceError {
  return e instanceof PythonServiceError;
}

// Maps a Python service error (or transport failure) to a BFF JSON body the
// browser can render. Never leak internal URLs or stack traces.
export function toClientError(e: unknown): {
  status: number;
  body: { error: string; code: string; detail?: string; trace_id?: string };
} {
  if (isPythonServiceError(e)) {
    const detail =
      typeof e.detail === "string"
        ? e.detail
        : e.detail != null
          ? JSON.stringify(e.detail).slice(0, 1200)
          : undefined;
    return {
      status: e.status,
      body: { error: e.message, code: e.code, detail },
    };
  }
  if (e instanceof Error && e.name === "AbortError") {
    return { status: 504, body: { error: "Upstream timed out", code: "UPSTREAM_TIMEOUT" } };
  }
  return { status: 502, body: { error: "Upstream unavailable", code: "UPSTREAM_UNAVAILABLE" } };
}

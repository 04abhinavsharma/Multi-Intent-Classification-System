import "server-only";

/** Default when PYTHON_API_TIMEOUT_MS is unset (PDF + multi-agent runs can exceed 2 min). */
const DEFAULT_PIPELINE_TIMEOUT_MS = 600_000;

/** Resolve upstream timeout at call time (not module init) so .env.local edits apply after restart. */
export function pipelineUpstreamTimeoutMs(): number {
  const raw = process.env.PYTHON_API_TIMEOUT_MS;
  if (raw != null && raw !== "") {
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return DEFAULT_PIPELINE_TIMEOUT_MS;
}

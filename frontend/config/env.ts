import "server-only";

function required(name: string, value: string | undefined, fallback?: string): string {
  if (value && value.length > 0) return value;
  if (fallback !== undefined) return fallback;
  throw new Error(`Missing required environment variable: ${name}`);
}

export const env = {
  PYTHON_API_URL: required("PYTHON_API_URL", process.env.PYTHON_API_URL, "http://127.0.0.1:8000"),
  /** Prefer pipelineUpstreamTimeoutMs() in route handlers — reads env at request time. */
  PYTHON_API_TIMEOUT_MS: Number(process.env.PYTHON_API_TIMEOUT_MS ?? 120_000),
  NODE_ENV: process.env.NODE_ENV ?? "development",
} as const;

export const isDev = env.NODE_ENV !== "production";

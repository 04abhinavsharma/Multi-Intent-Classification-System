import "server-only";

import { env } from "@/config/env";
import { PythonServiceError } from "./errors";
import { pipelineUpstreamTimeoutMs } from "./timeouts";

interface FetchOptions {
  method?: "GET" | "POST";
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}

async function pythonFetch<TRaw = unknown>(path: string, opts: FetchOptions = {}): Promise<TRaw> {
  const { method = "GET", body, signal, timeoutMs = pipelineUpstreamTimeoutMs() } = opts;

  const url = `${env.PYTHON_API_URL}${path}`;
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  const composedSignal = signal
    ? composeSignals(signal, ac.signal)
    : ac.signal;

  try {
    const res = await fetch(url, {
      method,
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: composedSignal,
      cache: "no-store",
    });

    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      throw new PythonServiceError(
        res.status,
        res.status >= 500 ? "UPSTREAM_ERROR" : "UPSTREAM_CLIENT_ERROR",
        `Python service responded ${res.status}`,
        detail,
      );
    }

    return (await res.json()) as TRaw;
  } finally {
    clearTimeout(timer);
  }
}

function composeSignals(...signals: AbortSignal[]): AbortSignal {
  const ac = new AbortController();
  for (const s of signals) {
    if (s.aborted) {
      ac.abort();
      break;
    }
    s.addEventListener("abort", () => ac.abort(), { once: true });
  }
  return ac.signal;
}

export const pythonClient = {
  get: <TRaw = unknown>(path: string, opts?: Omit<FetchOptions, "method" | "body">) =>
    pythonFetch<TRaw>(path, { ...opts, method: "GET" }),
  post: <TRaw = unknown>(path: string, body: unknown, opts?: Omit<FetchOptions, "method" | "body">) =>
    pythonFetch<TRaw>(path, { ...opts, method: "POST", body }),
};

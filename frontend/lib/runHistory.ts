/** Client-side run history until MongoDB integration is wired up. */

export type RunHistoryStatus = "complete" | "failed" | "clarification";

export interface RunHistorySnapshot {
  label: string;
  classification: {
    original_prompt: string;
    refined_prompt: string;
    needs_clarification: boolean;
    clarification_question: string | null;
    intents: Array<{
      text: string;
      domain: string;
      confidence: number;
      is_ambiguous: boolean;
      matched_example: string | null;
      alternatives: Array<{ domain: string; score: number }>;
    }>;
  };
  plan: {
    is_trivial: boolean;
    trace_id: string | null;
    nodes: Array<{
      id: string;
      agent: string;
      task: string;
      deps: string[];
      complexity: "low" | "medium" | "high";
    }>;
  };
  results: Record<string, string>;
  finalAnswer: string | null;
}

export interface RunHistoryEntry {
  id: string;
  traceId: string | null;
  promptPreview: string;
  createdAt: number;
  status: RunHistoryStatus;
  intentCount: number;
  nodeCount: number;
  finalAnswerPreview: string | null;
  snapshot: RunHistorySnapshot;
}

const STORAGE_KEY = "intent-router:run-history";
const MAX_ENTRIES = 24;

function readAll(): RunHistoryEntry[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as RunHistoryEntry[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeAll(entries: RunHistoryEntry[]) {
  if (typeof window === "undefined") return;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, MAX_ENTRIES)));
}

export function listRunHistory(): RunHistoryEntry[] {
  return readAll();
}

export function saveRunHistory(entry: Omit<RunHistoryEntry, "id" | "createdAt">): RunHistoryEntry {
  const full: RunHistoryEntry = {
    ...entry,
    id: `run_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now(),
  };
  const next = [full, ...readAll().filter((e) => e.id !== full.id)];
  writeAll(next);
  return full;
}

export function deleteRunHistory(id: string) {
  writeAll(readAll().filter((e) => e.id !== id));
}

export function clearRunHistory() {
  if (typeof window === "undefined") return;
  localStorage.removeItem(STORAGE_KEY);
}

export function formatRunTime(ts: number): string {
  const d = new Date(ts);
  const now = new Date();
  const sameDay =
    d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  if (sameDay) {
    return d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  }
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

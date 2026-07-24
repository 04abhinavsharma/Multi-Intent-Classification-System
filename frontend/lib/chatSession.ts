/** In-memory chat sessions — no DB yet. */

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: number;
  traceId?: string | null;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

const sessions = new Map<string, ChatSession>();
const MAX_SESSIONS = 32;
const MAX_MESSAGES_PER_SESSION = 80;
/** Keep last ~12k chars of transcript when building pipeline prompt. */
const MAX_CONTEXT_CHARS = 12_000;

function uid(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export function createChatSession(firstUserMessage?: string): ChatSession {
  const session: ChatSession = {
    id: uid("chat"),
    title: firstUserMessage ? truncateTitle(firstUserMessage) : "New chat",
    messages: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
  if (firstUserMessage?.trim()) {
    session.messages.push({
      id: uid("msg"),
      role: "user",
      content: firstUserMessage.trim(),
      timestamp: Date.now(),
    });
  }
  sessions.set(session.id, session);
  trimSessionMap();
  return session;
}

export function getChatSession(id: string): ChatSession | null {
  return sessions.get(id) ?? null;
}

export function listChatSessions(): ChatSession[] {
  return [...sessions.values()].sort((a, b) => b.updatedAt - a.updatedAt);
}

export function appendChatMessage(
  sessionId: string,
  role: ChatMessage["role"],
  content: string,
  traceId?: string | null,
): ChatMessage | null {
  const session = sessions.get(sessionId);
  if (!session) return null;
  const msg: ChatMessage = {
    id: uid("msg"),
    role,
    content: content.trim(),
    timestamp: Date.now(),
    traceId: traceId ?? null,
  };
  session.messages.push(msg);
  if (session.messages.length > MAX_MESSAGES_PER_SESSION) {
    session.messages = session.messages.slice(-MAX_MESSAGES_PER_SESSION);
  }
  if (role === "user" && session.messages.filter((m) => m.role === "user").length === 1) {
    session.title = truncateTitle(content);
  }
  session.updatedAt = Date.now();
  return msg;
}

/**
 * Build prompt for classifier/planner from full transcript.
 *
 * Pattern used by most API wrappers when backend has no native messages[]:
 * linear transcript with User/Assistant role labels (same idea as OpenAI
 * chat flattened to one string, Anthropic-style turns, etc.).
 */
export function buildPipelinePromptFromChat(messages: ChatMessage[]): string {
  if (messages.length === 0) return "";
  const lines = messages.map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`);
  let transcript = lines.join("\n\n");
  if (transcript.length > MAX_CONTEXT_CHARS) {
    transcript = transcript.slice(transcript.length - MAX_CONTEXT_CHARS);
    const firstBreak = transcript.indexOf("\n\nUser:");
    if (firstBreak > 0) transcript = transcript.slice(firstBreak + 2);
  }
  return (
    "Conversation so far:\n\n" +
    transcript +
    "\n\nRespond to the latest user message using full conversation context above."
  );
}

function truncateTitle(text: string): string {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length > 48 ? `${t.slice(0, 48)}…` : t;
}

function trimSessionMap() {
  if (sessions.size <= MAX_SESSIONS) return;
  const sorted = listChatSessions();
  sorted.slice(MAX_SESSIONS).forEach((s) => sessions.delete(s.id));
}

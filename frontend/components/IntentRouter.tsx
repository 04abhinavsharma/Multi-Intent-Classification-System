"use client";

import React, { useEffect, useRef, useState } from "react";
import Iridescence from "@/components/Iridescence";
import CardSwap, { Card } from "@/components/CardSwap";
import PipelineChatFeed from "@/components/PipelineChatFeed";
import AppSidebar from "@/components/AppSidebar";
import {
  isExecuteApiError,
  runClassify,
  runDispatchWave,
  runExecute,
  runMerge,
  runPlan,
  runRefine,
  type ApiClassification,
  type ApiPlan,
  type ExecuteResponse,
} from "@/lib/api";
import {
  addDispatchSubsteps,
  createInitialPipelineChat,
  patchStage,
  patchSubstep,
  setPipelineError,
  toggleStageOpen,
  type ChatStage,
  type PipelineChatState,
} from "@/lib/pipelineChat";
import {
  listRunHistory,
  saveRunHistory,
  type RunHistoryEntry,
  type RunHistorySnapshot,
  type RunHistoryStatus,
} from "@/lib/runHistory";
import ChatThread from "@/components/ChatThread";
import {
  appendChatMessage,
  buildPipelinePromptFromChat,
  createChatSession,
  getChatSession,
  type ChatMessage,
} from "@/lib/chatSession";

const SANS = "var(--font-sans), Inter, -apple-system, sans-serif";
const MONO = "var(--font-mono), 'JetBrains Mono', ui-monospace, monospace";

const COLORS = {
  pageBg: "#F7F8FA",
  // Slight translucency so the background remains visible under panels/cards.
  surface0: "rgba(255,255,255,0.84)",
  surface2: "rgba(252,252,253,0.76)",
  border: "#E7E9EE",
  borderSubtle: "#EFF1F4",
  nodeBorder: "#EDEFF3",
  textPrimary: "#0F1222",
  textSecondary: "#5B6072",
  textTertiary: "#9AA0AE",
  accent: "#4F46E5",
  accentHover: "#4338CA",
  accentTint: "#EEECFC",
  onAccent: "#FFFFFF",
  info: "#2F6FED",
  success: "#12A594",
  warning: "#E5A000",
  danger: "#E5484D",
  neutralIdle: "#C1C5CE",
  shadowSm: "0 1px 2px rgba(16,24,40,0.04)",
  shadowMd: "0 2px 8px rgba(16,24,40,0.06)",
  shadowLg: "0 8px 24px rgba(16,24,40,0.08)",
  nodeShadow: "0 1px 3px rgba(16,24,40,0.05), 0 4px 12px rgba(16,24,40,0.04)",
  nodeShadowHover: "0 2px 6px rgba(16,24,40,0.07), 0 8px 20px rgba(16,24,40,0.07)",
};

// Fixed 3-tier priority/complexity scale — never a fourth ad-hoc hue.
const PRIORITY: Record<string, string> = {
  low: "#2F9BE0",
  medium: "#4F46E5",
  high: "#E5484D",
};

type Complexity = "low" | "medium" | "high";

interface PlanNode {
  id: string;
  agent: string;
  task: string;
  deps: string[];
  complexity: Complexity;
}

interface Alternative {
  domain: string;
  score: number;
}

interface Intent {
  text: string;
  domain: string;
  confidence: number;
  is_ambiguous: boolean;
  matched_example: string | null;
  alternatives: Alternative[];
}

interface Classification {
  original_prompt: string;
  refined_prompt: string;
  needs_clarification: boolean;
  clarification_question: string | null;
  intents: Intent[];
}

interface Plan {
  is_trivial: boolean;
  trace_id: string | null;
  nodes: PlanNode[];
}

type AgentLinks = Record<
  string,
  {
    env_var: string;
    agent_id: string | null;
    invoke_url: string | null;
    curl: string | null;
  }
>;

interface Preset {
  label: string;
  classification: Classification;
  plan: Plan;
  results: Record<string, string>;
  finalAnswer: string | null;
  debug?: {
    routing_logs: Array<Record<string, unknown>>;
    agent_links: AgentLinks;
  };
}

interface Agent {
  agent: string;
  domain: string;
  label: string;
  hue: string;
}

interface Edge {
  from: string;
  to: string;
  d: string;
  dWave: string;
}

interface Layout {
  nodes: PlanNode[];
  byId: Record<string, PlanNode>;
  level: Record<string, number>;
  cols: string[][];
  numCols: number;
  pos: Record<string, { x: number; y: number }>;
  posW: Record<string, { x: number; y: number }>;
  edges: Edge[];
  w: number;
  h: number;
  hW: number;
  nodeW: number;
  nodeH: number;
  nodeHW: number;
  colWidth: number;
  padX: number;
}

interface RouterState {
  presetIndex: number;
  layout: Layout | null;
  stage: number;
  maxStage: number;
  running: boolean;
  done: boolean;
  refined: boolean;
  revealedIntents: number;
  dagLevel: number;
  nodeStatus: Record<string, string>;
  currentWave: number;
  showFinal: boolean;
  clarified: boolean;
}

export interface IntentRouterProps {
  accent?: string;
  reducedMotion?: boolean;
  showRail?: boolean;
}

// Fixed agent → accent mapping, reused identically across graph, sidebar and tags.
const AGENTS: Agent[] = [
  { agent: "data_query", domain: "DATA_QUERY", label: "Databases & SQL", hue: "#2F9BE0" },
  { agent: "doc_qa", domain: "DOC_QA", label: "Document QA / RAG", hue: "#12A594" },
  { agent: "web_retrieval", domain: "WEB_RETRIEVAL", label: "Live web retrieval", hue: "#4F46E5" },
  { agent: "code", domain: "CODE", label: "Write / review code", hue: "#64748B" },
  { agent: "compute_reason", domain: "COMPUTE_REASON", label: "Math & reasoning", hue: "#E5A000" },
  { agent: "content_gen", domain: "CONTENT_GEN", label: "Drafting & content", hue: "#D6409F" },
  { agent: "general", domain: "GENERAL", label: "Catch-all fallback", hue: "#94A3B8" },
];

const PRESETS: Preset[] = [
  {
    label: "Vendor renewal brief",
    classification: {
      original_prompt:
        "Summarize the attached MSA with Torah Logistics, pull our 12-month payment history with them from the warehouse, check the news for any disputes or financial trouble, and draft a renewal recommendation email to the category lead.",
      refined_prompt:
        "Summarize the Torah Logistics MSA, retrieve 12-month payment history from the data warehouse, search recent news for disputes or financial-distress signals, then draft a renewal recommendation email to the category lead.",
      needs_clarification: false,
      clarification_question: null,
      intents: [
        {
          text: "Summarize the attached MSA with Torah Logistics",
          domain: "DOC_QA",
          confidence: 0.93,
          is_ambiguous: false,
          matched_example: "Summarize the key terms of this contract",
          alternatives: [
            { domain: "DATA_QUERY", score: 0.04 },
            { domain: "CONTENT_GEN", score: 0.02 },
          ],
        },
        {
          text: "Pull our 12-month payment history with them from the warehouse",
          domain: "DATA_QUERY",
          confidence: 0.96,
          is_ambiguous: false,
          matched_example: "Query the database for invoices in the last year",
          alternatives: [
            { domain: "DOC_QA", score: 0.02 },
            { domain: "COMPUTE_REASON", score: 0.01 },
          ],
        },
        {
          text: "Check the news for any disputes or financial trouble",
          domain: "WEB_RETRIEVAL",
          confidence: 0.82,
          is_ambiguous: true,
          matched_example: "Search recent news about this company",
          alternatives: [
            { domain: "DATA_QUERY", score: 0.1 },
            { domain: "DOC_QA", score: 0.05 },
          ],
        },
        {
          text: "Draft a renewal recommendation email to the category lead",
          domain: "CONTENT_GEN",
          confidence: 0.91,
          is_ambiguous: false,
          matched_example: "Write a recommendation email",
          alternatives: [
            { domain: "GENERAL", score: 0.05 },
            { domain: "COMPUTE_REASON", score: 0.02 },
          ],
        },
      ],
    },
    plan: {
      is_trivial: false,
      trace_id: "rt_9f2a7c41",
      nodes: [
        { id: "t1", agent: "doc_qa", task: "Summarize key terms, renewal clauses and liabilities in the Torah Logistics MSA", deps: [], complexity: "medium" },
        { id: "t2", agent: "data_query", task: "Retrieve 12-month payment & invoice history for Torah Logistics", deps: [], complexity: "low" },
        { id: "t3", agent: "web_retrieval", task: "Search recent news for Torah Logistics disputes or financial-distress signals", deps: [], complexity: "medium" },
        { id: "t4", agent: "compute_reason", task: "Assess renewal risk and savings from {{t1.output}}, {{t2.output}}, {{t3.output}}", deps: ["t1", "t2", "t3"], complexity: "high" },
        { id: "t5", agent: "content_gen", task: "Draft renewal recommendation email to the category lead using {{t4.output}}", deps: ["t4"], complexity: "medium" },
      ],
    },
    results: {
      t1: "Terms extracted · auto-renew in 47d",
      t2: "14 invoices · $1.27M · 0 late",
      t3: "3 articles · 1 delay report",
      t4: "Risk Low–Med · ~8% savings",
      t5: "Email drafted · 168 words",
    },
    finalAnswer:
      "Torah Logistics is low-to-medium renewal risk: 14 invoices over 12 months totaling $1.27M with zero late payments, one minor logistics-delay report in the news, and an MSA auto-renewing in 47 days. Recommend renewing with a renegotiated ~8% volume discount — a 168-word recommendation email to the category lead is drafted and ready to send.",
  },
  {
    label: "Quick calculation",
    classification: {
      original_prompt: "What's 17% of our $4.2M quarterly logistics budget?",
      refined_prompt: "Compute 17% of the $4.2M quarterly logistics budget.",
      needs_clarification: false,
      clarification_question: null,
      intents: [
        {
          text: "What's 17% of our $4.2M quarterly logistics budget?",
          domain: "COMPUTE_REASON",
          confidence: 0.97,
          is_ambiguous: false,
          matched_example: "Calculate a percentage of a budget figure",
          alternatives: [
            { domain: "DATA_QUERY", score: 0.02 },
            { domain: "GENERAL", score: 0.01 },
          ],
        },
      ],
    },
    plan: {
      is_trivial: true,
      trace_id: null,
      nodes: [{ id: "t1", agent: "compute_reason", task: "Compute 17% of $4,200,000", deps: [], complexity: "low" }],
    },
    results: { t1: "= $714,000" },
    finalAnswer: "17% of the $4.2M quarterly logistics budget is $714,000.",
  },
  {
    label: "Code & analysis",
    classification: {
      original_prompt: "Write a Python function that dedupes our supplier list by fuzzy name match, then explain its time complexity.",
      refined_prompt: "Write a Python function to deduplicate a supplier list using fuzzy name matching, then analyze its time complexity.",
      needs_clarification: false,
      clarification_question: null,
      intents: [
        {
          text: "Write a Python function that dedupes our supplier list by fuzzy name match",
          domain: "CODE",
          confidence: 0.92,
          is_ambiguous: false,
          matched_example: "Write a function to deduplicate records",
          alternatives: [
            { domain: "COMPUTE_REASON", score: 0.05 },
            { domain: "DATA_QUERY", score: 0.02 },
          ],
        },
        {
          text: "Explain its time complexity",
          domain: "COMPUTE_REASON",
          confidence: 0.88,
          is_ambiguous: true,
          matched_example: "Analyze the time complexity of this algorithm",
          alternatives: [
            { domain: "CODE", score: 0.09 },
            { domain: "GENERAL", score: 0.02 },
          ],
        },
      ],
    },
    plan: {
      is_trivial: false,
      trace_id: "rt_3b81e0d9",
      nodes: [
        { id: "t1", agent: "code", task: "Write a Python function to dedupe a supplier list via fuzzy name matching (rapidfuzz)", deps: [], complexity: "medium" },
        { id: "t2", agent: "compute_reason", task: "Analyze the time complexity of {{t1.output}}", deps: ["t1"], complexity: "low" },
      ],
    },
    results: { t1: "dedupe_suppliers() · 24 LOC", t2: "O(n²·k) worst case" },
    finalAnswer:
      "Delivered a 24-line Python function dedupe_suppliers() using rapidfuzz token-sort ratio with a configurable threshold, plus a complexity analysis: O(n²·k) in the worst case — pairwise comparison of n names of length k — reducible toward O(n·k) by blocking on normalized name prefixes.",
  },
  {
    label: "Needs clarification",
    classification: {
      original_prompt: "Can you handle the Henderson account for me?",
      refined_prompt: "Handle the Henderson account — target action unspecified.",
      needs_clarification: true,
      clarification_question:
        "Did you want to pull data on the Henderson account, draft outreach to them, or review their open contracts? Routing is paused until you specify an action.",
      intents: [
        {
          text: "Handle the Henderson account",
          domain: "GENERAL",
          confidence: 0.41,
          is_ambiguous: true,
          matched_example: null,
          alternatives: [
            { domain: "DATA_QUERY", score: 0.34 },
            { domain: "CONTENT_GEN", score: 0.21 },
          ],
        },
      ],
    },
    plan: { is_trivial: false, trace_id: null, nodes: [] },
    results: {},
    finalAnswer: null,
  },
];

function hexA(hex: string, a: number): string {
  const h = hex.replace("#", "");
  const r = parseInt(h.substr(0, 2), 16);
  const g = parseInt(h.substr(2, 2), 16);
  const b = parseInt(h.substr(4, 2), 16);
  return `rgba(${r},${g},${b},${a})`;
}

function computeLayout(plan: Plan): Layout {
  const nodes = plan.nodes || [];
  const padX = 32;
  const padY = 28;
  const nodeW = 240;
  const nodeH = 112;
  const nodeHW = 104;
  const colWidth = 240 + 96;
  const rowGap = 32;
  const byId: Record<string, PlanNode> = {};
  nodes.forEach((n) => (byId[n.id] = n));
  const level: Record<string, number> = {};
  const lvl = (id: string): number => {
    if (id in level) return level[id];
    const n = byId[id];
    const l = n && n.deps && n.deps.length ? Math.max(...n.deps.map(lvl)) + 1 : 0;
    level[id] = l;
    return l;
  };
  nodes.forEach((n) => lvl(n.id));
  const numCols = nodes.length ? Math.max(...nodes.map((n) => level[n.id])) + 1 : 0;
  const cols: string[][] = [];
  for (let c = 0; c < numCols; c++) cols.push(nodes.filter((n) => level[n.id] === c).map((n) => n.id));
  const colH = (ids: string[], hh: number) => ids.length * hh + (ids.length - 1) * rowGap;
  const innerMax = cols.length ? Math.max(...cols.map((c) => colH(c, nodeH))) : 200;
  const innerMaxW = cols.length ? Math.max(...cols.map((c) => colH(c, nodeHW))) : 200;
  const pos: Record<string, { x: number; y: number }> = {};
  const posW: Record<string, { x: number; y: number }> = {};
  cols.forEach((ids, ci) => {
    const startY = padY + (innerMax - colH(ids, nodeH)) / 2;
    const startYW = padY + (innerMaxW - colH(ids, nodeHW)) / 2;
    ids.forEach((id, ri) => {
      pos[id] = { x: padX + ci * colWidth, y: startY + ri * (nodeH + rowGap) };
      posW[id] = { x: padX + ci * colWidth, y: startYW + ri * (nodeHW + rowGap) };
    });
  });
  const w = numCols ? padX * 2 + (numCols - 1) * colWidth + nodeW : 400;
  const h = innerMax + padY * 2;
  const hW = innerMaxW + padY * 2;
  // Smooth cubic-bezier from source right-center to target left-center.
  const edge = (p: { x: number; y: number }, q: { x: number; y: number }, nh: number) => {
    const x1 = p.x + nodeW;
    const y1 = p.y + nh / 2;
    const x2 = q.x;
    const y2 = q.y + nh / 2;
    const dx = (x2 - x1) * 0.5;
    return `M ${x1} ${y1} C ${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`;
  };
  const edges: Edge[] = [];
  nodes.forEach((n) =>
    (n.deps || []).forEach((d) => {
      edges.push({ from: d, to: n.id, d: edge(pos[d], pos[n.id], nodeH), dWave: edge(posW[d], posW[n.id], nodeHW) });
    })
  );
  return { nodes, byId, level, cols, numCols, pos, posW, edges, w, h, hW, nodeW, nodeH, nodeHW, colWidth, padX };
}

interface TaskSeg {
  t: string;
  ref: boolean;
}

function splitTask(task: string): TaskSeg[] {
  const parts = String(task)
    .split(/(\{\{[^}]+\}\})/g)
    .filter((s) => s.length);
  return parts.map((p) => ({ t: p, ref: /^\{\{.*\}\}$/.test(p) }));
}

function stripMarkdown(value: string | null | undefined): string | null {
  if (!value) return value ?? null;
  return value
    .replace(/```[\s\S]*?```/g, (block) => block.replace(/```[a-z]*|```/gi, ""))
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/^\s*\d+\.\s+/gm, "")
    .replace(/\[(.*?)\]\((.*?)\)/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function stripMarkdownRecord(record: Record<string, string>): Record<string, string> {
  return Object.fromEntries(
    Object.entries(record).map(([key, value]) => [key, stripMarkdown(value) ?? ""])
  );
}

function classifySummary(c: ApiClassification): string {
  const amb = c.intents.filter((i) => i.is_ambiguous).length;
  return `${c.intents.length} intent${c.intents.length === 1 ? "" : "s"}${amb ? ` · ${amb} ambiguous` : ""}\n${c.refined_prompt}`;
}

function planSummary(plan: ApiPlan, waves: string[][]): string {
  return `${plan.nodes.length} node${plan.nodes.length === 1 ? "" : "s"} · ${waves.length} wave${waves.length === 1 ? "" : "s"}${plan.is_trivial ? " · trivial short-circuit" : ""}`;
}

function emptyLivePlan(traceId: string | null): Plan {
  return { is_trivial: true, trace_id: traceId, nodes: [] };
}

function createRunTraceId(): string {
  return `fe_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function presetToSnapshot(P: Preset): RunHistorySnapshot {
  return {
    label: P.label,
    classification: P.classification,
    plan: P.plan,
    results: P.results,
    finalAnswer: P.finalAnswer,
  };
}

function snapshotToPreset(snapshot: RunHistorySnapshot): Preset {
  return {
    label: snapshot.label,
    classification: snapshot.classification as Classification,
    plan: snapshot.plan as Plan,
    results: snapshot.results,
    finalAnswer: snapshot.finalAnswer,
  };
}

function persistRun(
  snapshot: RunHistorySnapshot,
  prompt: string,
  status: RunHistoryStatus,
  traceId: string | null,
): RunHistoryEntry {
  return saveRunHistory({
    traceId,
    promptPreview: prompt.length > 120 ? `${prompt.slice(0, 120)}…` : prompt,
    status,
    intentCount: snapshot.classification.intents.length,
    nodeCount: snapshot.plan.nodes.length,
    finalAnswerPreview: snapshot.finalAnswer
      ? snapshot.finalAnswer.length > 100
        ? `${snapshot.finalAnswer.slice(0, 100)}…`
        : snapshot.finalAnswer
      : null,
    snapshot,
  });
}

// The backend produces a classification + plan; the Dispatcher/Merger stages are
// not built yet, so per-node results and the final answer are synthesized here so
// the live data still drives a coherent Dispatch and Merge view.
function synthFinalAnswer(c: Classification, plan: Plan): string | null {
  if (c.needs_clarification) return null;
  if (plan.is_trivial || plan.nodes.length <= 1) {
    const only = plan.nodes[0];
    return `Routed this request to the ${only ? only.agent : "general"} agent as a single-step task and returned its result.`;
  }
  const agentCount = new Set(plan.nodes.map((n) => n.agent)).size;
  const intentCount = c.intents.length;
  return `Decomposed ${intentCount} intent${intentCount === 1 ? "" : "s"} into ${plan.nodes.length} tasks across ${agentCount} specialist agent${
    agentCount === 1 ? "" : "s"
  }, executed them in dependency order, and merged the outputs into a single response.`;
}

function buildLivePreset(data: ExecuteResponse): Preset {
  const classification = data.classification as unknown as Classification;
  const plan = (data.plan ?? { is_trivial: true, trace_id: null, nodes: [] }) as unknown as Plan;
  // Real per-node agent outputs from the dispatcher; empty when clarification is needed.
  const results: Record<string, string> = stripMarkdownRecord(data.task_outputs ?? {});
  // Real synthesized answer from the merger; fall back to a synthesized summary.
  const finalAnswer = stripMarkdown(data.final_answer) ?? synthFinalAnswer(classification, plan);
  return { label: "Live", classification, plan, results, finalAnswer, debug: data.debug };
}

const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === "true";

const BackgroundLayer = React.memo(function BackgroundLayer() {
  return (
    <>
      <div aria-hidden style={{ position: "fixed", inset: 0, zIndex: -1, pointerEvents: "none" }}>
        <Iridescence color={[0.55, 0.6, 0.92]} mouseReact={false} amplitude={0.08} speed={0.55} />
      </div>
      <div
        aria-hidden
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 0,
          background: "linear-gradient(180deg, rgba(247,248,250,0.52), rgba(247,248,250,0.74))",
          pointerEvents: "none",
        }}
      />
    </>
  );
});

const INITIAL_STATE: RouterState = {
  presetIndex: 0,
  layout: null,
  stage: 0,
  maxStage: 0,
  running: false,
  done: false,
  refined: false,
  revealedIntents: 0,
  dagLevel: -1,
  nodeStatus: {},
  currentWave: -1,
  showFinal: false,
  clarified: false,
};

export default function IntentRouter(props: IntentRouterProps) {
  const [state, setState] = useState<RouterState>(INITIAL_STATE);
  const [runHover, setRunHover] = useState(false);
  const [phase, setPhase] = useState<"chat" | "run">("chat");
  const [livePreset, setLivePreset] = useState<Preset | null>(null);
  const [chatSessionId, setChatSessionId] = useState(() => createChatSession().id);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [composerInput, setComposerInput] = useState("");
  const [clarificationQuestion, setClarificationQuestion] = useState<string | null>(null);
  const [clarificationAnswer, setClarificationAnswer] = useState("");
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);
  const [fullscreenStage, setFullscreenStage] = useState<number | null>(null);
  const [uploadedPdf, setUploadedPdf] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [pipelineChat, setPipelineChat] = useState<PipelineChatState | null>(null);
  const [runTraceId, setRunTraceId] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [runHistory, setRunHistory] = useState<RunHistoryEntry[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [registryAgentLinks, setRegistryAgentLinks] = useState<AgentLinks>({});
  const timersRef = useRef<number[]>([]);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/health")
      .then((r) => r.json())
      .then((data: { upstream?: { detail?: { agent_links?: AgentLinks } } }) => {
        const links = data?.upstream?.detail?.agent_links;
        if (!cancelled && links && typeof links === "object") {
          setRegistryAgentLinks(links);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const clearTimers = () => {
    timersRef.current.forEach((t) => clearTimeout(t));
    timersRef.current = [];
  };
  const at = (ms: number, fn: () => void) => {
    timersRef.current.push(window.setTimeout(fn, ms));
  };
  const patch = (p: Partial<RouterState> | ((s: RouterState) => Partial<RouterState>)) =>
    setState((s) => ({ ...s, ...(typeof p === "function" ? p(s) : p) }));

  const syncChatMessages = (sessionId = chatSessionId) => {
    setChatMessages(getChatSession(sessionId)?.messages ?? []);
  };

  const newChat = () => {
    clearTimers();
    const session = createChatSession();
    setChatSessionId(session.id);
    setChatMessages([]);
    setComposerInput("");
    setPhase("chat");
    setFullscreenStage(null);
    setLoading(false);
    setPipelineChat(null);
    setRunTraceId(null);
    setApiError(null);
    setLivePreset(null);
    setActiveRunId(null);
    setClarificationQuestion(null);
    setClarificationAnswer("");
    setPendingPrompt(null);
    setState((st) => ({ ...INITIAL_STATE, presetIndex: st.presetIndex, layout: computeLayout(PRESETS[st.presetIndex].plan) }));
  };

  const showRunFromData = (P: Preset, idx: number) => {
    const layout = computeLayout(P.plan);
    const init: Record<string, string> = {};
    layout.nodes.forEach((n) => {
      init[n.id] = P.results[n.id] ? "done" : "pending";
    });
    setState({
      ...INITIAL_STATE,
      presetIndex: idx,
      layout,
      stage: P.classification.needs_clarification ? 0 : 3,
      maxStage: P.classification.needs_clarification ? 0 : 3,
      running: false,
      done: true,
      refined: true,
      revealedIntents: P.classification.intents.length,
      dagLevel: Math.max(0, layout.numCols - 1),
      nodeStatus: init,
      currentWave: Math.max(0, layout.numCols - 1),
      showFinal: !P.classification.needs_clarification && !!P.finalAnswer,
      clarified: P.classification.needs_clarification,
    });
    setPhase("run");
  };

  const applyClassifyView = (classification: Classification, traceId: string | null, presetIndex: number, isRunning = true) => {
    const plan = emptyLivePlan(traceId);
    const P: Preset = { label: "Live", classification, plan, results: {}, finalAnswer: null };
    setLivePreset(P);
    setState({
      ...INITIAL_STATE,
      presetIndex,
      layout: computeLayout(plan),
      stage: 0,
      maxStage: 0,
      running: isRunning,
      done: false,
      refined: true,
      revealedIntents: classification.intents.length,
      clarified: classification.needs_clarification,
    });
    setPhase("run");
  };

  const applyPlanView = (plan: Plan) => {
    const layout = computeLayout(plan);
    setLivePreset((prev) => (prev ? { ...prev, plan } : null));
    patch((s) => ({
      layout,
      stage: 1,
      maxStage: Math.max(s.maxStage, 1),
      dagLevel: Math.max(0, layout.numCols - 1),
      nodeStatus: Object.fromEntries(layout.nodes.map((n) => [n.id, "pending"])),
    }));
  };

  const applyDispatchWaveView = (waveIndex: number, waveIds: string[], taskOutputs: Record<string, string>) => {
    patch((s) => {
      const nodeStatus = { ...s.nodeStatus };
      waveIds.forEach((id) => {
        nodeStatus[id] = "done";
      });
      return {
        stage: 2,
        maxStage: Math.max(s.maxStage, 2),
        currentWave: waveIndex,
        nodeStatus,
        running: true,
      };
    });
    setLivePreset((prev) => (prev ? { ...prev, results: { ...prev.results, ...taskOutputs } } : null));
  };

  const applyMergeView = (finalAnswer: string | null, plan: Plan) => {
    setLivePreset((prev) => (prev ? { ...prev, finalAnswer } : null));
    const layout = computeLayout(plan);
    patch({
      stage: 3,
      maxStage: 3,
      running: false,
      done: true,
      showFinal: !!finalAnswer,
      dagLevel: Math.max(0, layout.numCols - 1),
      currentWave: Math.max(0, layout.numCols - 1),
    });
  };

  const animate = (P: Preset, idx: number) => {
    const layout = computeLayout(P.plan);
    const intents = P.classification.intents;
    const init: Record<string, string> = {};
    layout.nodes.forEach((n) => (init[n.id] = "pending"));
    clearTimers();
    setState({ ...INITIAL_STATE, presetIndex: idx, layout, running: true, nodeStatus: init });

    at(420, () => patch({ refined: true }));
    let t = 720;
    intents.forEach((_, i) => {
      at(t, () => patch({ revealedIntents: i + 1 }));
      t += 340;
    });
    t += 300;

    if (P.classification.needs_clarification) {
      at(t, () => patch({ clarified: true, running: false, done: true }));
      return;
    }

    at(t, () => patch((s) => ({ stage: 1, maxStage: Math.max(s.maxStage, 1) })));
    let tp = t + 260;
    for (let L = 0; L < layout.numCols; L++) {
      const ll = L;
      at(tp, () => patch({ dagLevel: ll }));
      tp += 400;
    }
    tp += 320;

    at(tp, () => patch((s) => ({ stage: 2, maxStage: Math.max(s.maxStage, 2) })));
    let tw = tp + 280;
    layout.cols.forEach((ids, w) => {
      const ww = w;
      at(tw, () =>
        patch((s) => {
          const m = { ...s.nodeStatus };
          ids.forEach((id) => (m[id] = "running"));
          return { nodeStatus: m, currentWave: ww };
        })
      );
      at(tw + 680, () =>
        patch((s) => {
          const m = { ...s.nodeStatus };
          ids.forEach((id) => (m[id] = "done"));
          return { nodeStatus: m };
        })
      );
      tw += 940;
    });
    tw += 150;

    at(tw, () => patch((s) => ({ stage: 3, maxStage: Math.max(s.maxStage, 3) })));
    at(tw + 650, () => patch({ showFinal: true }));
    at(tw + 980, () => patch({ running: false, done: true }));
  };

  const animateRef = useRef(animate);
  animateRef.current = animate;

  useEffect(() => {
    patch({ layout: computeLayout(PRESETS[0].plan) });
    setRunHistory(listRunHistory());
    return () => clearTimers();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refreshRunHistory = () => setRunHistory(listRunHistory());

  const recordRun = (P: Preset, prompt: string, status: RunHistoryStatus, traceId: string | null) => {
    const entry = persistRun(presetToSnapshot(P), prompt, status, traceId);
    setActiveRunId(entry.id);
    refreshRunHistory();
    return entry;
  };

  const loadHistoryRun = (entry: RunHistoryEntry) => {
    if (loading) return;
    clearTimers();
    const P = snapshotToPreset(entry.snapshot);
    setLivePreset(P);
    setActiveRunId(entry.id);
    setRunTraceId(entry.traceId);
    setApiError(null);
    setPipelineChat(null);
    setLoading(false);
    setClarificationQuestion(null);
    setPendingPrompt(null);
    showRunFromData(P, state.presetIndex);
  };

  const chooseScenario = (i: number) => {
    if (i === state.presetIndex) return;
    clearTimers();
    setLivePreset(null);
    clearTimers();
    setApiError(null);
    setClarificationQuestion(null);
    setClarificationAnswer("");
    setPendingPrompt(null);
    setComposerInput(PRESETS[i].classification.original_prompt);
    setState({ ...INITIAL_STATE, presetIndex: i, layout: computeLayout(PRESETS[i].plan) });
  };
  const startRun = async () => {
    const idx = state.presetIndex;
    const isClarify = !!clarificationQuestion;
    const userLine = isClarify ? clarificationAnswer.trim() : composerInput.trim();
    const clarifyText = userLine;

    if (!isClarify && !userLine) {
      setApiError("Enter a message.");
      return;
    }
    if (isClarify && !userLine) {
      setApiError("Answer clarification first.");
      return;
    }

    if (!isClarify) {
      appendChatMessage(chatSessionId, "user", userLine);
      syncChatMessages();
      setComposerInput("");
    } else {
      appendChatMessage(chatSessionId, "user", userLine);
      syncChatMessages();
      setClarificationAnswer("");
    }

    const prompt = buildPipelinePromptFromChat(getChatSession(chatSessionId)?.messages ?? []);

    const traceId = createRunTraceId();
    setApiError(null);
    setLoading(true);
    setRunTraceId(traceId);
    setPipelineChat(createInitialPipelineChat(prompt, traceId));
    setPhase("run");
    setLivePreset(null);
    clearTimers();

    if (DEMO_MODE) {
      animate(PRESETS[idx], idx);
      setLoading(false);
      recordRun(PRESETS[idx], prompt, PRESETS[idx].classification.needs_clarification ? "clarification" : "complete", traceId);
      return;
    }

    try {
      if (uploadedPdf) {
        const refinementPayload =
          clarificationQuestion && livePreset?.classification
            ? { classification: livePreset.classification as unknown as ApiClassification, clarificationAnswer: clarificationAnswer.trim() }
            : undefined;
        let chat = patchStage(createInitialPipelineChat(prompt, traceId), "classify", {
          open: true,
          substeps: [{ id: "execute", label: "Full pipeline (PDF attached)", method: "POST /api/execute", status: "running" }],
        });
        setPipelineChat(chat);
        const data = await runExecute(prompt, undefined, uploadedPdf, refinementPayload, traceId);
        const lp = buildLivePreset(data);
        chat = patchSubstep(chat, "classify", "execute", { status: "done", durationMs: 0, detail: classifySummary(data.classification) });
        chat = patchStage(chat, "classify", { status: "done", summary: classifySummary(data.classification) });
        setPipelineChat(chat);
        setLoading(false);
        if (lp.classification.needs_clarification) {
          setClarificationQuestion(lp.classification.clarification_question ?? "Please clarify your intent.");
          setPendingPrompt(prompt);
          setClarificationAnswer("");
          recordRun(lp, prompt, "clarification", lp.plan.trace_id ?? traceId);
          applyClassifyView(lp.classification, lp.plan.trace_id ?? traceId, idx, false);
          setPhase("chat");
          return;
        }
        setClarificationQuestion(null);
        setPendingPrompt(null);
        if (lp.finalAnswer) {
          appendChatMessage(chatSessionId, "assistant", lp.finalAnswer, lp.plan.trace_id ?? traceId);
          syncChatMessages();
        }
        recordRun(lp, prompt, "complete", lp.plan.trace_id ?? traceId);
        showRunFromData(lp, idx);
        setPipelineChat((prev) => (prev ? { ...prev, finalAnswer: lp.finalAnswer } : prev));
        return;
      }

      let chat = createInitialPipelineChat(prompt, traceId);
      const usingRefine = isClarify && !!livePreset?.classification;
      const classifyMethod = usingRefine ? "POST /api/refine" : "POST /api/classify";
      const classifyId = usingRefine ? "refine" : "classify";
      chat = patchSubstep(chat, "classify", classifyId, { label: usingRefine ? "Refine with clarification" : "Classify prompt", method: classifyMethod, status: "running" });
      setPipelineChat(chat);

      const classifyStarted = performance.now();
      const classification = usingRefine
        ? await runRefine(livePreset!.classification as unknown as ApiClassification, clarifyText, traceId)
        : await runClassify(prompt, traceId);
      const classifyMs = Math.round(performance.now() - classifyStarted);

      chat = patchSubstep(chat, "classify", classifyId, {
        status: "done",
        durationMs: classifyMs,
        detail: classifySummary(classification),
      });
      chat = patchStage(chat, "classify", { status: "done", open: true, summary: classifySummary(classification) });
      chat = patchStage(chat, "plan", { status: "running", open: true });
      setPipelineChat(chat);
      applyClassifyView(classification as unknown as Classification, traceId, idx, true);

      if (classification.needs_clarification) {
        setLoading(false);
        setClarificationQuestion(classification.clarification_question ?? "Please clarify your intent.");
        setPendingPrompt(prompt);
        recordRun(
          snapshotToPreset({
            label: "Live",
            classification: classification as unknown as Classification,
            plan: emptyLivePlan(traceId),
            results: {},
            finalAnswer: null,
          }),
          prompt,
          "clarification",
          traceId,
        );
        setPhase("chat");
        return;
      }

      chat = patchSubstep(chat, "plan", "plan", { label: "Build task DAG", method: "POST /api/plan", status: "running" });
      setPipelineChat(chat);
      const planStarted = performance.now();
      const { plan, waves } = await runPlan(classification, traceId);
      const planMs = Math.round(performance.now() - planStarted);
      const planTyped = plan as unknown as Plan;

      chat = patchSubstep(chat, "plan", "plan", { status: "done", durationMs: planMs, detail: planSummary(plan, waves) });
      chat = patchStage(chat, "plan", { status: "done", open: true, summary: planSummary(plan, waves) });
      chat = addDispatchSubsteps(patchStage(chat, "dispatch", { status: "running", open: true }), waves);
      chat = patchStage(chat, "merge", { status: "pending", open: false });
      setPipelineChat(chat);
      applyPlanView(planTyped);

      let taskOutputs: Record<string, string> = {};
      for (let waveIndex = 0; waveIndex < waves.length; waveIndex++) {
        const waveIds = waves[waveIndex];
        const subId = `wave-${waveIndex}-${waveIds.join("-")}`;
        chat = patchSubstep(chat, "dispatch", subId, { status: "running" });
        setPipelineChat(chat);
        patch((s) => {
          const nodeStatus = { ...s.nodeStatus };
          waveIds.forEach((id) => {
            nodeStatus[id] = "running";
          });
          return { currentWave: waveIndex, nodeStatus, running: true };
        });

        const waveStarted = performance.now();
        const waveResult = await runDispatchWave(plan, waveIndex, taskOutputs, traceId);
        const waveMs = Math.round(performance.now() - waveStarted);
        taskOutputs = stripMarkdownRecord(waveResult.task_outputs);
        const preview = waveIds.map((id) => `${id}: ${(taskOutputs[id] ?? "").slice(0, 80)}`).join("\n");

        chat = patchSubstep(chat, "dispatch", subId, { status: "done", durationMs: waveMs, detail: preview });
        setPipelineChat(chat);
        applyDispatchWaveView(waveIndex, waveIds, taskOutputs);
        if (waveResult.done && waveIndex < waves.length - 1) {
          for (let wi = waveIndex + 1; wi < waves.length; wi++) {
            const restId = `wave-${wi}-${waves[wi].join("-")}`;
            chat = patchSubstep(chat, "dispatch", restId, { status: "done", detail: "included in full dispatch fallback" });
          }
          setPipelineChat(chat);
          break;
        }
      }

      chat = patchStage(chat, "dispatch", { status: "done", open: true, summary: `${Object.keys(taskOutputs).length} agent output(s) collected` });
      chat = patchStage(chat, "merge", { status: "running", open: true });
      chat = patchSubstep(chat, "merge", "merge", { label: "Synthesise final answer", method: "POST /api/merge", status: "running" });
      setPipelineChat(chat);

      const mergeStarted = performance.now();
      const mergeResult = await runMerge(taskOutputs, classification.refined_prompt, plan.trace_id ?? traceId);
      const mergeMs = Math.round(performance.now() - mergeStarted);
      const finalAnswer = stripMarkdown(mergeResult.final_answer) ?? synthFinalAnswer(classification as unknown as Classification, planTyped);

      chat = patchSubstep(chat, "merge", "merge", { status: "done", durationMs: mergeMs, detail: finalAnswer?.slice(0, 240) ?? "" });
      chat = patchStage(chat, "merge", { status: "done", open: true, summary: finalAnswer?.slice(0, 280) ?? "" });
      chat = { ...chat, finalAnswer };
      setPipelineChat(chat);

      const lp: Preset = {
        label: "Live",
        classification: classification as unknown as Classification,
        plan: planTyped,
        results: taskOutputs,
        finalAnswer,
      };
      setLivePreset(lp);
      applyMergeView(finalAnswer, planTyped);
      setLoading(false);
      setClarificationQuestion(null);
      setPendingPrompt(null);
      if (finalAnswer) {
        appendChatMessage(chatSessionId, "assistant", finalAnswer, plan.trace_id ?? traceId);
        syncChatMessages();
      }
      recordRun(lp, prompt, "complete", plan.trace_id ?? traceId);
    } catch (err) {
      setLoading(false);
      const title = isExecuteApiError(err) ? err.message : "Pipeline request failed";
      const trace = isExecuteApiError(err) ? err.toTrace() : `trace_id: ${traceId}\nmessage: ${err instanceof Error ? err.message : String(err)}`;
      const detail = isExecuteApiError(err) ? err.detail : err instanceof Error ? err.message : String(err);
      setPipelineChat((prev) => setPipelineError(prev ?? createInitialPipelineChat(prompt, traceId), title, trace, detail || undefined));
      setApiError(title);
      setRunTraceId(isExecuteApiError(err) ? err.traceId : traceId);
      recordRun(
        snapshotToPreset({
          label: "Failed run",
          classification: { original_prompt: prompt, refined_prompt: prompt, needs_clarification: false, clarification_question: null, intents: [] },
          plan: emptyLivePlan(traceId),
          results: {},
          finalAnswer: null,
        }),
        prompt,
        "failed",
        isExecuteApiError(err) ? err.traceId : traceId,
      );
    }
  };
  const backToPrompt = newChat;
  const onPdfSelected = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    if (!file) {
      setUploadedPdf(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setApiError("Only PDF files are supported for document ingestion.");
      setUploadedPdf(null);
      e.target.value = "";
      return;
    }
    setApiError(null);
    setUploadedPdf(file);
  };
  const gotoStage = (n: number) => {
    if (n <= state.maxStage && !state.running) patch({ stage: n });
  };

  const s = state;
  const ACCENT = props.accent ?? COLORS.accent;
  const motion = (props.reducedMotion ?? false) ? false : true;
  const P = livePreset ?? PRESETS[s.presetIndex];
  const showPipelineCards = livePreset !== null && (phase === "run" || s.done);
  const routingLogs = P.debug?.routing_logs ?? [];
  const classifyLog = routingLogs.find((log) => String(log.event || "") === "classify") ?? null;
  const planLog = routingLogs.find((log) => String(log.event || "") === "plan") ?? null;
  const agentLinks = { ...registryAgentLinks, ...(P.debug?.agent_links ?? {}) };
  const layout = s.layout ?? computeLayout(P.plan);
  const C = P.classification;
  const plan = P.plan;

  // Header status pill — semantic colors, reused everywhere.
  let statusLabel = "Ready";
  let statusDot = COLORS.neutralIdle;
  let statusFg = COLORS.textTertiary;
  let statusBg = COLORS.surface2;
  let statusAnim = "none";
  if (loading) {
    statusLabel = "Running";
    statusDot = COLORS.info;
    statusFg = ACCENT;
    statusBg = COLORS.accentTint;
    statusAnim = motion ? "ir-dotpulse 1.1s ease-in-out infinite" : "none";
  } else if (apiError && pipelineChat?.error) {
    statusLabel = "Failed";
    statusDot = COLORS.danger;
    statusFg = COLORS.danger;
    statusBg = hexA(COLORS.danger, 0.1);
  } else if (s.running) {
    statusLabel = "Routing";
    statusDot = COLORS.info;
    statusFg = ACCENT;
    statusBg = COLORS.accentTint;
    statusAnim = motion ? "ir-dotpulse 1.1s ease-in-out infinite" : "none";
  } else if (s.done) {
    if (s.clarified) {
      statusLabel = "Paused";
      statusDot = COLORS.warning;
      statusFg = COLORS.warning;
      statusBg = hexA(COLORS.warning, 0.1);
    } else {
      statusLabel = "Complete";
      statusDot = COLORS.success;
      statusFg = COLORS.success;
      statusBg = hexA(COLORS.success, 0.1);
    }
  }

  const presetChips = PRESETS.map((p, i) => ({
    label: p.label,
    idx: i,
    active: i === s.presetIndex,
    onClick: () => chooseScenario(i),
  }));

  const stageDefs = [
    { label: "Classify", sub: "intents" },
    { label: "Plan", sub: "task DAG" },
    { label: "Dispatch", sub: "waves" },
    { label: "Merge", sub: "answer" },
  ];
  const steps = stageDefs.map((d, i) => {
    const reached = i <= s.maxStage;
    const active = i === s.stage;
    const done = i < s.maxStage || (s.done && reached);
    return {
      idx: i,
      label: d.label,
      sub: d.sub,
      num: String(i + 1),
      reached,
      active,
      done,
      onClick: () => gotoStage(i),
      cursor: reached && !s.running ? "pointer" : "default",
      underline: active ? ACCENT : "transparent",
      circleBg: active ? ACCENT : COLORS.surface0,
      circleBorder: active ? ACCENT : reached ? hexA(ACCENT, 0.4) : COLORS.border,
      numColor: active ? COLORS.onAccent : reached ? ACCENT : COLORS.textTertiary,
      labelColor: active ? COLORS.textPrimary : reached ? COLORS.textSecondary : COLORS.textTertiary,
      labelWeight: active ? 700 : 600,
      subColor: active ? ACCENT : COLORS.textTertiary,
    };
  });

  const ambiguousCount = C.intents.filter((i) => i.is_ambiguous).length;
  const classifyMeta = `${C.intents.length} intent${C.intents.length > 1 ? "s" : ""}${
    ambiguousCount ? ` · ${ambiguousCount} ambiguous` : ""
  }`;
  const intentCards = C.intents.map((it, i) => {
    const ag = AGENTS.find((a) => a.domain === it.domain)!;
    const revealed = i < s.revealedIntents;
    const pct = Math.round(it.confidence * 100);
    return {
      text: it.text,
      agentName: ag.agent,
      hue: ag.hue,
      confPct: pct + "%",
      confW: revealed ? pct + "%" : "0%",
      barColor: it.is_ambiguous ? COLORS.warning : ACCENT,
      op: revealed ? 1 : 0,
      ty: revealed ? "0px" : "10px",
      ambiguous: it.is_ambiguous,
      altText: it.alternatives.map((a) => a.domain.toLowerCase() + " " + a.score.toFixed(2)).join("   ·   "),
      matched: it.matched_example,
    };
  });

  const nodeStatus = s.nodeStatus || {};
  const accentOf = (agent: string) => AGENTS.find((a) => a.agent === agent)?.hue ?? COLORS.neutralIdle;
  const nodeAccent: Record<string, string> = {};
  layout.nodes.forEach((n) => (nodeAccent[n.id] = accentOf(n.agent)));
  const indeg: Record<string, number> = {};
  layout.edges.forEach((e) => (indeg[e.to] = (indeg[e.to] || 0) + 1));

  const dagNodes = layout.nodes.map((n) => {
    const ag = AGENTS.find((a) => a.agent === n.agent)!;
    const link = agentLinks[n.agent] ?? null;
    const L = layout.level[n.id];
    const pos = layout.pos[n.id];
    const posW = layout.posW[n.id];
    const planRevealed = s.stage > 1 ? true : L <= s.dagLevel;
    const st = nodeStatus[n.id] || "pending";
    const compHue = PRIORITY[n.complexity];
    let statusTextNode: string;
    let statusTextColor: string;
    if (st === "done") {
      statusTextNode = P.results[n.id] || "done";
      statusTextColor = COLORS.textSecondary;
    } else if (st === "running") {
      statusTextNode = "running…";
      statusTextColor = ACCENT;
    } else {
      statusTextNode = "queued";
      statusTextColor = COLORS.textTertiary;
    }
    return {
      idStr: n.id,
      agentName: n.agent,
      invokeUrl: link?.invoke_url ?? null,
      agentId: link?.agent_id ?? null,
      hue: ag.hue,
      complexity: n.complexity,
      compHue,
      left: pos.x,
      top: pos.y,
      w: layout.nodeW,
      h: layout.nodeH,
      topWave: posW.y,
      hWave: layout.nodeHW,
      planOp: planRevealed ? 1 : 0,
      planTy: planRevealed ? "0px" : "14px",
      segs: splitTask(n.task),
      st,
      statusText: statusTextNode,
      statusTextColor,
    };
  });

  const planEdges = layout.edges.map((e, i) => {
    const p = layout.pos[e.from];
    const q = layout.pos[e.to];
    const x1 = p.x + layout.nodeW;
    const y1 = p.y + layout.nodeH / 2;
    const x2 = q.x;
    const y2 = q.y + layout.nodeH / 2;
    const revealed = s.stage > 1 ? true : layout.level[e.from] <= s.dagLevel && layout.level[e.to] <= s.dagLevel;
    const merge = (indeg[e.to] || 0) > 1;
    return { gid: `gp${i}`, d: e.d, x1, y1, x2, y2, from: nodeAccent[e.from], to: nodeAccent[e.to], width: merge ? 2.5 : 1.5, offset: revealed ? 0 : 640, show: revealed, ex: x2, ey: y2 };
  });
  const dispEdges = layout.edges.map((e, i) => {
    const p = layout.posW[e.from];
    const q = layout.posW[e.to];
    const x1 = p.x + layout.nodeW;
    const y1 = p.y + layout.nodeHW / 2;
    const x2 = q.x;
    const y2 = q.y + layout.nodeHW / 2;
    const fromDone = nodeStatus[e.from] === "done";
    const toActive = nodeStatus[e.to] === "running" || nodeStatus[e.to] === "done";
    const act = fromDone && toActive;
    const merge = (indeg[e.to] || 0) > 1;
    return { gid: `gd${i}`, d: e.dWave, x1, y1, x2, y2, from: nodeAccent[e.from], to: nodeAccent[e.to], width: merge ? 2.5 : 1.5, active: act, ex: x2, ey: y2 };
  });

  const wavesMeta = layout.cols.map((ids, w) => ({
    label: "Wave " + (w + 1),
    x: layout.padX + w * layout.colWidth - 16,
    w: layout.nodeW + 32,
    bg: s.currentWave === w ? hexA(ACCENT, 0.05) : "transparent",
    bd: s.currentWave === w ? hexA(ACCENT, 0.22) : "transparent",
    labelColor: s.currentWave === w ? ACCENT : s.currentWave > w ? COLORS.textTertiary : COLORS.textTertiary,
  }));

  const planMeta = plan.is_trivial ? "trivial · 1 node · short-circuit" : `${plan.nodes.length} nodes · ${layout.numCols} waves`;
  const dispatchMeta = `${layout.numCols} wave${layout.numCols > 1 ? "s" : ""} · ${new Set(layout.nodes.map((n) => n.agent)).size} agents`;

  const downstream = new Set<string>();
  layout.nodes.forEach((n) => (n.deps || []).forEach((d) => downstream.add(d)));
  const terminal = layout.nodes.filter((n) => !downstream.has(n.id));
  const mergeInputs = terminal.map((n) => {
    const ag = AGENTS.find((a) => a.agent === n.agent)!;
    return {
      idStr: n.id,
      agentName: n.agent,
      hue: ag.hue,
      result: P.results[n.id] || "",
      op: s.showFinal ? 1 : 0,
      ty: s.showFinal ? "0px" : "8px",
    };
  });
  const mergeMeta = `${terminal.length} terminal output${terminal.length > 1 ? "s" : ""} merged`;

  const agents = AGENTS.map((a) => {
    const link = agentLinks[a.agent] ?? null;
    const myNodes = plan.nodes.filter((n) => n.agent === a.agent);
    const used = myNodes.length > 0;
    const chosen = C.intents.some((it, i) => it.domain === a.domain && i < s.revealedIntents);
    const sts = myNodes.map((n) => nodeStatus[n.id] || "pending");
    const anyRunning = sts.includes("running");
    const allDone = used && sts.every((x) => x === "done");
    let st = "idle";
    if (anyRunning) st = "running";
    else if (allDone && s.stage >= 2) st = "done";
    else if ((used && s.stage >= 1) || chosen) st = "selected";
    const on = st !== "idle";
    return {
      agent: a.agent,
      label: a.label,
      hue: a.hue,
      dotColor: on ? a.hue : COLORS.neutralIdle,
      dotOpacity: on ? 1 : 0.5,
      nameColor: on ? COLORS.textPrimary : COLORS.textTertiary,
      rowBg: st === "running" ? COLORS.accentTint : on ? COLORS.surface0 : "transparent",
      rowShadow: st === "running" || on ? COLORS.shadowSm : "none",
      rowAnim: st === "running" && motion ? "ir-pulse 1.6s ease-in-out infinite" : "none",
      statusLabel: st,
      statusColor:
        st === "running" ? COLORS.info : st === "done" ? COLORS.success : st === "selected" ? ACCENT : COLORS.textTertiary,
      invokeUrl: link?.invoke_url ?? null,
      agentId: link?.agent_id ?? null,
      envVar: link?.env_var ?? null,
    };
  });
  const agentsActiveLabel = `${agents.filter((a) => a.statusLabel !== "idle").length}/7 active`;

  const traceLabel = runTraceId ?? plan.trace_id ?? "—";

  const cardBase: React.CSSProperties = {
    background: COLORS.surface0,
    borderRadius: "16px",
    boxShadow: COLORS.shadowMd,
    border: `1px solid ${COLORS.borderSubtle}`,
  };
  const sectionTitle: React.CSSProperties = { margin: 0, fontSize: "17px", fontWeight: 700, color: COLORS.textPrimary, letterSpacing: "-0.01em" };
  const metaCaption: React.CSSProperties = { fontFamily: MONO, fontSize: "12px", fontWeight: 500, color: COLORS.textTertiary };
  const cardW = fullscreenStage !== null ? 1100 : 660;
  const cardH = fullscreenStage !== null ? 700 : 384;
  const cardStyle: React.CSSProperties = {
    background: COLORS.surface0,
    border: `1px solid ${COLORS.borderSubtle}`,
    boxShadow: COLORS.shadowLg,
    borderRadius: "16px",
    overflow: "hidden",
    cursor: "pointer",
  };
  const cardInner: React.CSSProperties = { height: "100%", overflow: "auto", padding: "22px 24px", boxSizing: "border-box" };
  // Scale the DAG graphs so they fit inside the card instead of scrolling.
  const graphAvailW = cardW - 48;
  const planScale = Math.min(1, graphAvailW / layout.w, 248 / layout.h);
  const dispScale = Math.min(1, graphAvailW / layout.w, 292 / layout.hW);
  const Logo = (
    <div style={{ width: "40px", height: "40px", borderRadius: "12px", background: ACCENT, display: "flex", alignItems: "center", justifyContent: "center", flex: "none" }}>
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="6" cy="12" r="2.2" />
        <circle cx="18" cy="6" r="2.2" />
        <circle cx="18" cy="18" r="2.2" />
        <path d="M8 11 16 7" />
        <path d="M8 13 16 17" />
      </svg>
    </div>
  );

  const showRail = props.showRail ?? false;
  const sidebarWidth = showRail ? (sidebarCollapsed ? 52 : 280) : 0;

  return (
    <div style={{ position: "relative", minHeight: "100vh", color: COLORS.textPrimary, fontFamily: SANS, overflowX: "hidden" }}>
      <BackgroundLayer />
      {showRail ? (
        <AppSidebar
          accent={ACCENT}
          runs={runHistory}
          activeRunId={activeRunId}
          onSelectRun={loadHistoryRun}
          onNewRun={backToPrompt}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
        />
      ) : null}
      {fullscreenStage !== null ? (
        <button
          onClick={() => setFullscreenStage(null)}
          style={{
            position: "fixed",
            top: "20px",
            right: "24px",
            zIndex: 200,
            border: `1px solid ${hexA("#FFFFFF", 0.25)}`,
            background: hexA("#0F1222", 0.72),
            color: "#FFFFFF",
            borderRadius: "10px",
            padding: "8px 14px",
            cursor: "pointer",
            fontSize: "12px",
            fontWeight: 700,
            letterSpacing: "0.04em",
            textTransform: "uppercase",
            boxShadow: "0 8px 24px rgba(0,0,0,0.25)",
          }}
        >
          Exit full screen
        </button>
      ) : null}
      <div
        style={{
          position: "relative",
          zIndex: 1,
          marginLeft: sidebarWidth,
          transition: "margin-left 220ms ease-out",
        }}
      >
        <div style={{ maxWidth: "1180px", margin: "0 auto", padding: "28px 24px 120px" }}>
        {/* ============ HEADER ============ */}
        <header style={{ display: "flex", alignItems: "center", justifyContent: "flex-end", gap: "20px", flexWrap: "wrap", marginBottom: "24px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "8px", padding: "5px 12px", borderRadius: "999px", background: statusBg }}>
              <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: statusDot, animation: statusAnim }} />
              <span style={{ fontSize: "12px", fontWeight: 600, letterSpacing: "0.02em", color: statusFg }}>{statusLabel}</span>
            </div>
            <span style={{ fontFamily: MONO, fontSize: "12px", fontWeight: 500, color: COLORS.textTertiary }}>{traceLabel}</span>
            <button
              onClick={backToPrompt}
              disabled={s.running}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                cursor: s.running ? "default" : "pointer",
                fontFamily: SANS,
                fontSize: "13px",
                fontWeight: 600,
                padding: "7px 14px",
                borderRadius: "10px",
                border: `1px solid ${COLORS.border}`,
                background: COLORS.surface0,
                color: s.running ? COLORS.textTertiary : COLORS.textSecondary,
                transition: "all 150ms ease-out",
              }}
            >
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M19 12H5" />
                <path d="M12 19l-7-7 7-7" />
              </svg>
              New chat
            </button>
          </div>
        </header>

        <div style={{ ...cardBase, padding: "16px 18px", marginBottom: "16px", maxHeight: "320px", overflowY: "auto" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "12px", marginBottom: "12px", flexWrap: "wrap" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              {Logo}
              <span style={{ fontSize: "14px", fontWeight: 700, color: COLORS.textPrimary }}>Chat</span>
            </div>
            <div style={{ display: "inline-flex", flexWrap: "wrap", gap: "2px", background: "#F1F2F5", borderRadius: "8px", padding: "2px" }}>
              {presetChips.map((chip) => (
                <button key={chip.idx} onClick={chip.onClick} style={{ cursor: "pointer", fontFamily: SANS, fontSize: "11px", fontWeight: chip.active ? 600 : 500, padding: "5px 10px", borderRadius: "6px", border: "none", background: chip.active ? COLORS.surface0 : "transparent", color: chip.active ? COLORS.textPrimary : COLORS.textSecondary }}>
                  {chip.label}
                </button>
              ))}
            </div>
          </div>
          <ChatThread messages={chatMessages} accent={ACCENT} loading={loading && !pipelineChat} />
        </div>

        <div
          style={{
            position: "sticky",
            bottom: "16px",
            zIndex: 20,
            ...cardBase,
            padding: "14px 16px",
            marginTop: "8px",
          }}
        >
          {clarificationQuestion ? (
            <div style={{ marginBottom: "10px", padding: "10px 12px", borderRadius: "10px", background: hexA(COLORS.warning, 0.08), border: `1px solid ${hexA(COLORS.warning, 0.25)}`, fontSize: "13px", color: COLORS.textSecondary }}>
              <strong style={{ color: COLORS.warning }}>Clarify:</strong> {clarificationQuestion}
            </div>
          ) : null}
          <div style={{ display: "flex", gap: "10px", alignItems: "flex-end" }}>
            <textarea
              value={clarificationQuestion ? clarificationAnswer : composerInput}
              onChange={(e) => (clarificationQuestion ? setClarificationAnswer(e.target.value) : setComposerInput(e.target.value))}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (!loading) void startRun();
                }
              }}
              placeholder={clarificationQuestion ? "Your clarification…" : "Message — follow-ups keep context"}
              disabled={loading}
              style={{ flex: 1, minHeight: "52px", maxHeight: "140px", resize: "vertical", border: `1px solid ${COLORS.border}`, borderRadius: "12px", padding: "11px 12px", background: COLORS.surface0, color: COLORS.textPrimary, fontFamily: SANS, fontSize: "14px", lineHeight: 1.5, outline: "none" }}
            />
            <button
              onClick={() => void startRun()}
              disabled={loading}
              style={{ cursor: loading ? "default" : "pointer", fontFamily: SANS, fontSize: "14px", fontWeight: 700, padding: "12px 18px", borderRadius: "12px", border: "none", background: loading ? COLORS.border : ACCENT, color: loading ? COLORS.textTertiary : COLORS.onAccent, flex: "none" }}
            >
              Send
            </button>
          </div>
          <div style={{ marginTop: "8px", display: "flex", alignItems: "center", gap: "12px", fontSize: "12px", color: COLORS.textTertiary }}>
            <label style={{ cursor: "pointer", display: "inline-flex", alignItems: "center", gap: "6px" }}>
              <input type="file" accept=".pdf,application/pdf" style={{ display: "none" }} onChange={onPdfSelected} />
              Attach PDF
            </label>
            {uploadedPdf ? <span>{uploadedPdf.name}</span> : null}
            <span style={{ marginLeft: "auto" }}>Enter send · Shift+Enter newline</span>
          </div>
        </div>

        {apiError && !pipelineChat?.error && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "8px",
              padding: "10px 14px",
              borderRadius: "12px",
              marginBottom: "14px",
              background: hexA(COLORS.warning, 0.1),
              border: `1px solid ${hexA(COLORS.warning, 0.3)}`,
              color: "#9A6700",
              fontSize: "13px",
              fontWeight: 500,
            }}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 9v4" />
              <path d="M12 17h.01" />
              <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" />
            </svg>
            {apiError}
          </div>
        )}

        {/* ============ STEPPER · connected progress rail ============ */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "4px",
            padding: "11px 20px",
            borderRadius: "18px",
            background: "rgba(255,255,255,0.72)",
            backdropFilter: "blur(14px)",
            WebkitBackdropFilter: "blur(14px)",
            border: `1px solid ${COLORS.borderSubtle}`,
            boxShadow: COLORS.shadowMd,
            overflowX: "auto",
            marginBottom: "8px",
          }}
        >
          {steps.map((st, i) => (
            <React.Fragment key={st.idx}>
              {i > 0 && (
                <div
                  style={{
                    flex: "1 1 28px",
                    minWidth: "20px",
                    height: "2px",
                    borderRadius: "2px",
                    background: st.reached ? hexA(ACCENT, 0.55) : COLORS.border,
                    transition: "background 220ms ease-out",
                  }}
                />
              )}
              <button
                onClick={st.onClick}
                disabled={st.cursor !== "pointer"}
                style={{
                  flex: "none",
                  cursor: st.cursor,
                  display: "flex",
                  alignItems: "center",
                  gap: "9px",
                  padding: "5px 8px",
                  border: "none",
                  background: "transparent",
                  textAlign: "left",
                }}
              >
                <span
                  style={{
                    flex: "none",
                    width: "26px",
                    height: "26px",
                    borderRadius: "50%",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontFamily: MONO,
                    fontSize: "12px",
                    fontWeight: 700,
                    background: st.done ? ACCENT : st.active ? COLORS.surface0 : COLORS.surface2,
                    border: st.done || st.active ? `1.5px solid ${ACCENT}` : `1px solid ${COLORS.border}`,
                    color: st.done ? COLORS.onAccent : st.reached ? ACCENT : COLORS.textTertiary,
                    boxShadow: st.active ? `0 0 0 4px ${hexA(ACCENT, 0.13)}` : "none",
                    transition: "all 200ms ease-out",
                  }}
                >
                  {st.done ? (
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M5 12l5 5L20 6" />
                    </svg>
                  ) : (
                    st.num
                  )}
                </span>
                <span
                  style={{
                    fontSize: "13.5px",
                    fontWeight: st.active ? 700 : 600,
                    letterSpacing: "-0.01em",
                    color: st.active ? COLORS.textPrimary : st.reached ? COLORS.textSecondary : COLORS.textTertiary,
                    whiteSpace: "nowrap",
                    transition: "color 200ms ease-out",
                  }}
                >
                  {st.label}
                </span>
              </button>
            </React.Fragment>
          ))}
        </div>

        {/* ============ PIPELINE CHAT + CARD VIEWER ============ */}
        {pipelineChat ? (
          <div style={{ height: "clamp(340px, 42vh, 500px)", marginBottom: "16px" }}>
            <PipelineChatFeed
              chat={pipelineChat}
              accent={ACCENT}
              reducedMotion={props.reducedMotion}
              onToggleStage={(stageId: ChatStage["id"]) =>
                setPipelineChat((prev) => (prev ? toggleStageOpen(prev, stageId) : prev))
              }
            />
          </div>
        ) : null}

        {apiError && pipelineChat?.error && !loading ? (
          <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", marginBottom: "14px" }}>
            <button
              onClick={() => void startRun()}
              style={{
                cursor: "pointer",
                fontFamily: SANS,
                fontSize: "13px",
                fontWeight: 700,
                padding: "10px 16px",
                borderRadius: "10px",
                border: "none",
                background: ACCENT,
                color: COLORS.onAccent,
              }}
            >
              Retry pipeline
            </button>
            <button
              onClick={backToPrompt}
              style={{
                cursor: "pointer",
                fontFamily: SANS,
                fontSize: "13px",
                fontWeight: 600,
                padding: "10px 16px",
                borderRadius: "10px",
                border: `1px solid ${COLORS.border}`,
                background: COLORS.surface0,
                color: COLORS.textSecondary,
              }}
            >
              Edit prompt
            </button>
          </div>
        ) : null}

        {showPipelineCards ? (
        <div
          style={
            fullscreenStage !== null
              ? {
                  position: "fixed",
                  inset: 0,
                  zIndex: 50,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  background: "rgba(10,14,22,0.72)",
                  backdropFilter: "blur(8px)",
                  WebkitBackdropFilter: "blur(8px)",
                  marginTop: 0,
                }
              : { position: "relative", height: "clamp(480px, 64vh, 600px)", marginTop: "12px" }
          }
        >
          <CardSwap
            width={cardW}
            height={cardH}
            cardDistance={fullscreenStage !== null ? 0 : 46}
            verticalDistance={fullscreenStage !== null ? 0 : 36}
            skewAmount={fullscreenStage !== null ? 0 : 4}
            className={fullscreenStage !== null ? "fullscreen" : ""}
            easing="power"
            delay={100000}
            pauseOnHover={false}
            active={fullscreenStage ?? s.stage}
            onCardClick={(i: number) => {
              if (fullscreenStage !== null) {
                setFullscreenStage(null);
                return;
              }
              if (!s.running && s.done && i === s.stage) {
                setFullscreenStage(i);
                return;
              }
              gotoStage(i);
            }}
          >
            <Card style={cardStyle}>
              <div style={cardInner}>
              {/* ---- STAGE 0: CLASSIFY ---- */}
              <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
                <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "12px", flexWrap: "wrap" }}>
                  <h2 style={sectionTitle}>Classification</h2>
                  <span style={{ fontSize: "12px", fontWeight: 500, color: COLORS.textTertiary }}>{classifyMeta}</span>
                </div>
                <div style={{ background: COLORS.surface2, border: `1px solid ${COLORS.borderSubtle}`, borderRadius: "12px", padding: "10px 12px" }}>
                  <div style={{ fontSize: "11px", fontWeight: 700, letterSpacing: "0.05em", textTransform: "uppercase", color: COLORS.textTertiary, marginBottom: "6px" }}>
                    Classifier logger
                  </div>
                  <pre style={{ margin: 0, fontFamily: MONO, fontSize: "11px", lineHeight: 1.45, color: COLORS.textSecondary, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
                    {classifyLog ? JSON.stringify(classifyLog, null, 2) : "No classifier log captured yet."}
                  </pre>
                </div>

                <div
                  style={{
                    display: s.refined ? "block" : "none",
                    background: COLORS.surface2,
                    border: `1px solid ${COLORS.borderSubtle}`,
                    borderRadius: "12px",
                    padding: "14px 16px",
                  }}
                >
                  <div style={{ fontSize: "11px", fontWeight: 600, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.textTertiary, marginBottom: "6px" }}>Refined</div>
                  <p style={{ margin: 0, fontSize: "14px", lineHeight: 1.5, color: COLORS.textSecondary }}>{C.refined_prompt}</p>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
                  {intentCards.map((it, i) => (
                    <div
                      key={i}
                      style={{
                        opacity: it.op,
                        transform: `translateY(${it.ty})`,
                        transition: "opacity 180ms ease-out, transform 180ms ease-out",
                        background: COLORS.surface0,
                        border: `1px solid ${COLORS.borderSubtle}`,
                        boxShadow: COLORS.shadowSm,
                        borderRadius: "12px",
                        padding: "16px",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "14px", flexWrap: "wrap" }}>
                        <p style={{ margin: 0, flex: "1 1 240px", fontSize: "14px", lineHeight: 1.5, color: COLORS.textPrimary }}>{it.text}</p>
                        <div style={{ display: "flex", alignItems: "center", gap: "10px", flex: "none" }}>
                          {it.ambiguous && (
                            <span
                              style={{
                                fontSize: "11px",
                                fontWeight: 600,
                                letterSpacing: "0.04em",
                                textTransform: "uppercase",
                                color: COLORS.warning,
                                background: hexA(COLORS.warning, 0.12),
                                borderRadius: "8px",
                                padding: "3px 8px",
                              }}
                            >
                              ambiguous
                            </span>
                          )}
                          <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: it.hue, flex: "none" }} />
                          <span style={{ fontSize: "14px", fontWeight: 600, color: COLORS.textPrimary }}>{it.agentName}</span>
                        </div>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: "12px", marginTop: "14px" }}>
                        <div style={{ flex: 1, height: "6px", borderRadius: "999px", background: COLORS.surface2, overflow: "hidden" }}>
                          <div style={{ height: "100%", width: it.confW, borderRadius: "999px", background: it.barColor, transition: "width .7s cubic-bezier(.2,.8,.2,1)" }} />
                        </div>
                        <span style={{ fontSize: "14px", fontWeight: 700, color: COLORS.textPrimary, minWidth: "44px", textAlign: "right" }}>{it.confPct}</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: "16px", marginTop: "12px", flexWrap: "wrap", fontSize: "12px", color: COLORS.textTertiary }}>
                        <span>alt&nbsp;&nbsp;{it.altText}</span>
                        {it.matched && <span>matched&nbsp;&nbsp;&ldquo;{it.matched}&rdquo;</span>}
                      </div>
                    </div>
                  ))}
                </div>

                <div
                  style={{
                    display: s.clarified && C.needs_clarification ? "flex" : "none",
                    gap: "13px",
                    alignItems: "flex-start",
                    background: hexA(COLORS.warning, 0.08),
                    border: `1px solid ${hexA(COLORS.warning, 0.3)}`,
                    borderRadius: "12px",
                    padding: "16px 18px",
                    animation: "ir-fade .3s ease-out",
                  }}
                >
                  <span
                    style={{
                      flex: "none",
                      width: "22px",
                      height: "22px",
                      borderRadius: "50%",
                      background: hexA(COLORS.warning, 0.15),
                      color: COLORS.warning,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontSize: "13px",
                      fontWeight: 700,
                    }}
                  >
                    ?
                  </span>
                  <div>
                    <div style={{ fontSize: "14px", fontWeight: 600, color: COLORS.warning, marginBottom: "4px" }}>Clarification needed — routing paused</div>
                    <p style={{ margin: 0, fontSize: "14px", lineHeight: 1.5, color: COLORS.textSecondary }}>{C.clarification_question || ""}</p>
                  </div>
                </div>
              </div>

              </div>
              </Card>
              <Card style={cardStyle}>
                <div style={cardInner}>
              {/* ---- STAGE 1: PLAN ---- */}
              <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
                <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "12px", flexWrap: "wrap" }}>
                  <h2 style={sectionTitle}>Task Plan</h2>
                  <span style={metaCaption}>{planMeta}</span>
                </div>
                <div style={{ background: COLORS.surface2, border: `1px solid ${COLORS.borderSubtle}`, borderRadius: "12px", padding: "10px 12px" }}>
                  <div style={{ fontSize: "11px", fontWeight: 700, letterSpacing: "0.05em", textTransform: "uppercase", color: COLORS.textTertiary, marginBottom: "6px" }}>
                    Planner logger
                  </div>
                  <pre style={{ margin: 0, fontFamily: MONO, fontSize: "11px", lineHeight: 1.45, color: COLORS.textSecondary, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
                    {planLog ? JSON.stringify(planLog, null, 2) : "No planner log captured yet."}
                  </pre>
                </div>
                <div style={{ width: `${layout.w * planScale}px`, height: `${layout.h * planScale}px`, margin: "0 auto" }}>
                  <div style={{ position: "relative", width: `${layout.w}px`, height: `${layout.h}px`, transform: `scale(${planScale})`, transformOrigin: "top left" }}>
                    <svg width={layout.w} height={layout.h} style={{ position: "absolute", inset: 0, overflow: "visible", pointerEvents: "none" }}>
                      {planEdges.map((e) => (
                        <path
                          key={e.gid}
                          d={e.d}
                          fill="none"
                          stroke="#D5D9E1"
                          strokeWidth={e.width}
                          strokeLinecap="round"
                          strokeDasharray="640"
                          style={{ strokeDashoffset: e.offset, transition: "stroke-dashoffset .6s ease-out" }}
                        />
                      ))}
                      {planEdges
                        .filter((e) => e.show)
                        .map((e) => (
                          <circle key={e.gid + "d"} cx={e.ex} cy={e.ey} r={2.5} fill="#B7BCC7" />
                        ))}
                    </svg>
                    {dagNodes.map((n, i) => (
                      <div
                        key={i}
                        style={{
                          position: "absolute",
                          left: `${n.left}px`,
                          top: `${n.top}px`,
                          width: `${n.w}px`,
                          height: `${n.h}px`,
                          opacity: n.planOp,
                          transform: `translateY(${n.planTy})`,
                          transition: "opacity 180ms ease-out, transform 180ms ease-out",
                          background: COLORS.surface0,
                          border: `1px solid ${COLORS.nodeBorder}`,
                          borderRadius: "16px",
                          boxShadow: COLORS.nodeShadow,
                          padding: "16px",
                          display: "flex",
                          flexDirection: "column",
                          gap: "10px",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
                          <span style={{ fontFamily: MONO, fontSize: "11px", fontWeight: 600, color: COLORS.textTertiary, background: COLORS.surface2, borderRadius: "8px", padding: "2px 8px" }}>{n.idStr}</span>
                          <div style={{ display: "flex", alignItems: "center", gap: "5px" }}>
                            <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: n.compHue }} />
                            <span style={{ fontSize: "10px", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: n.compHue }}>{n.complexity}</span>
                          </div>
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                          <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: n.hue, flex: "none" }} />
                          <span style={{ fontSize: "14px", fontWeight: 700, color: COLORS.textPrimary }}>{n.agentName}</span>
                        {n.invokeUrl ? (
                          <a
                            href={n.invokeUrl}
                            target="_blank"
                            rel="noreferrer"
                            style={{ fontSize: "11px", color: ACCENT, textDecoration: "none", fontWeight: 600 }}
                            title={n.agentId ?? undefined}
                          >
                            linked
                          </a>
                        ) : (
                          <span style={{ fontSize: "11px", color: COLORS.textTertiary }}>no link</span>
                        )}
                        </div>
                        <p
                          style={{
                            margin: 0,
                            fontSize: "13px",
                            lineHeight: 1.45,
                            color: COLORS.textSecondary,
                            display: "-webkit-box",
                            WebkitLineClamp: 2,
                            WebkitBoxOrient: "vertical",
                            overflow: "hidden",
                          }}
                        >
                          {n.segs.map((seg, si) =>
                            seg.ref ? (
                              <span key={si} style={{ fontFamily: MONO, fontSize: "12px", background: COLORS.accentTint, color: COLORS.accent, borderRadius: "6px", padding: "1px 5px" }}>
                                {seg.t}
                              </span>
                            ) : (
                              <span key={si}>{seg.t}</span>
                            )
                          )}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: "18px", flexWrap: "wrap", fontSize: "12px", color: COLORS.textTertiary }}>
                  <span style={{ fontWeight: 600, letterSpacing: "0.04em", textTransform: "uppercase", fontSize: "11px" }}>Complexity</span>
                  <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                    <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: PRIORITY.low }} />
                    low
                  </span>
                  <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                    <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: PRIORITY.medium }} />
                    medium
                  </span>
                  <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                    <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: PRIORITY.high }} />
                    high
                  </span>
                </div>
              </div>

              </div>
              </Card>
              <Card style={cardStyle}>
                <div style={cardInner}>
              {/* ---- STAGE 2: DISPATCH ---- */}
              <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
                <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "12px", flexWrap: "wrap" }}>
                  <h2 style={sectionTitle}>Dispatch</h2>
                  <span style={metaCaption}>{dispatchMeta}</span>
                </div>
                <div style={{ width: `${layout.w * dispScale}px`, height: `${layout.hW * dispScale}px`, margin: "0 auto" }}>
                  <div style={{ position: "relative", width: `${layout.w}px`, height: `${layout.hW}px`, transform: `scale(${dispScale})`, transformOrigin: "top left" }}>
                    {wavesMeta.map((wv, i) => (
                      <div
                        key={i}
                        style={{
                          position: "absolute",
                          top: 0,
                          left: `${wv.x}px`,
                          width: `${wv.w}px`,
                          height: "100%",
                          borderRadius: "14px",
                          background: wv.bg,
                          border: `1px solid ${wv.bd}`,
                          transition: "all 180ms ease-out",
                        }}
                      >
                        <div style={{ position: "absolute", top: "8px", left: 0, right: 0, textAlign: "center", fontSize: "11px", fontWeight: 600, letterSpacing: "0.04em", color: wv.labelColor, transition: "color 180ms ease-out" }}>
                          {wv.label}
                        </div>
                      </div>
                    ))}
                    <svg width={layout.w} height={layout.hW} style={{ position: "absolute", inset: 0, overflow: "visible", pointerEvents: "none" }}>
                      {dispEdges.map((e) => (
                        <path key={e.gid} d={e.d} fill="none" stroke={e.active ? ACCENT : "#E2E5EA"} strokeWidth={e.width} strokeLinecap="round" style={{ transition: "stroke 180ms ease-out" }} />
                      ))}
                      {dispEdges
                        .filter((e) => e.active)
                        .map((e) => (
                          <path
                            key={e.gid + "f"}
                            d={e.d}
                            fill="none"
                            stroke={ACCENT}
                            strokeWidth={e.width}
                            strokeLinecap="round"
                            strokeDasharray="4 18"
                            style={{ opacity: 0.85, animation: motion ? "ir-flow 1.1s linear infinite" : "none" }}
                          />
                        ))}
                      {dispEdges
                        .filter((e) => e.active)
                        .map((e) => (
                          <circle key={e.gid + "d"} cx={e.ex} cy={e.ey} r={3} fill={ACCENT} />
                        ))}
                    </svg>
                    {dagNodes.map((n, i) => {
                      const active = n.st === "running";
                      const done = n.st === "done";
                      const idle = n.st === "pending";
                      return (
                        <div
                          key={i}
                          style={{
                            position: "absolute",
                            left: `${n.left}px`,
                            top: `${n.topWave}px`,
                            width: `${n.w}px`,
                            height: `${n.hWave}px`,
                            background: active ? hexA(ACCENT, 0.05) : COLORS.surface0,
                            border: active ? `1.5px solid ${ACCENT}` : `1px solid ${COLORS.nodeBorder}`,
                            borderRadius: "16px",
                            boxShadow: active ? "none" : COLORS.nodeShadow,
                            animation: active && motion ? "ir-pulse 1.6s ease-in-out infinite" : "none",
                            padding: "14px 16px",
                            display: "flex",
                            flexDirection: "column",
                            gap: "9px",
                            transition: "border-color 180ms ease-out, background 180ms ease-out",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
                            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                              <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: n.hue, opacity: idle ? 0.4 : 1, flex: "none" }} />
                              <span style={{ fontSize: "14px", fontWeight: 700, color: idle ? COLORS.textSecondary : COLORS.textPrimary }}>{n.agentName}</span>
                              {n.invokeUrl ? (
                                <a href={n.invokeUrl} target="_blank" rel="noreferrer" style={{ fontSize: "11px", color: ACCENT, textDecoration: "none", fontWeight: 600 }}>
                                  linked
                                </a>
                              ) : (
                                <span style={{ fontSize: "11px", color: COLORS.textTertiary }}>no link</span>
                              )}
                            </div>
                            <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                              {done && (
                                <span style={{ display: "flex", alignItems: "center", justifyContent: "center", width: "16px", height: "16px", borderRadius: "50%", background: hexA(COLORS.success, 0.14), color: COLORS.success, fontSize: "10px" }}>✓</span>
                              )}
                              <span style={{ fontFamily: MONO, fontSize: "11px", fontWeight: 600, color: COLORS.textTertiary }}>{n.idStr}</span>
                            </div>
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: "8px", minHeight: "18px" }}>
                            <span style={{ flex: "none", width: "14px", height: "14px", display: "flex", alignItems: "center", justifyContent: "center" }}>
                              {done && <span style={{ color: COLORS.success, fontSize: "12px", lineHeight: 1 }}>✓</span>}
                              {active && <span style={{ width: "11px", height: "11px", borderRadius: "50%", border: `2px solid ${hexA(ACCENT, 0.25)}`, borderTopColor: ACCENT, animation: motion ? "ir-spin .7s linear infinite" : "none" }} />}
                              {idle && <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: COLORS.neutralIdle }} />}
                            </span>
                            <span style={{ fontFamily: done ? MONO : SANS, fontSize: "12px", color: n.statusTextColor, lineHeight: 1.35, display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical", overflow: "hidden" }}>{n.statusText}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              </div>
              </Card>
              <Card style={cardStyle}>
                <div style={cardInner}>
              {/* ---- STAGE 3: MERGE ---- */}
              <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "12px", flexWrap: "wrap" }}>
                  <h2 style={sectionTitle}>Merge</h2>
                  <span style={{ fontSize: "12px", fontWeight: 500, color: COLORS.textTertiary }}>{mergeMeta}</span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                  <span style={{ fontSize: "11px", fontWeight: 600, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.textTertiary }}>Contributions</span>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "10px" }}>
                    {mergeInputs.map((m, i) => (
                      <div
                        key={i}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "10px",
                          background: COLORS.surface0,
                          border: `1px solid ${COLORS.borderSubtle}`,
                          boxShadow: COLORS.shadowSm,
                          borderRadius: "12px",
                          padding: "10px 14px",
                          opacity: m.op,
                          transform: `translateY(${m.ty})`,
                          transition: "all 180ms ease-out",
                        }}
                      >
                        <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: m.hue, flex: "none" }} />
                        <span style={{ fontFamily: MONO, fontSize: "11px", fontWeight: 600, color: COLORS.textTertiary }}>{m.idStr}</span>
                        <span style={{ fontSize: "13px", fontWeight: 600, color: COLORS.textPrimary }}>{m.agentName}</span>
                        <span style={{ fontFamily: MONO, fontSize: "12px", color: COLORS.textSecondary }}>{m.result}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div
                  style={{
                    position: "relative",
                    background: COLORS.surface0,
                    border: `1px solid ${COLORS.borderSubtle}`,
                    boxShadow: COLORS.shadowMd,
                    borderRadius: "16px",
                    padding: "20px 22px 20px 26px",
                    overflow: "hidden",
                    opacity: s.showFinal ? 1 : 0,
                    transform: `translateY(${s.showFinal ? "0px" : "12px"})`,
                    transition: "all .4s ease-out",
                  }}
                >
                  <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: "3px", background: ACCENT }} />
                  <div style={{ display: "flex", alignItems: "center", gap: "9px", marginBottom: "12px" }}>
                    <span style={{ display: "flex", alignItems: "center", justifyContent: "center", width: "18px", height: "18px", borderRadius: "6px", background: COLORS.accentTint, color: COLORS.accent }}>
                      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M5 12l5 5L20 6" />
                      </svg>
                    </span>
                    <span style={{ fontSize: "11px", fontWeight: 600, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.textTertiary }}>Final answer</span>
                  </div>
                  <p style={{ margin: 0, fontSize: "15px", lineHeight: 1.65, color: COLORS.textPrimary }}>{P.finalAnswer || ""}</p>
                </div>
              </div>
              </div>
            </Card>
          </CardSwap>
        </div>
        ) : null}

        {/* ============ AGENT ROSTER ============ */}
        <div style={{ ...cardBase, padding: "16px 18px", marginTop: "30px" }}>
          <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", marginBottom: "14px" }}>
            <span style={sectionTitle}>Specialist agents</span>
            <span style={{ fontSize: "12px", fontWeight: 500, color: COLORS.textTertiary }}>{agentsActiveLabel}</span>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "10px" }}>
            {agents.map((a, i) => (
              <div
                key={i}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                  padding: "10px 14px",
                  borderRadius: "12px",
                  flex: "1 1 200px",
                  minWidth: "180px",
                  background: a.rowBg,
                  boxShadow: a.rowShadow,
                  animation: a.rowAnim,
                  transition: "all 150ms ease-out",
                }}
              >
                <span style={{ flex: "none", width: "8px", height: "8px", borderRadius: "50%", background: a.dotColor, opacity: a.dotOpacity }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: "14px", fontWeight: 600, color: a.nameColor }}>{a.agent}</div>
                  <div style={{ fontSize: "12px", color: COLORS.textTertiary, marginTop: "1px" }}>{a.label}</div>
                  <div style={{ fontSize: "11px", color: COLORS.textTertiary, marginTop: "3px" }}>
                    {a.invokeUrl ? (
                      <a href={a.invokeUrl} target="_blank" rel="noreferrer" style={{ color: ACCENT, textDecoration: "none" }}>
                        linked · {a.agentId}
                      </a>
                    ) : (
                      `none${a.envVar ? ` (${a.envVar})` : ""}`
                    )}
                  </div>
                </div>
                <span style={{ flex: "none", fontSize: "11px", fontWeight: 600, letterSpacing: "0.06em", textTransform: "uppercase", color: a.statusColor }}>{a.statusLabel}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
    </div>
  );
}

export type StepStatus = "pending" | "running" | "done" | "error";

export interface ChatSubStep {
  id: string;
  label: string;
  method: string;
  status: StepStatus;
  detail?: string;
  durationMs?: number;
}

export interface ChatStage {
  id: "classify" | "plan" | "dispatch" | "merge";
  title: string;
  status: StepStatus;
  open: boolean;
  substeps: ChatSubStep[];
  summary?: string;
}

export interface PipelineChatState {
  prompt: string;
  traceId: string;
  stages: ChatStage[];
  finalAnswer?: string | null;
  error?: { title: string; trace: string; detail?: string };
}

const STAGE_META: Array<{ id: ChatStage["id"]; title: string }> = [
  { id: "classify", title: "Classify" },
  { id: "plan", title: "Plan" },
  { id: "dispatch", title: "Dispatch" },
  { id: "merge", title: "Merge" },
];

export function createInitialPipelineChat(prompt: string, traceId: string): PipelineChatState {
  return {
    prompt,
    traceId,
    stages: STAGE_META.map((stage, index) => ({
      ...stage,
      status: index === 0 ? "running" : "pending",
      open: index === 0,
      substeps: [],
      summary: undefined,
    })),
  };
}

export function toggleStageOpen(state: PipelineChatState, stageId: ChatStage["id"]): PipelineChatState {
  return {
    ...state,
    stages: state.stages.map((stage) =>
      stage.id === stageId ? { ...stage, open: !stage.open } : stage,
    ),
  };
}

export function patchStage(
  state: PipelineChatState,
  stageId: ChatStage["id"],
  patch: Partial<ChatStage>,
): PipelineChatState {
  return {
    ...state,
    stages: state.stages.map((stage) => (stage.id === stageId ? { ...stage, ...patch } : stage)),
  };
}

export function patchSubstep(
  state: PipelineChatState,
  stageId: ChatStage["id"],
  substepId: string,
  patch: Partial<ChatSubStep>,
): PipelineChatState {
  return {
    ...state,
    stages: state.stages.map((stage) => {
      if (stage.id !== stageId) return stage;
      const exists = stage.substeps.some((s) => s.id === substepId);
      const substeps = exists
        ? stage.substeps.map((s) => (s.id === substepId ? { ...s, ...patch } : s))
        : [...stage.substeps, { id: substepId, label: substepId, method: "POST", status: "pending" as const, ...patch }];
      return { ...stage, substeps };
    }),
  };
}

export function addDispatchSubsteps(state: PipelineChatState, waves: string[][]): PipelineChatState {
  const substeps: ChatSubStep[] = waves.map((wave, waveIndex) => ({
    id: `wave-${waveIndex}-${wave.join("-")}`,
    label: `Wave ${waveIndex + 1} · ${wave.join(", ")}`,
    method: "POST /api/dispatch-wave",
    status: "pending" as const,
  }));
  return patchStage(state, "dispatch", { substeps });
}

export function setPipelineError(
  state: PipelineChatState,
  title: string,
  trace: string,
  detail?: string,
): PipelineChatState {
  const runningStage = state.stages.find((s) => s.status === "running");
  const next = runningStage
    ? patchStage(state, runningStage.id, { status: "error", open: true })
    : state;
  return { ...next, error: { title, trace, detail } };
}

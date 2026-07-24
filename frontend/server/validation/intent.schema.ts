import "server-only";

import { z } from "zod";

// Mirrors python-backend/src/techathon/schemas.py — keep in sync.
// Domain enum is intentionally a string union so unknown future domains added
// on the Python side don't blow up the BFF; we surface them as opaque strings.

export const DomainSchema = z.string();

export const DomainScoreSchema = z.object({
  domain: DomainSchema,
  score: z.number().min(0).max(1),
});

export const IntentSchema = z.object({
  text: z.string(),
  domain: DomainSchema,
  confidence: z.number().min(0).max(1),
  alternatives: z.array(DomainScoreSchema).default([]),
  is_ambiguous: z.boolean().default(false),
  matched_example: z.string().nullable().optional().default(null),
});

export const ClassificationResultSchema = z.object({
  original_prompt: z.string(),
  refined_prompt: z.string(),
  intents: z.array(IntentSchema).default([]),
  needs_clarification: z.boolean().default(false),
  clarification_question: z.string().nullable().optional().default(null),
  clarification_reason: z.string().nullable().optional().default(null),
  used_fallback: z.boolean().optional(),
  used_llm_pipeline: z.boolean().optional(),
});

export const ComplexitySchema = z.enum(["low", "medium", "high"]);

export const PlanNodeSchema = z.object({
  id: z.string(),
  agent: z.string(),
  task: z.string(),
  deps: z.array(z.string()).default([]),
  complexity: ComplexitySchema,
});

export const PlanSchema = z.object({
  nodes: z.array(PlanNodeSchema).default([]),
  is_trivial: z.boolean().default(false),
  trace_id: z.string().nullable().optional().default(null),
});

export const PipelineResponseSchema = z.object({
  classification: ClassificationResultSchema,
  plan: PlanSchema.nullable(),
  waves: z.array(z.array(z.string())).default([]),
});

export const ClassifyRequestSchema = z.object({
  prompt: z.string().min(1, "prompt is required").max(8_000, "prompt too long"),
});

// Field names match python-backend/server.py: { classification, answer }.
export const RefineRequestSchema = z.object({
  classification: ClassificationResultSchema,
  answer: z.string().min(1, "answer is required").max(4_000),
});

export const PipelineRequestSchema = ClassifyRequestSchema;

// ---- Dispatcher / Merger / Execute ----------------------------------------
// Mirror DispatchResult, MergeResult (schemas.py) and the /api/execute payload.

export const DispatchResultSchema = z.object({
  task_outputs: z.record(z.string()),
  trace_id: z.string().nullable().optional().default(null),
});

export const MergeResultSchema = z.object({
  final_answer: z.string(),
  is_trivial: z.boolean().default(false),
  is_fallback: z.boolean().default(false),
  trace_id: z.string().nullable().optional().default(null),
});

export const RoutingLogSchema = z.object({
  ts: z.string().optional(),
  trace_id: z.string().optional(),
  event: z.string(),
}).passthrough();

export const AgentLinkSchema = z.object({
  env_var: z.string(),
  agent_id: z.string().nullable(),
  invoke_url: z.string().nullable(),
  curl: z.string().nullable(),
});

export const ExecuteResponseSchema = z.object({
  classification: ClassificationResultSchema,
  plan: PlanSchema.nullable(),
  waves: z.array(z.array(z.string())).default([]),
  task_outputs: z.record(z.string()).nullable(),
  final_answer: z.string().nullable(),
  debug: z.object({
    routing_logs: z.array(RoutingLogSchema).default([]),
    agent_links: z.record(AgentLinkSchema).default({}),
  }).optional(),
});

// Request bodies for the new BFF routes.
export const DispatchRequestSchema = z.object({
  plan: PlanSchema,
});

export const DispatchWaveRequestSchema = z.object({
  plan: PlanSchema,
  wave_index: z.number().int().min(0),
  task_outputs: z.record(z.string()).default({}),
});

export const DispatchWaveResponseSchema = z.object({
  task_outputs: z.record(z.string()),
  wave_index: z.number().int(),
  done: z.boolean(),
  trace_id: z.string().nullable().optional().default(null),
});

export const PlanRequestSchema = z.object({
  classification: ClassificationResultSchema,
});

export const PlanOnlyResponseSchema = z.object({
  plan: PlanSchema,
  waves: z.array(z.array(z.string())).default([]),
});

export const MergeRequestSchema = z.object({
  task_outputs: z.record(z.string()),
  prompt: z.string().min(1, "prompt is required").max(8_000, "prompt too long"),
  trace_id: z.string().nullable().optional(),
});

export const ExecuteRequestSchema = z.object({
  prompt: z.string().min(1, "prompt is required").max(8_000, "prompt too long"),
  classification: ClassificationResultSchema.optional(),
  clarification_answer: z.string().min(1).max(4_000).optional(),
}).superRefine((val, ctx) => {
  const hasClassification = !!val.classification;
  const hasAnswer = !!val.clarification_answer?.trim();
  if (hasClassification !== hasAnswer) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message: "classification and clarification_answer must be provided together",
      path: ["clarification_answer"],
    });
  }
});

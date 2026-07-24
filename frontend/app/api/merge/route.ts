import { NextResponse } from "next/server";

import { pythonClient } from "@/server/python/client";
import { PYTHON_ENDPOINTS } from "@/server/python/endpoints";
import { toClientError } from "@/server/python/errors";
import {
  MergeRequestSchema,
  MergeResultSchema,
} from "@/server/validation/intent.schema";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 600;

export async function POST(req: Request) {
  let parsed;
  try {
    parsed = MergeRequestSchema.parse(await req.json());
  } catch (e) {
    return NextResponse.json(
      { error: "Invalid request body", code: "BAD_REQUEST", detail: (e as Error).message },
      { status: 400 },
    );
  }

  try {
    const raw = await pythonClient.post(PYTHON_ENDPOINTS.merge, {
      task_outputs: parsed.task_outputs,
      prompt: parsed.prompt,
      trace_id: parsed.trace_id ?? null,
    });
    const data = MergeResultSchema.parse(raw);
    return NextResponse.json(data, { status: 200 });
  } catch (e) {
    const { status, body } = toClientError(e);
    return NextResponse.json(body, { status });
  }
}

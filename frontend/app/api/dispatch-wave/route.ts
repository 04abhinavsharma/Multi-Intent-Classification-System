import { NextResponse } from "next/server";

import { pythonClient } from "@/server/python/client";
import { PYTHON_ENDPOINTS } from "@/server/python/endpoints";
import { toClientError } from "@/server/python/errors";
import {
  DispatchWaveRequestSchema,
  DispatchWaveResponseSchema,
} from "@/server/validation/intent.schema";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 600;

export async function POST(req: Request) {
  let parsed;
  try {
    parsed = DispatchWaveRequestSchema.parse(await req.json());
  } catch (e) {
    return NextResponse.json(
      { error: "Invalid request body", code: "BAD_REQUEST", detail: (e as Error).message },
      { status: 400 },
    );
  }

  try {
    const raw = await pythonClient.post(PYTHON_ENDPOINTS.dispatchWave, {
      plan: parsed.plan,
      wave_index: parsed.wave_index,
      task_outputs: parsed.task_outputs,
    });
    const data = DispatchWaveResponseSchema.parse(raw);
    return NextResponse.json(data, { status: 200 });
  } catch (e) {
    const { status, body } = toClientError(e);
    return NextResponse.json(body, { status });
  }
}

import { NextResponse } from "next/server";

import { pythonClient } from "@/server/python/client";
import { PYTHON_ENDPOINTS } from "@/server/python/endpoints";
import { toClientError } from "@/server/python/errors";
import {
  ClassificationResultSchema,
  RefineRequestSchema,
} from "@/server/validation/intent.schema";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(req: Request) {
  let parsed;
  try {
    parsed = RefineRequestSchema.parse(await req.json());
  } catch (e) {
    return NextResponse.json(
      { error: "Invalid request body", code: "BAD_REQUEST", detail: (e as Error).message },
      { status: 400 },
    );
  }

  try {
    const raw = await pythonClient.post(PYTHON_ENDPOINTS.refine, {
      classification: parsed.classification,
      answer: parsed.answer,
    });
    const data = ClassificationResultSchema.parse(raw);
    return NextResponse.json(data, { status: 200 });
  } catch (e) {
    const { status, body } = toClientError(e);
    return NextResponse.json(body, { status });
  }
}

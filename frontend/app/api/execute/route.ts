import { NextResponse } from "next/server";

import { pythonClient } from "@/server/python/client";
import { PYTHON_ENDPOINTS } from "@/server/python/endpoints";
import { toClientError } from "@/server/python/errors";
import { pipelineUpstreamTimeoutMs } from "@/server/python/timeouts";
import {
  ExecuteRequestSchema,
  ExecuteResponseSchema,
} from "@/server/validation/intent.schema";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
/** Allow long PDF + multi-agent pipeline runs (seconds). */
export const maxDuration = 600;

export async function POST(req: Request) {
  const contentType = req.headers.get("content-type") ?? "";
  if (contentType.includes("multipart/form-data")) {
    try {
      const form = await req.formData();
      const prompt = String(form.get("prompt") ?? "").trim();
      const file = form.get("file");
      const clarificationAnswerRaw = form.get("clarification_answer");
      const clarificationAnswer = String(clarificationAnswerRaw ?? "").trim();
      const classificationRaw = form.get("classification");
      if (!prompt) {
        return NextResponse.json(
          { error: "Invalid request body", code: "BAD_REQUEST", detail: "prompt is required" },
          { status: 400 },
        );
      }
      if (!(file instanceof File) || file.size === 0) {
        return NextResponse.json(
          { error: "Invalid request body", code: "BAD_REQUEST", detail: "file is required for multipart requests" },
          { status: 400 },
        );
      }
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        return NextResponse.json(
          { error: "Invalid request body", code: "BAD_REQUEST", detail: "only .pdf files are supported" },
          { status: 400 },
        );
      }

      const pdfBytes = await file.arrayBuffer();
      const payload: Record<string, unknown> = {
        prompt,
        file_name: file.name || "document.pdf",
        file_content_base64: Buffer.from(pdfBytes).toString("base64"),
      };
      if (clarificationAnswer) {
        payload.clarification_answer = clarificationAnswer;
      }
      if (classificationRaw != null && !(classificationRaw instanceof File)) {
        const classificationText = String(classificationRaw).trim();
        if (classificationText) {
          try {
            payload.classification = JSON.parse(classificationText);
          } catch {
            return NextResponse.json(
              { error: "Invalid request body", code: "BAD_REQUEST", detail: "classification must be valid JSON" },
              { status: 400 },
            );
          }
        }
      }

      const raw = await pythonClient.post(
        PYTHON_ENDPOINTS.execute,
        payload,
        { timeoutMs: pipelineUpstreamTimeoutMs() },
      );
      const data = ExecuteResponseSchema.parse(raw);
      return NextResponse.json(data, { status: 200 });
    } catch (e) {
      const { status, body } = toClientError(e);
      return NextResponse.json(body, { status });
    }
  }

  let parsed;
  try {
    parsed = ExecuteRequestSchema.parse(await req.json());
  } catch (e) {
    return NextResponse.json(
      { error: "Invalid request body", code: "BAD_REQUEST", detail: (e as Error).message },
      { status: 400 },
    );
  }

  try {
    const raw = await pythonClient.post(
      PYTHON_ENDPOINTS.execute,
      {
        prompt: parsed.prompt,
        classification: parsed.classification,
        clarification_answer: parsed.clarification_answer,
      },
      { timeoutMs: pipelineUpstreamTimeoutMs() },
    );
    const data = ExecuteResponseSchema.parse(raw);
    return NextResponse.json(data, { status: 200 });
  } catch (e) {
    const { status, body } = toClientError(e);
    return NextResponse.json(body, { status });
  }
}

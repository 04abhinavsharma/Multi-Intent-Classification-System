import { NextResponse } from "next/server";

import { pythonClient } from "@/server/python/client";
import { PYTHON_ENDPOINTS } from "@/server/python/endpoints";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  let upstream: { ok: boolean; detail?: unknown } = { ok: false };
  try {
    const raw = await pythonClient.get(PYTHON_ENDPOINTS.health, { timeoutMs: 3_000 });
    upstream = { ok: true, detail: raw };
  } catch (e) {
    upstream = { ok: false, detail: (e as Error).message };
  }
  return NextResponse.json(
    { bff: "ok", upstream },
    { status: upstream.ok ? 200 : 503 },
  );
}

"use client";

import React, { useEffect, useRef } from "react";
import type { ChatStage, PipelineChatState, StepStatus } from "@/lib/pipelineChat";

const SANS = "var(--font-sans), Inter, -apple-system, sans-serif";
const MONO = "var(--font-mono), 'JetBrains Mono', ui-monospace, monospace";

const COLORS = {
  surface0: "rgba(255,255,255,0.92)",
  surface2: "rgba(252,252,253,0.88)",
  border: "#E7E9EE",
  borderSubtle: "#EFF1F4",
  textPrimary: "#0F1222",
  textSecondary: "#5B6072",
  textTertiary: "#9AA0AE",
  accent: "#4F46E5",
  success: "#12A594",
  danger: "#E5484D",
  warning: "#E5A000",
  shadowSm: "0 1px 2px rgba(16,24,40,0.04)",
  shadowMd: "0 2px 8px rgba(16,24,40,0.06)",
};

function hexA(hex: string, a: number): string {
  const h = hex.replace("#", "");
  return `rgba(${parseInt(h.substr(0, 2), 16)},${parseInt(h.substr(2, 2), 16)},${parseInt(h.substr(4, 2), 16)},${a})`;
}

function statusColor(status: StepStatus, accent: string): string {
  if (status === "done") return COLORS.success;
  if (status === "error") return COLORS.danger;
  if (status === "running") return accent;
  return COLORS.textTertiary;
}

function SubstepRow({
  label,
  method,
  status,
  detail,
  durationMs,
  accent,
  motion,
}: {
  label: string;
  method: string;
  status: StepStatus;
  detail?: string;
  durationMs?: number;
  accent: string;
  motion: boolean;
}) {
  const color = statusColor(status, accent);
  return (
    <div style={{ padding: "8px 0", borderTop: `1px solid ${COLORS.borderSubtle}` }}>
      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
        <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: color, flex: "none" }} />
        <code style={{ fontFamily: MONO, fontSize: "11px", color: COLORS.textTertiary, flex: "none" }}>{method}</code>
        <span style={{ flex: 1, fontSize: "12px", fontWeight: 600, color: COLORS.textPrimary }}>{label}</span>
        {status === "running" ? (
          <span
            style={{
              width: "12px",
              height: "12px",
              borderRadius: "50%",
              border: `2px solid ${hexA(accent, 0.2)}`,
              borderTopColor: accent,
              animation: motion ? "ir-spin .7s linear infinite" : "none",
              flex: "none",
            }}
          />
        ) : null}
        {durationMs != null && status === "done" ? (
          <span style={{ fontFamily: MONO, fontSize: "10px", color: COLORS.textTertiary }}>{durationMs}ms</span>
        ) : null}
      </div>
      {detail ? (
        <pre
          style={{
            margin: "8px 0 0",
            padding: "8px 10px",
            borderRadius: "8px",
            background: COLORS.surface2,
            border: `1px solid ${COLORS.borderSubtle}`,
            fontFamily: MONO,
            fontSize: "10px",
            lineHeight: 1.45,
            color: COLORS.textSecondary,
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            maxHeight: "120px",
            overflow: "auto",
          }}
        >
          {detail}
        </pre>
      ) : null}
    </div>
  );
}

function StageCard({
  stage,
  accent,
  motion,
  onToggle,
}: {
  stage: ChatStage;
  accent: string;
  motion: boolean;
  onToggle: () => void;
}) {
  const color = statusColor(stage.status, accent);
  return (
    <div
      style={{
        background: COLORS.surface0,
        border: `1px solid ${stage.status === "running" ? hexA(accent, 0.35) : COLORS.borderSubtle}`,
        borderRadius: "14px",
        boxShadow: stage.status === "running" ? `0 0 0 3px ${hexA(accent, 0.08)}` : COLORS.shadowSm,
        overflow: "hidden",
        animation: motion ? "ir-feed-in .3s ease-out" : "none",
      }}
    >
      <button
        onClick={onToggle}
        style={{
          width: "100%",
          display: "flex",
          alignItems: "center",
          gap: "10px",
          padding: "12px 14px",
          border: "none",
          background: "transparent",
          cursor: "pointer",
          textAlign: "left",
          fontFamily: SANS,
        }}
      >
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke={COLORS.textTertiary}
          strokeWidth="2"
          strokeLinecap="round"
          style={{ transform: stage.open ? "rotate(90deg)" : "none", transition: "transform 180ms ease-out", flex: "none" }}
        >
          <path d="M9 18l6-6-6-6" />
        </svg>
        <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: color, flex: "none" }} />
        <span style={{ flex: 1, fontSize: "14px", fontWeight: 700, color: COLORS.textPrimary }}>{stage.title}</span>
        <span style={{ fontSize: "11px", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.05em", color }}>
          {stage.status}
        </span>
      </button>

      {stage.open ? (
        <div style={{ padding: "0 14px 12px" }}>
          {stage.substeps.length === 0 && !stage.summary ? (
            <div style={{ fontSize: "12px", color: COLORS.textTertiary, padding: "4px 0 8px" }}>Waiting to start…</div>
          ) : null}
          {stage.substeps.map((sub) => (
            <SubstepRow
              key={sub.id}
              label={sub.label}
              method={sub.method}
              status={sub.status}
              detail={sub.detail}
              durationMs={sub.durationMs}
              accent={accent}
              motion={motion}
            />
          ))}
          {stage.summary ? (
            <div
              style={{
                marginTop: stage.substeps.length ? "8px" : "0",
                padding: "10px 12px",
                borderRadius: "10px",
                background: hexA(accent, 0.05),
                border: `1px solid ${hexA(accent, 0.12)}`,
                fontSize: "12px",
                lineHeight: 1.55,
                color: COLORS.textSecondary,
                whiteSpace: "pre-wrap",
              }}
            >
              {stage.summary}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export interface PipelineChatFeedProps {
  chat: PipelineChatState;
  accent?: string;
  reducedMotion?: boolean;
  onToggleStage: (stageId: ChatStage["id"]) => void;
}

export default function PipelineChatFeed({ chat, accent = COLORS.accent, reducedMotion = false, onToggleStage }: PipelineChatFeedProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const motion = !reducedMotion;

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: motion ? "smooth" : "auto" });
  }, [chat.stages, chat.finalAnswer, chat.error, motion]);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        minHeight: "320px",
        background: "rgba(255,255,255,0.78)",
        backdropFilter: "blur(16px)",
        border: `1px solid ${COLORS.borderSubtle}`,
        borderRadius: "18px",
        boxShadow: COLORS.shadowMd,
        overflow: "hidden",
      }}
    >
      <div style={{ padding: "14px 18px", borderBottom: `1px solid ${COLORS.borderSubtle}`, background: COLORS.surface0 }}>
        <div style={{ fontSize: "10px", fontWeight: 700, letterSpacing: "0.07em", textTransform: "uppercase", color: COLORS.textTertiary }}>
          Pipeline assistant
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", gap: "12px", marginTop: "4px" }}>
          <span style={{ fontSize: "15px", fontWeight: 700, color: COLORS.textPrimary }}>Live execution</span>
          <code style={{ fontFamily: MONO, fontSize: "11px", color: COLORS.textTertiary }}>{chat.traceId}</code>
        </div>
      </div>

      <div ref={scrollRef} style={{ flex: 1, overflowY: "auto", padding: "16px", display: "flex", flexDirection: "column", gap: "12px" }}>
        <div style={{ alignSelf: "flex-end", maxWidth: "92%" }}>
          <div
            style={{
              background: accent,
              color: "#fff",
              borderRadius: "16px 16px 4px 16px",
              padding: "12px 14px",
              fontSize: "14px",
              lineHeight: 1.5,
              boxShadow: COLORS.shadowSm,
            }}
          >
            {chat.prompt}
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
          {chat.stages.map((stage) => (
            <StageCard
              key={stage.id}
              stage={stage}
              accent={accent}
              motion={motion}
              onToggle={() => onToggleStage(stage.id)}
            />
          ))}
        </div>

        {chat.finalAnswer ? (
          <div
            style={{
              background: COLORS.surface0,
              border: `1px solid ${hexA(COLORS.success, 0.25)}`,
              borderRadius: "14px",
              padding: "14px 16px",
              animation: motion ? "ir-feed-in .35s ease-out" : "none",
            }}
          >
            <div style={{ fontSize: "10px", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.success, marginBottom: "8px" }}>
              Final answer
            </div>
            <p style={{ margin: 0, fontSize: "14px", lineHeight: 1.6, color: COLORS.textPrimary }}>{chat.finalAnswer}</p>
          </div>
        ) : null}

        {chat.error ? (
          <div
            style={{
              background: hexA(COLORS.danger, 0.04),
              border: `1px solid ${hexA(COLORS.danger, 0.25)}`,
              borderRadius: "14px",
              padding: "14px 16px",
            }}
          >
            <div style={{ fontSize: "14px", fontWeight: 700, color: COLORS.danger }}>{chat.error.title}</div>
            {chat.error.detail ? (
              <pre style={{ margin: "8px 0 0", fontFamily: MONO, fontSize: "11px", color: COLORS.textSecondary, whiteSpace: "pre-wrap" }}>
                {chat.error.detail}
              </pre>
            ) : null}
            <pre style={{ margin: "8px 0 0", fontFamily: MONO, fontSize: "10px", color: COLORS.textTertiary, whiteSpace: "pre-wrap" }}>
              {chat.error.trace}
            </pre>
          </div>
        ) : null}
      </div>
    </div>
  );
}

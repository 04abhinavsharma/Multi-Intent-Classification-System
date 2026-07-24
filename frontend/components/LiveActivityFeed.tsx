"use client";

import React, { useEffect, useRef } from "react";

export type ActivityStatus = "pending" | "running" | "done" | "error";

export interface ActivityEvent {
  id: string;
  title: string;
  subtitle?: string;
  detail?: string;
  trace?: string;
  status: ActivityStatus;
  icon?: "prompt" | "agent" | "plan" | "dispatch" | "merge" | "error" | "success";
}

export interface LiveActivityFeedProps {
  events: ActivityEvent[];
  runTraceId?: string | null;
  accent?: string;
  reducedMotion?: boolean;
}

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
  const r = parseInt(h.substr(0, 2), 16);
  const g = parseInt(h.substr(2, 2), 16);
  const b = parseInt(h.substr(4, 2), 16);
  return `rgba(${r},${g},${b},${a})`;
}

function StatusDot({
  status,
  accent,
  motion,
}: {
  status: ActivityStatus;
  accent: string;
  motion: boolean;
}) {
  if (status === "done") {
    return (
      <span
        style={{
          width: "22px",
          height: "22px",
          borderRadius: "50%",
          background: hexA(COLORS.success, 0.14),
          color: COLORS.success,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          flex: "none",
        }}
      >
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
          <path d="M5 12l5 5L20 6" />
        </svg>
      </span>
    );
  }
  if (status === "error") {
    return (
      <span
        style={{
          width: "22px",
          height: "22px",
          borderRadius: "50%",
          background: hexA(COLORS.danger, 0.12),
          color: COLORS.danger,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          flex: "none",
          fontSize: "13px",
          fontWeight: 700,
        }}
      >
        !
      </span>
    );
  }
  if (status === "running") {
    return (
      <span
        style={{
          width: "22px",
          height: "22px",
          borderRadius: "50%",
          border: `2px solid ${hexA(accent, 0.22)}`,
          borderTopColor: accent,
          animation: motion ? "ir-spin .75s linear infinite" : "none",
          flex: "none",
        }}
      />
    );
  }
  return (
    <span
      style={{
        width: "22px",
        height: "22px",
        borderRadius: "50%",
        border: `1.5px solid ${COLORS.border}`,
        background: COLORS.surface2,
        flex: "none",
      }}
    />
  );
}

function StepIcon({ kind, accent }: { kind?: ActivityEvent["icon"]; accent: string }) {
  const stroke = kind === "error" ? COLORS.danger : kind === "success" ? COLORS.success : accent;
  const size = 16;
  const common = { width: size, height: size, stroke, fill: "none", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };

  switch (kind) {
    case "prompt":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
        </svg>
      );
    case "plan":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <circle cx="6" cy="12" r="2" />
          <circle cx="18" cy="6" r="2" />
          <circle cx="18" cy="18" r="2" />
          <path d="M8 11 16 7" />
          <path d="M8 13 16 17" />
        </svg>
      );
    case "dispatch":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z" />
        </svg>
      );
    case "merge":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <path d="M8 6h13" />
          <path d="M8 12h13" />
          <path d="M8 18h13" />
          <path d="M3 6h.01" />
          <path d="M3 12h.01" />
          <path d="M3 18h.01" />
        </svg>
      );
    case "error":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <path d="M12 9v4" />
          <path d="M12 17h.01" />
          <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" />
        </svg>
      );
    case "success":
      return (
        <svg {...common} viewBox="0 0 24 24">
          <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
          <path d="M22 4 12 14.01l-3-3" />
        </svg>
      );
    default:
      return (
        <svg {...common} viewBox="0 0 24 24">
          <rect x="3" y="3" width="18" height="18" rx="4" />
          <path d="M9 12h6" />
          <path d="M12 9v6" />
        </svg>
      );
  }
}

function ActivityCard({
  event,
  accent,
  motion,
  isLast,
}: {
  event: ActivityEvent;
  accent: string;
  motion: boolean;
  isLast: boolean;
}) {
  const isError = event.status === "error";
  const isRunning = event.status === "running";
  const borderColor = isError ? hexA(COLORS.danger, 0.35) : isRunning ? hexA(accent, 0.35) : COLORS.borderSubtle;
  const bg = isError ? hexA(COLORS.danger, 0.04) : isRunning ? hexA(accent, 0.04) : COLORS.surface0;

  return (
    <div
      style={{
        display: "flex",
        gap: "14px",
        animation: motion ? "ir-feed-in .35s ease-out" : "none",
      }}
    >
      <div style={{ display: "flex", flexDirection: "column", alignItems: "center", width: "22px", flex: "none" }}>
        <StatusDot status={event.status} accent={accent} motion={motion} />
        {!isLast && (
          <div
            style={{
              flex: 1,
              width: "2px",
              minHeight: "12px",
              marginTop: "6px",
              borderRadius: "2px",
              background:
                event.status === "done"
                  ? hexA(COLORS.success, 0.35)
                  : event.status === "error"
                    ? hexA(COLORS.danger, 0.25)
                    : COLORS.border,
            }}
          />
        )}
      </div>

      <div
        style={{
          flex: 1,
          minWidth: 0,
          marginBottom: isLast ? 0 : "12px",
          background: bg,
          border: `1px solid ${borderColor}`,
          borderRadius: "14px",
          boxShadow: isRunning ? `0 0 0 3px ${hexA(accent, 0.08)}` : COLORS.shadowSm,
          padding: "14px 16px",
          transition: "border-color 180ms ease-out, box-shadow 180ms ease-out",
        }}
      >
        <div style={{ display: "flex", alignItems: "flex-start", gap: "10px" }}>
          <span
            style={{
              flex: "none",
              width: "30px",
              height: "30px",
              borderRadius: "9px",
              background: isError ? hexA(COLORS.danger, 0.1) : hexA(accent, 0.1),
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <StepIcon kind={event.icon} accent={accent} />
          </span>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div
              style={{
                fontSize: "14px",
                fontWeight: 700,
                color: isError ? COLORS.danger : COLORS.textPrimary,
                letterSpacing: "-0.01em",
                lineHeight: 1.35,
              }}
            >
              {event.title}
            </div>
            {event.subtitle ? (
              <div style={{ marginTop: "4px", fontSize: "13px", lineHeight: 1.5, color: COLORS.textSecondary }}>{event.subtitle}</div>
            ) : null}
          </div>
        </div>

        {event.detail ? (
          <pre
            style={{
              margin: "12px 0 0",
              padding: "10px 12px",
              borderRadius: "10px",
              background: COLORS.surface2,
              border: `1px solid ${COLORS.borderSubtle}`,
              fontFamily: MONO,
              fontSize: "11px",
              lineHeight: 1.45,
              color: COLORS.textSecondary,
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              maxHeight: "160px",
              overflow: "auto",
            }}
          >
            {event.detail}
          </pre>
        ) : null}

        {event.trace ? (
          <div
            style={{
              marginTop: "10px",
              padding: "10px 12px",
              borderRadius: "10px",
              background: hexA(COLORS.danger, 0.06),
              border: `1px solid ${hexA(COLORS.danger, 0.18)}`,
            }}
          >
            <div
              style={{
                fontSize: "10px",
                fontWeight: 700,
                letterSpacing: "0.06em",
                textTransform: "uppercase",
                color: COLORS.danger,
                marginBottom: "6px",
              }}
            >
              Error trace
            </div>
            <code style={{ fontFamily: MONO, fontSize: "11px", color: COLORS.textSecondary, wordBreak: "break-all" }}>{event.trace}</code>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function LiveActivityFeed({ events, runTraceId, accent = COLORS.accent, reducedMotion = false }: LiveActivityFeedProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const motion = !reducedMotion;

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: motion ? "smooth" : "auto" });
  }, [events.length, motion, events]);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        background: "rgba(255,255,255,0.78)",
        backdropFilter: "blur(16px)",
        WebkitBackdropFilter: "blur(16px)",
        border: `1px solid ${COLORS.borderSubtle}`,
        borderRadius: "18px",
        boxShadow: COLORS.shadowMd,
        overflow: "hidden",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "12px",
          padding: "14px 18px",
          borderBottom: `1px solid ${COLORS.borderSubtle}`,
          background: COLORS.surface0,
        }}
      >
        <div>
          <div style={{ fontFamily: SANS, fontSize: "11px", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.textTertiary }}>
            Live pipeline
          </div>
          <div style={{ fontFamily: SANS, fontSize: "15px", fontWeight: 700, color: COLORS.textPrimary, marginTop: "2px" }}>Agent activity</div>
        </div>
        {runTraceId ? (
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "10px", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: COLORS.textTertiary }}>Trace</div>
            <code style={{ fontFamily: MONO, fontSize: "11px", color: COLORS.textSecondary }}>{runTraceId}</code>
          </div>
        ) : null}
      </div>

      <div
        ref={scrollRef}
        style={{
          flex: 1,
          overflowY: "auto",
          padding: "18px",
        }}
      >
        {events.length === 0 ? (
          <div style={{ fontSize: "13px", color: COLORS.textTertiary, textAlign: "center", padding: "24px 0" }}>Waiting to start…</div>
        ) : (
          events.map((event, i) => (
            <ActivityCard key={event.id} event={event} accent={accent} motion={motion} isLast={i === events.length - 1} />
          ))
        )}
      </div>
    </div>
  );
}

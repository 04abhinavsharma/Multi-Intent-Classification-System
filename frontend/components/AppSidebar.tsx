"use client";

import React, { useState } from "react";
import type { RunHistoryEntry } from "@/lib/runHistory";
import { formatRunTime } from "@/lib/runHistory";

const SANS = "var(--font-sans), Inter, -apple-system, sans-serif";
const MONO = "var(--font-mono), 'JetBrains Mono', ui-monospace, monospace";

const COLORS = {
  surface0: "rgba(255,255,255,0.88)",
  surface2: "rgba(252,252,253,0.82)",
  border: "#E7E9EE",
  borderSubtle: "#EFF1F4",
  textPrimary: "#0F1222",
  textSecondary: "#5B6072",
  textTertiary: "#9AA0AE",
  accent: "#4F46E5",
  accentTint: "#EEECFC",
  success: "#12A594",
  danger: "#E5484D",
  warning: "#E5A000",
  shadowSm: "0 1px 2px rgba(16,24,40,0.04)",
};

function hexA(hex: string, a: number): string {
  const h = hex.replace("#", "");
  const r = parseInt(h.substr(0, 2), 16);
  const g = parseInt(h.substr(2, 2), 16);
  const b = parseInt(h.substr(4, 2), 16);
  return `rgba(${r},${g},${b},${a})`;
}

export interface AppSidebarProps {
  accent?: string;
  runs: RunHistoryEntry[];
  activeRunId: string | null;
  onSelectRun: (entry: RunHistoryEntry) => void;
  onNewRun: () => void;
  collapsed?: boolean;
  onToggleCollapse?: () => void;
}

interface IntegrationPlaceholder {
  id: string;
  label: string;
  subtitle: string;
  status: "placeholder" | "soon";
}

const INTEGRATIONS: IntegrationPlaceholder[] = [
  { id: "mongodb", label: "MongoDB", subtitle: "Persist runs & session history", status: "placeholder" },
  { id: "azure", label: "Azure", subtitle: "APIM · Key Vault · App Insights", status: "placeholder" },
  { id: "tcsconfig", label: "TCSConfig", subtitle: "Tenant & routing configuration", status: "placeholder" },
];

function statusColor(status: RunHistoryEntry["status"], accent: string): string {
  if (status === "complete") return COLORS.success;
  if (status === "failed") return COLORS.danger;
  return COLORS.warning;
}

export default function AppSidebar({
  accent = COLORS.accent,
  runs,
  activeRunId,
  onSelectRun,
  onNewRun,
  collapsed = false,
  onToggleCollapse,
}: AppSidebarProps) {
  const [configOpen, setConfigOpen] = useState(false);

  if (collapsed) {
    return (
      <aside
        style={{
          position: "fixed",
          left: 0,
          top: 0,
          bottom: 0,
          width: "52px",
          zIndex: 40,
          background: COLORS.surface0,
          borderRight: `1px solid ${COLORS.borderSubtle}`,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          padding: "14px 0",
          gap: "10px",
          backdropFilter: "blur(14px)",
        }}
      >
        <button
          onClick={onToggleCollapse}
          title="Expand sidebar"
          style={{
            width: "36px",
            height: "36px",
            borderRadius: "10px",
            border: `1px solid ${COLORS.border}`,
            background: COLORS.surface2,
            cursor: "pointer",
            color: COLORS.textSecondary,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
            <path d="M9 18l6-6-6-6" />
          </svg>
        </button>
        <button
          onClick={onNewRun}
          title="New run"
          style={{
            width: "36px",
            height: "36px",
            borderRadius: "10px",
            border: "none",
            background: accent,
            cursor: "pointer",
            color: "#fff",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
            <path d="M12 5v14" />
            <path d="M5 12h14" />
          </svg>
        </button>
      </aside>
    );
  }

  return (
    <aside
      style={{
        position: "fixed",
        left: 0,
        top: 0,
        bottom: 0,
        width: "280px",
        zIndex: 40,
        background: COLORS.surface0,
        borderRight: `1px solid ${COLORS.borderSubtle}`,
        backdropFilter: "blur(16px)",
        WebkitBackdropFilter: "blur(16px)",
        display: "flex",
        flexDirection: "column",
        boxShadow: COLORS.shadowSm,
      }}
    >
      <div style={{ padding: "18px 16px 14px", borderBottom: `1px solid ${COLORS.borderSubtle}` }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
            <div
              style={{
                width: "34px",
                height: "34px",
                borderRadius: "10px",
                background: accent,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flex: "none",
              }}
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="1.8" strokeLinecap="round">
                <circle cx="6" cy="12" r="2" />
                <circle cx="18" cy="6" r="2" />
                <circle cx="18" cy="18" r="2" />
                <path d="M8 11 16 7" />
                <path d="M8 13 16 17" />
              </svg>
            </div>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontFamily: SANS, fontSize: "14px", fontWeight: 700, color: COLORS.textPrimary, letterSpacing: "-0.02em" }}>Intent Router</div>
              <div style={{ fontFamily: SANS, fontSize: "11px", color: COLORS.textTertiary, marginTop: "1px" }}>Run history</div>
            </div>
          </div>
          {onToggleCollapse ? (
            <button
              onClick={onToggleCollapse}
              style={{
                flex: "none",
                width: "30px",
                height: "30px",
                borderRadius: "8px",
                border: `1px solid ${COLORS.border}`,
                background: "transparent",
                cursor: "pointer",
                color: COLORS.textTertiary,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <path d="M15 18l-6-6 6-6" />
              </svg>
            </button>
          ) : null}
        </div>
        <button
          onClick={onNewRun}
          style={{
            marginTop: "14px",
            width: "100%",
            cursor: "pointer",
            fontFamily: SANS,
            fontSize: "13px",
            fontWeight: 600,
            padding: "9px 12px",
            borderRadius: "10px",
            border: "none",
            background: accent,
            color: "#fff",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: "6px",
          }}
        >
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
            <path d="M12 5v14" />
            <path d="M5 12h14" />
          </svg>
          New run
        </button>
      </div>

      <div style={{ flex: 1, overflowY: "auto", padding: "12px 10px" }}>
        <div
          style={{
            fontSize: "10px",
            fontWeight: 700,
            letterSpacing: "0.07em",
            textTransform: "uppercase",
            color: COLORS.textTertiary,
            padding: "0 6px 8px",
          }}
        >
          Previous runs
        </div>
        {runs.length === 0 ? (
          <div
            style={{
              margin: "0 6px",
              padding: "16px 12px",
              borderRadius: "12px",
              background: COLORS.surface2,
              border: `1px dashed ${COLORS.border}`,
              fontSize: "12px",
              lineHeight: 1.5,
              color: COLORS.textTertiary,
            }}
          >
            No runs yet. Execute a prompt and it will appear here.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
            {runs.map((run) => {
              const active = run.id === activeRunId;
              const dot = statusColor(run.status, accent);
              return (
                <button
                  key={run.id}
                  onClick={() => onSelectRun(run)}
                  style={{
                    textAlign: "left",
                    cursor: "pointer",
                    fontFamily: SANS,
                    padding: "11px 12px",
                    borderRadius: "12px",
                    border: active ? `1px solid ${hexA(accent, 0.35)}` : `1px solid ${COLORS.borderSubtle}`,
                    background: active ? hexA(accent, 0.06) : COLORS.surface2,
                    boxShadow: active ? COLORS.shadowSm : "none",
                    transition: "all 150ms ease-out",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px", marginBottom: "5px" }}>
                    <span style={{ width: "7px", height: "7px", borderRadius: "50%", background: dot, flex: "none" }} />
                    <span style={{ flex: 1, fontSize: "11px", color: COLORS.textTertiary }}>{formatRunTime(run.createdAt)}</span>
                    {run.traceId ? (
                      <code style={{ fontFamily: MONO, fontSize: "10px", color: COLORS.textTertiary }}>{run.traceId.slice(0, 10)}</code>
                    ) : null}
                  </div>
                  <div
                    style={{
                      fontSize: "13px",
                      fontWeight: 600,
                      color: COLORS.textPrimary,
                      lineHeight: 1.35,
                      display: "-webkit-box",
                      WebkitLineClamp: 2,
                      WebkitBoxOrient: "vertical",
                      overflow: "hidden",
                    }}
                  >
                    {run.promptPreview}
                  </div>
                  {run.finalAnswerPreview ? (
                    <div
                      style={{
                        marginTop: "6px",
                        fontSize: "11px",
                        lineHeight: 1.4,
                        color: COLORS.textSecondary,
                        display: "-webkit-box",
                        WebkitLineClamp: 2,
                        WebkitBoxOrient: "vertical",
                        overflow: "hidden",
                      }}
                    >
                      {run.finalAnswerPreview}
                    </div>
                  ) : (
                    <div style={{ marginTop: "6px", fontSize: "11px", color: COLORS.textTertiary }}>
                      {run.status === "failed" ? "Run failed" : `${run.intentCount} intent${run.intentCount === 1 ? "" : "s"} · ${run.nodeCount} node${run.nodeCount === 1 ? "" : "s"}`}
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div style={{ borderTop: `1px solid ${COLORS.borderSubtle}`, padding: "10px 10px 14px" }}>
        <button
          onClick={() => setConfigOpen((v) => !v)}
          style={{
            width: "100%",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "8px",
            padding: "8px 6px",
            border: "none",
            background: "transparent",
            cursor: "pointer",
            fontFamily: SANS,
          }}
        >
          <span style={{ fontSize: "10px", fontWeight: 700, letterSpacing: "0.07em", textTransform: "uppercase", color: COLORS.textTertiary }}>
            Integrations
          </span>
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke={COLORS.textTertiary}
            strokeWidth="2"
            strokeLinecap="round"
            style={{ transform: configOpen ? "rotate(180deg)" : "none", transition: "transform 180ms ease-out" }}
          >
            <path d="M6 9l6 6 6-6" />
          </svg>
        </button>
        {configOpen ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "6px", marginTop: "4px" }}>
            {INTEGRATIONS.map((item) => (
              <div
                key={item.id}
                style={{
                  padding: "10px 12px",
                  borderRadius: "10px",
                  background: COLORS.surface2,
                  border: `1px solid ${COLORS.borderSubtle}`,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
                  <span style={{ fontSize: "13px", fontWeight: 600, color: COLORS.textPrimary }}>{item.label}</span>
                  <span
                    style={{
                      fontSize: "9px",
                      fontWeight: 700,
                      letterSpacing: "0.06em",
                      textTransform: "uppercase",
                      color: COLORS.textTertiary,
                      background: hexA(COLORS.textTertiary, 0.12),
                      padding: "2px 6px",
                      borderRadius: "6px",
                    }}
                  >
                    Placeholder
                  </span>
                </div>
                <div style={{ marginTop: "3px", fontSize: "11px", color: COLORS.textTertiary, lineHeight: 1.4 }}>{item.subtitle}</div>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </aside>
  );
}

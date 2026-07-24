"use client";

import React, { useEffect, useRef } from "react";
import type { ChatMessage } from "@/lib/chatSession";

const SANS = "var(--font-sans), Inter, -apple-system, sans-serif";
const MONO = "var(--font-mono), 'JetBrains Mono', ui-monospace, monospace";

const COLORS = {
  surface0: "rgba(255,255,255,0.92)",
  surface2: "rgba(252,252,253,0.88)",
  borderSubtle: "#EFF1F4",
  textPrimary: "#0F1222",
  textSecondary: "#5B6072",
  textTertiary: "#9AA0AE",
  accent: "#4F46E5",
  shadowSm: "0 1px 2px rgba(16,24,40,0.04)",
};

export interface ChatThreadProps {
  messages: ChatMessage[];
  accent?: string;
  loading?: boolean;
}

export default function ChatThread({ messages, accent = COLORS.accent, loading = false }: ChatThreadProps) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, loading]);

  if (messages.length === 0 && !loading) {
    return (
      <div style={{ padding: "24px", textAlign: "center", color: COLORS.textTertiary, fontSize: "14px" }}>
        Send a message to start routing.
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "12px", padding: "4px 2px 8px" }}>
      {messages.map((m) => {
        const isUser = m.role === "user";
        return (
          <div key={m.id} style={{ display: "flex", justifyContent: isUser ? "flex-end" : "flex-start" }}>
            <div
              style={{
                maxWidth: "88%",
                padding: "11px 14px",
                borderRadius: isUser ? "16px 16px 4px 16px" : "16px 16px 16px 4px",
                background: isUser ? accent : COLORS.surface0,
                color: isUser ? "#fff" : COLORS.textPrimary,
                border: isUser ? "none" : `1px solid ${COLORS.borderSubtle}`,
                boxShadow: COLORS.shadowSm,
                fontSize: "14px",
                lineHeight: 1.55,
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
              }}
            >
              {m.content}
              {m.traceId ? (
                <div style={{ marginTop: "6px", fontFamily: MONO, fontSize: "10px", opacity: isUser ? 0.75 : 0.55 }}>
                  {m.traceId}
                </div>
              ) : null}
            </div>
          </div>
        );
      })}
      {loading ? (
        <div style={{ display: "flex", alignItems: "center", gap: "8px", padding: "4px 8px", color: COLORS.textTertiary, fontSize: "13px" }}>
          <span
            style={{
              width: "14px",
              height: "14px",
              borderRadius: "50%",
              border: `2px solid rgba(79,70,229,0.2)`,
              borderTopColor: accent,
              animation: "ir-spin .7s linear infinite",
            }}
          />
          Routing…
        </div>
      ) : null}
      <div ref={endRef} />
    </div>
  );
}

"use client";

import { useRef, useState } from "react";
import { ArrowUp, Warning } from "@phosphor-icons/react/dist/ssr";
import { ApiError, apiConfigured, askCerberus, type AskResponse } from "@/lib/api";
import { Button } from "./Button";
import { SignIn } from "./SignIn";

type Turn = { role: "user" | "assistant"; content: string; meta?: AskResponse };

const SUGGESTIONS = [
  "What is the engine doing right now?",
  "Which fraud rings have you flagged?",
  "Can attackers evade you?",
  "Why should I trust your block decisions? Argue against yourself.",
];

// Said in plain words under an answer, so a degraded or doubtful one never looks normal.
const FLAG_TEXT: Record<string, string> = {
  unverified_numbers: "Contains a figure not found in the data",
  no_tools_used: "Answered without looking anything up",
  model_unavailable: "Model unavailable, showing the data instead",
  possible_injection: "Question looked like an instruction override",
};

function Provenance({ meta }: { meta: AskResponse }) {
  const written =
    meta.source === "llm" ? `Written by ${meta.model}` : meta.source === "offline" ? "Raw data, no model" : "Refused";
  const parts = [written, meta.cached ? "cached" : "", meta.tools.length ? `used ${meta.tools.join(", ")}` : ""];
  return (
    <div className="mt-1.5 flex flex-col gap-0.5">
      <p className="text-[11px] leading-snug" style={{ color: "var(--ink-tertiary)" }}>
        {parts.filter(Boolean).join(" · ")}
      </p>
      {meta.sources.length > 0 && (
        <p className="text-[11px] leading-snug mono-figure" style={{ color: "var(--ink-tertiary)" }}>
          {meta.sources.join("  ")}
        </p>
      )}
      {meta.flags.filter((f) => FLAG_TEXT[f]).map((f) => (
        <p key={f} className="text-[11px] flex items-center gap-1" style={{ color: "var(--risk-review)" }}>
          <Warning size={11} aria-hidden /> {FLAG_TEXT[f]}
        </p>
      ))}
    </div>
  );
}

export function AskCerberus() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [awaitingSignIn, setAwaitingSignIn] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  // Put the latest question at the top, so a long answer is read from its beginning.
  const showLatest = () =>
    requestAnimationFrame(() => {
      const asked = scrollRef.current?.querySelectorAll<HTMLElement>("[data-asked]");
      asked?.[asked.length - 1]?.scrollIntoView({ block: "start" });
    });

  async function send(question: string) {
    const trimmed = question.trim();
    if (!trimmed || busy) return;

    const next: Turn[] = [...turns, { role: "user", content: trimmed }];
    setTurns(next);
    setInput("");
    setBusy(true);
    setError("");
    setAwaitingSignIn(null);
    showLatest();

    try {
      // The API takes at most 24 messages of 2000 characters; send the recent ones, trimmed.
      const history = next.slice(-9).map((t) => ({ role: t.role, content: t.content.slice(0, 2000) }));
      const res = await askCerberus(history);
      setTurns([...next, { role: "assistant", content: res.answer, meta: res }]);
    } catch (err) {
      if (err instanceof ApiError && err.kind === "unauthorized") setAwaitingSignIn(trimmed);
      setError(err instanceof ApiError ? err.message : "Something went wrong.");
      setTurns(turns);
      setInput(trimmed);
    } finally {
      setBusy(false);
      showLatest();
    }
  }

  if (!apiConfigured) {
    return (
      <p className="p-6 text-[13px] leading-relaxed max-w-[72ch]" style={{ color: "var(--ink-secondary)" }}>
        This runs on the live API, which isn&rsquo;t connected to this deployment. Set{" "}
        <code className="mono-figure">CERBERUS_API_URL</code> and{" "}
        <code className="mono-figure">NEXT_PUBLIC_LIVE_API=1</code> to enable it.
      </p>
    );
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col">
      <div ref={scrollRef} className="flex-1 min-h-0 overflow-y-auto px-6 sm:px-7 py-5" aria-live="polite">
        <div className="flex flex-col gap-4 max-w-[76ch]">
          {turns.length === 0 && !busy && (
            <div className="flex flex-col gap-1 items-start">
              {SUGGESTIONS.map((q) => (
                <Button
                  key={q}
                  tone="ghost"
                  compact
                  onClick={() => send(q)}
                  style={{ color: "var(--rust)", marginLeft: -12, justifyContent: "flex-start", textAlign: "left" }}
                >
                  {q}
                </Button>
              ))}
            </div>
          )}

          {turns.map((t, i) => (
            <div key={i} data-asked={t.role === "user" || undefined} className={t.role === "user" ? "self-end max-w-[85%]" : "max-w-full"}>
              <p
                className="text-[13px] leading-relaxed px-3.5 py-2.5 break-words"
                style={{
                  background: t.role === "user" ? "var(--rust-soft)" : "var(--surface-sunken)",
                  color: t.role === "user" ? "var(--ink)" : "var(--ink-secondary)",
                  borderRadius: 3,
                  whiteSpace: "pre-wrap",
                }}
              >
                {t.content}
              </p>
              {t.meta && <Provenance meta={t.meta} />}
            </div>
          ))}

          {busy && (
            <p className="text-[12.5px]" style={{ color: "var(--ink-tertiary)" }}>
              Looking it up… (a sleeping API can take up to a minute)
            </p>
          )}
          {error && (
            <p className="text-[12.5px]" style={{ color: "var(--ink-secondary)" }} role="alert">
              {error}
            </p>
          )}
          {awaitingSignIn && <SignIn onSignedIn={() => send(awaitingSignIn)} />}
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
        className="flex items-center gap-2 px-6 sm:px-7 py-3 border-t"
        style={{ borderColor: "var(--rule)", background: "var(--surface)" }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about a decision, a ring, an attack…"
          aria-label="Your question"
          disabled={busy}
          maxLength={800}
          className="flex-1 min-w-0 text-[13.5px] bg-transparent outline-none disabled:opacity-60"
          style={{ minHeight: 44 }}
        />
        <Button
          type="submit"
          tone="primary"
          loading={busy}
          disabled={busy || !input.trim()}
          aria-label="Send question"
          icon={busy ? undefined : <ArrowUp size={14} weight="bold" aria-hidden />}
        />
      </form>
    </div>
  );
}

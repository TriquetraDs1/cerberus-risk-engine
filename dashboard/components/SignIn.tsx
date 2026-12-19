"use client";

import { useState } from "react";
import { LockKey } from "@phosphor-icons/react/dist/ssr";
import { Button } from "./Button";

/**
 * Inline shared-password prompt, shown by a live feature when it is told to sign in. It signs in
 * and hands control back (`onSignedIn`) so the action the person was attempting just runs,
 * rather than making them find the button again.
 */
export function SignIn({ onSignedIn }: { onSignedIn: () => void }) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!password || busy) return;
    setBusy(true);
    setError("");
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (res.ok) {
        setPassword("");
        onSignedIn();
        return;
      }
      if (res.status === 429) {
        const wait = Number(res.headers.get("retry-after"));
        setError(`Too many attempts${wait > 0 ? `; try again in ${wait}s` : ""}.`);
      } else if (res.status === 401) {
        setError("That password isn’t right.");
      } else if (res.status === 503) {
        setError("Sign-in is misconfigured on the server.");
      } else {
        setError("Couldn’t sign in.");
      }
    } catch {
      setError("Couldn’t reach the server.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="mt-3 flex flex-col gap-2" aria-label="Sign in to use live features">
      <p className="text-[12px] leading-relaxed flex items-center gap-1.5" style={{ color: "var(--ink-secondary)" }}>
        <LockKey size={13} aria-hidden /> Live features need the shared password.
      </p>
      <div className="flex gap-2 items-center">
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          placeholder="Password"
          autoComplete="current-password"
          aria-label="Password"
          className="text-[13px] px-3 border flex-1 min-w-0"
          style={{
            minHeight: 44,
            background: "var(--surface)",
            borderColor: "var(--rule-strong)",
            borderRadius: 3,
            color: "var(--ink)",
          }}
        />
        <Button type="submit" tone="primary" loading={busy} disabled={!password || busy}>
          Sign in
        </Button>
      </div>
      {error && (
        <p className="text-xs" style={{ color: "var(--risk-block)" }} role="alert">
          {error}
        </p>
      )}
    </form>
  );
}

/**
 * Server-side forwarder from this dashboard to the Cerberus API's LLM routes.
 *
 * Why a proxy at all: the API's /dispute and /copilot routes spend LLM tokens, so they sit
 * behind an analyst API key. The dashboard used to call them straight from the browser, but
 * anything a browser sends is visible to whoever opens dev tools, so a key could not be
 * used there. It lives here instead, in a server-only environment variable that is never
 * sent to the client:
 *
 *   CERBERUS_API_URL       base URL of the API (falls back to NEXT_PUBLIC_API_BASE_URL so
 *                          an existing deployment keeps working)
 *   CERBERUS_ANALYST_KEY   an analyst-role key; omitted = no header, for an open API
 *
 * Access: when DASHBOARD_PASSWORD is set, callers must hold a signed session cookie (see
 * lib/session.ts), so a stranger who opens the page cannot reach the API through here. That is a
 * shared password, not per-user access. With no password set the proxy is open, and the
 * protection is that the key never reaches a browser and the API caps LLM calls per key per minute.
 */

import { NextResponse } from "next/server";
import { requireSession } from "./requireSession";

// A cold free-tier instance needs ~50 s to wake; stay under the platform's function limit.
export const FORWARD_TIMEOUT_MS = 55_000;
// Generous for a chat history, small enough that nobody can use this to push a novel at the model.
const MAX_BODY_BYTES = 32_000;
const SAFE_ID = /^[A-Za-z0-9_.:-]{1,80}$/;

export function apiBaseUrl(): string {
  return (process.env.CERBERUS_API_URL ?? process.env.NEXT_PUBLIC_API_BASE_URL ?? "").replace(/\/$/, "");
}

export function isSafeId(id: string): boolean {
  return SAFE_ID.test(id);
}

export async function forwardPost(path: string, request: Request): Promise<Response> {
  // Sign-in first, so an unauthenticated caller learns nothing about how the API is configured.
  const denied = requireSession(request);
  if (denied) return denied;

  const base = apiBaseUrl();
  if (!base) {
    return NextResponse.json({ error: "unconfigured" }, { status: 503 });
  }

  const raw = await request.text();
  if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) {
    return NextResponse.json({ error: "request too large" }, { status: 413 });
  }

  const headers: Record<string, string> = {};
  if (raw) headers["Content-Type"] = "application/json";
  const key = process.env.CERBERUS_ANALYST_KEY;
  if (key) headers["X-API-Key"] = key;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FORWARD_TIMEOUT_MS);
  try {
    const upstream = await fetch(`${base}${path}`, {
      method: "POST",
      headers,
      body: raw || undefined,
      signal: controller.signal,
      cache: "no-store",
    });
    const body = await upstream.text();
    const out = new NextResponse(body, {
      status: upstream.status,
      headers: { "Content-Type": upstream.headers.get("content-type") ?? "application/json" },
    });
    const retry = upstream.headers.get("retry-after");
    if (retry) out.headers.set("Retry-After", retry);
    return out;
  } catch (err) {
    const timedOut = err instanceof DOMException && err.name === "AbortError";
    return NextResponse.json({ error: timedOut ? "timeout" : "unreachable" }, { status: timedOut ? 504 : 502 });
  } finally {
    clearTimeout(timer);
  }
}

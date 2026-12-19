/**
 * Shared-password sign-in for the dashboard's write and spend paths.
 *
 * Scope, stated plainly. This gates two things: the server-side proxy to the API's LLM routes
 * (which spend tokens) and the case-action writes. The analytical pages stay public, because
 * they are static pipeline output and a login wall would hide the demo from the people it is
 * for. It is one shared password and a signed cookie. There are no user accounts, no
 * per-user identity, no password reset, no OAuth, and no way to revoke one person without
 * changing the password for everyone (which also signs everyone out, because the cookie is
 * signed with a key derived from it). Right-sized for a demo or a small team; wrong for a
 * multi-tenant product.
 *
 * Environment (server-only; never prefix with NEXT_PUBLIC_):
 *   DASHBOARD_PASSWORD        the shared password. Unset = sign-in is OFF and the gated routes are
 *                             open, which is the default so a fresh checkout works.
 *   DASHBOARD_SESSION_SECRET  at least 32 characters. Required whenever a password is set; with a
 *                             password but no usable secret every gated route fails closed (503)
 *                             rather than falling back to something guessable.
 *
 * Deliberately imports nothing from this app (no "@/" alias) so it can be tested with plain
 * `node --test`.
 */

import { createHash, createHmac, timingSafeEqual } from "node:crypto";

export const COOKIE_NAME = "cerberus_session";
export const SESSION_TTL_SECONDS = 8 * 60 * 60;
const MIN_SECRET_LENGTH = 32;

export type AuthState = "off" | "misconfigured" | "on";

export function authState(env: Record<string, string | undefined> = process.env): AuthState {
  if (!env.DASHBOARD_PASSWORD) return "off";
  const secret = env.DASHBOARD_SESSION_SECRET ?? "";
  return secret.length >= MIN_SECRET_LENGTH ? "on" : "misconfigured";
}

function digest(value: string): Buffer {
  return createHash("sha256").update(value).digest();
}

/** Constant-time comparison. Both sides are hashed first so lengths always match and the time
 * taken does not depend on how much of a guess was right. */
export function passwordMatches(candidate: string, expected: string): boolean {
  return timingSafeEqual(digest(candidate), digest(expected));
}

function mac(payload: string, secret: string): string {
  return createHmac("sha256", secret).update(payload).digest("base64url");
}

/** `<expiry-epoch-seconds>.<hmac>`. The signing key mixes in the password, so changing the
 * password invalidates every existing session. */
export function signSession(nowSeconds: number, secret: string, password: string): string {
  const expiry = String(nowSeconds + SESSION_TTL_SECONDS);
  return `${expiry}.${mac(expiry, `${secret}\u0000${password}`)}`;
}

export function verifySession(value: string | undefined, secret: string, password: string, nowSeconds: number): boolean {
  if (!value) return false;
  const dot = value.indexOf(".");
  if (dot < 1) return false;
  const expiry = value.slice(0, dot);
  const given = value.slice(dot + 1);
  if (!/^\d{1,12}$/.test(expiry)) return false;

  const want = mac(expiry, `${secret}\u0000${password}`);
  const a = Buffer.from(given);
  const b = Buffer.from(want);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return false;
  return Number(expiry) > nowSeconds;
}

export function readCookie(header: string | null, name: string): string | undefined {
  if (!header) return undefined;
  for (const part of header.split(";")) {
    const eq = part.indexOf("=");
    if (eq > 0 && part.slice(0, eq).trim() === name) return part.slice(eq + 1).trim();
  }
  return undefined;
}

export function isSignedIn(request: Request, env: Record<string, string | undefined> = process.env, nowMs = Date.now()): boolean {
  if (authState(env) !== "on") return false;
  const cookie = readCookie(request.headers.get("cookie"), COOKIE_NAME);
  return verifySession(cookie, env.DASHBOARD_SESSION_SECRET!, env.DASHBOARD_PASSWORD!, Math.floor(nowMs / 1000));
}

/** Sliding-window limiter for login attempts. In process memory, so on a serverless host it is
 * per instance and resets on a cold start: it slows guessing, it does not stop a determined
 * distributed attempt. */
export class AttemptLimiter {
  private hits = new Map<string, number[]>();
  private readonly limit: number;
  private readonly windowMs: number;

  constructor(limit = 5, windowMs = 60_000) {
    this.limit = limit;
    this.windowMs = windowMs;
  }

  /** Records an attempt. Returns 0 if allowed, else the seconds to wait. */
  check(identity: string, nowMs = Date.now()): number {
    const recent = (this.hits.get(identity) ?? []).filter((t) => nowMs - t < this.windowMs);
    if (recent.length >= this.limit) {
      this.hits.set(identity, recent);
      return Math.max(Math.ceil((this.windowMs - (nowMs - recent[0])) / 1000), 1);
    }
    recent.push(nowMs);
    this.hits.set(identity, recent);
    return 0;
  }
}

export const loginLimiter = new AttemptLimiter();

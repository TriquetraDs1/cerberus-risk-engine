import { NextResponse } from "next/server";
import {
  COOKIE_NAME,
  SESSION_TTL_SECONDS,
  authState,
  loginLimiter,
  passwordMatches,
  signSession,
} from "@/lib/session";

export async function POST(request: Request) {
  const state = authState();
  if (state === "off") return NextResponse.json({ error: "sign-in is not enabled" }, { status: 404 });
  if (state === "misconfigured") {
    return NextResponse.json({ error: "sign-in is misconfigured" }, { status: 503 });
  }

  const client = request.headers.get("x-forwarded-for")?.split(",")[0].trim() || "local";
  const wait = loginLimiter.check(client);
  if (wait > 0) {
    return NextResponse.json(
      { error: "too many attempts" },
      { status: 429, headers: { "Retry-After": String(wait) } },
    );
  }

  let body: { password?: unknown };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "invalid JSON body" }, { status: 400 });
  }
  if (typeof body.password !== "string" || body.password.length === 0 || body.password.length > 200) {
    return NextResponse.json({ error: "password required" }, { status: 400 });
  }

  if (!passwordMatches(body.password, process.env.DASHBOARD_PASSWORD!)) {
    return NextResponse.json({ error: "incorrect password" }, { status: 401 });
  }

  const token = signSession(
    Math.floor(Date.now() / 1000),
    process.env.DASHBOARD_SESSION_SECRET!,
    process.env.DASHBOARD_PASSWORD!,
  );
  const res = NextResponse.json({ authenticated: true });
  res.cookies.set(COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: "strict",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: SESSION_TTL_SECONDS,
  });
  return res;
}

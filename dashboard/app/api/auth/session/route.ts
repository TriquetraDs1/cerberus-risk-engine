import { NextResponse } from "next/server";
import { authState, isSignedIn } from "@/lib/session";

/** What the UI needs to decide whether to show a sign-in prompt. Never reveals the password. */
export async function GET(request: Request) {
  const state = authState();
  return NextResponse.json({
    required: state !== "off",
    misconfigured: state === "misconfigured",
    authenticated: state === "off" ? true : isSignedIn(request),
  });
}

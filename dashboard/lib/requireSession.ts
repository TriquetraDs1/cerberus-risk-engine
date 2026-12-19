import { NextResponse } from "next/server";
import { authState, isSignedIn } from "./session";

/**
 * Guard for a route that spends tokens or writes state. Returns a response to send back if the
 * request must not proceed, or null to carry on.
 *
 *   sign-in off          -> null (the route is open, as it was before sign-in existed)
 *   misconfigured        -> 503 (a password with no usable secret fails closed)
 *   no valid session     -> 401 with `X-Cerberus-Auth: required`, which is how the client tells
 *                           "sign in" apart from the API itself rejecting a key
 */
export function requireSession(request: Request): NextResponse | null {
  const state = authState();
  if (state === "off") return null;
  if (state === "misconfigured") {
    return NextResponse.json(
      { error: "sign-in is misconfigured: DASHBOARD_SESSION_SECRET must be at least 32 characters" },
      { status: 503 },
    );
  }
  if (isSignedIn(request)) return null;
  return NextResponse.json(
    { error: "sign_in_required" },
    { status: 401, headers: { "X-Cerberus-Auth": "required" } },
  );
}

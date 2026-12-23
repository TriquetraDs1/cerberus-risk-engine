/**
 * Client for the live Cerberus API (the FastAPI service, not this app's own routes).
 *
 * The four analytical pages read static pipeline output and need no backend. These calls
 * are different: dispute drafting and the case copilot are generative and only exist on
 * the running service. They go through this app's own /api/live/* routes, which hold the
 * API key server-side (see lib/liveApiProxy.ts) — a key in browser code is not a secret.
 * Every surface that uses them has to handle the states honestly rather than assuming a
 * healthy API:
 *
 *   unconfigured — no API URL on the server. Not an error; the dashboard is deliberately
 *                  deployable on its own.
 *   cold         — the free tier sleeps after 15 minutes and takes ~50s to wake. The UI
 *                  must say that rather than looking hung.
 *   unreachable  — down or refused.
 *   rate limited — the API caps LLM calls per minute; the UI says so and when to retry.
 */

// A public flag, not a secret: it only tells the UI to show the live features. The old
// NEXT_PUBLIC_API_BASE_URL still counts, so an existing deployment keeps working untouched.
export const apiConfigured =
  process.env.NEXT_PUBLIC_LIVE_API === "1" || Boolean(process.env.NEXT_PUBLIC_API_BASE_URL);

// Longer than a normal fetch timeout on purpose: a sleeping free-tier instance genuinely
// needs this long, and aborting at 10s would report "unreachable" for a service that is
// merely waking up.
const COLD_START_TIMEOUT_MS = 65_000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly kind: "unconfigured" | "timeout" | "http" | "network" | "rate_limited" | "unauthorized",
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  if (!apiConfigured) {
    throw new ApiError(
      "The live API isn't configured for this deployment. Set CERBERUS_API_URL on the server to enable it.",
      "unconfigured",
    );
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), COLD_START_TIMEOUT_MS);

  try {
    const res = await fetch(`/api/live${path}`, {
      method: "POST",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });

    if (!res.ok) {
      // The dashboard's own sign-in, not the API rejecting a key: the proxy marks it.
      if (res.status === 401 && res.headers.get("x-cerberus-auth") === "required") {
        throw new ApiError("Sign in to use the live features.", "unauthorized", 401);
      }
      if (res.status === 503) {
        throw new ApiError("The live API isn't configured for this deployment.", "unconfigured", 503);
      }
      if (res.status === 429) {
        const wait = Number(res.headers.get("retry-after"));
        throw new ApiError(
          `Too many requests to the model right now${wait > 0 ? `; try again in ${wait}s` : ""}.`,
          "rate_limited",
          429,
        );
      }
      if (res.status === 504) {
        throw new ApiError(
          "The API didn't respond in time. A free-tier instance sleeps after 15 minutes idle; try once more to wake it.",
          "timeout",
          504,
        );
      }
      if (res.status === 401 || res.status === 403) {
        throw new ApiError("The API rejected this dashboard's key. Check CERBERUS_ANALYST_KEY on the server.", "http", res.status);
      }
      const detail =
        res.status === 404
          ? "The API couldn't find or reconstruct that decision."
          : `The API returned ${res.status}.`;
      throw new ApiError(detail, "http", res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(
        "The API didn't respond in time. A free-tier instance sleeps after 15 minutes idle; try once more to wake it.",
        "timeout",
      );
    }
    throw new ApiError(
      "Couldn't reach the API. It may be asleep or down.",
      "network",
    );
  } finally {
    clearTimeout(timer);
  }
}

export interface DisputeResponse {
  transaction_id: string;
  draft: string;
  reason_codes: string[];
  source: "llm" | "template";
  // "audit_log" when the API scored this transaction itself, "supplied" when the
  // dashboard passed the decision. Queue rows are produced offline by the export
  // script, so they are the second case, and the UI says so.
  facts_from: "audit_log" | "supplied";
}

export interface DisputeFacts {
  decision: string;
  risk_score: number;
  segment: string;
  amount: number;
  account_id: string;
  reason_codes: string[];
  ring_id: string | null;
  timestamp?: string;
}

export interface CopilotResponse {
  ring_id: string;
  answer: string;
  n_members: number;
  source: "llm" | "template";
}

export const draftDispute = (transactionId: string, facts?: DisputeFacts) =>
  post<DisputeResponse>(`/dispute/${encodeURIComponent(transactionId)}`, facts);

export const askCopilot = (ringId: string, messages: { role: "user" | "assistant"; content: string }[]) =>
  post<CopilotResponse>(`/copilot/${encodeURIComponent(ringId)}`, { messages });

export interface AskResponse {
  answer: string;
  source: "llm" | "offline" | "guardrail";
  model: string | null;
  tools: string[];
  sources: string[];
  flags: string[];
  cached: boolean;
}

export const askCerberus = (messages: { role: "user" | "assistant"; content: string }[]) =>
  post<AskResponse>("/ask", { messages });

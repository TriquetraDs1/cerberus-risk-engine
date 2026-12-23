# Security model

What the API protects, how, and what it leaves unprotected. Written so a reviewer can check
each claim against `src/cerberus/serving/auth.py` and `tests/test_auth.py`.

## Scope

Cerberus is a research prototype on synthetic data. There is no real customer data and no real
money. The security work is aimed at the one thing a public deployment can lose that costs
something: **LLM tokens** spent through `/dispute` and `/copilot`, plus the read access to the
audit trail and the operational controls.

The red-team harness is defensive: it only attacks its own locally loaded models with
synthetic rings and has no code path to anything else.

## Roles

| Role | Routes | Intended caller |
| --- | --- | --- |
| *(none)* | `GET /health` | a load balancer probe |
| `service` | `POST /score`, `GET /metrics` | the payments backend, a Prometheus scrape |
| `analyst` | everything `service` can, plus `GET /explain/{id}`, `GET /audit/recent`, `POST /dispute/{id}`, `POST /copilot/{ring}` | a person reviewing cases, or the dashboard's server |
| `admin` | everything above, plus `POST /admin/graph-status` | an operator |

Each role is a superset of the one before it. A valid key with too low a role gets `403`; a
missing or wrong key gets `401` with a `WWW-Authenticate: Bearer` header.

## How keys work

- Configured by environment variable, one comma-separated list per role
  (`CERBERUS_SERVICE_KEYS`, `CERBERUS_ANALYST_KEYS`, `CERBERUS_ADMIN_KEYS`). Two values in a
  list let a key be rotated with no downtime: add the new one, move callers, remove the old one.
- Sent as `X-API-Key: <key>` or `Authorization: Bearer <key>`.
- Read from the environment on every request, so rotation needs no restart.
- Compared with `hmac.compare_digest` against **every** configured key, with no early exit on a
  match, so response time does not reveal which role or how much of a guess was right. A test
  (`test_comparison_is_constant_time_and_does_not_stop_at_a_match`) fails if that is changed to
  short-circuit.
- Never logged and never echoed in a response. Logs carry the first 8 hex characters of the key's
  SHA-256, which is enough to tell callers apart.

## Open mode and how to avoid it by accident

With no keys configured the API is **open**, exactly as it was before this was added, so a fresh
checkout and the local demo need no setup. That is also the dangerous default, so:

- `/health` reports `"auth": "open"` or `"auth": "enforced"`, which a deploy check can assert.
- A warning is logged at startup when open.
- `CERBERUS_AUTH_REQUIRED=1` makes the service refuse to start without keys. Set it once the keys
  exist; set before them it fails the deploy.
- The hosted Docker image sets `CERBERUS_PUBLIC=1`. While no keys are configured, that image never calls a
  paid model, so a stranger cannot spend the owner's credits. Answers fall back to templates and data.

## Rate limiting

`/explain`, `/dispute` and `/copilot` are limited to 20 calls per minute per key (`CERBERUS_LLM_RATE_PER_MIN`),
returning `429` with `Retry-After`. In open mode every caller shares one bucket, so the limit
becomes a global ceiling on token spend even before keys are set.

The limiter is a sliding window held in process memory: it is **per worker** (N workers allow N
times the limit) and resets on restart. It bounds the damage from a leaked key or a runaway
client. It is not fair-share scheduling and it is not a defence against a distributed flood.

## Ask Cerberus

`POST /ask` accepts any role and rate-limits like the other model routes. The role decides which
tools the assistant may run, enforced when the tool executes and not only in what the model is
offered: a `service` key gets documentation and aggregate results, never individual transactions.
Every tool reads; there is none that changes anything, which is what bounds a prompt injection.
`GET /ask/traces` is admin-only and stores the first 200 characters of each question. With an
`ANTHROPIC_API_KEY` set, tool results (transaction and account identifiers included) are sent to
Anthropic. The full account is in [ASSISTANT.md](ASSISTANT.md).

## The dashboard

The dashboard's dispute and copilot panels call its own `/api/live/*` routes, which forward to the
API server-side and attach the analyst key from a server-only variable. A key placed in a
`NEXT_PUBLIC_` variable would be readable by anyone, which is why the browser does not call the
API directly. The proxy also validates the id, caps the request body at 32 KB, and sets a timeout.

**Sign-in.** With `DASHBOARD_PASSWORD` and `DASHBOARD_SESSION_SECRET` (32+ characters) set, the
two routes that spend tokens or write state, `/api/live/*` and `POST /api/case-actions`, require a
signed session cookie. The analytical pages stay public: they are static pipeline output, and a
login wall would hide the demo from the people it is for. Mechanics:

- One shared password, compared in constant time (both sides hashed first, so length does not leak).
- On success a cookie `<expiry>.<HMAC-SHA256>` is issued: `HttpOnly`, `SameSite=Strict`, `Secure` in
  production, 8 hours. The signing key mixes in the password, so **changing the password signs
  everyone out**, which is the only revocation there is.
- 5 login attempts per minute per client address (`429` with `Retry-After`). In-process, so on a
  serverless host it is per instance and resets on a cold start.
- Unset password means sign-in is off and those routes are open, as before. A password with no
  usable secret fails closed (`503`) rather than falling back to anything guessable.
- A signed-out click on a live feature shows an inline password prompt and, once signed in, runs the
  action the person was attempting.

## What this does not protect

- **Sign-in is one shared password, not per-user access.** Everyone who knows it is the same
  identity: case actions are recorded as "demo-analyst" whoever made them, there is no password
  reset, no OAuth or SSO, no MFA, and no way to remove one person without changing the password for
  all. If `DASHBOARD_PASSWORD` is not set the live routes are open (the API-side per-key rate limit
  then bounds token spend). The analytical pages are public by design.
- **Keys and the shared password identify a caller, not a person.** There are no user accounts, no
  per-user audit identity and no scopes finer than the three roles.
- **No key issuance or revocation service.** Rotating or revoking a key means changing an
  environment variable on the host.
- **No transport security of its own.** TLS comes from the host (Render and Vercel provide it).
  Run behind HTTPS or the keys travel in the clear.
- **The case-actions API route is unauthenticated unless the dashboard password is set** (see above), and writes a JSON file. On a read-only
  serverless filesystem it likely fails to persist; this has not been verified on the deployed
  site and is not a security boundary.
- **Prompt injection into the LLM layer** is mitigated by design rather than defended in depth:
  the LLM never changes a decision, it only writes prose about one, and every LLM route has a
  deterministic template fallback. A hostile input can make the prose worse, not move a decision.
- **The synthetic data is not a threat model for real fraud.** See `MODEL_CARD.md` for what the
  detection numbers do and do not show.

## Verified how

`tests/test_auth.py` covers 401/403/200 for every role on every protected route of the real app,
the constant-time property, key rotation, the Bearer form, the rate limit and its per-key
isolation, and the refuse-to-start guard. Two of those tests were confirmed to fail when the
behaviour they guard is deliberately broken. The proxy was exercised end to end against a running
API with keys enforced: the key does not appear in any page or client script, the fourth LLM call
in a minute returns 429 and the UI shows a plain retry message, an unsafe id is rejected, and an
oversized body returns 413. The sign-in was exercised the same way against a running dashboard:
signed-out requests to the gated routes get 401, a wrong password 401, a forged cookie 401, a right
password sets an `HttpOnly`, `SameSite=Strict` cookie that unlocks the proxy and case actions, logout
clears it, rapid repeated attempts are rate limited, and neither the password nor the secret appears
in any page or client script. In the browser a signed-out click showed the prompt and signing in
re-ran the draft. `dashboard/tests/session.test.ts` (10 tests, run in CI) covers the cookie logic,
and three of its properties (expiry, password-bound signing key, signature check) were confirmed to
fail when deliberately broken.

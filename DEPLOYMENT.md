# Deploying Cerberus — frontend, backend, and the LLM layer

## What the three pieces are, and how coupled they are today

| Piece | What it is | Needs at runtime |
|---|---|---|
| **Frontend** | `dashboard/` — Next.js analyst console | The static JSON in `dashboard/public/data/` (committed). Nothing else. |
| **Backend** | `cerberus.serving.app` — FastAPI `/score`, `/explain/{id}`, `/health`, `/metrics`, `/audit/recent`, `/admin/graph-status` | Model artifacts on disk (`models/`, `reports/decision_layer.json`, `data/processed/*.csv`). SQLite audit log. |
| **AI / LLM** | `cerberus.llm` — decision narration | Nothing to run the template path. `ANTHROPIC_API_KEY` for LLM-written text. |

**How coupled they are:** the four analytical pages (queue, ring graph, calibration,
adversarial report) render *offline export* data produced by
`scripts/export_dashboard_data.py` and need no backend at all. Two panels do call the live
API — dispute drafting in the transaction drawer and the case copilot on the ring page —
and both render an honest "not connected" note when it isn't configured. So the two halves
still deploy independently (Path A); connecting them is optional and additive.

---

## Path A — deploy the three pieces live (recommended before 2026-09-05, ~30 min)

Keeps the current architecture. Gets you a clickable dashboard URL and a live API URL for
the video. Loosely coupled, exactly as designed.

### A1. Frontend → Vercel

The dashboard has all the JSON it needs committed in `public/data/`, so it deploys with
**zero backend and zero env vars**.

- **Dashboard UI:** vercel.com → Add New → Project → import `TriquetraDs1/cerberus-risk-engine`
  → **set Root Directory to `dashboard`** → framework auto-detects Next.js → Deploy.
- **Or CLI:** `cd dashboard && npx vercel` then `npx vercel --prod`.

`/` and `/rings` are `force-dynamic`, so they run as serverless functions (Vercel handles
this automatically — a plain static export would break them). The `/api/case-actions`
route writes to a local file, which is **ephemeral on serverless** — escalate/dismiss will
appear to work within a session but won't persist across cold starts. Fixing that is
Path B / roadmap C1.

### A2. Backend → Render (or Railway / Fly)

The API needs model artifacts. The `serving-standalone` Docker target (the Dockerfile's
last stage) **bakes them in at build time** — training runs on the build machine, and the
running container only loads a ~1 MB booster, so it stays well under a 512 MB free-tier
RAM limit and boots instantly.

- **Render Blueprint:** `render.yaml` is in the repo. Render → New → Blueprint → pick this
  repo → it creates a Docker web service on the free plan with a `/health` check.
- **Render manual:** New → Web Service → this repo → Runtime **Docker** → deploy.
- **Then set env vars** (Render → your service → Environment):
  - `ANTHROPIC_API_KEY` — has no effect until the access keys in the next section are set. Enables LLM narration on `/explain`, dispute drafts, the case copilot and
    Ask Cerberus. Without it, templates and raw data are shown. Every call is billed; read
    `docs/ASSISTANT.md` (what leaves the server) first.
  - `CERBERUS_CORS_ORIGINS` — set this to your Vercel URL (e.g. `https://cerberus-xyz.vercel.app`)
    only if you do Path B. Leave unset for Path A.

**Free-tier gotchas:**
- The service spins down after ~15 min idle; next request has a ~50 s cold start (just the
  container, no pipeline). **Hit the URL once a few minutes before you present.**
- The SQLite audit log lives in the container's ephemeral filesystem — it resets on every
  deploy/restart. Fine for a demo. Persistence = roadmap C2 (Postgres) or a Fly.io volume.
- The baked image serves the **baseline** model (the adversarial harness is skipped at
  build). `/score` and `/explain` need nothing more. To serve the hardened model instead,
  add `run_adversarial_harness.py --min-recovery -1.0` to that `RUN` in the Dockerfile.

### Alternative: Hugging Face Spaces (16 GB RAM free, no card)

Best free option for the ML stack. Create a **Docker** Space, then:
- Point it at this repo, or add the repo as a remote and push.
- In the Space's `README.md` YAML frontmatter set `app_port: 8000` (Spaces serve on 7860
  by default; the API listens on `${PORT:-8000}`), or set a `PORT` space variable to 7860.
- Space **Settings → Variables and secrets**: add `ANTHROPIC_API_KEY` as a secret.
- The Space builds the Dockerfile's last stage (`serving-standalone`) automatically.
- Free Spaces sleep after 48 h idle (much longer than Render's 15 min).

**Railway:** Deploy from repo → reads the `Dockerfile` → add the env vars. Free trial
credit only, then paid. **Fly.io:** `fly launch`, `fly deploy`, `fly secrets set
ANTHROPIC_API_KEY=…`; add a volume + `[mounts]` for a persistent `data/`. Also trial
credit, then paid.

### A3. LLM layer

Nothing to deploy — it's in the backend. Setting `ANTHROPIC_API_KEY` on the backend host
(A2) is the whole step. `GET /explain/{id}` then returns `narration_source: "llm"`.

To also get LLM-written text into the dashboard's static `queue.json` (Path A keeps it
static): run the export locally with the key set, commit the result:
```bash
export ANTHROPIC_API_KEY=…
pip install -e ".[llm]"
python scripts/export_dashboard_data.py     # prints "(llm mode)"
git add dashboard/public/data/queue.json && git commit -m "queue: LLM-written explanations"
```

### A4. Verify

```bash
curl https://<your-render-url>/health
curl -X POST https://<your-render-url>/score -H 'content-type: application/json' -d '{
  "transaction_id":"t1","account_id":"a1","device_id":"d1","ip":"i1",
  "card_fingerprint":"c1","amount":1899,"timestamp":"2026-06-01T02:15:00","segment":"travel_luxury"}'
curl https://<your-render-url>/explain/t1
```
Open the Vercel URL, click a `block` row, confirm the drawer + Summary render.

---

## Connecting the dashboard to the live API (optional)

The four analytical pages never need a backend. Two panels do: **Draft dispute evidence**
in the transaction drawer, and the **case copilot** on the ring page. Without an API they
render an honest note saying so, which is a supported deployment — nothing breaks.

The browser never talks to the API directly. It calls the dashboard's own `/api/live/*`
routes, which forward to the API from the server and hold the API key there (a key in browser
code is visible to anyone, so it cannot live in a `NEXT_PUBLIC_` variable). That also means the
API needs no CORS setting for the dashboard.

To enable them:

1. **Render** (the API) → Environment → add three keys, each a long random string
   (`python -c "import secrets; print(secrets.token_urlsafe(32))"`):
   `CERBERUS_SERVICE_KEYS`, `CERBERUS_ANALYST_KEYS`, `CERBERUS_ADMIN_KEYS`. Once those
   exist, also set `CERBERUS_AUTH_REQUIRED=1` so the service refuses to start if the keys ever go
   missing (set it first and the deploy fails, because there are no keys yet). Without keys the
   API runs **open** and `/health` says `"auth": "open"`.
2. **Vercel** (the dashboard) → Settings → Environment Variables:
   `CERBERUS_API_URL` = `https://cerberus-api-eocy.onrender.com`,
   `CERBERUS_ANALYST_KEY` = the same value as the analyst key from step 1 (server-only; do
   not prefix it with `NEXT_PUBLIC_`), and `NEXT_PUBLIC_LIVE_API` = `1` → redeploy.

3. **Optional, Vercel: a sign-in for the live features.** Add `DASHBOARD_PASSWORD` (the shared
   password) and `DASHBOARD_SESSION_SECRET` (`python -c "import secrets; print(secrets.token_urlsafe(48))"`,
   at least 32 characters). Both server-only. With these set, the LLM panels and case actions ask for
   the password; the analytical pages stay public. Without them those routes are open and the
   per-key rate limit is the only cap on token spend. Changing the password signs everyone out.

An existing deployment that only has `NEXT_PUBLIC_API_BASE_URL` keeps working: the proxy falls
back to it, and sends no key, which an open API accepts.

Check it from outside once both are set:

```bash
curl -s https://cerberus-api-eocy.onrender.com/health                 # "auth":"enforced"
curl -s -o /dev/null -w "%{http_code}\n" https://cerberus-api-eocy.onrender.com/audit/recent   # 401
```

**What this protects, and what it does not.** The three roles are `service` (`/score`,
`/metrics`), `analyst` (adds `/explain`, `/audit/recent`, `/dispute`, `/copilot`) and `admin`
(adds `/admin/*`); `/health` is open. LLM routes are capped at 20 calls a minute per key
(`CERBERUS_LLM_RATE_PER_MIN`), so a leaked analyst key can spend a bounded amount of tokens.
With step 3 the dashboard's live features need a shared password; without it anyone who can open
the page can use the proxy, and the protection is only that the key never reaches a browser and
the cap bounds the spend. Either way it is one shared identity, not per-user access. See
`docs/SECURITY.md`.

**Before demoing either panel, wake the API.** The free tier sleeps after 15 minutes and
takes ~50 seconds to start. The panels say so rather than appearing hung, but a judge
watching a spinner for a minute has already moved on:

```bash
curl https://cerberus-api-eocy.onrender.com/health
```

**Why the dispute panel sends the decision with the request:** the review queue is
generated offline by `scripts/export_dashboard_data.py`, so the live service has no
record of those transactions. `/dispute` accepts the decision in the request body for
exactly this case, and the response's `facts_from` field states whether the facts came
from the service's own audit log (`audit_log`) or from the caller (`supplied`). A dispute
submission should never blur those two.

---

## Path B — wire them into one full-stack app (post-deadline)

This is the "real" integrated system. It's days of work and most of it is already scoped
in `IMPLEMENTATION_ROADMAP.md` (Phase 3, C1–C2). Do it after the submission.

### B1. Let the browser call the API
- Done, differently from this sketch: the dashboard proxies server-side through
  `/api/live/*` (see "Connecting the dashboard to the live API" above), so no CORS setting
  or browser-visible key is needed. `CERBERUS_CORS_ORIGINS` remains for anyone who wants to
  call the API from a browser directly.

### B2. Add live surfaces (don't convert the analytical pages)
The queue / ring-graph / calibration / adversarial pages render pipeline *analysis* — they
stay export-driven. Integration means **adding** live surfaces next to them:
- A "Score a transaction" form component → `POST ${API}/score` → render decision, reason
  codes, cost basis, and the `/explain` summary.
- An "Audit log" view → `GET ${API}/audit/recent`.
- Wire the drawer's Summary to call `${API}/explain/{id}` live instead of reading the
  baked `explanation` field.

### B3. Unify state and persistence
- **Case actions** (roadmap **C1**): replace the Next.js local-file route
  (`dashboard/app/api/case-actions/`, `lib/caseActions.ts`) with backend endpoints and a
  `case_actions` table in the audit DB. Removes the "ephemeral on serverless" problem.
- **Persistence** (roadmap **C2**): swap SQLite for Postgres behind `serving/audit.py`
  (Render and Railway both offer a managed Postgres add-on), or attach a Fly.io volume to
  keep the SQLite file.

### B4. One-container option
If you'd rather ship frontend + backend as a single deployable: `next build && next
export` won't work (the `force-dynamic` pages), so run the Next.js server and FastAPI
behind one reverse proxy (nginx/Caddy) in a compose stack, or use Next.js
`rewrites` to proxy `/api/*` to the FastAPI service. This is roadmap C6 territory and only
worth it at real volume.

---

## TL;DR

- **Before Sept 5:** Path A. Vercel for `dashboard/` (root dir = `dashboard`, no env),
  Render Blueprint (`render.yaml`) for the API, set `ANTHROPIC_API_KEY`. Warm the API
  before you present.
- **After Sept 5:** Path B, following `IMPLEMENTATION_ROADMAP.md` Phase 3.

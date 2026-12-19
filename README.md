# Cerberus — an adversarially-hardened transaction risk engine

**A fraud detector that attacks itself.** A cost-sensitive risk model, a graph-based fraud-ring
detector, and a red-team harness that tries to evade both — then retrains on whatever got through.

[![CI](https://github.com/TriquetraDs1/cerberus-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/TriquetraDs1/cerberus-risk-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

`Python` · `LightGBM` · `NetworkX` + GNN · `FastAPI` · `Docker` · `Next.js 16` dashboard · 85 tests · CI regression gate

**Live:** [analyst dashboard](https://cerberus-risk-engine.vercel.app) · [API docs](https://cerberus-api-eocy.onrender.com/docs)
(the API is on a free tier that sleeps when idle, so the first request can take about a minute, and
it serves the baseline model; the hardened one needs the harness run).

![Per-transaction recall under attack: not hardened, hardened with the attack family held out, and hardened on it](docs/assets/hero.png)

### Results that matter

Per-transaction recall of the point-risk model, before the attack, under the attack the harness
found, and after retraining on it. The last two columns are what the first three leave out.

| Attack the harness ran | Before | Under attack | After hardening | …if that attack family was *held out* of training | Does the ring detector catch the ring? |
|---|---|---|---|---|---|
| **Identity rotation** (ring rotates devices) | 100% | 12% | 100% | **54%** (33–96) | **No — 0% under attack, hardened or not** |
| **Amount structuring** (split into sub-threshold amounts) | 100% | 0% | 100% | **44%**¹ (37–54) | Yes |
| **Slow ramp** (ring stretches its burst over time) | 100% | 12.5% | 100% | **98%** (94–100) | Yes |

The first three columns are one harness run. The held-out column is a 3-seed mean from
`scripts/audit_hardening.py`, with the min–max in brackets. Averaged over those same 3 seeds the
*unhardened* model reaches 36% (0–77), 11% and 8% under the three attacks, so a single search is noisy.
¹ The held-out structuring model trained on 22% as many adversarial rows as the others, so part of
that number is training volume rather than novelty.

**Read the table honestly.** Retraining on an attack recovers it fully, but that is the same attack
family the model just trained on. Against a family it never saw, hardening transfers unevenly: almost
completely to slow ramp (8% → 98%), partly to identity rotation (11% → 54%, with a wide spread), and not
demonstrably to structuring (36% → 44%, inside the search's own noise). Identity rotation shows why
per-transaction recall alone flatters: every transaction in the ring is caught (100%) and the ring is
still not found (0%).

**Hardening costs almost nothing on clean traffic once each model has its own thresholds.** Scored
on held-out legitimate and fraudulent traffic, with thresholds fitted for each model on a separate
calibration split, the hardened model ranks the same as the baseline (ROC-AUC difference +0.002, 95% CI
−0.004 to +0.008; PR-AUC −0.001, −0.014 to +0.009) and puts 150 transactions per 1,000 in front of an
analyst against the baseline's 152, at a total cost of 67,345 against 69,051. No interval is computed for
those last two, so read them as roughly equal. An earlier version of this audit reported +28% analyst
load and +6.3% cost; that came from scoring the hardened model at thresholds tuned in-sample on the
baseline, and it disappeared when both models were fitted the same way. The API now loads the decision
layer that matches the model it serves.

Segmented threshold routing saves **12.9%** against one global threshold when each segment's threshold
is fitted on a separate calibration split and scored on the test split (95% CI 0.6 to 24.9%; 30–133 fraud
positives per segment; digital subscription loses 4.6% to the global threshold). The decision layer used
to fit thresholds on the rows it scored and reported 21.8%; the audit's own two-fold check of the same
rows gives 4.0%. The honest reading is a saving that is positive and poorly pinned down.
Ring detection: 0.8863 ROC-AUC (GNN) · 69.1% ring recovery (Louvain).

**Known limitation, stated plainly:** the ring detector can't be hardened the way the point-risk
model can. Identity rotation still defeats ring *recovery* even when every transaction in the ring
is individually caught. [MODEL_CARD.md](MODEL_CARD.md) documents this, and records an earlier
ROC-AUC of 1.0000 that turned out to be a leak in the generator rather than a result. The story of
how that was caught: [My GNN scored 1.0000. A one-line rule scored the same.](docs/WRITEUP_GNN_PERFECT_SCORE.md)

### The analyst console

<table>
<tr>
<td width="50%"><img src="docs/assets/dashboard-queue.png" alt="Review queue: every held-out transaction with its score, routing decision and top reason"></td>
<td width="50%"><img src="docs/assets/dashboard-rings.png" alt="Ring network: the entity-link graph with Louvain-detected communities and the household false-positive rate"></td>
</tr>
<tr><td align="center">Review queue</td><td align="center">Ring network</td></tr>
</table>

The Adversarial page puts the headline chart and the audit that qualifies it on one screen:
[full-page screenshot](docs/assets/dashboard-adversarial.png).

### How it fits together

```mermaid
flowchart LR
  G["Synthetic generator<br/>4 segments, 4 ring shapes, households"] --> F["Features<br/>19 columns"]
  F --> P["Point-risk model<br/>LightGBM + isotonic calibration"]
  G --> L["Ring detector<br/>Louvain + behavioural filter"]
  P --> D["Decision layer<br/>per-segment cost thresholds<br/>approve / review / block"]
  L --> D
  S["Sequence GRU<br/>escalate-only"] -.-> D
  N["GNN<br/>second opinion"] -.-> D
  D --> A["FastAPI /score<br/>reason codes, audit log, metrics"]
  A --> U["Analyst dashboard<br/>queue, rings, case actions"]
  A -.-> M["LLM narration<br/>never changes a decision"]
  H["Red-team harness<br/>attacks only its own sandbox"] -- "attacks" --> P
  H -- "attacks" --> L
  H -- "retrains on what evaded" --> P
```

Dotted lines are advisory: the sequence model can only escalate a decision, the GNN is a second
opinion beside Louvain, and the LLM writes prose about a decision that was already made.

### Performance

`/score` p95 is about 9 ms for a single caller and 80–84 ms at 8 concurrent callers, against the
200 ms requirement, measured on one laptop with a single worker. It was 212–278 ms at 8 callers until
an SQLite journal-mode change fixed write contention in the audit log. Method, ranges and what the
numbers do not show: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Security

The API has three role-scoped keys (`service`, `analyst`, `admin`), compared in constant time, with a
per-key rate limit on the two LLM routes. The dashboard reaches those routes through a server-side
proxy so the key never touches a browser, and an optional shared-password sign-in gates that proxy and the
case actions (the analytical pages stay public). With no keys set the API runs open and `/health` says so.
What this does and does not protect, including that it is one shared identity rather than user accounts:
[docs/SECURITY.md](docs/SECURITY.md).

### Run it

```bash
pip install -r requirements.txt && pip install -e .
python scripts/generate_data.py && python scripts/train_baseline.py
python scripts/run_adversarial_harness.py    # the headline table above
uvicorn cerberus.serving.app:app --reload    # POST /score
```

Full setup, including the optional LLM narration layer, is in [Quickstart](#quickstart) below.

<details>
<summary><b>Internal docs — design, model card, deployment, roadmap</b></summary>

> **Where to start**
>
> | You want to | Read |
> |---|---|
> | Pick the project back up | [HANDOFF.md](HANDOFF.md) — status, run commands, decisions not to undo |
> | Understand the design | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
> | Know what the model can and can't do | [MODEL_CARD.md](MODEL_CARD.md) |
> | Retrain or change the model | [docs/TRAINING.md](docs/TRAINING.md) — runbook + testing |
> | See what was tried and what it found | [docs/EXPERIMENT_ADVANCED_TRAINING.md](docs/EXPERIMENT_ADVANCED_TRAINING.md) |
> | Deploy it | [DEPLOYMENT.md](DEPLOYMENT.md) |
> | Know what to build next | [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) |
> | See how fast `/score` is, and why | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
> | Check what the API protects | [docs/SECURITY.md](docs/SECURITY.md) |
> | Read the story behind the GNN's perfect score | [docs/WRITEUP_GNN_PERFECT_SCORE.md](docs/WRITEUP_GNN_PERFECT_SCORE.md) |
> | Work on the dashboard's design | [DESIGN.md](DESIGN.md), [PRODUCT.md](PRODUCT.md) |

</details>

> **Scope and guardrail, stated up front:** Cerberus is a **defensive** fraud-detection
> research project. The "adversarial" component in this repo is a red-team harness that
> attacks **only its own sandboxed synthetic model** to generate hardening data for that
> same model. Nothing in this repo is offense-capable: there is no real-world evasion
> tooling, no code that targets Razorpay or any third-party system, and no exploit code of
> any kind. Every dataset used is either public (Kaggle) or synthetically generated by this
> repo's own generator. If any file here reads as ambiguous on this point, treat this
> paragraph as the authoritative scope statement.

## What this is

A transaction-risk engine built around a simple thesis: static fraud thresholds get
reverse-engineered by fraud rings within weeks. A model that only reports precision/recall
on a public dataset never demonstrates that it survives contact with an adaptive fraud
ring. Cerberus does three things most submissions in this space don't:

1. **Scores individual transactions** with a cost-sensitive point-risk model (not an
   accuracy-maximizing one — a false positive and a false negative do not cost the same,
   and the threshold reflects that).
2. **Detects coordinated fraud rings** via an entity-link graph (shared device / IP / card
   / address) and community detection — not just point-in-time scoring.
3. **Red-teams itself.** A synthetic adversary tries to evade the detector (amount
   structuring, identity rotation, slow-ramp ring behavior), we measure how much recall
   decays under each attack, and we hardened the model in response. That loop, with a
   before/after recall-decay number, is the actual submission — not the classifier.

Named for the three-headed guard dog: three detection layers (point-risk, ring, harness)
guarding one gate.

## Why not just a classifier

See `docs/ARCHITECTURE.md` for the full writeup, but the short version: a tabular
classifier on a public Kaggle dataset is table stakes, not a differentiator. Every honest
metric it produces has already been produced by a hundred tutorials. The differentiator
here is the closed loop — build a detector, attack it, measure the damage, fix it, prove
the fix — because that is the actual lifecycle a production fraud team lives in, and it's
the one thing a red-team background is directly useful for building.

## Project layout

```
cerberus-risk-engine/
├── src/cerberus/
│   ├── data/          # dataset loading + synthetic ring injection [done]
│   ├── features/       # velocity, amount z-score, entity-link features [done]
│   ├── detection/       # point-risk model (LightGBM) + ring detector (Louvain) [done]
│   ├── decision/        # cost matrix, threshold optimization, 3-way routing (Day 4)
│   ├── adversarial/      # evasion strategies + adaptive search + hardening loop [done]
│   ├── serving/         # FastAPI /score, audit log (SQLite), Prometheus metrics [done]
│   └── common/          # shared config/paths (pydantic-settings)
├── scripts/            # CLI entry points: generate_data, detect_rings, train_baseline,
│                       #   export_dashboard_data (+ run harness / serve, later days)
├── data/raw/            # put a Kaggle creditcard.csv here if you have one (optional)
├── data/processed/       # generated synthetic datasets land here (gitignored)
├── models/             # trained model artifacts (gitignored)
├── reports/            # baseline_metrics.json, ring_detection_report.json [done];
│                       #   figures/ for the Day 5-6 recall-decay plot — your best slide
├── dashboard/           # Next.js analyst console: Review Queue, Ring Network,
│                       #   System Health — reads real pipeline output, zero mocks [done]
├── docs/ARCHITECTURE.md   # full system design + trade-off analysis
├── MODEL_CARD.md         # intended use, training data, known limitations
├── Dockerfile / docker-compose.yml   # one-command reproducible pipeline
└── tests/
```

## Quickstart

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\Activate.ps1 in PowerShell
pip install -r requirements.txt
pip install -e .
# optional: the A1 narration layer. Without it, explanations fall back to a
# deterministic template. With it, set ANTHROPIC_API_KEY for LLM-written summaries.
pip install -e ".[llm]"

# Day 1-2: synthetic data + calibrated baseline point-risk model
python scripts/generate_data.py
python scripts/train_baseline.py

# Day 3: Louvain ring detector, validated against ground truth
python scripts/detect_rings.py

# Day 4: per-segment cost matrix + 3-way routing thresholds
python scripts/build_decision_layer.py

# Day 5-6: attack the model, harden it, prove the recovery — takes ~1-2 min
python scripts/run_adversarial_harness.py

# Export real pipeline output as JSON for the dashboard (no mock data)
python scripts/export_dashboard_data.py

# Optional: validate the ring detector's false-positive rate against real entity-sharing.
# Needs IEEE-CIS train_transaction.csv in data/raw/ (creditcard.csv cannot be used — it
# has no card/device/address fields, so no entity graph can be built from it).
python scripts/validate_rings_real_data.py
```

Or with Docker: `docker compose run pipeline` runs the same pipeline end-to-end into
`./data`, `./models`, `./reports`.

Then the analyst dashboard:
```bash
cd dashboard
npm install
npm run dev   # http://localhost:3000
```

And the live `/score` API (Day 7):
```bash
uvicorn cerberus.serving.app:app --reload   # http://localhost:8000
# or: docker compose up serving

curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "transaction_id": "txn_1", "account_id": "acct_1", "device_id": "dev_1",
  "ip": "ip_1", "card_fingerprint": "card_1", "amount": 1899.0,
  "timestamp": "2026-06-01T02:15:00", "segment": "travel_luxury"
}'
curl localhost:8000/health
curl localhost:8000/metrics
curl localhost:8000/audit/recent
curl localhost:8000/explain/txn_1                                   # plain-English summary of a scored txn
curl -X POST "localhost:8000/admin/graph-status?status=degraded"   # demo the degraded path
```

If you drop a Kaggle `creditcard.csv` into `data/raw/`, the loader blends its base rate
into the synthetic generator instead of using a fully synthetic baseline — see
`src/cerberus/data/loader.py`. This is optional; the pipeline runs end-to-end without it.

## Honest limitations (read this before the panel does)

- Fraud rings are synthetic, and the adversary attacking the model is also code we wrote.
  This validates robustness to *known* evasion classes, not a real-world adversarial
  guarantee. A production version needs real labeled fraud and an actual red-team process,
  not a script.
- Louvain community detection is validated against synthetic ground truth; the honest
  false-positive story (legitimate users who share a device, e.g. family members) needs to
  be checked against the non-fraud portion of a real dataset — see `docs/ARCHITECTURE.md`.
- Chargebacks land 30–90 days after the transaction in reality; this repo does not model
  that label lag.
- Authentication identifies callers, not people: three shared-secret API roles and one shared dashboard
  password, no user accounts, SSO or per-user audit identity. Fine for service-to-service use, not for a multi-tenant product
  (`docs/SECURITY.md`).
- SQLite, a synchronous API, and a batch-recomputed entity graph are demo-appropriate
  choices, not production-scale ones. See `docs/ARCHITECTURE.md` → Trade-off Analysis for
  what changes at real volume.

## Status

The 10-day plan is complete, plus calibration, a case-management workflow, the full LLM
layer, and two additional models beyond the original scope:
- Synthetic data generator with injectable fraud rings, innocent household sharing, and
  four merchant segments with genuinely different fraud economics
- Baseline point-risk model (LightGBM) with **isotonic probability calibration** —
  Brier score 0.0905 → 0.0173, expected calibration error 0.2035 → 0.0034. `risk_score`
  is a real probability, not just a ranking.
- Louvain ring detector with a **behavioural coordination filter** — 13/25 rings
  recovered perfectly, 69.1% mean recovery, and a **22.3% false-positive rate** on
  innocent household device-sharing. Structure alone scored 94.1% false positives,
  because a four-person family and a four-person ring are the same graph; a community is
  now only flagged if it *also* bursts in time and clusters its amounts.
- **Per-segment cost matrix + 3-way routing** (`cerberus.decision.cost_matrix`) — each
  segment's FP/FN cost is derived from its own transaction data, not one global
  assumption. Thresholds are fitted on a calibration split and scored on the test split, where
  segmented routing saves **12.9%** against one global threshold (95% CI 0.6 to 24.9%). The audit's
  two-fold check gives 4.0%, and fitting on the scored rows (how this was first reported) gave 21.8%:
  the gap is the optimism of fitting four thresholds to the rows they are then scored on.
- **Adversarial hardening harness** (`cerberus.adversarial`) — the actual
  differentiator. Three evasion strategies (structuring, identity rotation, slow-ramp
  timing), each found by an adaptive local search against the live model, not a fixed
  script (hill-climb by default, `--searcher bayesopt` available). Combined
  detection decayed **0.44-0.94** under attack; retraining recovered structuring and slow-ramp to
  1.00 — against attacks it had trained on. With the attack family **held out** of
  training, per-transaction recall under attack is 44%, 54% and 98%, not ~100%
  (`scripts/audit_hardening.py`). Identity rotation's evasion of the graph layer recovers only to 0.50 — reported
  as an honest, unresolved limitation, not silently patched, because Louvain isn't
  retrainable the way a classifier is. It is also *worse* than an earlier model version
  (0.33 -> 0.02 under attack): adding graph features to the point-risk model let it lean
  on structure that rotation destroys. ROC-AUC was highest in exactly that configuration
  — only the harness caught it. See `docs/EXPERIMENT_ADVANCED_TRAINING.md`. The
  regression gate (`--min-recovery`) runs in CI on every push.
- An analyst dashboard (`dashboard/`, Next.js) rendering all of the above from real
  pipeline output — Review Queue, Transaction detail, Ring Network, Adversarial
  Hardening (the before/attack/after chart), System Health — plus a **case-management
  workflow**: escalate or dismiss a detected ring from its side panel, mark a
  transaction reviewed from its drawer, and the action persists across reloads
  (`app/api/case-actions`). Turns the dashboard from a read-only viewer into something
  an analyst actually works in.
- **Live `/score` API** (`cerberus.serving`, FastAPI) — serves the hardened model by
  default, real-time feature computation (in-process per-account velocity history),
  segment-aware 3-way routing, SHAP reason codes, a SQLite audit log (`/audit/recent`),
  Prometheus metrics (`/metrics`), structured JSON logs, and a demoable graceful-
  degradation path (`POST /admin/graph-status`) — flip the graph service to
  "unavailable" and watch `/score` keep serving decisions with `ring_check:
  "unavailable"` instead of crashing.
- **Plain-English narration (A1)** (`cerberus.llm`) — every queued decision and the
  `GET /explain/{transaction_id}` endpoint carry a 2-3 sentence summary built from that
  decision's own reason codes and cost basis. It describes the deterministic output, it
  never re-scores. Uses Claude if `ANTHROPIC_API_KEY` is set (`pip install -e ".[llm]"`),
  a deterministic template otherwise — so the repo, the dashboard export, and CI all run
  with no key and no network.
- CI (lint + full pipeline + adversarial regression gate + tests, including live
  serving smoke tests), two-stage Docker (`pipeline` / `serving`), MODEL_CARD.md

- **Dispute drafting + case copilot (A2, A3)** (`cerberus.llm`) — `POST /dispute/{id}`
  drafts sectioned chargeback evidence for a logged decision; `POST /copilot/{ring_id}`
  answers analyst questions about one ring, grounded only in a pre-assembled case bundle.
  The copilot holds no tools and performs no writes, so a prompt injection in case data
  has nothing to escalate to. Both fall back to deterministic templates with no API key.
- **Sequence model and GNN, live** — `/score` returns `sequence_score` and
  `gnn_ring_score` alongside the point-risk decision. The sequence model is
  **escalate-only** (it can raise caution, never clear a transaction, because the
  thresholds were fitted on the point-risk distribution); the GNN is a **second opinion**
  on ring membership, with `gnn_agrees_with_louvain` as the field worth watching. Both
  are optional: absent their checkpoints, `/score` behaves exactly as before.

**What's genuinely next** is not another model. `docs/EXPERIMENT_ADVANCED_TRAINING.md`
records that a `degree >= 2` threshold matches the GraphSAGE detector's perfect score
exactly, which means this dataset cannot distinguish between graph detectors at all. The
highest-value next work is generator variety — non-uniform ring topologies, larger
innocent clusters, gradual ring formation — which would make the graph layer measurable
for the first time and would likely move the headline numbers down. See
`IMPLEMENTATION_ROADMAP.md`.

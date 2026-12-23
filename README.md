# Cerberus — an adversarially-hardened transaction risk engine

**A fraud detector that attacks itself.** A cost-sensitive risk model, a graph-based fraud-ring
detector, and a red-team harness that tries to evade both — then retrains on whatever got through.

[![CI](https://github.com/TriquetraDs1/cerberus-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/TriquetraDs1/cerberus-risk-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

`Python` · `LightGBM` · `NetworkX` + GNN · `FastAPI` · `Docker` · `Next.js 16` dashboard · 166 tests · CI regression gate

**Live:** [analyst dashboard](https://cerberus-risk-engine.vercel.app) · [API docs](https://cerberus-api-eocy.onrender.com/docs)
(the API is on a free tier that sleeps when idle, so the first request can take about a minute. It serves
the hardened model, with the sequence model and the GNN as second opinions).

![Per-transaction recall under attack: not hardened, hardened with the attack family held out, and hardened on it](docs/assets/hero.png)

### Results that matter

**On real card payments.** The same training recipe, run on 283,726 public European card payments and
tested only on payments that came later: it caught **54 of 74 frauds with 8 false alarms in 56,672
legitimate payments** (PR-AUC 0.777, 95% CI 0.686 to 0.860). Plain logistic regression scored 0.736 and
caught 53 with 15 false alarms, so the edge over a simple model is not established (difference +0.041,
−0.022 to +0.105). This is a separate model from the one served here, because that dataset has no accounts
or devices. For the same reason it says nothing about ring detection or the attacks below.
`scripts/validate_point_risk_real_data.py`.

**Under attack.** Everything from here on is synthetic data. Share of a fraud ring's transactions still
caught after the red-team harness has searched for the best evasion, averaged over 10 independent
searches (lowest to highest in brackets):

| Attack | Not hardened | Hardened, attack *never seen* in training | Hardened on that attack | Is the ring itself found? |
|---|---|---|---|---|
| **Slow ramp** (ring stretches its burst over time) | 16% (0–59) | **94%** (75–100) | 100% | Yes |
| **Amount structuring** (split into sub-threshold amounts) | 36% (11–78) | **74%** (46–93) | 93% (70–100) | Yes |
| **Identity rotation** (ring rotates devices) | 54% (17–89) | **68%** (32–100) | 93% (53–100) | **No. 0%, hardened or not** |

**Read the table honestly.** The last recall column is the flattering one: the model trained on that very
attack. The middle column is the fair test. The gain there is clear for slow ramp (+78 points, 95% CI +60 to
+96) and structuring (+38, +22 to +54), and **not established for identity rotation** (+14, −8 to +36).
Identity rotation also shows why per-transaction recall alone flatters: most of the ring's transactions are
stopped and the ring is still never identified. The three attacks share one generator, so this is a small
test of transfer.

**Hardening costs little on clean traffic.** Each model is scored at thresholds fitted for it on a separate
split. The hardened model ranks very slightly better (ROC-AUC +0.005, 95% CI +0.001 to +0.009; PR-AUC +0.001,
−0.012 to +0.013) and sends 134 transactions per 1,000 to an analyst against the baseline's 136, at a total
cost of 64,386 against 63,684. No interval is computed for those last two, so read them as roughly equal.

**Per-segment thresholds did not hold up.** They save 2.8% against one global threshold, with a 95% CI of
−7.9 to +12.7%, so the saving is not established. This README used to say 12.9%. Fixing a bug in the
generator's clock on 2026-12-23 moved the data slightly and most of that figure went with it, which is what its
wide interval (0.6 to 24.9%) had been warning about.

Ring detection: 0.8782 ROC-AUC (GNN) · 69.1% ring recovery (Louvain) · 18.8% of innocent households flagged.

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

### Ask Cerberus

A read-only assistant over the engine's own records and documents: what it is doing, why it decided
something, what it cannot catch. It answers from tools rather than memory, cannot change anything,
flags figures it cannot trace, and shows the raw data when no model key is set. No model is
fine-tuned; it is held to a fixed set of hostile questions. It runs free on a local
model (`local/ask.ps1`) or on Claude with a key. Design, limits and what leaves the server:
[docs/ASSISTANT.md](docs/ASSISTANT.md).

## Security

The API has three role-scoped keys (`service`, `analyst`, `admin`), compared in constant time, with a
per-key rate limit on every route that calls a language model. The dashboard reaches those routes through a server-side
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

- One test uses real payments, and it covers only the per-transaction recipe. Fraud rings are synthetic, and the adversary attacking the model is also code we wrote.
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
  Brier score 0.0881 → 0.0171, expected calibration error 0.1971 → 0.0042. `risk_score`
  is a real probability, not just a ranking.
- Louvain ring detector with a **behavioural coordination filter** — 13/25 rings
  recovered perfectly, 69.1% mean recovery, and a **18.8% false-positive rate** on
  innocent household device-sharing. Structure alone scored 94.1% false positives,
  because a four-person family and a four-person ring are the same graph; a community is
  now only flagged if it *also* bursts in time and clusters its amounts.
- **Per-segment cost matrix + 3-way routing** (`cerberus.decision.cost_matrix`) — each
  segment's FP/FN cost is derived from its own transaction data, not one global
  assumption. Thresholds are fitted on a calibration split and scored on the test split, where
  segmented routing saves 2.8% against one global threshold (95% CI −7.9 to 12.7%): not established.
  Fitting on the scored rows, as this project first did, reports 10.6% on the same data. The gap is the
  optimism of fitting four thresholds to the rows they are then scored on.
- **Adversarial hardening harness** (`cerberus.adversarial`) — the actual
  differentiator. Three evasion strategies (structuring, identity rotation, slow-ramp
  timing), each found by an adaptive local search against the live model, not a fixed
  script (hill-climb by default, `--searcher bayesopt` available). Averaged
  over 10 searches, combined detection under attack rises from 0.58 to 1.00 (slow ramp) and 0.68 to 0.97
  (structuring) after retraining on the attack. With the attack family **held out** of training,
  per-transaction recall is 94%, 74% and 68%, not ~100% (`scripts/audit_hardening.py`). Identity
  rotation reaches only 0.46 combined, because it hides the ring from the graph layer entirely. That is reported
  as an honest, unresolved limitation, not silently patched, because Louvain isn't
  retrainable the way a classifier is. An earlier model version got *worse*
  at it (0.33 -> 0.02 under attack): adding graph features to the point-risk model let it lean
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
  on ring membership, with `gnn_agrees_with_louvain` as the field worth watching. Both run
  on NumPy, so the service needs no PyTorch. In practice the sequence model hardly matters:
  on 12,114 held-out payments it escalates one decision, and that payment was legitimate.

**What's genuinely next** is not another model. `docs/EXPERIMENT_ADVANCED_TRAINING.md`
records that a `degree >= 2` threshold matches the GraphSAGE detector's perfect score
exactly, which means this dataset cannot distinguish between graph detectors at all. The
highest-value next work is generator variety — non-uniform ring topologies, larger
innocent clusters, gradual ring formation — which would make the graph layer measurable
for the first time and would likely move the headline numbers down. See
`IMPLEMENTATION_ROADMAP.md`.

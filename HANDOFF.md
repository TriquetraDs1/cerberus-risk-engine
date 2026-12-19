# Handoff — read this first in a new session

**Last updated:** 2026-12-19. **Earlier deadline:** Sept 5, 2026 (Razorpay Track 2 submission) — earlier
sessions planned around it. If that date has passed, the "record the video first" priority list at the
bottom is stale; the work below is what's actually left.
**Repo:** https://github.com/TriquetraDs1/cerberus-risk-engine (public, clean tree, all pushed).
**Local path:** `C:\Users\kshit\cerberus-risk-engine`

This file exists so a new session (or you, later) can pick up work without re-deriving
context from chat history. If you're an AI assistant starting fresh: read this file,
then `docs/ARCHITECTURE.md`, then you're ready to build — don't re-plan from scratch.
Retraining or changing the model? `docs/TRAINING.md` is the runbook: exact command
order, what to re-run after what, and the checks that keep a result honest.

## What Cerberus is

A transaction-risk engine that red-teams itself: point-risk model + graph-based ring
detector + a cost-optimized decision layer, all validated by an adaptive adversarial
harness that attacks the model and proves hardening works. Built for Razorpay's Track 2
hackathon. Defensive-only — see README.md's first paragraph for the scope statement;
repeat that framing in anything you write about this project.

## Status: the 10-day plan is complete, plus several items beyond it

Everything below is **built, tested, and verified working** — not aspirational.
Beyond the original plan: probability calibration, a case-management workflow, the full
LLM layer (A1 narration, A2 dispute drafting, A3 case copilot), Optuna cost-tuning, a
Bayesian-optimisation adversarial searcher, and a sequence model and GNN both live in
`/score` as second opinions. What remains is the submission video and the research work
named in `IMPLEMENTATION_ROADMAP.md`.

| Component | Where | Real result |
|---|---|---|
| Synthetic data + rings | `src/cerberus/data/synthetic_rings.py` | 60,566 txns; 25 rings across 4 topologies (clique/star/chain/partial) with gradual formation; 202 innocent household pairs from 2-5 person clusters; 4 merchant segments |
| Point-risk model | `src/cerberus/detection/point_risk.py` | ROC-AUC 0.9023, PR-AUC 0.6000; 19 features, Optuna-tuned against cost |
| **Calibration** | `src/cerberus/detection/calibration.py` | Brier 0.0905→0.0173, ECE 0.2035→0.0034 (isotonic regression) |
| Ring detector (Louvain + behaviour) | `src/cerberus/detection/ring_detector.py` | 13/25 rings, 69.1% mean recovery, 22.3% FP. Structure alone gave 94.1% FP — the coordination filter is what makes it usable. |
| **Decision layer (Day 4)** | `src/cerberus/decision/cost_matrix.py` | Per-segment cost matrices, 21.8% cheaper than one global threshold **in-sample** (~4% out-of-sample — see Known methodological debt) |
| **Adversarial harness (Day 5-6)** | `src/cerberus/adversarial/` | 3 adaptive strategies, hillclimb + bayesopt searchers. All three start at 1.00. Structuring/slow-ramp fall to 0.50 and recover to 0.99/1.00. Identity rotation 1.00→0.02→0.50 — the graph layer is what it attacks, and Louvain isn't retrainable. |
| **Serving API (Day 7)** | `src/cerberus/serving/app.py` | FastAPI `/score`, `/health`, `/metrics`, `/explain/{id}`, SQLite audit log, demoable graceful degradation |
| **A1 narration (Day 8)** | `src/cerberus/llm/` | 2-3 sentence plain-English summary per decision, in `queue.json` and `/explain`. LLM (Claude) if `ANTHROPIC_API_KEY` set, deterministic template otherwise. Never re-scores. |
| **Dashboard** | `dashboard/` (Next.js) | Review Queue, Ring Network, Adversarial Hardening, System Health — all reading real pipeline output; the drawer shows the A1 Summary |
| **Case management** | `dashboard/app/api/case-actions/`, `lib/caseActions.ts` | Escalate/dismiss rings, mark transactions reviewed, persists server-side |
| **Hardening audit** | `src/cerberus/adversarial/audit.py`, `scripts/audit_hardening.py` | Measures what the headline recall table leaves out: clean-traffic cost, held-out-family transfer (37–94% vs the ~100% headline), out-of-sample decision savings. Rendered on `/adversarial`. |
| **Latency benchmark** | `scripts/benchmark_score.py`, `docs/PERFORMANCE.md` | `/score` p95 ≈ 9 ms single caller, 80–84 ms at 8 callers (one worker). Found and fixed audit-log write contention (SQLite WAL): 212–278 → 80–84 ms. |
| **Packaging** | `docs/assets/hero.png` (`scripts/make_readme_figures.py`), `CHANGELOG.md`, `docs/WRITEUP_GNN_PERFECT_SCORE.md` | README hero chart regenerated from the audit JSON; v1.0.0 notes; the GNN-leak story. |
| CI | `.github/workflows/ci.yml` | Lint → full pipeline → adversarial regression gate → fast audit → tests (58/58 passing) |
| Docker | `Dockerfile`, `docker-compose.yml` | Two-stage: `pipeline` target and `serving` target |

## How to run everything (from a clean clone)

```bash
cd cerberus-risk-engine
python -m venv .venv && source .venv/Scripts/activate   # or .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
pip install -e ".[llm]"                   # optional: A1 LLM narration (template fallback without it)

python scripts/generate_data.py           # Day 1-2: synthetic data
python scripts/detect_rings.py            # Day 3: Louvain ring detector
python scripts/train_baseline.py          # Day 1-2 + calibration
python scripts/build_decision_layer.py    # Day 4: per-segment routing
python scripts/run_adversarial_harness.py # Day 5-6: attack, harden, prove recovery (~1-2 min)
python scripts/audit_hardening.py         # what that headline leaves out (~10 min; --skip-transfer = seconds)
python scripts/export_dashboard_data.py   # writes dashboard/public/data/*.json

# Dashboard
cd dashboard && npm install && npm run dev   # http://localhost:3000

# Live API (separate terminal, from repo root with venv active)
uvicorn cerberus.serving.app:app --reload   # http://localhost:8000
```

Or: `docker compose run pipeline` then `docker compose up serving`.

Tests: `pytest tests/ -v` (58 tests; `test_serving.py` skips gracefully if the pipeline
hasn't run yet, since it needs a trained model on disk; `test_llm.py` needs neither a
model nor an API key — it pins the deterministic template path).

## Where every number comes from (no mock data anywhere)

`scripts/export_dashboard_data.py` reads the *actual* trained model, calibrator, SHAP
explainer, Louvain output, and adversarial report off disk and writes them to
`dashboard/public/data/*.json`. The dashboard has zero hand-typed numbers. If you
change the model/pipeline, re-run the scripts above in order and the dashboard updates.

## Key design decisions worth knowing before you touch anything

- **Time-based / three-way chronological splits everywhere** (`three_way_split` in
  `point_risk.py`) — never random splits, because fraud rings cluster in time and would
  leak across a random boundary. If you add a new evaluation, follow this pattern.
- **`FEATURE_COLUMNS`** lives in `src/cerberus/features/pipeline.py` — it's the single
  source of truth for the model's input schema (15 base features + 4 one-hot segment
  columns). Every training/scoring path imports it from there, including the live API's
  hand-built row in `serving/app.py`; add a feature in one place and you must add it in
  both. Don't hardcode a feature list anywhere else.
- **`shared_entity_strength` and `component_size` are computed but NOT in
  `FEATURE_COLUMNS`, on purpose.** Putting them in made the point-risk model lean on
  graph structure, which identity rotation dissolves — its under-attack score went
  0.33 → 0.00. ROC-AUC was *highest* in that configuration; only the harness caught it.
  Don't "fix" the exclusion. See `docs/EXPERIMENT_ADVANCED_TRAINING.md`.
- **Always read the GNN's degree-baseline control before its own score.** On the old
  easy generator the GNN scored 1.0000 and a `degree >= 2` threshold matched it exactly —
  a fact about the dataset, not the model. The generator was fixed; the control stays,
  because the moment a score becomes flattering again is when it most needs a baseline.
- **The ring detector needs transactions, not just a graph.** `detect_communities` filters
  structural candidates by behavioural coordination; calling it without `transactions=`
  falls back to structure alone, which false-positives on 94% of households.
- **Reason codes** are shared between the offline export and the live API via
  `src/cerberus/detection/explain.py` — don't duplicate that logic again.
- **Attacks go through `score_ring`, which unwraps `.booster_`.** A `lgb.Booster.predict` returns
  probabilities; an sklearn `LGBMClassifier.predict` returns hard 0/1 labels. The harness used to attack
  the baseline as one and the retrained hardened model as the other — before/after under different
  decision rules, and neither matching serving. Measured effect on the headline was within search noise
  (structuring 0.988 vs 0.975), but it is pinned by `tests/test_hardening_audit.py`; don't remove the unwrap.
- **The adversarial harness only ever attacks its own sandboxed model.** This is a
  hard, non-negotiable guardrail (see README's first paragraph). Any future evasion
  strategy you add must keep generating fresh synthetic accounts and only scoring
  against locally-loaded model files — never anything that could look like real-world
  evasion tooling.
- **The ring detector's identity-rotation vulnerability is real and intentionally
  unfixed.** Don't "solve" it by quietly tuning Louvain parameters to hide the number —
  the honesty of that limitation is a stated strength of this submission (see
  `docs/ARCHITECTURE.md` panel-pushback section and `MODEL_CARD.md`).
- **The serving API prefers the hardened model** (`models/point_risk_hardened.txt`) if
  it exists, falling back to the baseline. Both are gitignored (regenerable via
  scripts, not committed) — if you clone fresh, you must run the pipeline before the
  API or dashboard export will work.
- **`app/page.tsx` and `app/rings/page.tsx` are `force-dynamic`** — they read mutable
  case-action state from a local JSON file. Don't remove that export or a production
  build will silently serve stale case-action state. `/health` and `/adversarial`
  correctly stay static.
- **A1 narration (`src/cerberus/llm/`) is strictly downstream and non-decisional.** It
  reads a decision that's already been made and writes prose about it. The structured
  `reason_codes` stay authoritative; the LLM text is an extra field. It must never feed
  back into scoring, and it must always have a working templated fallback — the repo,
  the export, and CI all run with no `anthropic` and no `ANTHROPIC_API_KEY`. `anthropic`
  is imported lazily inside `_call_claude`, never at module load.

## Known methodological debt (measured by the audit, deliberately not "fixed" quietly)

These are not bugs; each changes a documented number if fixed, so each is a decision, not a cleanup.

1. **Decision-layer thresholds are fitted on the rows their savings are scored on.** In-sample 21.8%
   (the decision layer's own figure); with thresholds chosen on separate data, ~4.0% (16.9% in-sample on
   the audit's two-fold split → 12.8 points of optimism). All of the in-sample saving is in travel and
   electronics; travel has 30 fraud positives. Fix: select thresholds on the calibration split in
   `build_segment_routing`, then re-run everything — every doc figure moves.
2. **The hardened model is served with baseline-derived thresholds.** On clean traffic that is +28%
   analyst load (96→123 flags per 1,000) and +6.3% cost, with the same ranking (ROC-AUC diff 95% CI
   −0.006…+0.005). Fix: derive the decision layer from the model actually served — a new step after the
   harness, plus serving loading the matching file.
3. **The hardening headline is in-family.** ~100% recovery is against attacks from the generators the model
   trained on; with the family held out it is 37% (identity rotation), 55% (structuring, trained on only 18%
   as many rows — partly volume), 94% (slow ramp). Three related families is a small test of transfer.
4. **Attack rings are scored in isolation** (fresh accounts, ring-only graph), not embedded in a population
   graph. Unmeasured how much that flatters either detector.
5. **Headline metrics carry false precision.** Baseline ROC-AUC 0.9023 / PR-AUC 0.6000 rest on 382 fraud rows:
   bootstrap 95% CI 0.882–0.920 / 0.555–0.642. Don't compare independent models on differences below ~0.02.
   (Paired comparisons are tighter: the sequence ensemble's PR-AUC gain, +0.008…+0.020, holds up — checked.)
6. **The API has no authentication.** `/admin/graph-status`, `/audit/recent` and the LLM routes (`/dispute`,
   `/copilot`, which spend tokens if `ANTHROPIC_API_KEY` is set) are open on the deployed instance. Fix: role-scoped
   API keys (service / analyst / admin), constant-time compare, 401/403 tests, rate limits on LLM routes. Not done.
7. **Single worker, in-process state.** The benchmark shows contention is gone at 8 callers on one worker, but
   scaling out needs shared state first (velocity history is in process memory; SQLite is single-writer).
8. **The deployed Render API serves the baseline model** (the Docker build skips the harness), not the hardened one.
9. **Ring-detector FP rate is still synthetic-only.** `scripts/validate_rings_real_data.py` exists and is tested
   but has never run on real data: it needs IEEE-CIS `train_transaction.csv` in `data/raw/` (Kaggle rules
   acceptance — manual). Only `creditcard.csv` is present, which has no entity fields.

## What's NOT done (the honest remainder)

- **Day 8 A1 — DONE.** Plain-English reason-code narration is built (`src/cerberus/llm/`,
  `queue.json` `explanation` field, `GET /explain/{id}`, drawer Summary block). What's
  still stretch: **A2** (chargeback dispute drafting) and **A3** (analyst copilot) — see
  `IMPLEMENTATION_ROADMAP.md` Phase 1. Both explicitly optional; do only if the video is
  recorded with days to spare.
- **Day 9-10:** record the submission video, final docs pass, submit by Sept 5. This is
  the actual highest-priority remaining work — not more features.
- **Case-action store is file-based** (`dashboard/data/case_actions.json`, gitignored),
  separate from the Day 7 SQLite audit log. Noted in `lib/caseActions.ts` as a
  known seam to unify later, not a bug.
- No real-data validation of anything (by design — see README's honest-limitations
  section). No auth/RBAC on the dashboard or API. No Kafka/Postgres/Redis — all named
  in `docs/ARCHITECTURE.md`'s Trade-off Analysis as the production path, not built.

## If you're picking this up to keep building, in priority order

1. **Record the video.** You have a working dashboard with a genuinely strong
   before/attack/after chart on `/adversarial` — that's your best 30 seconds.
2. **Re-read `MODEL_CARD.md` and `docs/ARCHITECTURE.md`'s "Anticipated panel pushback"
   section** and rehearse answering those two questions out loud.
3. Only if 1-2 are done with days to spare: A2 (dispute drafting), unify the two audit
   trails, or add a real-data backtest for the ring detector's FP rate (all named as
   "would strengthen this further" in earlier planning, none required).

Do not restart the ML pipeline design, re-litigate synthetic-vs-real data, or rebuild
the dashboard's design system from scratch — all of that is settled and working.
Building "on top" means adding to what's here, not re-deriving it.

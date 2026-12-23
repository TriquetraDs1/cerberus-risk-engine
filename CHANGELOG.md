# Changelog

## 1.1.0 — 2026-12-23

- **Tested on real card payments** for the first time: 54 of 74 frauds caught with 8 false alarms in 56,672
  legitimate payments, on payments later than any the model trained on. A separate model, trained with the same
  recipe; not established as better than logistic regression (`scripts/validate_point_risk_real_data.py`).
- **Fixed: the synthetic generator's clock.** It added the hour on top of a random time of day, so fraud was no
  more likely at night. Time of day now follows hourly shares measured on real card payments. Every model was
  retrained and every figure updated.
- **Claims that changed.** The saving from per-segment thresholds went from 12.9% to 2.8% (95% CI −7.9 to 12.7%)
  and is no longer established. Hardening does transfer to structuring (36% → 74%); the 1.0.0 figure came from
  three searches, which was too few, and the audit now runs ten. Household false positives 22.3% → 18.8%.
- `GET /explain/{id}` calls the language model and had no rate limit. It has one now. The hosted image also
  refuses to call a paid model until access keys are configured (`CERBERUS_PUBLIC`).
- The CI regression gate moved from −0.05 to −0.15, outside the attack search's measured noise.
- **Ask Cerberus:** `POST /ask` and a dashboard page. Read-only tools over the audit log, rings and
  reports, retrieval over docs and module docstrings, role-filtered permissions, input and output
  checks, answer cache, small/large model routing, per-question traces, and a 31-case question set.
  See `docs/ASSISTANT.md`. Runs free on a local model
  (`local/ask.ps1`); not yet run on Claude.
- **Fixed:** the dispute drafter and case copilot sent `temperature`, which their default model
  rejects. The error was caught and both silently returned the template, so with a valid key neither
  used the model.
- **Fixed:** `/explain`, `/dispute` and `/copilot` reported `llm` as the source when the model call had failed and
  the text was the template. The source now describes the text returned.
- **All models run on the hosted API.** It serves the hardened model instead of the baseline, and the sequence model
  and GNN run on NumPy instead of PyTorch, which did not fit in the free host's memory. `/health` lists what loaded.
- **Fixed:** the live API built the sequence model's input differently from training: a false 30-day gap once an
  account had more than eight payments, and the newest payment's segment on every step. 84% of held-out windows were
  affected. The model's ranking was no worse for it (PR-AUC 0.537 with the bug, 0.535 without), and it escalates
  1 of 12,114 decisions either way.
- Optional dashboard sign-in for the live features; dashboard CI job.

## 1.0.0 — 2026-12-19

First tagged release. Everything below is built, tested and runs from a clean checkout.

### What it is

An adversarially hardened transaction-risk engine: a calibrated risk model, a graph-based fraud-ring
detector, a per-segment cost-optimal decision layer, and a red-team harness that attacks the system's
own sandboxed models and retrains on whatever evaded them. Defensive only: the harness never touches
anything but synthetic rings scored against local model files.

### Detection and decisions

- LightGBM point-risk model (19 features, Optuna-tuned), isotonic-calibrated: Brier 0.0905 → 0.0173.
- Louvain ring detector with a behavioural coordination filter: household false positives 94.1% → 22.3%.
- Second opinions that never overrule the primary: a GRU sequence model (escalate-only) and a GraphSAGE
  GNN beside Louvain.
- Per-segment cost matrices and approve / review / block thresholds, fitted on a calibration split and scored on the test split: 12.9% cheaper than one global threshold (95% CI 0.6 to 24.9%). The hardened model has its own decision layer.

### Adversarial hardening

- Three adaptive attack families (structuring, identity rotation, slow ramp), hill-climb and Bayesian
  searchers, retrain-and-reattack loop, CI regression gate.
- **Hardening audit:** against an attack family held out of training, per-transaction recall is 44% (structuring), 54% (identity rotation) and 98% (slow ramp), against 36% / 11% / 8% unhardened. It transfers unevenly, and not demonstrably to structuring. On clean traffic, with each model at thresholds fitted for it, hardening is roughly free: same ranking, 150 vs 152 analyst flags per 1,000.

### Serving and product

- FastAPI `/score`, `/explain`, `/dispute`, `/copilot`, `/health`, `/metrics`, `/audit/recent`; role-scoped API keys (service / analyst / admin), constant-time compare, per-key rate limit on the LLM routes (`docs/SECURITY.md`); SQLite
  audit log (WAL); structured logs; graceful degradation when the graph service is down.
- `/score` p95 ≈ 9 ms single caller, 80–84 ms at 8 concurrent callers on one worker (`docs/PERFORMANCE.md`).
- Next.js analyst console: review queue, ring network, adversarial hardening, system health, case actions. The LLM panels reach the API through a server-side proxy so no key is exposed to a browser, and an optional shared-password sign-in (signed `HttpOnly` cookie, rate limited, fails closed when misconfigured) gates that proxy and the case actions. Favicon, Open Graph image.
- Optional LLM layer (narration, dispute drafting, case copilot) with deterministic template fallbacks.

### Engineering

- 85 tests, ruff, GitHub Actions CI (pipeline, regression gate, audit, tests), multi-target Docker image (pipeline, serving, standalone),
  model card, retraining runbook.

### Known limitations

Stated in `MODEL_CARD.md`, `HANDOFF.md` and `docs/SECURITY.md`. The ones that matter most: all data is synthetic; the ring detector's false-positive rate has not been validated on real data; the decision-layer saving is positive but poorly pinned down; authentication identifies callers, not people, and the dashboard has no login; the deployed API serves the baseline model.

### Fixed in this release

- The harness scored the baseline and the retrained hardened model under different decision rules
  (probabilities vs hard labels). Fixed at the single scoring choke point and pinned by a test.
- The audit script's fast mode overwrote a slow result with null. It now carries it forward.
- Audit-log write contention at concurrent load: p95 at 8 callers 212–278 ms → 80–84 ms.
- Decision-layer thresholds were fitted on the rows their savings were scored on (21.8% reported; 12.9% out-of-sample).
- The hardened model was served with the baseline's thresholds. The "+28% analyst load" this audit first reported was largely an artifact of baseline thresholds tuned in-sample; corrected in `MODEL_CARD.md`.
- The API's `/admin`, `/audit/recent` and LLM routes were open to anyone.

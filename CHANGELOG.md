# Changelog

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
- Per-segment cost matrices and approve / review / block thresholds.

### Adversarial hardening

- Three adaptive attack families (structuring, identity rotation, slow ramp), hill-climb and Bayesian
  searchers, retrain-and-reattack loop, CI regression gate.
- **Hardening audit:** against an attack family held out of training, recall is 37–94%, not the ~100%
  headline; hardening costs +28% analyst load and +6.3% cost on clean traffic at baseline-derived
  thresholds; decision-layer savings are 21.8% in-sample and about 4% out-of-sample.

### Serving and product

- FastAPI `/score`, `/explain`, `/dispute`, `/copilot`, `/health`, `/metrics`, `/audit/recent`; SQLite
  audit log (WAL); structured logs; graceful degradation when the graph service is down.
- `/score` p95 ≈ 9 ms single caller, 80–84 ms at 8 concurrent callers on one worker (`docs/PERFORMANCE.md`).
- Next.js analyst console: review queue, ring network, adversarial hardening, system health, case actions.
- Optional LLM layer (narration, dispute drafting, case copilot) with deterministic template fallbacks.

### Engineering

- 58 tests, ruff, GitHub Actions CI (pipeline, regression gate, audit, tests), multi-target Docker image (pipeline, serving, standalone),
  model card, retraining runbook.

### Known limitations

Stated in `MODEL_CARD.md` and `HANDOFF.md`. The ones that matter most: all data is synthetic; the ring
detector's false-positive rate has not been validated on real data; the hardened model is served with
thresholds derived for the baseline; the API has no authentication.

### Fixed in this release

- The harness scored the baseline and the retrained hardened model under different decision rules
  (probabilities vs hard labels). Fixed at the single scoring choke point and pinned by a test.
- The audit script's fast mode overwrote a slow result with null. It now carries it forward.
- Audit-log write contention at concurrent load: p95 at 8 callers 212–278 ms → 80–84 ms.

#!/usr/bin/env python
"""Audit the hardening headline: what it costs, whether it transfers, whether the decision
layer's savings survive out-of-sample.

`run_adversarial_harness.py` produces the headline table (recall before / under attack /
after hardening). This script measures the three things that table leaves out. See
`cerberus.adversarial.audit` for why each matters. Writes `reports/hardening_audit.json`.

Usage:
    python scripts/run_adversarial_harness.py     # needs the hardened model it writes
    python scripts/audit_hardening.py             # default 10 seeds, a few at a time
    python scripts/audit_hardening.py --seeds 1   # quick look
    python scripts/audit_hardening.py --skip-transfer   # seconds: clean-traffic + OOS only
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from cerberus.adversarial.audit import (
    bootstrap_decision_savings,
    clean_traffic_comparison,
    leave_one_strategy_out,
    load_previous_transfer,
    out_of_sample_decision_savings,
    paired_bootstrap_metric_diff,
)
from cerberus.adversarial.harness import STRATEGIES
from cerberus.adversarial.search import SEARCHERS
from cerberus.common.config import (
    BASELINE_MODEL_PATH,
    CALIBRATOR_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    SYNTHETIC_ENTITY_EDGES_CSV,
    SYNTHETIC_TRANSACTIONS_CSV,
    settings,
)
from cerberus.detection.point_risk import three_way_split
from cerberus.features.pipeline import FEATURE_COLUMNS, build_features

DECISION_LAYER_JSON = REPORTS_DIR / "decision_layer.json"
DECISION_LAYER_HARDENED_JSON = REPORTS_DIR / "decision_layer_hardened.json"
HARDENING_AUDIT_JSON = REPORTS_DIR / "hardening_audit.json"
HARDENED_MODEL = MODELS_DIR / "point_risk_hardened.txt"
HARDENED_CALIBRATOR = MODELS_DIR / "point_risk_calibrator_hardened.joblib"

COMPONENTS = ("point_risk_caught", "ring_recovered", "combined")


def _gain(per_seed: list[dict[str, dict]], strategy: str, regime: str) -> dict:
    """Per-transaction recall gained over the unhardened model, paired by seed, with a 95% t interval."""
    diff = np.array([
        r[strategy][regime]["point_risk_caught"] - r[strategy]["baseline"]["point_risk_caught"] for r in per_seed
    ])
    if len(diff) < 2:
        return {"mean": float(diff.mean()), "ci95_low": None, "ci95_high": None}
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return {"mean": float(diff.mean()), "ci95_low": float(diff.mean() - half), "ci95_high": float(diff.mean() + half)}


def _mean_over_seeds(per_seed: list[dict[str, dict]]) -> dict[str, dict]:
    """Average each (strategy, regime, component) across seeds, and keep the spread —
    a single attack search is a noisy minimum, so one seed is an anecdote."""
    out: dict[str, dict] = {}
    for strategy in STRATEGIES:
        out[strategy] = {}
        for regime in ("baseline", "transfer", "seen"):
            out[strategy][regime] = {}
            for c in COMPONENTS:
                vals = np.array([seed_result[strategy][regime][c] for seed_result in per_seed])
                out[strategy][regime][c] = {
                    "mean": float(vals.mean()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                }
        # "transfer" and "seen" differ in family coverage AND in how many adversarial rows
        # the model trained on (holding a family out removes its rows). Structuring multiplies
        # rows per ring, so holding it out removes most of them. Report the ratio so the
        # reader can see how much of a weak transfer number is volume rather than novelty.
        ratios = [r[strategy]["n_training_examples_transfer"] / r[strategy]["n_training_examples_seen"] for r in per_seed]
        out[strategy]["training_rows_ratio"] = float(np.mean(ratios))
        out[strategy]["gain_over_unhardened"] = {k: _gain(per_seed, strategy, k) for k in ("transfer", "seen")}
    return out


def _transfer_for_seed(job: tuple) -> dict:
    """One seed of the transfer test. Top-level so a worker process can import it."""
    booster, calibrator, routing, global_thr, train_df, calib_df, test_df, seed, n_restarts, n_steps, searcher = job
    result = leave_one_strategy_out(
        booster, calibrator, routing, global_thr, train_df, calib_df, seed, n_restarts, n_steps, searcher, test_df=test_df,
    )
    print(f"  seed {seed} done", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Each search scores one small ring at a time. Two 3-seed runs on slightly different data put
    # held-out structuring at 44% and 77%, so three seeds could not support a published number.
    parser.add_argument("--seeds", type=int, default=10, help="independent attack-search seeds for the transfer test")
    parser.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help="seeds to run at once")
    parser.add_argument("--n-restarts", type=int, default=5)
    parser.add_argument("--n-steps", type=int, default=15)
    parser.add_argument("--searcher", choices=SEARCHERS, default="hillclimb")
    parser.add_argument("--skip-transfer", action="store_true", help="skip the slow leave-one-strategy-out test")
    args = parser.parse_args()

    for path in (SYNTHETIC_TRANSACTIONS_CSV, BASELINE_MODEL_PATH, CALIBRATOR_PATH, DECISION_LAYER_JSON, DECISION_LAYER_HARDENED_JSON, HARDENED_MODEL, HARDENED_CALIBRATOR):
        if not path.exists():
            raise SystemExit(f"Missing {path} — run the pipeline and scripts/run_adversarial_harness.py first.")

    decision_layer = json.loads(DECISION_LAYER_JSON.read_text())
    segment_routing = decision_layer["segments"]
    global_thr = decision_layer["global_default_threshold"]
    hardened_layer = json.loads(DECISION_LAYER_HARDENED_JSON.read_text())
    hardened_routing = hardened_layer["segments"]

    baseline = (lgb.Booster(model_file=str(BASELINE_MODEL_PATH)), joblib.load(CALIBRATOR_PATH))
    hardened = (lgb.Booster(model_file=str(HARDENED_MODEL)), joblib.load(HARDENED_CALIBRATOR))

    txns = pd.read_csv(SYNTHETIC_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    edges = pd.read_csv(SYNTHETIC_ENTITY_EDGES_CSV)
    features = build_features(txns, edges)
    train_df, calib_df, test_df = three_way_split(features)

    print("\n--- 1. What hardening costs on clean traffic (each model at thresholds fitted for it) ---")
    clean = clean_traffic_comparison(
        test_df,
        {"baseline": baseline, "hardened": hardened, "hardened_at_baseline_thresholds": hardened},
        segment_routing,
        routing_by_model={"hardened": hardened_routing},
    )
    for name, m in clean.items():
        print(
            f"  {name:9s} ROC-AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  "
            f"legit blocked {m['legit_blocked_rate']:.2%}  legit flagged {m['legit_flagged_rate']:.2%}  "
            f"fraud blocked {m['fraud_blocked_recall']:.1%}  analyst load {m['analyst_load_per_1000']:.0f}/1000  "
            f"cost {m['cost_at_block']:,.0f}"
        )

    y_test = test_df["label"].to_numpy()
    rank = paired_bootstrap_metric_diff(
        y_test,
        baseline[1].predict(baseline[0].predict(test_df[FEATURE_COLUMNS])),
        hardened[1].predict(hardened[0].predict(test_df[FEATURE_COLUMNS])),
    )
    print(
        f"  hardened minus baseline, paired bootstrap: ROC-AUC {rank['roc_auc']['diff']:+.4f} "
        f"(95% CI {rank['roc_auc']['ci95_low']:+.4f} to {rank['roc_auc']['ci95_high']:+.4f}); "
        f"PR-AUC {rank['pr_auc']['diff']:+.4f} ({rank['pr_auc']['ci95_low']:+.4f} to {rank['pr_auc']['ci95_high']:+.4f})"
    )

    print("\n--- 3. Decision-layer savings: in-sample vs. out-of-sample ---")
    base_scores = baseline[1].predict(baseline[0].predict(test_df[FEATURE_COLUMNS]))
    oos = out_of_sample_decision_savings(test_df, base_scores, segment_routing)
    oos["bootstrap"] = bootstrap_decision_savings(test_df, base_scores, segment_routing, global_thr)
    b = oos["bootstrap"]
    print(
        f"  decision layer as shipped (thresholds fitted on calibration split): {b['point_pct']:.1f}% "
        f"(95% CI {b['ci95_low_pct']:.1f} to {b['ci95_high_pct']:.1f}, positive in {b['share_of_draws_positive']:.0%} of resamples)"
    )
    hardened_scores = hardened[1].predict(hardened[0].predict(test_df[FEATURE_COLUMNS]))
    oos["bootstrap_hardened"] = h = bootstrap_decision_savings(
        test_df, hardened_scores, hardened_routing, hardened_layer["global_default_threshold"]
    )
    print(f"  same for the hardened model: {h['point_pct']:.1f}% (95% CI {h['ci95_low_pct']:.1f} to {h['ci95_high_pct']:.1f})")
    print(
        f"  in-sample {oos['in_sample_savings_pct']:.1f}%   out-of-sample {oos['out_of_sample_savings_pct']:.1f}%   "
        f"optimism {oos['optimism_pct_points']:+.1f} pts   (fraud positives per segment: {oos['fraud_positives_per_segment']})"
    )

    transfer = None
    n_seeds, n_restarts, n_steps, searcher = args.seeds, args.n_restarts, args.n_steps, args.searcher
    transfer_generated_at = datetime.now(timezone.utc).isoformat()
    if args.skip_transfer:
        previous = load_previous_transfer(HARDENING_AUDIT_JSON)
        if previous:
            transfer = previous["leave_one_strategy_out"]
            transfer["mean"] = _mean_over_seeds(transfer["per_seed"])
            n_seeds, n_restarts, n_steps = previous["n_seeds"], previous["n_restarts"], previous["n_steps"]
            searcher = previous["searcher"]
            transfer_generated_at = previous.get("transfer_generated_at", previous["generated_at"])
            print(f"\n--- 2. Leave-one-strategy-out transfer: skipped, kept results from {transfer_generated_at} ---")
        else:
            n_seeds = 0
    else:
        print(f"\n--- 2. Leave-one-strategy-out transfer ({args.seeds} seeds, {args.n_restarts}x{args.n_steps} search) ---")
        jobs = [
            (
                *baseline, segment_routing, global_thr, train_df, calib_df, test_df,
                settings.random_seed + i, args.n_restarts, args.n_steps, args.searcher,
            )
            for i in range(args.seeds)
        ]
        # The workers share the cores between them instead of each claiming all of them.
        os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // args.jobs))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            per_seed = list(pool.map(_transfer_for_seed, jobs))
        transfer = {"per_seed": per_seed, "mean": _mean_over_seeds(per_seed)}
        print("\n  point-risk caught fraction under attack (mean over seeds):")
        print(f"  {'strategy':20s} {'baseline':>9s} {'transfer':>9s} {'seen':>9s}   (transfer = hardened WITHOUT this family)")
        for strategy, regimes in transfer["mean"].items():
            row = [regimes[r]["point_risk_caught"]["mean"] for r in ("baseline", "transfer", "seen")]
            print(f"  {strategy:20s} {row[0]:9.3f} {row[1]:9.3f} {row[2]:9.3f}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "searcher": searcher,
        "transfer_generated_at": transfer_generated_at if transfer else None,
        "n_seeds": n_seeds,
        "n_restarts": n_restarts,
        "n_steps": n_steps,
        "clean_traffic": clean,
        "ranking_diff_hardened_minus_baseline": rank,
        "decision_layer_out_of_sample": oos,
        "leave_one_strategy_out": transfer,
        "limitations": [
            "Clean-traffic numbers score each model at thresholds fitted on the calibration split "
            "for its own score distribution (`hardened_at_baseline_thresholds` shows the old "
            "mismatch), on synthetic held-out data. They show relative cost on this generator, "
            "not an absolute false-positive rate in production.",
            "Leave-one-strategy-out holds out one of THREE families. Three families that "
            "share a generator is a small, related set: transfer between them says little "
            "about transfer to a genuinely novel attack.",
            "Transfer vs. seen is confounded by training volume: holding a family out also "
            "removes its adversarial rows (see `training_rows_ratio`). It is lowest for "
            "structuring, which multiplies rows per ring, so part of structuring's gap between "
            "the two is less training data rather than an unfamiliar attack.",
            "Each attack search is a noisy minimum; the transfer test averages a small number "
            "of seeds. `gain_over_unhardened` gives a 95% t interval on the paired gain over seeds; it "
            "covers search and retraining randomness, not a different dataset.",
            "Out-of-sample savings use a two-fold split of a held-out set with few fraud "
            "positives per segment; the per-segment positive counts are reported so the "
            "noise is visible.",
        ],
    }
    HARDENING_AUDIT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {HARDENING_AUDIT_JSON}")


if __name__ == "__main__":
    main()

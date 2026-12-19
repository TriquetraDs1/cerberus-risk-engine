#!/usr/bin/env python
"""Day 4: derive per-segment cost matrices and cost-optimal 3-way routing thresholds.

Thresholds are fitted on the CALIBRATION split and the savings are measured on the TEST
split. They used to be fitted on the test split as well, which overstated the saving
(21.8% in-sample vs about 4% out-of-sample). The hardened model gets its own decision layer
(`reports/decision_layer_hardened.json`, written by `run_adversarial_harness.py`), because its
score distribution differs from the baseline's and thresholds are only valid for the
distribution they were fitted on.

Usage:
    python scripts/generate_data.py
    python scripts/train_baseline.py
    python scripts/build_decision_layer.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from cerberus.common.config import (
    REPORTS_DIR,
    SYNTHETIC_ENTITY_EDGES_CSV,
    SYNTHETIC_TRANSACTIONS_CSV,
)
from cerberus.decision.cost_matrix import (
    build_segment_routing,
    decision_layer_report,
    derive_segment_cost_matrices,
)
from cerberus.detection.point_risk import three_way_split, train
from cerberus.features.pipeline import build_features

DECISION_LAYER_JSON = REPORTS_DIR / "decision_layer.json"


def main() -> None:
    if not SYNTHETIC_TRANSACTIONS_CSV.exists():
        raise SystemExit("No data found — run `python scripts/generate_data.py` first.")

    txns = pd.read_csv(SYNTHETIC_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    edges = pd.read_csv(SYNTHETIC_ENTITY_EDGES_CSV)
    features = build_features(txns, edges)

    print("Deriving per-segment cost matrices from the training split...")
    train_df, _, _ = three_way_split(features)
    cost_matrices = derive_segment_cost_matrices(train_df)
    for seg, cm in cost_matrices.items():
        print(f"  {seg:24s} mean_amount={cm.mean_amount:8.2f}  fp_cost={cm.fp_cost:7.2f}  fn_cost={cm.fn_cost:8.2f}")

    print("\nRetraining to get calibrated scores (same seed, deterministic)...")
    result = train(features)

    print("Fitting thresholds on the calibration split, scoring on the test split...")
    routing = build_segment_routing(
        result.calib_df,
        result.calib_scores_calibrated,
        result.test_df,
        result.test_scores_calibrated,
        cost_matrices,
        result.cost_optimal_threshold,
    )

    print("\n--- Per-segment routing report (out-of-sample) ---")
    for seg, r in routing.items():
        print(
            f"  {seg:24s} block>={r.block_threshold:.3f}  review>={r.review_threshold:.3f}  "
            f"[{r.n_block} block / {r.n_review} review / {r.n_approve} approve]  "
            f"cost saved vs. global default: {r.cost_savings_pct:5.1f}%"
        )

    report = decision_layer_report(routing, result.cost_optimal_threshold, "baseline")
    print(
        f"\n=> Segmented routing saves {report['overall_savings_pct_vs_global_threshold']:.1f}% total cost vs. "
        "applying the single global threshold to every segment (thresholds fitted on calibration, scored on test)."
    )
    DECISION_LAYER_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {DECISION_LAYER_JSON}")


if __name__ == "__main__":
    main()

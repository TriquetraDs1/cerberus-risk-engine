"""The decision layer must choose its thresholds on data it is not then scored on.

It used to pick each segment's threshold on the same held-out rows it reported savings on.
These tests pin the separation so it cannot quietly come back.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.data.synthetic_rings import SEGMENTS
from cerberus.decision.cost_matrix import (
    SegmentCostMatrix,
    build_segment_routing,
    decision_layer_report,
    fit_thresholds,
)
from cerberus.detection.point_risk import cost_at_threshold


def _costs() -> dict[str, SegmentCostMatrix]:
    return {s: SegmentCostMatrix(s, 100.0, 5.0, 50.0) for s in SEGMENTS}


def _rows(rng: np.random.Generator, n_per_segment: int, fraud_scores_high: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    frames, scores = [], []
    for seg in SEGMENTS:
        y = (rng.random(n_per_segment) < 0.15).astype(int)
        base = rng.beta(2, 8, n_per_segment)
        s = np.where(y == 1, np.clip(base + (0.45 if fraud_scores_high else 0.0), 0, 1), base)
        frames.append(pd.DataFrame({"segment": seg, "label": y}))
        scores.append(s)
    return pd.concat(frames, ignore_index=True), np.concatenate(scores)


def test_thresholds_depend_only_on_the_selection_set():
    rng = np.random.default_rng(0)
    sel_df, sel_s = _rows(rng, 400)
    eval_a, score_a = _rows(rng, 300)
    eval_b, score_b = _rows(rng, 300, fraud_scores_high=False)  # a very different evaluation set

    ra = build_segment_routing(sel_df, sel_s, eval_a, score_a, _costs(), 0.2)
    rb = build_segment_routing(sel_df, sel_s, eval_b, score_b, _costs(), 0.2)
    for seg in SEGMENTS:
        assert ra[seg].block_threshold == rb[seg].block_threshold
        assert ra[seg].review_threshold == rb[seg].review_threshold


def test_changing_the_selection_labels_moves_the_thresholds():
    rng = np.random.default_rng(1)
    sel_df, sel_s = _rows(rng, 400)
    before = fit_thresholds(sel_df, sel_s, _costs())
    flipped = sel_df.assign(label=1 - sel_df["label"])
    after = fit_thresholds(flipped, sel_s, _costs())
    assert any(before[s]["block_threshold"] != after[s]["block_threshold"] for s in SEGMENTS)


def test_reported_cost_is_the_selected_threshold_measured_on_the_evaluation_rows():
    rng = np.random.default_rng(2)
    sel_df, sel_s = _rows(rng, 400)
    eval_df, eval_s = _rows(rng, 300)
    routing = build_segment_routing(sel_df, sel_s, eval_df, eval_s, _costs(), 0.2)
    for seg in SEGMENTS:
        m = (eval_df["segment"] == seg).to_numpy()
        expected = cost_at_threshold(
            eval_df.loc[m, "label"].to_numpy(), eval_s[m], routing[seg].block_threshold, 5.0, 50.0
        )
        assert routing[seg].cost_at_optimal_threshold == pytest.approx(expected)


def test_out_of_sample_cost_is_never_better_than_an_oracle_fitted_on_the_evaluation_rows():
    """The old behaviour reported the oracle's cost. A threshold chosen elsewhere can at best
    tie it, so on a noisy draw the honest number is usually strictly worse."""
    rng = np.random.default_rng(3)
    sel_df, sel_s = _rows(rng, 150)
    eval_df, eval_s = _rows(rng, 150)
    honest = build_segment_routing(sel_df, sel_s, eval_df, eval_s, _costs(), 0.2)
    oracle = build_segment_routing(eval_df, eval_s, eval_df, eval_s, _costs(), 0.2)
    for seg in SEGMENTS:
        assert honest[seg].cost_at_optimal_threshold >= oracle[seg].cost_at_optimal_threshold - 1e-9
    assert any(honest[s].cost_at_optimal_threshold > oracle[s].cost_at_optimal_threshold for s in SEGMENTS)


def test_report_records_how_it_was_fitted_and_is_the_shape_consumers_read():
    rng = np.random.default_rng(4)
    sel_df, sel_s = _rows(rng, 200)
    eval_df, eval_s = _rows(rng, 200)
    routing = build_segment_routing(sel_df, sel_s, eval_df, eval_s, _costs(), 0.2)
    report = decision_layer_report(routing, 0.2, "hardened")

    assert report["model_version"] == "hardened"
    assert report["thresholds_fitted_on"] == "calibration split"
    assert report["savings_measured_on"] == "test split"
    assert set(report["segments"]) == set(SEGMENTS)
    for seg in SEGMENTS:
        entry = report["segments"][seg]
        assert {"block_threshold", "review_threshold", "cost_matrix", "cost_savings_pct"} <= set(entry)
        assert entry["review_threshold"] < entry["block_threshold"]
    assert any("out-of-sample" in note for note in report["limitations"])

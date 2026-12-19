"""Tests for the hardening audit and the Booster-vs-classifier fix it exposed.

Independent of any trained artifact: tiny stub models and a small model trained on random
data, so these run in CI before — and regardless of — the full pipeline.
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.adversarial.attacker import score_ring
from cerberus.adversarial.audit import (
    bootstrap_decision_savings,
    clean_traffic_comparison,
    load_previous_transfer,
    out_of_sample_decision_savings,
)
from cerberus.adversarial.strategies import generate_baseline_ring
from cerberus.data.synthetic_rings import SEGMENTS
from cerberus.features.pipeline import FEATURE_COLUMNS


def _routing(block=0.8, review=0.4, fp=10.0, fn=100.0) -> dict:
    return {
        sg: {
            "block_threshold": block,
            "review_threshold": review,
            "cost_matrix": {"fp_cost": fp, "fn_cost": fn},
        }
        for sg in SEGMENTS
    }


class _StubModel:
    """Returns a preset score per row regardless of features."""

    def __init__(self, scores):
        self._scores = np.asarray(scores, dtype=float)

    def predict(self, X):
        assert len(X) == len(self._scores)
        return self._scores


class _Identity:
    def predict(self, x):
        return np.asarray(x, dtype=float)


def _frame(labels, segments=None, timestamps=None) -> pd.DataFrame:
    n = len(labels)
    df = pd.DataFrame(0.0, index=range(n), columns=FEATURE_COLUMNS)
    df["label"] = labels
    df["segment"] = segments if segments is not None else [SEGMENTS[0]] * n
    df["timestamp"] = timestamps if timestamps is not None else pd.date_range("2026-01-01", periods=n, freq="h")
    return df


def test_score_ring_treats_a_classifier_and_its_booster_identically():
    """An sklearn LGBMClassifier's .predict() returns hard 0/1 labels; a Booster's returns
    probabilities. The harness used to attack the baseline as one and the hardened model as
    the other, scoring before/after under different decision rules. Both must now agree.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((300, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = rng.integers(0, 2, 300)  # noisy labels -> genuinely non-saturated probabilities
    clf = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, verbose=-1, random_state=0).fit(X, y)

    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    calibrator.fit(clf.predict_proba(X)[:, 1], y)

    ring = generate_baseline_ring(np.random.default_rng(1), ring_size=6)
    routing = _routing(block=0.6, review=0.4)

    as_classifier = score_ring(ring, clf, calibrator, routing, 0.5)
    as_booster = score_ring(ring, clf.booster_, calibrator, routing, 0.5)
    assert as_classifier == as_booster


def test_clean_traffic_comparison_arithmetic():
    #            legit legit legit legit fraud fraud
    scores = [0.9, 0.5, 0.1, 0.1, 0.9, 0.2]
    df = _frame([0, 0, 0, 0, 1, 1])

    out = clean_traffic_comparison(df, {"m": (_StubModel(scores), _Identity())}, _routing())["m"]

    # block >= 0.8: row0 (legit -> FP), row4 (fraud -> TP). Missed fraud: row5.
    assert out["legit_blocked_rate"] == 1 / 4
    assert out["fraud_blocked_recall"] == 1 / 2
    # flagged (review or block) >= 0.4: rows 0, 1, 4
    assert out["legit_flagged_rate"] == 2 / 4
    assert out["fraud_flagged_recall"] == 1 / 2
    assert out["analyst_load_per_1000"] == 500.0
    # 1 false positive * 10 + 1 false negative * 100
    assert out["cost_at_block"] == 110.0


def test_clean_traffic_comparison_reports_each_model_separately():
    df = _frame([0, 1])
    out = clean_traffic_comparison(
        df,
        {"a": (_StubModel([0.1, 0.9]), _Identity()), "b": (_StubModel([0.9, 0.1]), _Identity())},
        _routing(),
    )
    assert out["a"]["cost_at_block"] == 0.0  # perfect
    assert out["b"]["cost_at_block"] == 10.0 + 100.0  # exactly wrong


def test_out_of_sample_savings_is_zero_not_a_crash_when_both_policies_are_free():
    # perfectly separable: every threshold between the classes costs nothing
    labels = [0, 1] * 100
    scores = np.array([0.1, 0.9] * 100)
    df = _frame(labels)
    out = out_of_sample_decision_savings(df, scores, _routing())
    assert out["in_sample_savings_pct"] == 0.0
    assert out["out_of_sample_savings_pct"] == 0.0
    assert out["optimism_pct_points"] == 0.0


def test_out_of_sample_savings_reports_positives_and_finite_numbers():
    rng = np.random.default_rng(3)
    n = 600
    segments = rng.choice(SEGMENTS, n)
    labels = (rng.random(n) < 0.1).astype(int)
    scores = np.clip(labels * 0.4 + rng.random(n) * 0.6, 0, 1)
    df = _frame(labels, segments=list(segments))

    out = out_of_sample_decision_savings(df, scores, _routing())

    assert sum(out["fraud_positives_per_segment"].values()) == int(labels.sum())
    for key in ("in_sample_savings_pct", "out_of_sample_savings_pct", "optimism_pct_points"):
        assert np.isfinite(out[key])
    assert set(out["costs"]) == {"in_seg", "in_glob", "oos_seg", "oos_glob"}


def test_fast_rerun_carries_a_previous_transfer_result_forward(tmp_path):
    """`--skip-transfer` is the command CI runs. It must never replace a ~10 minute result
    with null — that already happened once, by hand."""
    report = tmp_path / "hardening_audit.json"
    assert load_previous_transfer(report) is None  # no file

    report.write_text('{"leave_one_strategy_out": null}')
    assert load_previous_transfer(report) is None  # a previous fast run holds nothing worth keeping

    report.write_text("not json")
    assert load_previous_transfer(report) is None  # corrupt file degrades, doesn't crash

    report.write_text('{"leave_one_strategy_out": {"mean": {}}, "n_seeds": 3}')
    assert load_previous_transfer(report)["n_seeds"] == 3


def test_bootstrap_savings_is_zero_when_segment_thresholds_equal_the_global_one():
    df = _frame([0, 1] * 200, segments=[SEGMENTS[i % 4] for i in range(400)])
    scores = np.linspace(0, 1, len(df))
    routing = {
        g: {"block_threshold": 0.5, "cost_matrix": {"fp_cost": 5.0, "fn_cost": 50.0}} for g in SEGMENTS
    }
    out = bootstrap_decision_savings(df, scores, routing, global_threshold=0.5, n_boot=200)
    assert out["point_pct"] == 0.0
    assert out["ci95_low_pct"] == out["ci95_high_pct"] == 0.0


def test_bootstrap_savings_interval_brackets_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(
        {"label": (rng.random(n) < 0.2).astype(int), "segment": rng.choice(SEGMENTS, n)}
    )
    scores = np.where(df["label"] == 1, rng.beta(4, 3, n), rng.beta(2, 6, n))
    routing = {
        g: {"block_threshold": 0.35, "cost_matrix": {"fp_cost": 5.0, "fn_cost": 50.0}} for g in SEGMENTS
    }
    a = bootstrap_decision_savings(df, scores, routing, global_threshold=0.6, n_boot=300, seed=1)
    b = bootstrap_decision_savings(df, scores, routing, global_threshold=0.6, n_boot=300, seed=1)
    assert a == b
    assert a["ci95_low_pct"] <= a["point_pct"] <= a["ci95_high_pct"]
    assert a["point_pct"] > 0  # a threshold nearer the cost-optimal one beats a far-off global one

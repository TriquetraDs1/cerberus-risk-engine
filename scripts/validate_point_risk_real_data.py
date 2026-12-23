#!/usr/bin/env python
"""Train and test the point-risk recipe on real card payments.

Every other result in this repo comes from data the repo generated. This one does not: it uses the
public Kaggle card dataset (284,807 European card payments over two days in September 2013, 492 of
them fraud).

What it tests: whether the *recipe* (these LightGBM settings, isotonic calibration, a threshold
chosen on cost, a chronological split) works on real fraud. What it cannot test:

  * the deployed model, whose features are account velocity, device sharing and segment. This
    dataset has none of those columns, so a separate model is trained on what it does have;
  * the ring detector and the attack harness, which need accounts and devices.

Rules, fixed before the first run and not changed after seeing the result:

  * exact duplicate rows are dropped, so no payment sits on both sides of a split;
  * train on the earliest 64%, choose the threshold on the next 16%, report on the last 20%;
  * LGBM_PARAMS as they are, tuned on synthetic data. No tuning here;
  * `Time` is left out. It only counts seconds since the start, so a tree could learn "later rows";
  * logistic regression gets the same split, as the bar to beat;
  * the usual random split is reported next to it, because it is commonly used on this
    dataset and it is not how a fraud model is used.

Usage:
    python scripts/validate_point_risk_real_data.py     # needs data/raw/creditcard.csv; ~1 min

Writes reports/real_data_point_risk.json.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cerberus.adversarial.audit import paired_bootstrap_metric_diff
from cerberus.common.config import KAGGLE_CREDITCARD_CSV, REPORTS_DIR, settings
from cerberus.detection.calibration import calibrate_and_report
from cerberus.detection.point_risk import (
    DEFAULT_FN_COST,
    DEFAULT_FP_COST,
    cost_at_threshold,
    cost_sensitive_threshold,
    fit_classifier,
    three_way_split,
)

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
REPORT_JSON = REPORTS_DIR / "real_data_point_risk.json"
N_BOOTSTRAP = 1000


def fit_logistic(X: pd.DataFrame, y: pd.Series):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    return model.fit(X, y)


MODELS = {"cerberus_recipe": fit_classifier, "logistic_regression": fit_logistic}


def bootstrap_interval(y: np.ndarray, score: np.ndarray, metric, rng: np.random.Generator) -> list[float]:
    """95% interval, resampling fraud and legitimate rows separately so every draw has fraud in it."""
    fraud, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(N_BOOTSTRAP):
        rows = np.concatenate([rng.choice(fraud, len(fraud)), rng.choice(legit, len(legit))])
        draws.append(metric(y[rows], score[rows]))
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def evaluate(train: pd.DataFrame, calib: pd.DataFrame, test: pd.DataFrame, fit, intervals: bool):
    """Fit on `train`, calibrate and choose the threshold on `calib`, score `test` once.
    Returns the metrics and the raw test scores."""
    model = fit(train[FEATURES], train["label"])
    raw_calib = model.predict_proba(calib[FEATURES])[:, 1]
    raw_test = model.predict_proba(test[FEATURES])[:, 1]
    y_calib, y = calib["label"].to_numpy(), test["label"].to_numpy()

    calibrator = calibrate_and_report(raw_calib, y_calib, raw_test, y).calibrator
    threshold, _ = cost_sensitive_threshold(y_calib, calibrator.predict(raw_calib), DEFAULT_FP_COST, DEFAULT_FN_COST)
    flagged = calibrator.predict(raw_test) >= threshold

    # Ranking is measured on the raw score: with this little fraud, isotonic calibration collapses
    # the scores into a few steps, and those ties would blur the ranking.
    out = {
        "roc_auc": float(roc_auc_score(y, raw_test)),
        "pr_auc": float(average_precision_score(y, raw_test)),
        "threshold": float(threshold),
        "frauds_in_test": int(y.sum()),
        "frauds_caught": int((flagged & (y == 1)).sum()),
        "false_alarms": int((flagged & (y == 0)).sum()),
        "legitimate_in_test": int((y == 0).sum()),
        "cost": cost_at_threshold(y, flagged.astype(float), 0.5, DEFAULT_FP_COST, DEFAULT_FN_COST),
        "cost_if_nothing_were_flagged": DEFAULT_FN_COST * int(y.sum()),
    }
    if intervals:
        rng = np.random.default_rng(settings.random_seed)
        out["roc_auc_ci95"] = bootstrap_interval(y, raw_test, roc_auc_score, rng)
        out["pr_auc_ci95"] = bootstrap_interval(y, raw_test, average_precision_score, rng)
    return out, raw_test


def random_split(df: pd.DataFrame, seed: int):
    rest, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    train, calib = train_test_split(rest, test_size=0.2, stratify=rest["label"], random_state=seed)
    return train, calib, test


def run(df: pd.DataFrame, intervals: bool = True) -> dict:
    """`df` is the Kaggle table as published. Separate from main() so a test can pass a small fake."""
    n_raw = len(df)
    df = df.drop_duplicates().rename(columns={"Class": "label", "Time": "timestamp"})
    by_time = three_way_split(df)
    by_chance = random_split(df, settings.random_seed)
    later = {name: evaluate(*by_time, fit, intervals) for name, fit in MODELS.items()}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "Kaggle mlg-ulb/creditcardfraud: European card payments, two days, September 2013",
        "n_payments": len(df),
        "n_duplicates_dropped": n_raw - len(df),
        "n_frauds": int(df["label"].sum()),
        "split_sizes": dict(zip(("train", "calibration", "test"), map(len, by_time), strict=True)),
        "split_frauds": dict(
            zip(("train", "calibration", "test"), (int(p["label"].sum()) for p in by_time), strict=True)
        ),
        "fp_cost": DEFAULT_FP_COST,
        "fn_cost": DEFAULT_FN_COST,
        "tested_on_later_payments": {name: metrics for name, (metrics, _) in later.items()},
        # Same test payments for both models, so the interval is on the difference itself.
        "recipe_minus_logistic_regression": paired_bootstrap_metric_diff(
            by_time[2]["label"].to_numpy(),
            later["logistic_regression"][1],
            later["cerberus_recipe"][1],
            n_boot=N_BOOTSTRAP if intervals else 20,
        ),
        "tested_on_a_random_split": {name: evaluate(*by_chance, fit, False)[0] for name, fit in MODELS.items()},
        "not_tested_here": (
            "The deployed model's own features, the ring detector and the attack harness: this dataset "
            "has no accounts, devices or segments."
        ),
    }


def main() -> None:
    if not KAGGLE_CREDITCARD_CSV.exists():
        raise SystemExit(
            f"{KAGGLE_CREDITCARD_CSV} not found. Download creditcard.csv from "
            "https://www.kaggle.com/mlg-ulb/creditcardfraud"
        )
    report = run(pd.read_csv(KAGGLE_CREDITCARD_CSV))
    REPORT_JSON.write_text(json.dumps(report, indent=2))

    print(f"{report['n_payments']:,} payments, {report['n_frauds']} frauds; per split {report['split_frauds']}")
    for split in ("tested_on_later_payments", "tested_on_a_random_split"):
        print(f"\n{split.replace('_', ' ')}")
        for name, r in report[split].items():
            ci = " [{:.3f}, {:.3f}]".format(*r["pr_auc_ci95"]) if "pr_auc_ci95" in r else ""
            print(
                f"  {name:20s} ROC-AUC {r['roc_auc']:.4f}  PR-AUC {r['pr_auc']:.4f}{ci}  caught "
                f"{r['frauds_caught']}/{r['frauds_in_test']}, {r['false_alarms']} false alarms in "
                f"{r['legitimate_in_test']:,}  cost {r['cost']:,.0f} (flag nothing: {r['cost_if_nothing_were_flagged']:,.0f})"
            )
    d = report["recipe_minus_logistic_regression"]["pr_auc"]
    print(f"\nRecipe minus logistic regression, PR-AUC: {d['diff']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]")
    print(f"Wrote {REPORT_JSON}")


if __name__ == "__main__":
    main()

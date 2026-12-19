"""Audit of the hardening headline: three measurements the headline table does not show.

The adversarial harness reports "recall before / under attack / after hardening". That is
the project's best result, and it has three gaps — the kind a sceptical reviewer finds in
five minutes. This module measures each one rather than arguing about it.

  1. **What hardening costs on normal traffic.** A model can reach 100% recall on attacks
     by flagging everything unusual. The headline says nothing about the legitimate
     customers it now blocks. `clean_traffic_comparison` scores baseline and hardened on
     the clean held-out set at the production thresholds.

  2. **Whether hardening transfers.** The model is hardened on attacks produced by the
     same three generators it is then scored against. Recovering from an attack you
     trained on is memorisation until shown otherwise. `leave_one_strategy_out` hardens on
     two families and attacks with the third.

  3. **Whether the decision layer's savings are real.** The decision layer used to pick each
     segment's threshold on the same rows it reported savings on — with four thresholds
     against one, in-sample savings overstate. It now fits on the calibration split and
     scores on the test split; `out_of_sample_decision_savings` stays as an independent
     cross-check, picking on one half of the held-out set and evaluating on the other.

Both models are audited at thresholds fitted for their OWN score distribution, which is what
the serving API now applies. The earlier audit scored the hardened model at thresholds that had
been tuned in-sample on the baseline's held-out rows, which flattered the baseline and produced a
large apparent cost of hardening that disappears when both are fitted the same way. The
mismatched case is kept in the report as `hardened_at_baseline_thresholds` so that comparison
stays visible.

Defensive-only, like everything in this package: every attack is a fresh synthetic ring
scored against locally-loaded model files. Nothing here touches a real system.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cerberus.adversarial.attacker import SearchResult
from cerberus.adversarial.harness import (
    STRATEGIES,
    decision_layer_for,
    generate_hardening_examples,
    retrain_hardened_model,
    run_evasion_search,
)
from cerberus.data.synthetic_rings import SEGMENTS
from cerberus.detection.point_risk import cost_at_threshold, cost_sensitive_threshold
from cerberus.features.pipeline import FEATURE_COLUMNS

# --------------------------------------------------------------------------------------
# 1. Clean-traffic cost
# --------------------------------------------------------------------------------------


def _raw_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Probabilities from a Booster or an sklearn LGBMClassifier (whose .predict() would
    return hard labels — see attacker.score_ring for why that distinction matters)."""
    return getattr(model, "booster_", model).predict(X)


def clean_traffic_comparison(
    test_df: pd.DataFrame,
    models: dict[str, tuple[object, object]],
    segment_routing: dict,
    routing_by_model: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Score each (model, calibrator) on clean held-out traffic at per-segment thresholds,
    and report what each does to legitimate customers.

    `segment_routing` is the default for every model. `routing_by_model` overrides it per
    name, so a model can be scored at thresholds fitted for its own score distribution (the
    production setup) while the same model is also scored at someone else's thresholds (the
    mismatch the serving API used to have). Thresholds are never re-tuned on this data.
    """
    y = test_df["label"].to_numpy()
    segs = test_df["segment"].to_numpy()
    X = test_df[FEATURE_COLUMNS]

    n_legit, n_fraud = int((y == 0).sum()), int((y == 1).sum())
    out: dict[str, dict] = {}
    for name, (model, calibrator) in models.items():
        routing = (routing_by_model or {}).get(name, segment_routing)
        block_t = np.array([routing[s]["block_threshold"] for s in segs])
        review_t = np.array([routing[s]["review_threshold"] for s in segs])
        fp_cost = np.array([routing[s]["cost_matrix"]["fp_cost"] for s in segs])
        fn_cost = np.array([routing[s]["cost_matrix"]["fn_cost"] for s in segs])
        scores = calibrator.predict(_raw_scores(model, X))
        block = scores >= block_t
        flagged = scores >= review_t  # review or block — what an analyst actually sees
        fp = block & (y == 0)
        fn = ~block & (y == 1)
        out[name] = {
            "roc_auc": float(roc_auc_score(y, scores)),
            "pr_auc": float(average_precision_score(y, scores)),
            "n_legit": n_legit,
            "n_fraud": n_fraud,
            "legit_blocked_rate": float(fp.sum() / max(n_legit, 1)),
            "legit_flagged_rate": float((flagged & (y == 0)).sum() / max(n_legit, 1)),
            "fraud_blocked_recall": float((block & (y == 1)).sum() / max(n_fraud, 1)),
            "fraud_flagged_recall": float((flagged & (y == 1)).sum() / max(n_fraud, 1)),
            "analyst_load_per_1000": float(flagged.mean() * 1000),
            "cost_at_block": float((fp * fp_cost).sum() + (fn * fn_cost).sum()),
        }
    return out


# --------------------------------------------------------------------------------------
# 2. Leave-one-strategy-out transfer
# --------------------------------------------------------------------------------------


def _components(result: SearchResult) -> dict:
    s = result.best_score
    return {
        "point_risk_caught": s.point_risk_caught_fraction,
        "ring_recovered": s.ring_recovered_fraction,
        "combined": s.combined_score,
    }


def leave_one_strategy_out(
    booster,
    calibrator,
    segment_routing: dict,
    global_default_threshold: float,
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    seed: int,
    n_restarts: int = 5,
    n_steps: int = 15,
    searcher: str = "hillclimb",
    test_df: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """For each strategy S, harden on the *other two* families only, then attack the
    retrained model with S — a family it never saw a single example of.

    Three numbers per strategy, all against a fresh search of the same budget:
      - `baseline`:  the original model under attack (what hardening is trying to fix)
      - `transfer`:  hardened WITHOUT S, attacked with S  (does hardening generalise?)
      - `seen`:      hardened WITH S, attacked with S     (the headline's own setup)

    `seen - baseline` is the headline's gain; `transfer - baseline` is the part of it that
    survives contact with an attack the model was not trained on. The gap between them is
    how much of the headline is memorisation.

    When `test_df` is given, every retrained model is attacked under thresholds fitted for
    its own score distribution (as the serving API now does); otherwise all models share the
    baseline's `segment_routing`, which is how the earlier audit ran.
    """
    rng = np.random.default_rng(seed)
    kw = dict(rng=rng, n_restarts=n_restarts, n_steps=n_steps, searcher=searcher)

    def attack(model, cal, **extra):
        if test_df is None:
            routing, thr = segment_routing, global_default_threshold
        else:
            layer = decision_layer_for(model, cal, train_df, calib_df, test_df, "retrained")
            routing, thr = layer["segments"], layer["global_default_threshold"]
        return run_evasion_search(model, cal, segment_routing=routing, global_default_threshold=thr, **kw, **extra)

    original = run_evasion_search(
        booster, calibrator, segment_routing=segment_routing,
        global_default_threshold=global_default_threshold, **kw,
    )

    full_examples = generate_hardening_examples(original, rng)
    full_model, full_cal = retrain_hardened_model(train_df, calib_df, full_examples, seed)
    full = attack(full_model, full_cal)

    out: dict[str, dict] = {}
    for held_out in STRATEGIES:
        seen_results = {s: r for s, r in original.items() if s != held_out}
        examples = generate_hardening_examples(seen_results, rng)
        model, cal = retrain_hardened_model(train_df, calib_df, examples, seed)
        transfer = attack(model, cal, strategies=(held_out,))[held_out]
        out[held_out] = {
            "baseline": _components(original[held_out]),
            "transfer": _components(transfer),
            "seen": _components(full[held_out]),
            "n_training_examples_transfer": len(examples),
            "n_training_examples_seen": len(full_examples),
        }
    return out


# --------------------------------------------------------------------------------------
# 3. Out-of-sample decision-layer savings
# --------------------------------------------------------------------------------------


def _fold_cost(y, s, seg, thresholds: dict[str, float], costs: dict[str, tuple[float, float]]) -> float:
    total = 0.0
    for sg in SEGMENTS:
        m = seg == sg
        if m.any():
            fp, fn = costs[sg]
            total += cost_at_threshold(y[m], s[m], thresholds[sg], fp, fn)
    return total


def _select_thresholds(y, s, seg, costs, fp_global: float, fn_global: float):
    per_segment = {}
    for sg in SEGMENTS:
        m = seg == sg
        fp, fn = costs[sg]
        per_segment[sg] = cost_sensitive_threshold(y[m], s[m], fp, fn)[0] if m.any() else 0.5
    global_thr = cost_sensitive_threshold(y, s, fp_global, fn_global)[0]
    return per_segment, {sg: global_thr for sg in SEGMENTS}


def out_of_sample_decision_savings(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    segment_routing: dict,
    fp_global: float = 5.0,
    fn_global: float = 50.0,
) -> dict:
    """Segmented vs. single-global-threshold cost, with thresholds chosen on data the
    cost is NOT measured on.

    Two-fold, time-ordered: split the held-out rows in half, choose thresholds on one half
    and measure cost on the other, then swap and sum. Compared against the same
    selection-and-measurement on the *same* half (the in-sample number the decision layer
    reports). The difference is the optimism built into the headline savings figure.

    Costs always use each segment's own matrix, so the two policies differ only in the
    threshold: one per segment versus one for everyone.
    """
    order = np.argsort(pd.to_datetime(test_df["timestamp"]).to_numpy(), kind="stable")
    y = test_df["label"].to_numpy()[order]
    s = np.asarray(scores)[order]
    seg = test_df["segment"].to_numpy()[order]
    costs = {
        sg: (segment_routing[sg]["cost_matrix"]["fp_cost"], segment_routing[sg]["cost_matrix"]["fn_cost"])
        for sg in SEGMENTS
    }

    half = len(y) // 2
    folds = [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]

    totals = {"in_seg": 0.0, "in_glob": 0.0, "oos_seg": 0.0, "oos_glob": 0.0}
    for select, evaluate in folds:
        ys, ss, sgs = y[select], s[select], seg[select]
        ye, se, sge = y[evaluate], s[evaluate], seg[evaluate]

        # out-of-sample: choose on `select`, measure on `evaluate`
        per, glob = _select_thresholds(ys, ss, sgs, costs, fp_global, fn_global)
        totals["oos_seg"] += _fold_cost(ye, se, sge, per, costs)
        totals["oos_glob"] += _fold_cost(ye, se, sge, glob, costs)

        # in-sample: choose AND measure on `evaluate` — the decision layer's own method
        per, glob = _select_thresholds(ye, se, sge, costs, fp_global, fn_global)
        totals["in_seg"] += _fold_cost(ye, se, sge, per, costs)
        totals["in_glob"] += _fold_cost(ye, se, sge, glob, costs)

    def pct(seg_cost, glob_cost):
        return float(100.0 * (glob_cost - seg_cost) / glob_cost) if glob_cost > 0 else 0.0

    in_pct = pct(totals["in_seg"], totals["in_glob"])
    oos_pct = pct(totals["oos_seg"], totals["oos_glob"])
    positives_per_segment = {sg: int(y[seg == sg].sum()) for sg in SEGMENTS}
    return {
        "in_sample_savings_pct": in_pct,
        "out_of_sample_savings_pct": oos_pct,
        "optimism_pct_points": in_pct - oos_pct,
        "costs": {k: float(v) for k, v in totals.items()},
        "fraud_positives_per_segment": positives_per_segment,
    }


def paired_bootstrap_metric_diff(
    y: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 500, seed: int = 0
) -> dict:
    """95% interval for (b - a) in ROC-AUC and PR-AUC, resampling the SAME rows for both models.

    Pairing matters: the two models are scored on identical transactions, so most of the
    variance cancels and the interval is much tighter than two independent ones would be.
    Resamples test rows only; it does not capture training randomness.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    out: dict[str, dict] = {}
    draws = {"roc_auc": [], "pr_auc": []}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():  # a degenerate draw with one class cannot be scored
            continue
        draws["roc_auc"].append(roc_auc_score(y[i], scores_b[i]) - roc_auc_score(y[i], scores_a[i]))
        draws["pr_auc"].append(average_precision_score(y[i], scores_b[i]) - average_precision_score(y[i], scores_a[i]))
    point = {
        "roc_auc": roc_auc_score(y, scores_b) - roc_auc_score(y, scores_a),
        "pr_auc": average_precision_score(y, scores_b) - average_precision_score(y, scores_a),
    }
    for name, d in draws.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[name] = {"diff": float(point[name]), "ci95_low": float(lo), "ci95_high": float(hi)}
    out["n_boot"] = n_boot
    return out


def bootstrap_decision_savings(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    segment_routing: dict,
    global_threshold: float,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """How much the decision layer's saving moves when the held-out rows are resampled.

    The thresholds are held fixed (they were fitted on the calibration split), so this measures
    only evaluation noise: with 30-133 fraud rows per segment, a handful of frauds falling one
    side of a threshold moves the saving a lot. It does NOT capture selection noise (how
    different the thresholds would be on another calibration draw); the two-fold
    `out_of_sample_decision_savings` is the cruder check of that.
    """
    y = test_df["label"].to_numpy()
    seg = test_df["segment"].to_numpy()
    s = np.asarray(scores)
    block_t = np.array([segment_routing[g]["block_threshold"] for g in seg])
    fp = np.array([segment_routing[g]["cost_matrix"]["fp_cost"] for g in seg])
    fn = np.array([segment_routing[g]["cost_matrix"]["fn_cost"] for g in seg])

    def row_cost(threshold) -> np.ndarray:
        blocked = s >= threshold
        return (blocked & (y == 0)) * fp + (~blocked & (y == 1)) * fn

    seg_cost, glob_cost = row_cost(block_t), row_cost(global_threshold)
    point = 100.0 * (glob_cost.sum() - seg_cost.sum()) / glob_cost.sum()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    sc, gc = seg_cost[idx].sum(axis=1), glob_cost[idx].sum(axis=1)
    draws = 100.0 * (gc - sc) / np.where(gc > 0, gc, np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {
        "point_pct": float(point),
        "ci95_low_pct": float(lo),
        "ci95_high_pct": float(hi),
        "share_of_draws_positive": float(np.nanmean(draws > 0)),
        "n_boot": n_boot,
    }


def load_previous_transfer(report_path: Path) -> dict | None:
    """The previous report, if it holds leave-one-strategy-out results.

    The transfer test takes ~10 minutes; the rest of the audit takes seconds. A fast re-run
    (`--skip-transfer`, which CI uses) must not overwrite a slow result with `null` — it
    carries the previous one forward instead, stamped with when it was actually produced.
    """
    if not report_path.exists():
        return None
    try:
        previous = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return None
    return previous if previous.get("leave_one_strategy_out") else None

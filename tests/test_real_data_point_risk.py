"""The real-card-data test, run on a small fake table with the same columns (the real file is not in
the repo). Checks the rules the script promises, not the published numbers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import validate_point_risk_real_data as real  # noqa: E402


@pytest.fixture
def fake_card_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 4_000
    fraud = rng.random(n) < 0.05
    columns = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    columns["V1"] = columns["V1"] + 3 * fraud
    df = pd.DataFrame({"Time": np.sort(rng.uniform(0, 172_800, n)), **columns, "Amount": rng.lognormal(3, 1, n)})
    df["Class"] = fraud.astype(int)
    return pd.concat([df, df.iloc[:25]], ignore_index=True)  # 25 exact duplicates


def test_duplicates_are_dropped_and_the_test_rows_come_last(fake_card_data):
    report = real.run(fake_card_data, intervals=False)
    assert report["n_duplicates_dropped"] == 25
    assert report["n_payments"] == 4_000

    clean = fake_card_data.drop_duplicates().rename(columns={"Class": "label", "Time": "timestamp"})
    train, calib, test = real.three_way_split(clean)
    assert train["timestamp"].max() <= calib["timestamp"].min()
    assert calib["timestamp"].max() <= test["timestamp"].min()


def test_the_clock_is_not_a_feature():
    assert not {"Time", "timestamp"} & set(real.FEATURES)


def test_counts_add_up_and_a_learnable_signal_is_learned(fake_card_data):
    report = real.run(fake_card_data, intervals=False)
    r = report["tested_on_later_payments"]["cerberus_recipe"]
    assert r["roc_auc"] > 0.85
    assert r["frauds_caught"] <= r["frauds_in_test"] == report["split_frauds"]["test"]
    missed = r["frauds_in_test"] - r["frauds_caught"]
    assert r["cost"] == report["fp_cost"] * r["false_alarms"] + report["fn_cost"] * missed

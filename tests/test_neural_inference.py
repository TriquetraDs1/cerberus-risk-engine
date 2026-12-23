"""The NumPy versions of the two neural networks must give PyTorch's answers, and the live API must build
the same window training did. The expected values come from PyTorch 2.13 and PyTorch Geometric with these
exact weights, so the check also runs where PyTorch is not installed (CI, the deployed image)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.data.synthetic_rings import SEGMENTS
from cerberus.detection.neural_inference import SequenceModel, gnn_ring_scores
from cerberus.features.sequences import build_sequences, window_from_history


@pytest.fixture
def weights(tmp_path):
    """Random weights for both networks, drawn in a fixed order, and an input for each."""
    rng = np.random.default_rng(7)

    def draw(*shape):
        return rng.normal(size=shape).astype(np.float32)

    gru = {}
    for layer, n_in in ((0, 3), (1, 4)):
        gru[f"gru.weight_ih_l{layer}"], gru[f"gru.weight_hh_l{layer}"] = draw(12, n_in), draw(12, 4)
        gru[f"gru.bias_ih_l{layer}"], gru[f"gru.bias_hh_l{layer}"] = draw(12), draw(12)
    gru["head.weight"], gru["head.bias"] = draw(1, 4), draw(1)
    windows = draw(3, 5, 3)
    gnn = {}
    for conv, n_in in (("conv1", 2), ("conv2", 4)):
        gnn[f"{conv}.lin_l.weight"], gnn[f"{conv}.lin_l.bias"] = draw(4, n_in), draw(4)
        gnn[f"{conv}.lin_r.weight"] = draw(4, n_in)
    gnn["head.weight"], gnn["head.bias"] = draw(1, 4), draw(1)
    nodes = draw(4, 2)
    np.savez(tmp_path / "gru.npz", **gru, calibration_x=[0.0, 0.5, 1.0], calibration_y=[0.0, 0.1, 1.0])
    np.savez(tmp_path / "gnn.npz", **gnn)
    return tmp_path, windows, nodes


def test_gru_matches_pytorch_and_applies_the_calibration(weights):
    folder, windows, _ = weights
    model = SequenceModel(folder / "gru.npz")
    raw = model.raw(windows)
    assert raw == pytest.approx([0.893161, 0.817677, 0.892276], abs=1e-5)
    assert model.score(windows) == pytest.approx(0.1 + (raw - 0.5) * 1.8, abs=1e-6)


def test_graphsage_matches_pytorch_including_a_node_with_no_links(weights):
    folder, _, nodes = weights
    links = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])  # node 3 has none
    assert gnn_ring_scores(nodes, links, folder / "gnn.npz") == pytest.approx(
        [0.099241, 0.003574, 0.533784, 0.03922], abs=1e-5
    )


def test_the_live_window_is_the_training_window():
    """Long histories with mixed segments: the two cases the live code used to get wrong."""
    rng = np.random.default_rng(3)
    n = 60
    txns = pd.DataFrame({
        "account_id": rng.choice(["a", "b", "c"], n),
        "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 900, n)), unit="h"),
        "amount": rng.uniform(1, 500, n),
        "segment": rng.choice(SEGMENTS, n),
        "label": 0,
    })
    X, _, ordered = build_sequences(txns)
    for i, row in enumerate(ordered.itertuples()):
        past = ordered.iloc[: i + 1]
        past = past[past["account_id"] == row.account_id]
        window = window_from_history(list(past["timestamp"]), list(past["amount"]), list(past["segment"]))
        np.testing.assert_allclose(window[0], X[i], atol=1e-6)

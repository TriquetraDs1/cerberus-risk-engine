"""Run the two small neural networks with NumPy alone.

PyTorch is needed to train them, not to use them. Importing it costs more memory than the free host has
(512 MB), which kept both models off the deployed API. The networks are a two-layer GRU and a two-layer
GraphSAGE, about 30k weights together, so the forward passes are written out here instead.

The training scripts export to `models/*.npz`: plain arrays, no pickles, small enough to commit.
`tests/test_neural_inference.py` checks these functions against PyTorch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cerberus.common.config import MODELS_DIR

SEQUENCE_NPZ = MODELS_DIR / "sequence_risk.npz"
GNN_NPZ = MODELS_DIR / "gnn_ring.npz"


def export(state_dict, path: Path, **extra: np.ndarray) -> None:
    """Save a PyTorch state dict, and any extra arrays, as plain NumPy arrays."""
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in state_dict.items()}, **extra)


def export_sequence(state_dict, calibrator, path: Path = SEQUENCE_NPZ) -> None:
    export(
        state_dict, path,
        calibration_x=np.asarray(calibrator.X_thresholds_), calibration_y=np.asarray(calibrator.y_thresholds_),
    )


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class SequenceModel:
    """The GRU of `sequence_risk.build_model`, plus its isotonic calibration."""

    def __init__(self, path: Path = SEQUENCE_NPZ) -> None:
        self.w = _load(path)

    def raw(self, windows: np.ndarray) -> np.ndarray:
        """Uncalibrated scores for (batch, steps, features)."""
        w, steps = self.w, windows
        layer = 0
        while f"gru.weight_ih_l{layer}" in w:
            w_in, w_hid = w[f"gru.weight_ih_l{layer}"].T, w[f"gru.weight_hh_l{layer}"].T
            b_in, b_hid = w[f"gru.bias_ih_l{layer}"], w[f"gru.bias_hh_l{layer}"]
            hidden = np.zeros((len(steps), w_hid.shape[0]), dtype=np.float32)
            outputs = []
            for t in range(steps.shape[1]):
                # PyTorch stacks the reset, update and candidate weights in that order.
                r_in, z_in, n_in = np.split(steps[:, t] @ w_in + b_in, 3, axis=1)
                r_hid, z_hid, n_hid = np.split(hidden @ w_hid + b_hid, 3, axis=1)
                reset, update = _sigmoid(r_in + r_hid), _sigmoid(z_in + z_hid)
                hidden = (1 - update) * np.tanh(n_in + reset * n_hid) + update * hidden
                outputs.append(hidden)
            steps = np.stack(outputs, axis=1)
            layer += 1
        return _sigmoid(steps[:, -1] @ w["head.weight"].T + w["head.bias"])[:, 0]

    def score(self, windows: np.ndarray) -> np.ndarray:
        """Calibrated P(fraud). Isotonic regression predicts by linear interpolation, clipped at the ends."""
        return np.interp(self.raw(windows), self.w["calibration_x"], self.w["calibration_y"])


def gnn_ring_scores(features: np.ndarray, edge_index: np.ndarray, path: Path = GNN_NPZ) -> np.ndarray:
    """The GraphSAGE of `gnn_ring.build_model`: each layer adds the node to the mean of its neighbours."""
    w, x = _load(path), features
    source, target = edge_index
    n_neighbours = np.maximum(np.bincount(target, minlength=len(x)), 1)[:, None]
    for conv in ("conv1", "conv2"):
        total = np.zeros_like(x)
        np.add.at(total, target, x[source])
        mean = total / n_neighbours
        x = np.maximum(mean @ w[f"{conv}.lin_l.weight"].T + w[f"{conv}.lin_l.bias"] + x @ w[f"{conv}.lin_r.weight"].T, 0)
        x = x.astype(np.float32)
    return _sigmoid(x @ w["head.weight"].T + w["head.bias"])[:, 0]

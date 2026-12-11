"""
QUANTARA V4 inference (raw 30 WDBC features -> diagnosis).

Pipeline (identical to training):
  raw features -> StandardScaler -> PCA(4) -> MinMax(-pi, pi) angle scaler
  -> 4-qubit AngleEmbedding(RY) + 3x StronglyEntanglingLayers -> <Z_i> (4)
  -> concat[PCA(4), <Z>(4)] -> linear head -> sigmoid = P(benign)

Label convention: 0 = malignant, 1 = benign  (P is probability of BENIGN).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pennylane as qml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

N_QUBITS = 4
N_LAYERS = 3

_dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(_dev, interface="numpy")
def _circuit(features, weights):
    qml.AngleEmbedding(features, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    params = np.load(MODELS_DIR / "v4_complete_parameters.npy")
    q_end = N_LAYERS * N_QUBITS * 3
    return {
        "scaler": joblib.load(MODELS_DIR / "standard_scaler.joblib"),
        "pca": joblib.load(MODELS_DIR / "pca_4_components.joblib"),
        "angle_scaler": joblib.load(MODELS_DIR / "v4_quantum_angle_scaler.joblib"),
        "q_weights": params[:q_end].reshape(N_LAYERS, N_QUBITS, 3),
        "head_w": params[q_end : q_end + 2 * N_QUBITS],
        "head_b": float(params[q_end + 2 * N_QUBITS]),
    }


def predict(X_raw) -> dict:
    """X_raw: array/DataFrame (n, 30) in the WDBC feature order."""
    art = load_artifacts()
    X = art["scaler"].transform(X_raw)
    pca = art["pca"].transform(X)
    ang = art["angle_scaler"].transform(pca)
    q = np.array(
        [np.array(_circuit(s, art["q_weights"])) for s in ang], dtype=float
    )
    fused = np.concatenate([pca, q], axis=1)
    logit = fused @ art["head_w"] + art["head_b"]
    p_benign = 1.0 / (1.0 + np.exp(-logit))
    return {
        "p_benign": p_benign,
        "p_malignant": 1.0 - p_benign,
        "label": (p_benign >= 0.5).astype(int),
        "quantum_features": q,
        "pca_features": pca,
        "logit": logit,
    }

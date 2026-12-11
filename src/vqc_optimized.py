from pathlib import Path
import json

import numpy as onp
import pandas as pd
import pennylane as qml

from pennylane import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# CONFIGURATION
# ============================================================

N_QUBITS = 4
N_LAYERS = 3

RANDOM_STATE = 42

onp.random.seed(RANDOM_STATE)


# ============================================================
# QUANTUM DEVICE
# ============================================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    X_train = pd.read_csv(
        PROCESSED_DATA_DIR / "X_train_pca.csv"
    ).values

    X_test = pd.read_csv(
        PROCESSED_DATA_DIR / "X_test_pca.csv"
    ).values

    y_train = pd.read_csv(
        PROCESSED_DATA_DIR / "y_train.csv"
    ).squeeze("columns").values

    y_test = pd.read_csv(
        PROCESSED_DATA_DIR / "y_test.csv"
    ).squeeze("columns").values

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# ANGLE NORMALIZATION
# ============================================================

def normalize_angles(
    X_train,
    X_test
):

    scaler = MinMaxScaler(
        feature_range=(
            -onp.pi,
            onp.pi
        )
    )

    X_train_normalized = scaler.fit_transform(
        X_train
    )

    X_test_normalized = scaler.transform(
        X_test
    )

    return (
        X_train_normalized,
        X_test_normalized,
        scaler
    )


# ============================================================
# QUANTUM FEATURE MAP
# ============================================================

@qml.qnode(
    dev,
    interface="autograd"
)
def quantum_feature_map(
    features,
    weights
):

    # --------------------------------------------------------
    # ANGLE ENCODING
    # --------------------------------------------------------

    qml.AngleEmbedding(
        features,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # --------------------------------------------------------
    # TRAINABLE QUANTUM LAYERS
    # --------------------------------------------------------

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    # --------------------------------------------------------
    # MULTI-QUBIT MEASUREMENTS
    # --------------------------------------------------------

    return [
        qml.expval(
            qml.PauliZ(i)
        )
        for i in range(N_QUBITS)
    ]


# ============================================================
# INITIALIZE QUANTUM WEIGHTS
# ============================================================

def initialize_quantum_weights():

    weights = onp.random.uniform(
        low=-0.5,
        high=0.5,
        size=(
            N_LAYERS,
            N_QUBITS,
            3
        )
    )

    return np.array(
        weights,
        requires_grad=False
    )


# ============================================================
# QUANTUM FEATURE EXTRACTION
# ============================================================

def extract_quantum_features(
    X,
    weights
):

    quantum_features = []

    for sample in X:

        output = quantum_feature_map(
            sample,
            weights
        )

        quantum_features.append(
            [
                float(value)
                for value in output
            ]
        )

    return onp.array(
        quantum_features
    )


# ============================================================
# TRAIN HYBRID CLASSIFIER
# ============================================================

def train_hybrid_model():

    print("=" * 65)
    print(
        "QUANTARA - HYBRID QUANTUM-CLASSICAL VQC V2"
    )
    print("=" * 65)


    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = load_data()


    print(
        "\nQuantum-ready PCA data loaded."
    )

    print(
        f"Training Samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing Samples : "
        f"{len(X_test)}"
    )


    # --------------------------------------------------------
    # NORMALIZE ANGLES
    # --------------------------------------------------------

    (
        X_train_normalized,
        X_test_normalized,
        angle_scaler
    ) = normalize_angles(
        X_train,
        X_test
    )


    print(
        "\nAngle normalization completed."
    )

    print(
        "Feature range mapped to [-π, π]."
    )


    # --------------------------------------------------------
    # QUANTUM WEIGHTS
    # --------------------------------------------------------

    weights = (
        initialize_quantum_weights()
    )


    print(
        f"\nQuantum Configuration:"
    )

    print(
        f"Qubits : {N_QUBITS}"
    )

    print(
        f"Layers : {N_LAYERS}"
    )


    # --------------------------------------------------------
    # QUANTUM FEATURE EXTRACTION
    # --------------------------------------------------------

    print(
        "\nExtracting quantum features..."
    )


    X_train_quantum = (
        extract_quantum_features(
            X_train_normalized,
            weights
        )
    )


    X_test_quantum = (
        extract_quantum_features(
            X_test_normalized,
            weights
        )
    )


    print(
        f"Quantum Feature Shape "
        f"(Train): "
        f"{X_train_quantum.shape}"
    )

    print(
        f"Quantum Feature Shape "
        f"(Test) : "
        f"{X_test_quantum.shape}"
    )


    # ========================================================
    # HYBRID CLASSICAL READOUT
    # ========================================================

    print(
        "\nTraining Classical Readout..."
    )


    classifier = LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE
    )


    classifier.fit(
        X_train_quantum,
        y_train
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    predictions = (
        classifier.predict(
            X_test_quantum
        )
    )


    probabilities = (
        classifier.predict_proba(
            X_test_quantum
        )[:, 1]
    )


    # ========================================================
    # METRICS
    # ========================================================

    metrics = {

        "accuracy":

            float(
                accuracy_score(
                    y_test,
                    predictions
                )
            ),


        "precision":

            float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),


        "recall":

            float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),


        "f1_score":

            float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),


        "roc_auc":

            float(
                roc_auc_score(
                    y_test,
                    probabilities
                )
            )
    }


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test,
        predictions
    )


    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print(
        "\nHYBRID QUANTUM-CLASSICAL RESULTS"
    )

    print(
        "-" * 65
    )


    for metric, value in metrics.items():

        print(
            f"{metric.upper():<12}: "
            f"{value:.4f}"
        )


    print(
        "\nCONFUSION MATRIX"
    )

    print(
        "-" * 65
    )

    print(
        cm
    )


    # ========================================================
    # SAVE ARTIFACTS
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # Save angle scaler

    joblib.dump(
        angle_scaler,
        MODELS_DIR /
        "quantum_angle_scaler.joblib"
    )


    # Save classical readout

    joblib.dump(
        classifier,
        MODELS_DIR /
        "hybrid_quantum_readout.joblib"
    )


    # Save quantum weights

    onp.save(
        MODELS_DIR /
        "hybrid_quantum_weights.npy",
        onp.array(weights)
    )


    # Save metrics

    with open(
        RESULTS_DIR /
        "hybrid_quantum_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    # Save confusion matrix

    pd.DataFrame(
        cm,
        index=[
            "Actual Malignant",
            "Actual Benign"
        ],
        columns=[
            "Predicted Malignant",
            "Predicted Benign"
        ]
    ).to_csv(
        RESULTS_DIR /
        "hybrid_quantum_confusion_matrix.csv"
    )


    # ========================================================
    # COMPLETION
    # ========================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "HYBRID QUANTUM-CLASSICAL TRAINING COMPLETED"
    )

    print(
        "=" * 65
    )


    return (
        classifier,
        weights,
        metrics
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    train_hybrid_model()
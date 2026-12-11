from pathlib import Path

import numpy as onp
import pandas as pd
import joblib
import pennylane as qml


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# ============================================================
# QUANTUM CONFIGURATION
# ============================================================

N_QUBITS = 4
N_LAYERS = 3


# ============================================================
# QUANTUM DEVICE
# ============================================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ============================================================
# QUANTUM FEATURE MAP
# ============================================================

@qml.qnode(dev)
def quantum_feature_map(features, weights):

    # Angle encoding
    qml.AngleEmbedding(
        features,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # Entangled quantum layers
    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    # Quantum expectation values
    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


# ============================================================
# LOAD HYBRID QUANTUM ARTIFACTS
# ============================================================

def load_hybrid_artifacts():

    print("\nLoading Hybrid Quantum V3 artifacts...")

    quantum_angle_scaler = joblib.load(
        MODELS_DIR /
        "v3_quantum_angle_scaler.joblib"
    )

    fused_feature_scaler = joblib.load(
        MODELS_DIR /
        "v3_fused_feature_scaler.joblib"
    )

    hybrid_logistic = joblib.load(
        MODELS_DIR /
        "v3_hybrid_logistic.joblib"
    )

    hybrid_svm = joblib.load(
        MODELS_DIR /
        "v3_hybrid_svm.joblib"
    )

    quantum_weights = onp.load(
        MODELS_DIR /
        "v3_quantum_weights.npy"
    )

    print("Quantum angle scaler loaded.")
    print("Fused feature scaler loaded.")
    print("Hybrid Logistic Regression loaded.")
    print("Hybrid Quantum SVM loaded.")
    print("Quantum weights loaded.")

    return {
        "quantum_angle_scaler":
            quantum_angle_scaler,

        "fused_feature_scaler":
            fused_feature_scaler,

        "hybrid_logistic":
            hybrid_logistic,

        "hybrid_svm":
            hybrid_svm,

        "quantum_weights":
            quantum_weights
    }


# ============================================================
# EXTRACT QUANTUM FEATURES
# ============================================================

def extract_quantum_features(
    X_quantum,
    quantum_weights
):

    quantum_features = []

    for sample in X_quantum:

        measurements = quantum_feature_map(
            sample,
            quantum_weights
        )

        quantum_features.append(
            [
                float(value)
                for value in measurements
            ]
        )

    return onp.array(
        quantum_features
    )


# ============================================================
# HYBRID QUANTUM PREDICTION
# ============================================================

def predict_hybrid_quantum_from_pca(
    X_pca
):

    artifacts = load_hybrid_artifacts()

    quantum_angle_scaler = (
        artifacts["quantum_angle_scaler"]
    )

    fused_feature_scaler = (
        artifacts["fused_feature_scaler"]
    )

    hybrid_logistic = (
        artifacts["hybrid_logistic"]
    )

    hybrid_svm = (
        artifacts["hybrid_svm"]
    )

    quantum_weights = (
        artifacts["quantum_weights"]
    )


    # --------------------------------------------------------
    # Ensure numpy array
    # --------------------------------------------------------

    X_pca = onp.asarray(
        X_pca,
        dtype=float
    )


    # --------------------------------------------------------
    # Ensure 2D input
    # --------------------------------------------------------

    if X_pca.ndim == 1:

        X_pca = X_pca.reshape(
            1,
            -1
        )


    # --------------------------------------------------------
    # Validate PCA features
    # --------------------------------------------------------

    if X_pca.shape[1] != N_QUBITS:

        raise ValueError(
            f"Expected {N_QUBITS} PCA features, "
            f"but received {X_pca.shape[1]}"
        )


    # --------------------------------------------------------
    # Quantum angle normalization
    # --------------------------------------------------------

    X_quantum_input = (
        quantum_angle_scaler.transform(
            X_pca
        )
    )


    # --------------------------------------------------------
    # Quantum feature extraction
    # --------------------------------------------------------

    X_quantum = (
        extract_quantum_features(
            X_quantum_input,
            quantum_weights
        )
    )


    # --------------------------------------------------------
    # Feature fusion
    # --------------------------------------------------------

    X_fused = onp.concatenate(
        [
            X_pca,
            X_quantum
        ],
        axis=1
    )


    # --------------------------------------------------------
    # Standardize fused features
    # --------------------------------------------------------

    X_fused_scaled = (
        fused_feature_scaler.transform(
            X_fused
        )
    )


    # ========================================================
    # HYBRID LOGISTIC PREDICTION
    # ========================================================

    logistic_prediction = (
        hybrid_logistic.predict(
            X_fused_scaled
        )
    )

    logistic_probability = (
        hybrid_logistic.predict_proba(
            X_fused_scaled
        )
    )


    # ========================================================
    # HYBRID SVM PREDICTION
    # ========================================================

    svm_prediction = (
        hybrid_svm.predict(
            X_fused_scaled
        )
    )

    svm_probability = (
        hybrid_svm.predict_proba(
            X_fused_scaled
        )
    )


    # ========================================================
    # RESULTS
    # ========================================================

    results = {

        "hybrid_logistic": {

            "prediction":
                int(
                    logistic_prediction[0]
                ),

            "class":
                (
                    "Benign"
                    if logistic_prediction[0] == 1
                    else "Malignant"
                ),

            "malignant_probability":
                float(
                    logistic_probability[0][0]
                ),

            "benign_probability":
                float(
                    logistic_probability[0][1]
                )

        },


        "hybrid_quantum_svm": {

            "prediction":
                int(
                    svm_prediction[0]
                ),

            "class":
                (
                    "Benign"
                    if svm_prediction[0] == 1
                    else "Malignant"
                ),

            "malignant_probability":
                float(
                    svm_probability[0][0]
                ),

            "benign_probability":
                float(
                    svm_probability[0][1]
                )

        }

    }


    return results


# ============================================================
# TEST WITH EXISTING PCA TEST SAMPLE
# ============================================================

def test_hybrid_prediction():

    print("=" * 65)

    print(
        "QUANTARA - HYBRID QUANTUM V3 PREDICTION PIPELINE"
    )

    print("=" * 65)


    # Load PCA test data

    X_test_pca = pd.read_csv(
        DATA_DIR /
        "X_test_pca.csv"
    ).values


    y_test = pd.read_csv(
        DATA_DIR /
        "y_test.csv"
    ).squeeze("columns").values


    # Select one test sample

    sample_index = 0

    X_sample = (
        X_test_pca[
            sample_index
        ]
    )

    actual_class = (
        "Benign"
        if y_test[sample_index] == 1
        else "Malignant"
    )


    print(
        "\nTesting Hybrid Quantum Prediction..."
    )

    print(
        f"Actual Class: "
        f"{actual_class}"
    )


    # Prediction

    results = (
        predict_hybrid_quantum_from_pca(
            X_sample
        )
    )


    print(
        "\n" + "-" * 65
    )

    print(
        "HYBRID LOGISTIC REGRESSION"
    )

    print(
        "-" * 65
    )

    logistic = (
        results[
            "hybrid_logistic"
        ]
    )

    print(
        f"Prediction : "
        f"{logistic['class']}"
    )

    print(
        f"Malignant P: "
        f"{logistic['malignant_probability']:.4f}"
    )

    print(
        f"Benign P   : "
        f"{logistic['benign_probability']:.4f}"
    )


    print(
        "\n" + "-" * 65
    )

    print(
        "HYBRID QUANTUM SVM"
    )

    print(
        "-" * 65
    )

    svm = (
        results[
            "hybrid_quantum_svm"
        ]
    )

    print(
        f"Prediction : "
        f"{svm['class']}"
    )

    print(
        f"Malignant P: "
        f"{svm['malignant_probability']:.4f}"
    )

    print(
        f"Benign P   : "
        f"{svm['benign_probability']:.4f}"
    )


    print(
        "\n" + "=" * 65
    )

    print(
        "HYBRID QUANTUM PREDICTION COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 65
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    test_hybrid_prediction()
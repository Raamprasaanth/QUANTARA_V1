from pathlib import Path
import json

import numpy as onp
import pandas as pd
import pennylane as qml
import joblib

from pennylane import numpy as np

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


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

    X_train_pca = pd.read_csv(
        PROCESSED_DATA_DIR / "X_train_pca.csv"
    ).values

    X_test_pca = pd.read_csv(
        PROCESSED_DATA_DIR / "X_test_pca.csv"
    ).values

    y_train = pd.read_csv(
        PROCESSED_DATA_DIR / "y_train.csv"
    ).squeeze("columns").values

    y_test = pd.read_csv(
        PROCESSED_DATA_DIR / "y_test.csv"
    ).squeeze("columns").values

    return (
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    )


# ============================================================
# NORMALIZE PCA FEATURES FOR QUANTUM ENCODING
# ============================================================

def normalize_quantum_features(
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
    # ENTANGLED QUANTUM LAYERS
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
# FEATURE FUSION
# ============================================================

def fuse_features(
    classical_features,
    quantum_features
):

    return onp.concatenate(
        [
            classical_features,
            quantum_features
        ],
        axis=1
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    predictions,
    probabilities
):

    return {

        "accuracy":

            float(
                accuracy_score(
                    y_true,
                    predictions
                )
            ),

        "precision":

            float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "recall":

            float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "f1_score":

            float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "roc_auc":

            float(
                roc_auc_score(
                    y_true,
                    probabilities
                )
            )
    }


# ============================================================
# TRAIN AND EVALUATE MODEL
# ============================================================

def train_and_evaluate(
    model,
    model_name,
    X_train,
    X_test,
    y_train,
    y_test
):

    print(
        f"\nTraining {model_name}..."
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )

    print(
        f"\n{model_name.upper()} RESULTS"
    )

    print(
        "-" * 65
    )

    for metric, value in metrics.items():

        print(
            f"{metric.upper():<12}: "
            f"{value:.4f}"
        )

    return (
        model,
        metrics,
        predictions,
        probabilities
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def train_hybrid_v3():

    print("=" * 65)

    print(
        "QUANTARA - HYBRID QUANTUM-CLASSICAL V3"
    )

    print("=" * 65)


    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    ) = load_data()


    print(
        "\nPCA biomedical data loaded successfully."
    )

    print(
        f"Training Shape: "
        f"{X_train_pca.shape}"
    )

    print(
        f"Testing Shape : "
        f"{X_test_pca.shape}"
    )


    # --------------------------------------------------------
    # QUANTUM ANGLE NORMALIZATION
    # --------------------------------------------------------

    (
        X_train_quantum_input,
        X_test_quantum_input,
        quantum_scaler
    ) = normalize_quantum_features(
        X_train_pca,
        X_test_pca
    )


    print(
        "\nQuantum angle normalization completed."
    )


    # --------------------------------------------------------
    # QUANTUM FEATURE EXTRACTION
    # --------------------------------------------------------

    weights = (
        initialize_quantum_weights()
    )


    print(
        "\nExtracting quantum features..."
    )

    X_train_quantum = (
        extract_quantum_features(
            X_train_quantum_input,
            weights
        )
    )

    X_test_quantum = (
        extract_quantum_features(
            X_test_quantum_input,
            weights
        )
    )


    print(
        f"Quantum Train Shape: "
        f"{X_train_quantum.shape}"
    )

    print(
        f"Quantum Test Shape : "
        f"{X_test_quantum.shape}"
    )


    # --------------------------------------------------------
    # FEATURE FUSION
    # --------------------------------------------------------

    X_train_fused = (
        fuse_features(
            X_train_pca,
            X_train_quantum
        )
    )

    X_test_fused = (
        fuse_features(
            X_test_pca,
            X_test_quantum
        )
    )


    print(
        "\nFeature fusion completed."
    )

    print(
        f"Fused Train Shape: "
        f"{X_train_fused.shape}"
    )

    print(
        f"Fused Test Shape : "
        f"{X_test_fused.shape}"
    )


    # ========================================================
    # STANDARDIZE FUSED FEATURES
    # ========================================================

    fused_scaler = StandardScaler()

    X_train_fused = (
        fused_scaler.fit_transform(
            X_train_fused
        )
    )

    X_test_fused = (
        fused_scaler.transform(
            X_test_fused
        )
    )


    # ========================================================
    # MODEL 1 - LOGISTIC REGRESSION
    # ========================================================

    logistic_model = LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE
    )


    (
        trained_logistic,
        logistic_metrics,
        logistic_predictions,
        logistic_probabilities
    ) = train_and_evaluate(

        logistic_model,
        "Hybrid Logistic Regression",

        X_train_fused,
        X_test_fused,

        y_train,
        y_test
    )


    # ========================================================
    # MODEL 2 - SVM
    # ========================================================

    svm_model = SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE
    )


    (
        trained_svm,
        svm_metrics,
        svm_predictions,
        svm_probabilities
    ) = train_and_evaluate(

        svm_model,
        "Hybrid Quantum SVM",

        X_train_fused,
        X_test_fused,

        y_train,
        y_test
    )


    # ========================================================
    # DETERMINE BEST MODEL
    # ========================================================

    if (
        svm_metrics["accuracy"]
        >
        logistic_metrics["accuracy"]
    ):

        best_model = trained_svm
        best_name = "Hybrid Quantum SVM"
        best_metrics = svm_metrics
        best_predictions = svm_predictions

    else:

        best_model = trained_logistic
        best_name = (
            "Hybrid Logistic Regression"
        )
        best_metrics = logistic_metrics
        best_predictions = (
            logistic_predictions
        )


    # ========================================================
    # BEST MODEL RESULTS
    # ========================================================

    best_cm = confusion_matrix(
        y_test,
        best_predictions
    )


    print(
        "\n" + "=" * 65
    )

    print(
        "BEST HYBRID MODEL"
    )

    print(
        "=" * 65
    )

    print(
        f"Model: {best_name}"
    )

    print()

    for metric, value in best_metrics.items():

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
        best_cm
    )


    # ========================================================
    # CREATE DIRECTORIES
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # SAVE MODELS
    # ========================================================

    joblib.dump(
        quantum_scaler,
        MODELS_DIR /
        "v3_quantum_angle_scaler.joblib"
    )

    joblib.dump(
        fused_scaler,
        MODELS_DIR /
        "v3_fused_feature_scaler.joblib"
    )

    joblib.dump(
        trained_logistic,
        MODELS_DIR /
        "v3_hybrid_logistic.joblib"
    )

    joblib.dump(
        trained_svm,
        MODELS_DIR /
        "v3_hybrid_svm.joblib"
    )


    # ========================================================
    # SAVE QUANTUM WEIGHTS
    # ========================================================

    onp.save(
        MODELS_DIR /
        "v3_quantum_weights.npy",
        onp.array(
            weights
        )
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    all_results = {

        "hybrid_logistic":
            logistic_metrics,

        "hybrid_quantum_svm":
            svm_metrics,

        "best_model":
            best_name,

        "best_metrics":
            best_metrics
    }


    with open(
        RESULTS_DIR /
        "hybrid_quantum_v3_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )


    # ========================================================
    # SAVE CONFUSION MATRIX
    # ========================================================

    pd.DataFrame(

        best_cm,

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
        "hybrid_quantum_v3_confusion_matrix.csv"
    )


    # ========================================================
    # COMPLETION
    # ========================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "HYBRID QUANTUM V3 TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 65
    )


    return all_results


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    train_hybrid_v3()
"""
======================================================================
QUANTARA - HYBRID QUANTUM V3 EVALUATION
======================================================================

This module evaluates the trained Hybrid Quantum-Classical V3 models.

Pipeline:
    PCA Biomedical Features (4)
                |
                v
    Quantum Angle Scaling
                |
                v
    Quantum Feature Extraction
                |
                v
    Classical PCA + Quantum Feature Fusion
                |
                v
    Fused Feature Scaling
                |
                v
    Hybrid Logistic Regression / Hybrid Quantum SVM

Artifacts:
    models/v3_quantum_angle_scaler.joblib
    models/v3_fused_feature_scaler.joblib
    models/v3_hybrid_logistic.joblib
    models/v3_hybrid_svm.joblib
    models/v3_quantum_weights.npy
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pennylane as qml

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

warnings.filterwarnings("ignore")


# ======================================================================
# PROJECT PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# QUANTUM CONFIGURATION
# ======================================================================

N_QUBITS = 4
N_LAYERS = 3

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ======================================================================
# LOAD DATA
# ======================================================================

def load_data():
    """
    Load PCA test data and test labels.
    """

    print("Loading PCA biomedical test data...")

    X_test_path = PROCESSED_DIR / "X_test_pca.csv"
    y_test_path = PROCESSED_DIR / "y_test.csv"

    if not X_test_path.exists():
        raise FileNotFoundError(
            f"\nPCA test dataset not found:\n{X_test_path}"
        )

    if not y_test_path.exists():
        raise FileNotFoundError(
            f"\nTest labels not found:\n{y_test_path}"
        )

    X_test = pd.read_csv(X_test_path)

    y_test = pd.read_csv(y_test_path)

    # Convert DataFrame / Series safely to 1D NumPy array
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0]

    y_test = np.asarray(y_test).reshape(-1)

    X_test = np.asarray(
        X_test,
        dtype=float
    )

    print("PCA test data loaded successfully.")

    print(
        f"Testing Shape: {X_test.shape}"
    )

    return X_test, y_test


# ======================================================================
# LOAD ARTIFACTS
# ======================================================================

def load_artifacts():
    """
    Load all Hybrid Quantum V3 artifacts.
    """

    print("\nLoading Hybrid Quantum V3 artifacts...")

    artifact_paths = {

        "quantum_angle_scaler":
            MODELS_DIR /
            "v3_quantum_angle_scaler.joblib",

        "fused_feature_scaler":
            MODELS_DIR /
            "v3_fused_feature_scaler.joblib",

        "hybrid_logistic":
            MODELS_DIR /
            "v3_hybrid_logistic.joblib",

        "hybrid_svm":
            MODELS_DIR /
            "v3_hybrid_svm.joblib",

        "quantum_weights":
            MODELS_DIR /
            "v3_quantum_weights.npy",
    }

    # --------------------------------------------------------------
    # VERIFY FILES
    # --------------------------------------------------------------

    for name, path in artifact_paths.items():

        if not path.exists():

            raise FileNotFoundError(
                "\nRequired Hybrid Quantum V3 artifact not found:\n"
                f"{path}"
            )

    # --------------------------------------------------------------
    # LOAD ARTIFACTS
    # --------------------------------------------------------------

    artifacts = {}

    artifacts[
        "quantum_angle_scaler"
    ] = joblib.load(
        artifact_paths[
            "quantum_angle_scaler"
        ]
    )

    print(
        "Loaded: v3_quantum_angle_scaler"
    )

    artifacts[
        "fused_feature_scaler"
    ] = joblib.load(
        artifact_paths[
            "fused_feature_scaler"
        ]
    )

    print(
        "Loaded: v3_fused_feature_scaler"
    )

    artifacts[
        "hybrid_logistic"
    ] = joblib.load(
        artifact_paths[
            "hybrid_logistic"
        ]
    )

    print(
        "Loaded: v3_hybrid_logistic"
    )

    artifacts[
        "hybrid_svm"
    ] = joblib.load(
        artifact_paths[
            "hybrid_svm"
        ]
    )

    print(
        "Loaded: v3_hybrid_svm"
    )

    artifacts[
        "quantum_weights"
    ] = np.load(
        artifact_paths[
            "quantum_weights"
        ],
        allow_pickle=False
    )

    print(
        "Loaded: v3_quantum_weights"
    )

    print(
        "\nAll Hybrid Quantum V3 artifacts "
        "loaded successfully."
    )

    return artifacts


# ======================================================================
# QUANTUM CIRCUIT
# ======================================================================

@qml.qnode(dev)
def quantum_feature_circuit(
    features,
    weights
):
    """
    Quantum circuit used for Hybrid Quantum V3.

    Parameters
    ----------
    features : array-like
        Four PCA biomedical features after angle scaling.

    weights : array-like
        Trainable quantum circuit weights.

    Returns
    -------
    array
        Expectation values from all four qubits.
    """

    # --------------------------------------------------------------
    # ANGLE EMBEDDING
    # --------------------------------------------------------------

    qml.AngleEmbedding(
        features,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # --------------------------------------------------------------
    # VARIATIONAL QUANTUM LAYERS
    # --------------------------------------------------------------

    for layer in range(N_LAYERS):

        # Single qubit rotations
        for qubit in range(N_QUBITS):

            qml.Rot(
                weights[layer, qubit, 0],
                weights[layer, qubit, 1],
                weights[layer, qubit, 2],
                wires=qubit
            )

        # Circular entanglement
        for qubit in range(N_QUBITS - 1):

            qml.CNOT(
                wires=[
                    qubit,
                    qubit + 1
                ]
            )

        qml.CNOT(
            wires=[
                N_QUBITS - 1,
                0
            ]
        )

    # --------------------------------------------------------------
    # QUANTUM MEASUREMENTS
    # --------------------------------------------------------------

    return [
        qml.expval(
            qml.PauliZ(qubit)
        )
        for qubit in range(N_QUBITS)
    ]


# ======================================================================
# QUANTUM FEATURE EXTRACTION
# ======================================================================

def extract_quantum_features(
    X,
    quantum_weights
):
    """
    Extract quantum features for all samples.
    """

    quantum_features = []

    for sample in X:

        measurement = quantum_feature_circuit(
            sample,
            quantum_weights
        )

        quantum_features.append(
            np.asarray(
                measurement,
                dtype=float
            )
        )

    quantum_features = np.asarray(
        quantum_features,
        dtype=float
    )

    return quantum_features


# ======================================================================
# PREPARE HYBRID FEATURES
# ======================================================================

def prepare_hybrid_features(
    X_pca,
    artifacts
):
    """
    Complete Hybrid Quantum V3 feature pipeline.

    PCA Features
        ->
    Quantum Angle Scaling
        ->
    Quantum Circuit
        ->
    Quantum Features
        ->
    Classical + Quantum Fusion
        ->
    Fused Feature Scaling
    """

    print(
        "\nPreparing Hybrid Quantum features..."
    )

    # --------------------------------------------------------------
    # LOAD ARTIFACTS
    # --------------------------------------------------------------

    angle_scaler = artifacts[
        "quantum_angle_scaler"
    ]

    fused_scaler = artifacts[
        "fused_feature_scaler"
    ]

    quantum_weights = artifacts[
        "quantum_weights"
    ]

    # --------------------------------------------------------------
    # QUANTUM ANGLE NORMALIZATION
    # --------------------------------------------------------------

    X_angles = angle_scaler.transform(
        X_pca
    )

    # --------------------------------------------------------------
    # QUANTUM FEATURE EXTRACTION
    # --------------------------------------------------------------

    print(
        "Extracting quantum features..."
    )

    X_quantum = extract_quantum_features(
        X_angles,
        quantum_weights
    )

    print(
        f"Quantum Feature Shape: "
        f"{X_quantum.shape}"
    )

    # --------------------------------------------------------------
    # FEATURE FUSION
    # --------------------------------------------------------------

    X_fused = np.concatenate(
        [
            X_pca,
            X_quantum
        ],
        axis=1
    )

    print(
        f"Fused Feature Shape: "
        f"{X_fused.shape}"
    )

    # --------------------------------------------------------------
    # FUSED FEATURE SCALING
    # --------------------------------------------------------------

    X_fused_scaled = fused_scaler.transform(
        X_fused
    )

    print(
        f"Final Hybrid Feature Shape: "
        f"{X_fused_scaled.shape}"
    )

    return (
        X_angles,
        X_quantum,
        X_fused,
        X_fused_scaled
    )


# ======================================================================
# MODEL EVALUATION
# ======================================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name
):
    """
    Evaluate a trained classification model.
    """

    print(
        f"\nEvaluating: {model_name}"
    )

    print(
        "-" * 70
    )

    # --------------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------------

    y_pred = model.predict(
        X_test
    )

    # --------------------------------------------------------------
    # PROBABILITIES
    # --------------------------------------------------------------

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = model.predict_proba(
            X_test
        )

        # Class 1 = Benign according to dataset mapping
        y_probability = probabilities[:, 1]

    else:

        # Fallback
        y_probability = np.asarray(
            y_pred,
            dtype=float
        )

    # --------------------------------------------------------------
    # METRICS
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    try:

        roc_auc = roc_auc_score(
            y_test,
            y_probability
        )

    except ValueError:

        roc_auc = np.nan

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    # --------------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------------

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        cm
    )

    return {

        "model_name":
            model_name,

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1_score":
            float(f1),

        "roc_auc":
            float(roc_auc),

        "confusion_matrix":
            cm.tolist(),

        "predictions":
            np.asarray(
                y_pred
            ),

        "probabilities":
            np.asarray(
                y_probability
            )
    }


# ======================================================================
# CONFUSION MATRIX VISUALIZATION
# ======================================================================

def save_confusion_matrix(
    cm,
    model_name,
    filename
):
    """
    Save confusion matrix visualization.
    """

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        cm,
        interpolation="nearest"
    )

    plt.colorbar(
        image
    )

    ax.set_title(
        f"{model_name} - Confusion Matrix"
    )

    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "Actual Class"
    )

    ax.set_xticks(
        [0, 1]
    )

    ax.set_yticks(
        [0, 1]
    )

    ax.set_xticklabels(
        [
            "Malignant",
            "Benign"
        ]
    )

    ax.set_yticklabels(
        [
            "Malignant",
            "Benign"
        ]
    )

    threshold = cm.max() / 2

    for i in range(
        cm.shape[0]
    ):

        for j in range(
            cm.shape[1]
        ):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR /
        filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nConfusion matrix saved:\n"
        f"{output_path}"
    )


# ======================================================================
# ROC CURVE
# ======================================================================

def save_roc_comparison(
    y_test,
    logistic_results,
    svm_results
):
    """
    Save ROC curve comparison for both Hybrid V3 models.
    """

    fig = plt.figure(
        figsize=(8, 6)
    )

    model_results = [
        logistic_results,
        svm_results
    ]

    for result in model_results:

        probabilities = result[
            "probabilities"
        ]

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"{result['model_name']} "
                f"(AUC = {roc_auc:.4f})"
            )
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "QUANTARA Hybrid Quantum V3 - ROC Comparison"
    )

    plt.legend(
        loc="lower right"
    )

    plt.grid(
        True
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR /
        "hybrid_quantum_v3_roc_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nROC comparison saved:"
    )

    print(
        output_path
    )


# ======================================================================
# SAVE RESULTS
# ======================================================================

def save_results(
    logistic_results,
    svm_results
):
    """
    Save evaluation metrics.
    """

    metrics = []

    for result in [
        logistic_results,
        svm_results
    ]:

        metrics.append({

            "Model":
                result[
                    "model_name"
                ],

            "Accuracy":
                result[
                    "accuracy"
                ],

            "Precision":
                result[
                    "precision"
                ],

            "Recall":
                result[
                    "recall"
                ],

            "F1 Score":
                result[
                    "f1_score"
                ],

            "ROC-AUC":
                result[
                    "roc_auc"
                ]
        })

    metrics_df = pd.DataFrame(
        metrics
    )

    # --------------------------------------------------------------
    # CSV
    # --------------------------------------------------------------

    csv_path = (
        RESULTS_DIR /
        "hybrid_quantum_v3_evaluation.csv"
    )

    metrics_df.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------------------------------------
    # JSON
    # --------------------------------------------------------------

    json_path = (
        RESULTS_DIR /
        "hybrid_quantum_v3_evaluation.json"
    )

    json_results = {

        "Hybrid Logistic Regression": {

            "accuracy":
                logistic_results[
                    "accuracy"
                ],

            "precision":
                logistic_results[
                    "precision"
                ],

            "recall":
                logistic_results[
                    "recall"
                ],

            "f1_score":
                logistic_results[
                    "f1_score"
                ],

            "roc_auc":
                logistic_results[
                    "roc_auc"
                ],

            "confusion_matrix":
                logistic_results[
                    "confusion_matrix"
                ]
        },

        "Hybrid Quantum SVM": {

            "accuracy":
                svm_results[
                    "accuracy"
                ],

            "precision":
                svm_results[
                    "precision"
                ],

            "recall":
                svm_results[
                    "recall"
                ],

            "f1_score":
                svm_results[
                    "f1_score"
                ],

            "roc_auc":
                svm_results[
                    "roc_auc"
                ],

            "confusion_matrix":
                svm_results[
                    "confusion_matrix"
                ]
        }
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_results,
            file,
            indent=4
        )

    print(
        "\nResults Saved:"
    )

    print(
        f"• {csv_path}"
    )

    print(
        f"• {json_path}"
    )

    return metrics_df


# ======================================================================
# MAIN EVALUATION PIPELINE
# ======================================================================

def run_hybrid_quantum_evaluation():

    print(
        "=" * 70
    )

    print(
        "QUANTARA - HYBRID QUANTUM V3 EVALUATION"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------------

    X_test, y_test = load_data()

    # --------------------------------------------------------------
    # LOAD ARTIFACTS
    # --------------------------------------------------------------

    artifacts = load_artifacts()

    # --------------------------------------------------------------
    # PREPARE HYBRID FEATURES
    # --------------------------------------------------------------

    (
        X_angles,
        X_quantum,
        X_fused,
        X_hybrid
    ) = prepare_hybrid_features(
        X_test,
        artifacts
    )

    # --------------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------------

    logistic_model = artifacts[
        "hybrid_logistic"
    ]

    svm_model = artifacts[
        "hybrid_svm"
    ]

    # --------------------------------------------------------------
    # EVALUATE HYBRID LOGISTIC REGRESSION
    # --------------------------------------------------------------

    print(
        "\n" +
        "=" * 70
    )

    logistic_results = evaluate_model(
        logistic_model,
        X_hybrid,
        y_test,
        "Hybrid Logistic Regression"
    )

    # --------------------------------------------------------------
    # EVALUATE HYBRID QUANTUM SVM
    # --------------------------------------------------------------

    print(
        "\n" +
        "=" * 70
    )

    svm_results = evaluate_model(
        svm_model,
        X_hybrid,
        y_test,
        "Hybrid Quantum SVM"
    )

    # --------------------------------------------------------------
    # CONFUSION MATRICES
    # --------------------------------------------------------------

    save_confusion_matrix(
        np.asarray(
            logistic_results[
                "confusion_matrix"
            ]
        ),
        "Hybrid Logistic Regression",
        "hybrid_quantum_v3_logistic_confusion_matrix.png"
    )

    save_confusion_matrix(
        np.asarray(
            svm_results[
                "confusion_matrix"
            ]
        ),
        "Hybrid Quantum SVM",
        "hybrid_quantum_v3_svm_confusion_matrix.png"
    )

    # --------------------------------------------------------------
    # ROC COMPARISON
    # --------------------------------------------------------------

    save_roc_comparison(
        y_test,
        logistic_results,
        svm_results
    )

    # --------------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------------

    metrics_df = save_results(
        logistic_results,
        svm_results
    )

    # --------------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------------

    print(
        "\n" +
        "=" * 70
    )

    print(
        "HYBRID QUANTUM V3 EVALUATION SUMMARY"
    )

    print(
        "=" * 70
    )

    print()

    print(
        metrics_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------------

    best_index = metrics_df[
        "Accuracy"
    ].idxmax()

    best_model = metrics_df.loc[
        best_index
    ]

    print(
        "\nBest Hybrid Quantum Model:"
    )

    print(
        f"Model    : "
        f"{best_model['Model']}"
    )

    print(
        f"Accuracy : "
        f"{best_model['Accuracy']:.4f}"
    )

    print(
        f"ROC-AUC  : "
        f"{best_model['ROC-AUC']:.4f}"
    )

    print(
        "\n" +
        "=" * 70
    )

    print(
        "HYBRID QUANTUM V3 EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    run_hybrid_quantum_evaluation()
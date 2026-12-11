"""
======================================================================
QUANTARA - CLINICAL PERFORMANCE EVALUATION
======================================================================

Clinical-style evaluation of:

1. Classical Logistic Regression
2. Hybrid Quantum V3 Logistic Regression

Metrics:
- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision / PPV
- Negative Predictive Value (NPV)
- F1 Score
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- ROC-AUC
- Bootstrap 95% Confidence Intervals
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import pennylane as qml

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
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

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# QUANTUM CONFIGURATION
# IMPORTANT:
# Must match the architecture used during Hybrid Quantum V3 training.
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

    print("Loading biomedical test datasets...")

    # Classical scaled features
    X_test_scaled = pd.read_csv(
        PROCESSED_DIR / "X_test_scaled.csv"
    )

    # Quantum PCA features
    X_test_pca = pd.read_csv(
        PROCESSED_DIR / "X_test_pca.csv"
    )

    # Test labels
    y_test = pd.read_csv(
        PROCESSED_DIR / "y_test.csv"
    )

    if isinstance(
        y_test,
        pd.DataFrame
    ):
        y_test = y_test.iloc[:, 0]

    y_test = np.asarray(
        y_test
    ).reshape(-1)

    print("Biomedical datasets loaded successfully.")

    print(
        f"Classical Test Shape: {X_test_scaled.shape}"
    )

    print(
        f"Quantum PCA Test Shape: {X_test_pca.shape}"
    )

    print(
        f"Test Labels: {y_test.shape[0]}"
    )

    return (
        X_test_scaled,
        X_test_pca,
        y_test
    )


# ======================================================================
# QUANTUM CIRCUIT
# ======================================================================

@qml.qnode(dev)
def quantum_feature_circuit(
    features,
    weights
):

    qml.AngleEmbedding(
        features,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    for layer in range(N_LAYERS):

        for qubit in range(N_QUBITS):

            qml.Rot(
                weights[layer, qubit, 0],
                weights[layer, qubit, 1],
                weights[layer, qubit, 2],
                wires=qubit
            )

        for qubit in range(
            N_QUBITS - 1
        ):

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

    features = []

    for sample in X:

        measurement = quantum_feature_circuit(
            sample,
            quantum_weights
        )

        features.append(
            np.asarray(
                measurement,
                dtype=float
            )
        )

    return np.asarray(
        features,
        dtype=float
    )


# ======================================================================
# LOAD MODELS
# ======================================================================

def load_models():

    print(
        "\nLoading trained QUANTARA models..."
    )

    classical_model = joblib.load(
        MODELS_DIR /
        "logistic_regression.joblib"
    )

    print(
        "Loaded: Classical Logistic Regression"
    )

    angle_scaler = joblib.load(
        MODELS_DIR /
        "v3_quantum_angle_scaler.joblib"
    )

    print(
        "Loaded: Hybrid Quantum angle scaler"
    )

    fused_scaler = joblib.load(
        MODELS_DIR /
        "v3_fused_feature_scaler.joblib"
    )

    print(
        "Loaded: Hybrid fused feature scaler"
    )

    hybrid_model = joblib.load(
        MODELS_DIR /
        "v3_hybrid_logistic.joblib"
    )

    print(
        "Loaded: Hybrid Quantum Logistic Regression"
    )

    quantum_weights = np.load(
        MODELS_DIR /
        "v3_quantum_weights.npy",
        allow_pickle=False
    )

    print(
        "Loaded: Hybrid Quantum weights"
    )

    return {
        "classical_model":
            classical_model,

        "angle_scaler":
            angle_scaler,

        "fused_scaler":
            fused_scaler,

        "hybrid_model":
            hybrid_model,

        "quantum_weights":
            quantum_weights
    }


# ======================================================================
# PREPARE HYBRID QUANTUM FEATURES
# ======================================================================

def prepare_hybrid_features(
    X_test_pca,
    models
):

    print(
        "\nPreparing Hybrid Quantum V3 features..."
    )

    # Quantum angle normalization

    X_angles = models[
        "angle_scaler"
    ].transform(
        X_test_pca
    )

    # Quantum feature extraction

    X_quantum = extract_quantum_features(
        X_angles,
        models[
            "quantum_weights"
        ]
    )

    print(
        f"Quantum Features: "
        f"{X_quantum.shape}"
    )

    # Feature fusion

    X_fused = np.concatenate(
        [
            np.asarray(
                X_test_pca
            ),
            X_quantum
        ],
        axis=1
    )

    print(
        f"Fused Features: "
        f"{X_fused.shape}"
    )

    # Final scaling

    X_hybrid = models[
        "fused_scaler"
    ].transform(
        X_fused
    )

    return X_hybrid


# ======================================================================
# CLINICAL METRICS
# ======================================================================

def calculate_clinical_metrics(
    y_true,
    y_pred,
    y_prob,
    model_name
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # --------------------------------------------------------------
    # CORE METRICS
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # In this dataset:
    # 0 = Malignant
    # 1 = Benign
    #
    # For clinical cancer detection,
    # Malignant is treated as the positive condition.

    malignant_true = (
        np.asarray(y_true) == 0
    ).astype(int)

    malignant_pred = (
        np.asarray(y_pred) == 0
    ).astype(int)

    # Probability of malignant:
    # predict_proba column 0

    malignant_prob = y_prob[:, 0]

    sensitivity = recall_score(
        malignant_true,
        malignant_pred,
        zero_division=0
    )

    specificity = recall_score(
        1 - malignant_true,
        1 - malignant_pred,
        zero_division=0
    )

    ppv = precision_score(
        malignant_true,
        malignant_pred,
        zero_division=0
    )

    # NPV = TN / (TN + FN)
    #
    # Here positive means malignant.
    #
    # Negative prediction = benign.

    malignant_cm = confusion_matrix(
        malignant_true,
        malignant_pred,
        labels=[0, 1]
    )

    tn_m, fp_m, fn_m, tp_m = (
        malignant_cm.ravel()
    )

    npv_denominator = (
        tn_m + fn_m
    )

    if npv_denominator == 0:

        npv = 0.0

    else:

        npv = (
            tn_m /
            npv_denominator
        )

    f1 = f1_score(
        malignant_true,
        malignant_pred,
        zero_division=0
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            malignant_true,
            malignant_pred
        )
    )

    mcc = matthews_corrcoef(
        malignant_true,
        malignant_pred
    )

    roc_auc = roc_auc_score(
        malignant_true,
        malignant_prob
    )

    return {

        "Model":
            model_name,

        "Accuracy":
            accuracy,

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity,

        "PPV":
            ppv,

        "NPV":
            npv,

        "F1 Score":
            f1,

        "Balanced Accuracy":
            balanced_accuracy,

        "MCC":
            mcc,

        "ROC-AUC":
            roc_auc,

        "Confusion Matrix":
            cm.tolist()
    }


# ======================================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ======================================================================

def bootstrap_confidence_interval(
    y_true,
    y_pred,
    metric_function,
    n_bootstraps=1000,
    confidence=0.95,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    n_samples = len(
        y_true
    )

    bootstrap_scores = []

    for _ in range(
        n_bootstraps
    ):

        indices = rng.integers(
            0,
            n_samples,
            n_samples
        )

        score = metric_function(
            y_true[indices],
            y_pred[indices]
        )

        bootstrap_scores.append(
            score
        )

    alpha = (
        1 - confidence
    ) / 2

    lower = np.percentile(
        bootstrap_scores,
        100 * alpha
    )

    upper = np.percentile(
        bootstrap_scores,
        100 * (
            1 - alpha
        )
    )

    return (
        float(lower),
        float(upper)
    )


# ======================================================================
# EVALUATE MODEL
# ======================================================================

def evaluate_clinical_model(
    model,
    X_test,
    y_test,
    model_name
):

    print(
        "\n" +
        "=" * 70
    )

    print(
        f"CLINICAL EVALUATION: "
        f"{model_name}"
    )

    print(
        "=" * 70
    )

    # Predictions

    y_pred = model.predict(
        X_test
    )

    # Probabilities

    y_prob = model.predict_proba(
        X_test
    )

    # Clinical metrics

    metrics = calculate_clinical_metrics(
        y_test,
        y_pred,
        y_prob,
        model_name
    )

    # --------------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------------

    for metric in [

        "Accuracy",
        "Sensitivity",
        "Specificity",
        "PPV",
        "NPV",
        "F1 Score",
        "Balanced Accuracy",
        "MCC",
        "ROC-AUC"

    ]:

        print(
            f"{metric:<20}: "
            f"{metrics[metric]:.4f}"
        )

    print(
        "\nConfusion Matrix:"
    )

    print(
        np.asarray(
            metrics[
                "Confusion Matrix"
            ]
        )
    )

    # --------------------------------------------------------------
    # BOOTSTRAP CONFIDENCE INTERVAL
    # --------------------------------------------------------------

    print(
        "\nCalculating Bootstrap "
        "95% Confidence Intervals..."
    )

    accuracy_ci = (
        bootstrap_confidence_interval(
            y_test,
            y_pred,
            accuracy_score
        )
    )

    f1_ci = (
        bootstrap_confidence_interval(
            y_test,
            y_pred,
            lambda a, b:
            f1_score(
                a,
                b,
                zero_division=0
            )
        )
    )

    metrics[
        "Accuracy CI Lower"
    ] = accuracy_ci[0]

    metrics[
        "Accuracy CI Upper"
    ] = accuracy_ci[1]

    metrics[
        "F1 CI Lower"
    ] = f1_ci[0]

    metrics[
        "F1 CI Upper"
    ] = f1_ci[1]

    print(
        f"Accuracy 95% CI: "
        f"[{accuracy_ci[0]:.4f}, "
        f"{accuracy_ci[1]:.4f}]"
    )

    print(
        f"F1 Score 95% CI: "
        f"[{f1_ci[0]:.4f}, "
        f"{f1_ci[1]:.4f}]"
    )

    return metrics


# ======================================================================
# SAVE RESULTS
# ======================================================================

def save_results(
    classical_metrics,
    hybrid_metrics
):

    results = pd.DataFrame(
        [
            classical_metrics,
            hybrid_metrics
        ]
    )

    csv_path = (
        RESULTS_DIR /
        "clinical_model_evaluation.csv"
    )

    results.to_csv(
        csv_path,
        index=False
    )

    json_path = (
        RESULTS_DIR /
        "clinical_model_evaluation.json"
    )

    results.to_json(
        json_path,
        orient="records",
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

    return results


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run_clinical_evaluation():

    print(
        "=" * 70
    )

    print(
        "QUANTARA - CLINICAL PERFORMANCE EVALUATION"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------------

    (
        X_test_scaled,
        X_test_pca,
        y_test
    ) = load_data()

    # --------------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------------

    models = load_models()

    # --------------------------------------------------------------
    # CLASSICAL EVALUATION
    # --------------------------------------------------------------

    classical_metrics = (
        evaluate_clinical_model(
            models[
                "classical_model"
            ],
            X_test_scaled,
            y_test,
            "Classical Logistic Regression"
        )
    )

    # --------------------------------------------------------------
    # HYBRID FEATURE PREPARATION
    # --------------------------------------------------------------

    X_hybrid = (
        prepare_hybrid_features(
            X_test_pca,
            models
        )
    )

    # --------------------------------------------------------------
    # HYBRID EVALUATION
    # --------------------------------------------------------------

    hybrid_metrics = (
        evaluate_clinical_model(
            models[
                "hybrid_model"
            ],
            X_hybrid,
            y_test,
            "Hybrid Quantum V3 Logistic"
        )
    )

    # --------------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------------

    results = save_results(
        classical_metrics,
        hybrid_metrics
    )

    # --------------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------------

    print(
        "\n" +
        "=" * 70
    )

    print(
        "FINAL CLINICAL MODEL COMPARISON"
    )

    print(
        "=" * 70
    )

    display_columns = [

        "Model",
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "PPV",
        "NPV",
        "F1 Score",
        "Balanced Accuracy",
        "MCC",
        "ROC-AUC"

    ]

    print()

    print(
        results[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n" +
        "=" * 70
    )

    print(
        "CLINICAL EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    run_clinical_evaluation()
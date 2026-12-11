"""
======================================================================
QUANTARA CROSS-VALIDATION EVALUATION
======================================================================

Publication-quality stratified cross-validation evaluation for:

1. Classical Logistic Regression
2. Classical SVM
3. Classical Random Forest
4. Hybrid Quantum V3 Logistic
5. Hybrid Quantum V3 SVM
6. QUANTARA V4 Trainable Hybrid

Methodology:
    Raw dataset
        |
        v
    Stratified K-Fold Split
        |
        +------------------------------------------------------+
        |                 FOR EACH FOLD                        |
        |                                                      |
        | Training Fold                                        |
        |     -> StandardScaler.fit_transform                  |
        |     -> PCA.fit_transform                             |
        |     -> Quantum Angle Scaling.fit_transform           |
        |     -> Model Training                                |
        |                                                      |
        | Validation Fold                                      |
        |     -> StandardScaler.transform                      |
        |     -> PCA.transform                                 |
        |     -> Quantum Angle Scaling.transform               |
        |     -> Model Evaluation                              |
        +------------------------------------------------------+

Outputs:
    results/
        cross_validation_fold_results.csv
        cross_validation_summary.csv
        cross_validation_confidence_intervals.csv
        cross_validation_results.json

    results/figures/
        cv_accuracy_comparison.png
        cv_f1_comparison.png
        cv_roc_auc_comparison.png
        cv_model_stability.png

======================================================================
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pennylane as qml

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
)

from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
)

from scipy import stats


warnings.filterwarnings("ignore")


# =====================================================================
# PROJECT PATHS
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# REPRODUCIBILITY
# =====================================================================

RANDOM_STATE = 42

np.random.seed(
    RANDOM_STATE
)


# =====================================================================
# CROSS-VALIDATION CONFIGURATION
# =====================================================================

N_SPLITS = 5

N_QUBITS = 4
N_LAYERS = 3

CLASSICAL_FEATURE_COUNT = 4
QUANTUM_FEATURE_COUNT = 4

EPSILON = 1e-10


# =====================================================================
# QUANTUM DEVICE
# =====================================================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# =====================================================================
# LOAD DATASET
# =====================================================================

def load_dataset():

    print(
        "Loading breast cancer dataset..."
    )

    raw_path = (
        RAW_DIR /
        "breast_cancer_raw.csv"
    )

    if raw_path.exists():

        dataset = pd.read_csv(
            raw_path
        )

        print(
            f"Loaded raw dataset: {raw_path}"
        )

        print(
            "Dataset Columns:"
        )

        for column in dataset.columns:

            print(
                f"• {column}"
            )

        # ----------------------------------------------------------
        # IDENTIFY TARGET COLUMN
        # ----------------------------------------------------------

        possible_targets = [
            "target",
            "Target",
            "diagnosis",
            "Diagnosis",
            "label",
            "Label",
            "class",
            "Class",
        ]

        target_column = None

        for column in possible_targets:

            if column in dataset.columns:

                target_column = column

                break

        if target_column is None:

            print(
                "\nTarget column could not be "
                "identified automatically."
            )

            print(
                "Using sklearn breast cancer dataset "
                "as fallback."
            )

            breast_data = (
                load_breast_cancer()
            )

            X = breast_data.data
            y = breast_data.target

        else:

            print(
                f"\nDetected Target Column: "
                f"{target_column}"
            )

            X_dataframe = dataset.drop(
                columns=[
                    target_column
                ]
            )

            X_dataframe = (
                X_dataframe.select_dtypes(
                    include=[
                        np.number
                    ]
                )
            )

            X = np.asarray(
                X_dataframe,
                dtype=float
            )

            y_raw = (
                dataset[
                    target_column
                ]
            )

            # ------------------------------------------------------
            # HANDLE STRING LABELS
            # ------------------------------------------------------

            if (
                y_raw.dtype == object
                or y_raw.dtype.name == "category"
            ):

                y_values = (
                    y_raw.astype(
                        str
                    )
                    .str.strip()
                    .str.lower()
                )

                unique_values = sorted(
                    y_values.unique()
                )

                if len(unique_values) != 2:

                    raise ValueError(
                        "Binary classification requires "
                        "exactly two target classes."
                    )

                mapping = {
                    unique_values[0]: 0,
                    unique_values[1]: 1,
                }

                y = (
                    y_values.map(
                        mapping
                    )
                    .to_numpy()
                )

            else:

                y = np.asarray(
                    y_raw,
                    dtype=int
                )

    else:

        print(
            "Raw CSV not found."
        )

        print(
            "Loading sklearn breast cancer dataset."
        )

        breast_data = (
            load_breast_cancer()
        )

        X = breast_data.data
        y = breast_data.target

    X = np.asarray(
        X,
        dtype=float
    )

    y = np.asarray(
        y
    ).reshape(-1)

    print(
        f"\nDataset Shape: {X.shape}"
    )

    print(
        f"Target Shape : {y.shape}"
    )

    print(
        "\nClass Distribution:"
    )

    unique_labels, counts = (
        np.unique(
            y,
            return_counts=True
        )
    )

    for label, count in zip(
        unique_labels,
        counts
    ):

        print(
            f"Class {label}: {count}"
        )

    return (
        X,
        y
    )


# =====================================================================
# QUANTUM FEATURE MAP
# =====================================================================

@qml.qnode(dev)
def quantum_feature_circuit(
    features,
    weights
):

    qml.AngleEmbedding(
        features,
        wires=range(
            N_QUBITS
        ),
        rotation="Y"
    )

    for layer in range(
        N_LAYERS
    ):

        for qubit in range(
            N_QUBITS
        ):

            qml.Rot(
                weights[
                    layer,
                    qubit,
                    0
                ],
                weights[
                    layer,
                    qubit,
                    1
                ],
                weights[
                    layer,
                    qubit,
                    2
                ],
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
            qml.PauliZ(
                qubit
            )
        )
        for qubit in range(
            N_QUBITS
        )
    ]


# =====================================================================
# QUANTUM FEATURE EXTRACTION
# =====================================================================

def extract_quantum_features(
    X_angles,
    quantum_weights
):

    quantum_features = []

    for sample in X_angles:

        measurement = (
            quantum_feature_circuit(
                sample,
                quantum_weights
            )
        )

        quantum_features.append(
            np.asarray(
                measurement,
                dtype=float
            )
        )

    return np.asarray(
        quantum_features,
        dtype=float
    )


# =====================================================================
# INITIALIZE QUANTUM WEIGHTS
# =====================================================================

def initialize_quantum_weights(
    random_state
):

    rng = np.random.default_rng(
        random_state
    )

    return rng.normal(
        loc=0.0,
        scale=0.1,
        size=(
            N_LAYERS,
            N_QUBITS,
            3
        )
    )


# =====================================================================
# QUANTARA V4 QUANTUM CIRCUIT
# =====================================================================

@qml.qnode(
    dev,
    interface="autograd",
    diff_method="backprop"
)
def v4_quantum_feature_circuit(
    features,
    quantum_weights
):

    qml.AngleEmbedding(
        features,
        wires=range(
            N_QUBITS
        ),
        rotation="Y"
    )

    qml.StronglyEntanglingLayers(
        quantum_weights,
        wires=range(
            N_QUBITS
        )
    )

    return [
        qml.expval(
            qml.PauliZ(
                wire
            )
        )
        for wire in range(
            N_QUBITS
        )
    ]


# =====================================================================
# V4 QUANTUM FEATURES
# =====================================================================

def get_v4_quantum_features(
    X_angles,
    quantum_weights
):

    outputs = []

    for sample in X_angles:

        output = (
            v4_quantum_feature_circuit(
                sample,
                quantum_weights
            )
        )

        outputs.append(
            np.asarray(
                output,
                dtype=float
            )
        )

    return np.asarray(
        outputs,
        dtype=float
    )


# =====================================================================
# SAFE SIGMOID
# =====================================================================

def sigmoid(
    values
):

    values = np.clip(
        values,
        -500,
        500
    )

    return (
        1.0 /
        (
            1.0 +
            np.exp(
                -values
            )
        )
    )


# =====================================================================
# METRIC CALCULATION
# =====================================================================

def calculate_metrics(
    y_true,
    probabilities,
    predictions
):

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    probabilities = np.asarray(
        probabilities
    ).reshape(-1)

    predictions = np.asarray(
        predictions
    ).reshape(-1)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[
                0,
                1
            ]
        ).ravel()
    )

    specificity = (
        tn /
        (
            tn +
            fp +
            EPSILON
        )
    )

    return {

        "Accuracy":
            float(
                accuracy_score(
                    y_true,
                    predictions
                )
            ),

        "Precision":
            float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "Recall":
            float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "F1-score":
            float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "ROC-AUC":
            float(
                roc_auc_score(
                    y_true,
                    probabilities
                )
            ),

        "Balanced Accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    predictions
                )
            ),

        "MCC":
            float(
                matthews_corrcoef(
                    y_true,
                    predictions
                )
            ),

        "Sensitivity":
            float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

        "Specificity":
            float(
                specificity
            ),
    }


# =====================================================================
# CLASSICAL MODEL EVALUATION
# =====================================================================

def evaluate_classical_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    start_time = (
        time.perf_counter()
    )

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter()
        -
        start_time
    )

    prediction_start = (
        time.perf_counter()
    )

    probabilities = (
        model.predict_proba(
            X_validation
        )[
            :,
            1
        ]
    )

    predictions = (
        model.predict(
            X_validation
        )
    )

    prediction_time = (
        time.perf_counter()
        -
        prediction_start
    )

    metrics = (
        calculate_metrics(
            y_validation,
            probabilities,
            predictions
        )
    )

    metrics[
        "Training Time (seconds)"
    ] = float(
        training_time
    )

    metrics[
        "Prediction Time (seconds)"
    ] = float(
        prediction_time
    )

    return metrics


# =====================================================================
# V3 HYBRID FEATURE PREPARATION
# =====================================================================

def prepare_v3_features(
    X_pca_train,
    X_pca_validation,
    random_state
):

    # Quantum angles must be fitted only on training fold.

    angle_scaler = MinMaxScaler(
        feature_range=(
            0.0,
            np.pi
        )
    )

    X_angles_train = (
        angle_scaler.fit_transform(
            X_pca_train
        )
    )

    X_angles_validation = (
        angle_scaler.transform(
            X_pca_validation
        )
    )

    quantum_weights = (
        initialize_quantum_weights(
            random_state
        )
    )

    quantum_train = (
        extract_quantum_features(
            X_angles_train,
            quantum_weights
        )
    )

    quantum_validation = (
        extract_quantum_features(
            X_angles_validation,
            quantum_weights
        )
    )

    fused_train = (
        np.concatenate(
            (
                X_pca_train,
                quantum_train
            ),
            axis=1
        )
    )

    fused_validation = (
        np.concatenate(
            (
                X_pca_validation,
                quantum_validation
            ),
            axis=1
        )
    )

    fused_scaler = (
        StandardScaler()
    )

    X_train_final = (
        fused_scaler.fit_transform(
            fused_train
        )
    )

    X_validation_final = (
        fused_scaler.transform(
            fused_validation
        )
    )

    return (
        X_train_final,
        X_validation_final
    )


# =====================================================================
# V4 FEATURE PREPARATION
# =====================================================================

def prepare_v4_features(
    X_pca_train,
    X_pca_validation,
    random_state
):

    angle_scaler = MinMaxScaler(
        feature_range=(
            0.0,
            np.pi
        )
    )

    X_angles_train = (
        angle_scaler.fit_transform(
            X_pca_train
        )
    )

    X_angles_validation = (
        angle_scaler.transform(
            X_pca_validation
        )
    )

    quantum_weights = (
        initialize_quantum_weights(
            random_state
        )
    )

    quantum_train = (
        get_v4_quantum_features(
            X_angles_train,
            quantum_weights
        )
    )

    quantum_validation = (
        get_v4_quantum_features(
            X_angles_validation,
            quantum_weights
        )
    )

    fused_train = (
        np.concatenate(
            (
                X_pca_train,
                quantum_train
            ),
            axis=1
        )
    )

    fused_validation = (
        np.concatenate(
            (
                X_pca_validation,
                quantum_validation
            ),
            axis=1
        )
    )

    return (
        fused_train,
        fused_validation
    )


# =====================================================================
# V4 CLASSICAL HEAD
# =====================================================================

def train_v4_classical_head(
    X_train,
    y_train
):

    head = (
        LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=5000
        )
    )

    head.fit(
        X_train,
        y_train
    )

    return head


# =====================================================================
# MAIN CROSS-VALIDATION
# =====================================================================

def run_cross_validation():

    print(
        "=" * 75
    )

    print(
        "QUANTARA CROSS-VALIDATION EVALUATION"
    )

    print(
        "=" * 75
    )

    # --------------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------------

    X, y = (
        load_dataset()
    )

    # --------------------------------------------------------------
    # CROSS VALIDATION
    # --------------------------------------------------------------

    cv = (
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE
        )
    )

    all_results = []

    print(
        "\n"
        + "=" * 75
    )

    print(
        f"RUNNING {N_SPLITS}-FOLD "
        "STRATIFIED CROSS-VALIDATION"
    )

    print(
        "=" * 75
    )

    for fold_index, (
        train_index,
        validation_index
    ) in enumerate(
        cv.split(
            X,
            y
        ),
        start=1
    ):

        print(
            "\n"
            + "-" * 75
        )

        print(
            f"FOLD {fold_index}/{N_SPLITS}"
        )

        print(
            "-" * 75
        )

        X_train_raw = X[
            train_index
        ]

        X_validation_raw = X[
            validation_index
        ]

        y_train = y[
            train_index
        ]

        y_validation = y[
            validation_index
        ]

        # ----------------------------------------------------------
        # STANDARDIZATION
        # ----------------------------------------------------------

        print(
            "Fitting StandardScaler..."
        )

        scaler = (
            StandardScaler()
        )

        X_train_scaled = (
            scaler.fit_transform(
                X_train_raw
            )
        )

        X_validation_scaled = (
            scaler.transform(
                X_validation_raw
            )
        )

        # ----------------------------------------------------------
        # PCA
        # ----------------------------------------------------------

        print(
            "Fitting PCA..."
        )

        pca = (
            PCA(
                n_components=N_QUBITS,
                random_state=RANDOM_STATE
            )
        )

        X_train_pca = (
            pca.fit_transform(
                X_train_scaled
            )
        )

        X_validation_pca = (
            pca.transform(
                X_validation_scaled
            )
        )

        # ----------------------------------------------------------
        # CLASSICAL MODELS
        # ----------------------------------------------------------

        classical_models = {

            "Classical Logistic Regression":
                LogisticRegression(
                    random_state=RANDOM_STATE,
                    max_iter=5000
                ),

            "Classical SVM":
                SVC(
                    probability=True,
                    random_state=RANDOM_STATE
                ),

            "Classical Random Forest":
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                ),
        }

        for model_name, model in (
            classical_models.items()
        ):

            print(
                f"Evaluating "
                f"{model_name}..."
            )

            metrics = (
                evaluate_classical_model(
                    model,
                    X_train_scaled,
                    y_train,
                    X_validation_scaled,
                    y_validation
                )
            )

            row = {

                "Fold":
                    fold_index,

                "Model":
                    model_name,

                "Type":
                    "Classical",
            }

            row.update(
                metrics
            )

            all_results.append(
                row
            )

        # ----------------------------------------------------------
        # HYBRID QUANTUM V3
        # ----------------------------------------------------------

        print(
            "Preparing Hybrid Quantum V3 features..."
        )

        (
            X_v3_train,
            X_v3_validation
        ) = (
            prepare_v3_features(
                X_train_pca,
                X_validation_pca,
                RANDOM_STATE +
                fold_index
            )
        )

        v3_models = {

            "Hybrid Quantum V3 Logistic":
                LogisticRegression(
                    random_state=RANDOM_STATE,
                    max_iter=5000
                ),

            "Hybrid Quantum V3 SVM":
                SVC(
                    probability=True,
                    random_state=RANDOM_STATE
                ),
        }

        for model_name, model in (
            v3_models.items()
        ):

            print(
                f"Evaluating "
                f"{model_name}..."
            )

            metrics = (
                evaluate_classical_model(
                    model,
                    X_v3_train,
                    y_train,
                    X_v3_validation,
                    y_validation
                )
            )

            row = {

                "Fold":
                    fold_index,

                "Model":
                    model_name,

                "Type":
                    "Hybrid Quantum",
            }

            row.update(
                metrics
            )

            all_results.append(
                row
            )

        # ----------------------------------------------------------
        # QUANTARA V4
        # ----------------------------------------------------------

        print(
            "Preparing QUANTARA V4 features..."
        )

        (
            X_v4_train,
            X_v4_validation
        ) = (
            prepare_v4_features(
                X_train_pca,
                X_validation_pca,
                RANDOM_STATE +
                100 +
                fold_index
            )
        )

        print(
            "Training QUANTARA V4 "
            "classification head..."
        )

        metrics = (
            evaluate_classical_model(
                train_v4_classical_head(
                    X_v4_train,
                    y_train
                ),
                X_v4_train,
                y_train,
                X_v4_validation,
                y_validation
            )
        )

        row = {

            "Fold":
                fold_index,

            "Model":
                "QUANTARA V4 Trainable Hybrid",

            "Type":
                "Trainable Hybrid Quantum",
        }

        row.update(
            metrics
        )

        all_results.append(
            row
        )

    # =================================================================
    # RESULTS DATAFRAME
    # =================================================================

    results_dataframe = (
        pd.DataFrame(
            all_results
        )
    )

    fold_results_path = (
        RESULTS_DIR /
        "cross_validation_fold_results.csv"
    )

    results_dataframe.to_csv(
        fold_results_path,
        index=False
    )

    print(
        f"\nSaved:\n{fold_results_path}"
    )

    # =================================================================
    # SUMMARY
    # =================================================================

    metric_columns = [

        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Balanced Accuracy",
        "MCC",
        "Sensitivity",
        "Specificity",
        "Training Time (seconds)",
        "Prediction Time (seconds)",
    ]

    summary_rows = []

    for model_name in (
        results_dataframe[
            "Model"
        ].unique()
    ):

        model_data = (
            results_dataframe[
                results_dataframe[
                    "Model"
                ]
                ==
                model_name
            ]
        )

        row = {

            "Model":
                model_name,

            "Type":
                model_data[
                    "Type"
                ]
                .iloc[
                    0
                ],
        }

        for metric in metric_columns:

            values = (
                model_data[
                    metric
                ]
                .astype(
                    float
                )
            )

            row[
                f"{metric} Mean"
            ] = float(
                values.mean()
            )

            row[
                f"{metric} SD"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        summary_rows.append(
            row
        )

    summary_dataframe = (
        pd.DataFrame(
            summary_rows
        )
    )

    summary_path = (
        RESULTS_DIR /
        "cross_validation_summary.csv"
    )

    summary_dataframe.to_csv(
        summary_path,
        index=False
    )

    print(
        f"Saved:\n{summary_path}"
    )

    # =================================================================
    # CONFIDENCE INTERVALS
    # =================================================================

    confidence_rows = []

    confidence_metrics = [

        "Accuracy",
        "F1-score",
        "ROC-AUC",
        "Balanced Accuracy",
        "MCC",
    ]

    for model_name in (
        results_dataframe[
            "Model"
        ].unique()
    ):

        model_data = (
            results_dataframe[
                results_dataframe[
                    "Model"
                ]
                ==
                model_name
            ]
        )

        for metric in (
            confidence_metrics
        ):

            values = (
                model_data[
                    metric
                ]
                .astype(
                    float
                )
                .to_numpy()
            )

            mean_value = (
                np.mean(
                    values
                )
            )

            standard_error = (
                stats.sem(
                    values
                )
            )

            confidence_interval = (
                stats.t.interval(
                    confidence=0.95,
                    df=len(
                        values
                    ) - 1,
                    loc=mean_value,
                    scale=standard_error
                )
            )

            confidence_rows.append({

                "Model":
                    model_name,

                "Metric":
                    metric,

                "Mean":
                    float(
                        mean_value
                    ),

                "Standard Deviation":
                    float(
                        np.std(
                            values,
                            ddof=1
                        )
                    ),

                "CI Lower":
                    float(
                        confidence_interval[
                            0
                        ]
                    ),

                "CI Upper":
                    float(
                        confidence_interval[
                            1
                        ]
                    ),

                "Confidence Level":
                    "95%",
            })

    confidence_dataframe = (
        pd.DataFrame(
            confidence_rows
        )
    )

    confidence_path = (
        RESULTS_DIR /
        "cross_validation_confidence_intervals.csv"
    )

    confidence_dataframe.to_csv(
        confidence_path,
        index=False
    )

    print(
        f"Saved:\n{confidence_path}"
    )

    # =================================================================
    # JSON RESULTS
    # =================================================================

    json_data = {

        "configuration": {

            "random_state":
                RANDOM_STATE,

            "n_splits":
                N_SPLITS,

            "n_qubits":
                N_QUBITS,

            "n_layers":
                N_LAYERS,
        },

        "summary":
            summary_dataframe.to_dict(
                orient="records"
            ),

        "confidence_intervals":
            confidence_dataframe.to_dict(
                orient="records"
            ),
    }

    json_path = (
        RESULTS_DIR /
        "cross_validation_results.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_data,
            file,
            indent=4
        )

    print(
        f"Saved:\n{json_path}"
    )

    # =================================================================
    # VISUALIZATION
    # =================================================================

    print(
        "\nGenerating publication-quality "
        "cross-validation figures..."
    )

    plot_metric_comparison(
        results_dataframe,
        "Accuracy",
        "cv_accuracy_comparison.png",
        "Cross-Validation Accuracy"
    )

    plot_metric_comparison(
        results_dataframe,
        "F1-score",
        "cv_f1_comparison.png",
        "Cross-Validation F1-score"
    )

    plot_metric_comparison(
        results_dataframe,
        "ROC-AUC",
        "cv_roc_auc_comparison.png",
        "Cross-Validation ROC-AUC"
    )

    plot_model_stability(
        results_dataframe
    )

    # =================================================================
    # FINAL PRINT
    # =================================================================

    print(
        "\n"
        + "=" * 75
    )

    print(
        "CROSS-VALIDATION SUMMARY"
    )

    print(
        "=" * 75
    )

    display_columns = [

        "Model",

        "Accuracy Mean",
        "Accuracy SD",

        "F1-score Mean",
        "F1-score SD",

        "ROC-AUC Mean",
        "ROC-AUC SD",
    ]

    print(
        summary_dataframe[
            display_columns
        ]
        .to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "QUANTARA CROSS-VALIDATION "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 75
    )

    return (
        results_dataframe,
        summary_dataframe,
        confidence_dataframe
    )


# =====================================================================
# METRIC COMPARISON PLOT
# =====================================================================

def plot_metric_comparison(
    dataframe,
    metric,
    filename,
    title
):

    grouped = (
        dataframe.groupby(
            "Model"
        )[metric]
        .agg(
            [
                "mean",
                "std"
            ]
        )
        .reset_index()
    )

    grouped = (
        grouped.sort_values(
            "mean",
            ascending=False
        )
    )

    plt.figure(
        figsize=(
            12,
            7
        )
    )

    plt.bar(
        grouped[
            "Model"
        ],
        grouped[
            "mean"
        ],
        yerr=grouped[
            "std"
        ],
        capsize=5
    )

    plt.ylabel(
        metric
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        title
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# =====================================================================
# MODEL STABILITY PLOT
# =====================================================================

def plot_model_stability(
    dataframe
):

    grouped = (
        dataframe.groupby(
            "Model"
        )["Accuracy"]
        .std()
        .sort_values()
    )

    plt.figure(
        figsize=(
            12,
            7
        )
    )

    plt.bar(
        grouped.index,
        grouped.values
    )

    plt.ylabel(
        "Accuracy Standard Deviation"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Model Stability Across Cross-Validation Folds"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "cv_model_stability.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# =====================================================================
# EXECUTION
# =====================================================================

if __name__ == "__main__":

    run_cross_validation()
"""
======================================================================
QUANTARA - COMPUTATIONAL EFFICIENCY BENCHMARKING
======================================================================

This module benchmarks the computational performance of:

1. Classical Logistic Regression
2. Classical SVM
3. Random Forest
4. Hybrid Quantum V3 Logistic Regression
5. Hybrid Quantum V3 SVM

Metrics measured:
- Training time
- Prediction time
- Total execution time
- Test accuracy
- Samples processed per second

The hybrid quantum models use the same V3 feature preparation
pipeline used during hybrid model training and evaluation:

PCA Features
      ↓
Quantum Angle Scaling
      ↓
Quantum Feature Extraction
      ↓
Classical + Quantum Feature Fusion
      ↓
Fused Feature Scaling
      ↓
Hybrid Classifier
======================================================================
"""

import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import pennylane as qml

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ======================================================================
# CONFIGURATION
# ======================================================================

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

N_QUBITS = 4

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# QUANTUM DEVICE
# ======================================================================

quantum_device = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ======================================================================
# QUANTUM CIRCUIT
# ======================================================================

@qml.qnode(quantum_device)
def quantum_circuit(
    x,
    weights
):
    """
    QUANTARA Hybrid Quantum V3 quantum circuit.

    Parameters
    ----------
    x : array-like
        Input quantum feature vector.

    weights : ndarray

        Expected shape:

        (
            n_layers,
            n_qubits,
            3
        )

        For QUANTARA V3:

        (
            3,
            4,
            3
        )

    Returns
    -------
    list
        Pauli-Z expectation values for each qubit.
    """

    # --------------------------------------------------------------
    # Angle Encoding
    # --------------------------------------------------------------

    for qubit in range(N_QUBITS):

        qml.RY(
            x[qubit],
            wires=qubit
        )

    # --------------------------------------------------------------
    # Variational Quantum Layers
    # --------------------------------------------------------------

    n_layers = weights.shape[0]

    for layer in range(n_layers):

        # ----------------------------------------------------------
        # Trainable Rotations
        # ----------------------------------------------------------

        for qubit in range(N_QUBITS):

            params = weights[
                layer,
                qubit,
                :
            ]

            qml.Rot(
                params[0],
                params[1],
                params[2],
                wires=qubit
            )

        # ----------------------------------------------------------
        # Entanglement Layer
        # ----------------------------------------------------------

        for qubit in range(N_QUBITS - 1):

            qml.CNOT(
                wires=[
                    qubit,
                    qubit + 1
                ]
            )

        # ----------------------------------------------------------
        # Circular Entanglement
        # ----------------------------------------------------------

        qml.CNOT(
            wires=[
                N_QUBITS - 1,
                0
            ]
        )

    # --------------------------------------------------------------
    # Measurement
    # --------------------------------------------------------------

    return [
        qml.expval(
            qml.PauliZ(qubit)
        )
        for qubit in range(N_QUBITS)
    ]


# ======================================================================
# DATA LOADING
# ======================================================================

def load_processed_data():
    """
    Load processed classical and quantum datasets.
    """

    print(
        "Loading processed datasets..."
    )

    X_train_scaled_path = (
        DATA_DIR /
        "X_train_scaled.csv"
    )

    X_test_scaled_path = (
        DATA_DIR /
        "X_test_scaled.csv"
    )

    X_train_pca_path = (
        DATA_DIR /
        "X_train_pca.csv"
    )

    X_test_pca_path = (
        DATA_DIR /
        "X_test_pca.csv"
    )

    y_train_path = (
        DATA_DIR /
        "y_train.csv"
    )

    y_test_path = (
        DATA_DIR /
        "y_test.csv"
    )

    required_files = [
        X_train_scaled_path,
        X_test_scaled_path,
        X_train_pca_path,
        X_test_pca_path,
        y_train_path,
        y_test_path
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required dataset not found:\n"
                f"{file_path}"
            )

    # --------------------------------------------------------------
    # Classical data
    # --------------------------------------------------------------

    X_train_classical = pd.read_csv(
        X_train_scaled_path
    )

    X_test_classical = pd.read_csv(
        X_test_scaled_path
    )

    # --------------------------------------------------------------
    # Quantum PCA data
    # --------------------------------------------------------------

    X_train_pca = pd.read_csv(
        X_train_pca_path
    )

    X_test_pca = pd.read_csv(
        X_test_pca_path
    )

    # --------------------------------------------------------------
    # Labels
    # --------------------------------------------------------------

    y_train = pd.read_csv(
        y_train_path
    ).values.ravel()

    y_test = pd.read_csv(
        y_test_path
    ).values.ravel()

    print(
        "Datasets loaded successfully."
    )

    print(
        f"Classical Training Shape: "
        f"{X_train_classical.shape}"
    )

    print(
        f"Classical Testing Shape : "
        f"{X_test_classical.shape}"
    )

    print(
        f"Quantum Training Shape  : "
        f"{X_train_pca.shape}"
    )

    print(
        f"Quantum Testing Shape   : "
        f"{X_test_pca.shape}"
    )

    return (
        X_train_classical,
        X_test_classical,
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    )


# ======================================================================
# CLASSICAL MODEL LOADING
# ======================================================================

def load_classical_models():
    """
    Load trained classical QUANTARA models.
    """

    print(
        "\nLoading trained models..."
    )

    model_paths = {

        "Classical Logistic Regression":
            MODELS_DIR /
            "logistic_regression.joblib",

        "Classical SVM":
            MODELS_DIR /
            "svm.joblib",

        "Random Forest":
            MODELS_DIR /
            "random_forest.joblib"
    }

    models = {}

    for model_name, model_path in model_paths.items():

        if not model_path.exists():

            raise FileNotFoundError(
                f"Required model not found:\n"
                f"{model_path}"
            )

        models[
            model_name
        ] = joblib.load(
            model_path
        )

        print(
            f"Loaded: {model_name}"
        )

    return models


# ======================================================================
# HYBRID QUANTUM ARTIFACT LOADING
# ======================================================================

def load_hybrid_artifacts():
    """
    Load Hybrid Quantum V3 artifacts.
    """

    print(
        "Loading Hybrid Quantum V3 artifacts..."
    )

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
            "v3_quantum_weights.npy"
    }

    artifacts = {}

    for artifact_name, artifact_path in artifact_paths.items():

        if not artifact_path.exists():

            raise FileNotFoundError(
                f"Required artifact not found:\n"
                f"{artifact_path}"
            )

        # ----------------------------------------------------------
        # Quantum weights
        # ----------------------------------------------------------

        if artifact_name == "quantum_weights":

            artifacts[
                artifact_name
            ] = np.load(
                artifact_path
            )

        # ----------------------------------------------------------
        # Joblib artifacts
        # ----------------------------------------------------------

        else:

            artifacts[
                artifact_name
            ] = joblib.load(
                artifact_path
            )

        print(
            f"Loaded: {artifact_name}"
        )

    weights = artifacts[
        "quantum_weights"
    ]

    print(
        f"Quantum weights shape: "
        f"{weights.shape}"
    )

    # --------------------------------------------------------------
    # Validate weight structure
    # --------------------------------------------------------------

    if weights.ndim != 3:

        raise ValueError(
            "Quantum weights must have shape "
            "(layers, qubits, rotation_parameters). "
            f"Received: {weights.shape}"
        )

    if weights.shape[1] != N_QUBITS:

        raise ValueError(
            f"Quantum weights expect "
            f"{weights.shape[1]} qubits, "
            f"but QUANTARA configuration uses "
            f"{N_QUBITS} qubits."
        )

    if weights.shape[2] != 3:

        raise ValueError(
            "Each quantum rotation must contain "
            "exactly 3 parameters for qml.Rot(). "
            f"Received shape: {weights.shape}"
        )

    print(
        "Hybrid Quantum V3 artifacts loaded successfully."
    )

    return artifacts


# ======================================================================
# QUANTUM FEATURE EXTRACTION
# ======================================================================

def quantum_feature_map(
    X,
    weights
):
    """
    Extract quantum expectation-value features.

    Input
    -----
    X:
        Shape:
        (
            n_samples,
            n_qubits
        )

    weights:
        Shape:
        (
            n_layers,
            n_qubits,
            3
        )

    Output
    ------
    Quantum feature matrix:

        (
            n_samples,
            n_qubits
        )
    """

    # --------------------------------------------------------------
    # Convert safely to NumPy
    # --------------------------------------------------------------

    X = np.asarray(
        X,
        dtype=float
    )

    weights = np.asarray(
        weights,
        dtype=float
    )

    # --------------------------------------------------------------
    # Validate input
    # --------------------------------------------------------------

    if X.ndim != 2:

        raise ValueError(
            "Quantum input must be a 2D array. "
            f"Received shape: {X.shape}"
        )

    if X.shape[1] != N_QUBITS:

        raise ValueError(
            f"Expected {N_QUBITS} PCA features "
            f"for quantum encoding, "
            f"but received {X.shape[1]}."
        )

    # --------------------------------------------------------------
    # Validate weights
    # --------------------------------------------------------------

    if weights.ndim != 3:

        raise ValueError(
            "Quantum weights must be 3-dimensional. "
            f"Received: {weights.shape}"
        )

    n_layers = weights.shape[0]

    n_weight_qubits = weights.shape[1]

    n_rotation_params = weights.shape[2]

    if n_weight_qubits != N_QUBITS:

        raise ValueError(
            f"Weight/qubit mismatch. "
            f"Expected {N_QUBITS} qubits but "
            f"weights contain {n_weight_qubits}."
        )

    if n_rotation_params != 3:

        raise ValueError(
            "Quantum circuit expects "
            "3 rotation parameters per qubit. "
            f"Received {n_rotation_params}."
        )

    # --------------------------------------------------------------
    # Extract quantum features
    # --------------------------------------------------------------

    quantum_features = []

    for sample in X:

        measurement = quantum_circuit(
            sample,
            weights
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

    # --------------------------------------------------------------
    # Final validation
    # --------------------------------------------------------------

    expected_shape = (
        X.shape[0],
        N_QUBITS
    )

    if quantum_features.shape != expected_shape:

        raise ValueError(
            "Unexpected quantum feature shape. "
            f"Expected {expected_shape}, "
            f"received {quantum_features.shape}."
        )

    return quantum_features


# ======================================================================
# HYBRID FEATURE PREPARATION
# ======================================================================

def prepare_hybrid_features(
    X_pca,
    quantum_angle_scaler,
    quantum_weights,
    fused_feature_scaler
):
    """
    Prepare Hybrid Quantum V3 feature representation.

    Pipeline:

    PCA
      ↓
    Angle Normalization
      ↓
    Quantum Circuit
      ↓
    Quantum Measurements
      ↓
    Classical + Quantum Fusion
      ↓
    Fused Feature Scaling
    """

    # --------------------------------------------------------------
    # Preserve numerical values
    # --------------------------------------------------------------

    X_pca_array = np.asarray(
        X_pca,
        dtype=float
    )

    # --------------------------------------------------------------
    # Validate PCA feature count
    # --------------------------------------------------------------

    if X_pca_array.ndim != 2:

        raise ValueError(
            "PCA data must be a 2D matrix."
        )

    if X_pca_array.shape[1] != N_QUBITS:

        raise ValueError(
            f"Expected {N_QUBITS} PCA features "
            f"but received "
            f"{X_pca_array.shape[1]}."
        )

    # --------------------------------------------------------------
    # STEP 1
    # Quantum angle normalization
    # --------------------------------------------------------------

    X_angles = quantum_angle_scaler.transform(
        X_pca_array
    )

    X_angles = np.asarray(
        X_angles,
        dtype=float
    )

    # --------------------------------------------------------------
    # STEP 2
    # Quantum feature extraction
    # --------------------------------------------------------------

    X_quantum = quantum_feature_map(
        X_angles,
        quantum_weights
    )

    # --------------------------------------------------------------
    # STEP 3
    # Feature fusion
    # --------------------------------------------------------------

    X_fused = np.hstack(
        [
            X_pca_array,
            X_quantum
        ]
    )

    # Expected:
    #
    # 4 PCA +
    # 4 Quantum =
    # 8 fused features

    if X_fused.shape[1] != 8:

        raise ValueError(
            "Hybrid feature fusion failed. "
            f"Expected 8 features but received "
            f"{X_fused.shape[1]}."
        )

    # --------------------------------------------------------------
    # STEP 4
    # Final feature scaling
    # --------------------------------------------------------------

    X_final = fused_feature_scaler.transform(
        X_fused
    )

    X_final = np.asarray(
        X_final,
        dtype=float
    )

    return X_final


# ======================================================================
# CLASSICAL MODEL BENCHMARKING
# ======================================================================

def benchmark_classical_model(
    model_name,
    model,
    X_test,
    y_test
):
    """
    Benchmark prediction efficiency of a trained
    classical model.
    """

    print(
        f"\nBenchmarking: {model_name}"
    )

    # --------------------------------------------------------------
    # Prediction timing
    # --------------------------------------------------------------

    start_time = time.perf_counter()

    predictions = model.predict(
        X_test
    )

    end_time = time.perf_counter()

    prediction_time = (
        end_time -
        start_time
    )

    # --------------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # --------------------------------------------------------------
    # Throughput
    # --------------------------------------------------------------

    if prediction_time > 0:

        samples_per_second = (
            len(X_test) /
            prediction_time
        )

    else:

        samples_per_second = np.inf

    result = {

        "Model":
            model_name,

        "Type":
            "Classical",

        "Test Samples":
            int(len(X_test)),

        "Prediction Time (seconds)":
            float(prediction_time),

        "Samples per Second":
            float(samples_per_second),

        "Accuracy":
            float(accuracy)
    }

    return result


# ======================================================================
# HYBRID QUANTUM BENCHMARKING
# ======================================================================

def benchmark_hybrid_model(
    model_name,
    model,
    X_pca_test,
    y_test,
    quantum_angle_scaler,
    quantum_weights,
    fused_feature_scaler
):
    """
    Benchmark complete Hybrid Quantum V3 inference.

    Timing includes:

    PCA input
      ↓
    Quantum angle scaling
      ↓
    Quantum circuit execution
      ↓
    Feature fusion
      ↓
    Fused feature scaling
      ↓
    Classical hybrid readout prediction
    """

    print(
        f"\nBenchmarking: {model_name}"
    )

    # --------------------------------------------------------------
    # Start complete pipeline timer
    # --------------------------------------------------------------

    start_time = time.perf_counter()

    # --------------------------------------------------------------
    # Prepare hybrid features
    # --------------------------------------------------------------

    X_hybrid = prepare_hybrid_features(
        X_pca=X_pca_test,
        quantum_angle_scaler=quantum_angle_scaler,
        quantum_weights=quantum_weights,
        fused_feature_scaler=fused_feature_scaler
    )

    # --------------------------------------------------------------
    # Hybrid prediction
    # --------------------------------------------------------------

    predictions = model.predict(
        X_hybrid
    )

    end_time = time.perf_counter()

    total_time = (
        end_time -
        start_time
    )

    # --------------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # --------------------------------------------------------------
    # Throughput
    # --------------------------------------------------------------

    if total_time > 0:

        samples_per_second = (
            len(X_pca_test) /
            total_time
        )

    else:

        samples_per_second = np.inf

    result = {

        "Model":
            model_name,

        "Type":
            "Hybrid Quantum",

        "Test Samples":
            int(len(X_pca_test)),

        "Prediction Time (seconds)":
            float(total_time),

        "Samples per Second":
            float(samples_per_second),

        "Accuracy":
            float(accuracy)
    }

    return result


# ======================================================================
# TRAINING TIME BENCHMARK
# ======================================================================

def benchmark_training_time(
    model_name,
    model_class,
    model_parameters,
    X_train,
    y_train,
    model_type
):
    """
    Benchmark model training time using a fresh
    model instance.
    """

    print(
        f"Training benchmark: {model_name}"
    )

    model = model_class(
        **model_parameters
    )

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    end_time = time.perf_counter()

    training_time = (
        end_time -
        start_time
    )

    return {

        "Model":
            model_name,

        "Type":
            model_type,

        "Training Time (seconds)":
            float(training_time)
    }


# ======================================================================
# VISUALIZATION
# ======================================================================

def generate_benchmark_plots(
    benchmark_df
):
    """
    Generate computational efficiency comparison plots.
    """

    # --------------------------------------------------------------
    # Prediction Time Plot
    # --------------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        benchmark_df["Model"],
        benchmark_df[
            "Prediction Time (seconds)"
        ]
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylabel(
        "Prediction Time (seconds)"
    )

    plt.title(
        "QUANTARA Computational Efficiency: Prediction Time"
    )

    plt.tight_layout()

    prediction_plot_path = (
        RESULTS_DIR /
        "computational_prediction_time_comparison.png"
    )

    plt.savefig(
        prediction_plot_path,
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------------
    # Throughput Plot
    # --------------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        benchmark_df["Model"],
        benchmark_df[
            "Samples per Second"
        ]
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylabel(
        "Samples per Second"
    )

    plt.title(
        "QUANTARA Computational Efficiency: Throughput"
    )

    plt.tight_layout()

    throughput_plot_path = (
        RESULTS_DIR /
        "computational_throughput_comparison.png"
    )

    plt.savefig(
        throughput_plot_path,
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------------
    # Accuracy vs Time
    # --------------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )

    plt.scatter(
        benchmark_df[
            "Prediction Time (seconds)"
        ],
        benchmark_df[
            "Accuracy"
        ],
        s=100
    )

    for _, row in benchmark_df.iterrows():

        plt.annotate(
            row["Model"],
            (
                row[
                    "Prediction Time (seconds)"
                ],
                row[
                    "Accuracy"
                ]
            ),
            fontsize=8
        )

    plt.xlabel(
        "Prediction Time (seconds)"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "QUANTARA Accuracy vs Computational Time"
    )

    plt.tight_layout()

    accuracy_time_plot_path = (
        RESULTS_DIR /
        "computational_accuracy_vs_time.png"
    )

    plt.savefig(
        accuracy_time_plot_path,
        dpi=300
    )

    plt.close()

    return [
        prediction_plot_path,
        throughput_plot_path,
        accuracy_time_plot_path
    ]


# ======================================================================
# MAIN COMPUTATIONAL BENCHMARK
# ======================================================================

def run_computational_benchmark():

    print(
        "=" * 70
    )

    print(
        "QUANTARA - COMPUTATIONAL EFFICIENCY BENCHMARKING"
    )

    print(
        "=" * 70
    )

    # ==============================================================
    # LOAD DATA
    # ==============================================================

    (
        X_train_classical,
        X_test_classical,
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    ) = load_processed_data()

    # ==============================================================
    # LOAD CLASSICAL MODELS
    # ==============================================================

    classical_models = load_classical_models()

    # ==============================================================
    # LOAD HYBRID ARTIFACTS
    # ==============================================================

    hybrid_artifacts = load_hybrid_artifacts()

    # ==============================================================
    # STORE RESULTS
    # ==============================================================

    benchmark_results = []

    # ==============================================================
    # CLASSICAL BENCHMARKS
    # ==============================================================

    for model_name, model in classical_models.items():

        result = benchmark_classical_model(
            model_name=model_name,
            model=model,
            X_test=X_test_classical,
            y_test=y_test
        )

        benchmark_results.append(
            result
        )

    # ==============================================================
    # HYBRID QUANTUM LOGISTIC
    # ==============================================================

    hybrid_logistic_result = benchmark_hybrid_model(
        model_name=
            "Hybrid Quantum V3 Logistic",

        model=
            hybrid_artifacts[
                "hybrid_logistic"
            ],

        X_pca_test=
            X_test_pca,

        y_test=
            y_test,

        quantum_angle_scaler=
            hybrid_artifacts[
                "quantum_angle_scaler"
            ],

        quantum_weights=
            hybrid_artifacts[
                "quantum_weights"
            ],

        fused_feature_scaler=
            hybrid_artifacts[
                "fused_feature_scaler"
            ]
    )

    benchmark_results.append(
        hybrid_logistic_result
    )

    # ==============================================================
    # HYBRID QUANTUM SVM
    # ==============================================================

    hybrid_svm_result = benchmark_hybrid_model(
        model_name=
            "Hybrid Quantum V3 SVM",

        model=
            hybrid_artifacts[
                "hybrid_svm"
            ],

        X_pca_test=
            X_test_pca,

        y_test=
            y_test,

        quantum_angle_scaler=
            hybrid_artifacts[
                "quantum_angle_scaler"
            ],

        quantum_weights=
            hybrid_artifacts[
                "quantum_weights"
            ],

        fused_feature_scaler=
            hybrid_artifacts[
                "fused_feature_scaler"
            ]
    )

    benchmark_results.append(
        hybrid_svm_result
    )

    # ==============================================================
    # CREATE DATAFRAME
    # ==============================================================

    benchmark_df = pd.DataFrame(
        benchmark_results
    )

    # ==============================================================
    # SAVE CSV
    # ==============================================================

    csv_path = (
        RESULTS_DIR /
        "computational_benchmark_results.csv"
    )

    benchmark_df.to_csv(
        csv_path,
        index=False
    )

    # ==============================================================
    # SAVE JSON
    # ==============================================================

    json_path = (
        RESULTS_DIR /
        "computational_benchmark_results.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            benchmark_results,
            file,
            indent=4
        )

    # ==============================================================
    # GENERATE PLOTS
    # ==============================================================

    plot_paths = generate_benchmark_plots(
        benchmark_df
    )

    # ==============================================================
    # PRINT RESULTS
    # ==============================================================

    print()

    print(
        "=" * 70
    )

    print(
        "COMPUTATIONAL BENCHMARK RESULTS"
    )

    print(
        "=" * 70
    )

    print()

    print(
        benchmark_df.to_string(
            index=False
        )
    )

    # ==============================================================
    # SUMMARY
    # ==============================================================

    fastest_model = benchmark_df.loc[
        benchmark_df[
            "Prediction Time (seconds)"
        ].idxmin()
    ]

    highest_throughput_model = benchmark_df.loc[
        benchmark_df[
            "Samples per Second"
        ].idxmax()
    ]

    best_accuracy_model = benchmark_df.loc[
        benchmark_df[
            "Accuracy"
        ].idxmax()
    ]

    print()

    print(
        "=" * 70
    )

    print(
        "COMPUTATIONAL BENCHMARK SUMMARY"
    )

    print(
        "=" * 70
    )

    print()

    print(
        f"Fastest Model: "
        f"{fastest_model['Model']}"
    )

    print(
        f"Prediction Time: "
        f"{fastest_model['Prediction Time (seconds)']:.6f} seconds"
    )

    print()

    print(
        f"Highest Throughput: "
        f"{highest_throughput_model['Model']}"
    )

    print(
        f"Samples/Second: "
        f"{highest_throughput_model['Samples per Second']:.2f}"
    )

    print()

    print(
        f"Best Accuracy: "
        f"{best_accuracy_model['Model']}"
    )

    print(
        f"Accuracy: "
        f"{best_accuracy_model['Accuracy']:.4f}"
    )

    print()

    print(
        "Results Saved:"
    )

    print(
        f"• {csv_path}"
    )

    print(
        f"• {json_path}"
    )

    for plot_path in plot_paths:

        print(
            f"• {plot_path}"
        )

    print()

    print(
        "=" * 70
    )

    print(
        "COMPUTATIONAL BENCHMARKING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    run_computational_benchmark()
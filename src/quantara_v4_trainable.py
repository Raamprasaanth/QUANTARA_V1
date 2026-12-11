from pathlib import Path
import json
import time

import numpy as onp
import pandas as pd
import joblib
import pennylane as qml

from pennylane import numpy as np

from sklearn.preprocessing import MinMaxScaler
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


# ============================================================
# QUANTARA V4
# TRAINABLE HYBRID QUANTUM-CLASSICAL MODEL
# ============================================================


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

RANDOM_STATE = 42

N_QUBITS = 4
N_LAYERS = 3

LEARNING_RATE = 0.03
EPOCHS = 100
BATCH_SIZE = 32

L2_LAMBDA = 1e-4
EPSILON = 1e-7


# ============================================================
# PARAMETER COUNTS
# ============================================================

QUANTUM_PARAMETER_COUNT = (
    N_LAYERS
    * N_QUBITS
    * 3
)

CLASSICAL_PARAMETER_COUNT = (
    N_QUBITS * 2
)

BIAS_PARAMETER_COUNT = 1

TOTAL_PARAMETER_COUNT = (
    QUANTUM_PARAMETER_COUNT
    + CLASSICAL_PARAMETER_COUNT
    + BIAS_PARAMETER_COUNT
)


# ============================================================
# RANDOM SEED
# ============================================================

onp.random.seed(RANDOM_STATE)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

def create_directories():

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading processed datasets...")

    X_train_path = (
        PROCESSED_DATA_DIR /
        "X_train_pca.csv"
    )

    X_test_path = (
        PROCESSED_DATA_DIR /
        "X_test_pca.csv"
    )

    y_train_path = (
        PROCESSED_DATA_DIR /
        "y_train.csv"
    )

    y_test_path = (
        PROCESSED_DATA_DIR /
        "y_test.csv"
    )

    X_train = pd.read_csv(
        X_train_path
    ).values

    X_test = pd.read_csv(
        X_test_path
    ).values

    y_train = pd.read_csv(
        y_train_path
    ).squeeze(
        "columns"
    ).values

    y_test = pd.read_csv(
        y_test_path
    ).squeeze(
        "columns"
    ).values

    print(
        "Processed datasets loaded successfully."
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# QUANTUM FEATURE NORMALIZATION
# ============================================================

def normalize_quantum_features(
    X_train,
    X_test
):

    print(
        "\nPreparing quantum angle encoding..."
    )

    quantum_scaler = MinMaxScaler(
        feature_range=(
            -onp.pi,
            onp.pi
        )
    )

    X_train_quantum = (
        quantum_scaler.fit_transform(
            X_train
        )
    )

    X_test_quantum = (
        quantum_scaler.transform(
            X_test
        )
    )

    print(
        "Quantum angle normalization completed."
    )

    return (
        X_train_quantum,
        X_test_quantum,
        quantum_scaler
    )


# ============================================================
# QUANTUM DEVICE
# ============================================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ============================================================
# QUANTUM CIRCUIT
# ============================================================

@qml.qnode(
    dev,
    interface="autograd",
    diff_method="backprop"
)
def quantum_feature_circuit(
    features,
    quantum_weights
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
        quantum_weights,
        wires=range(N_QUBITS)
    )

    # --------------------------------------------------------
    # QUANTUM FEATURE MEASUREMENTS
    # --------------------------------------------------------

    return [
        qml.expval(
            qml.PauliZ(wire)
        )
        for wire in range(N_QUBITS)
    ]


# ============================================================
# UNPACK PARAMETER VECTOR
# ============================================================

def unpack_parameters(
    parameters
):

    quantum_end = (
        QUANTUM_PARAMETER_COUNT
    )

    classical_end = (
        QUANTUM_PARAMETER_COUNT
        + CLASSICAL_PARAMETER_COUNT
    )

    # --------------------------------------------------------
    # QUANTUM PARAMETERS
    # --------------------------------------------------------

    quantum_flat = (
        parameters[
            0:quantum_end
        ]
    )

    quantum_weights = (
        quantum_flat.reshape(
            (
                N_LAYERS,
                N_QUBITS,
                3
            )
        )
    )

    # --------------------------------------------------------
    # CLASSICAL HEAD WEIGHTS
    # --------------------------------------------------------

    classical_weights = (
        parameters[
            quantum_end:
            classical_end
        ]
    )

    # --------------------------------------------------------
    # BIAS
    # --------------------------------------------------------

    bias = (
        parameters[
            classical_end
        ]
    )

    return (
        quantum_weights,
        classical_weights,
        bias
    )


# ============================================================
# QUANTUM FEATURE EXTRACTION
# ============================================================

def get_quantum_features(
    X,
    quantum_weights
):

    outputs = []

    for sample in X:

        quantum_output = (
            quantum_feature_circuit(
                sample,
                quantum_weights
            )
        )

        outputs.append(
            quantum_output
        )

    return np.stack(
        outputs
    )


# ============================================================
# SIGMOID
# ============================================================

def sigmoid(x):

    return (
        1.0 /
        (
            1.0
            + np.exp(-x)
        )
    )


# ============================================================
# HYBRID FORWARD PASS
# ============================================================

def hybrid_forward(
    parameters,
    X_quantum,
    X_classical
):

    (
        quantum_weights,
        classical_weights,
        bias
    ) = unpack_parameters(
        parameters
    )

    # --------------------------------------------------------
    # QUANTUM FEATURES
    # --------------------------------------------------------

    quantum_features = (
        get_quantum_features(
            X_quantum,
            quantum_weights
        )
    )

    # --------------------------------------------------------
    # FEATURE FUSION
    # --------------------------------------------------------

    fused_features = (
        np.concatenate(
            (
                X_classical,
                quantum_features
            ),
            axis=1
        )
    )

    # --------------------------------------------------------
    # CLASSICAL PREDICTION HEAD
    # --------------------------------------------------------

    logits = (
        np.dot(
            fused_features,
            classical_weights
        )
        + bias
    )

    probabilities = (
        sigmoid(
            logits
        )
    )

    return (
        probabilities,
        fused_features,
        quantum_features
    )


# ============================================================
# BINARY CROSS ENTROPY
# ============================================================

def binary_cross_entropy(
    y_true,
    probabilities
):

    probabilities = (
        np.clip(
            probabilities,
            EPSILON,
            1.0 - EPSILON
        )
    )

    loss = -np.mean(

        y_true
        * np.log(
            probabilities
        )

        +

        (
            1.0
            - y_true
        )

        * np.log(
            1.0
            - probabilities
        )
    )

    return loss


# ============================================================
# COST FUNCTION
# ============================================================

def cost_function(
    parameters,
    X_quantum,
    X_classical,
    y
):

    (
        probabilities,
        _,
        _
    ) = hybrid_forward(
        parameters,
        X_quantum,
        X_classical
    )

    classification_loss = (
        binary_cross_entropy(
            y,
            probabilities
        )
    )

    # --------------------------------------------------------
    # L2 REGULARIZATION
    # --------------------------------------------------------

    (
        quantum_weights,
        classical_weights,
        _
    ) = unpack_parameters(
        parameters
    )

    regularization = (

        L2_LAMBDA

        * (

            np.sum(
                quantum_weights ** 2
            )

            +

            np.sum(
                classical_weights ** 2
            )
        )
    )

    total_loss = (
        classification_loss
        + regularization
    )

    return total_loss


# ============================================================
# INITIALIZE PARAMETERS
# ============================================================

def initialize_parameters():

    print(
        "\nInitializing trainable parameters..."
    )

    # --------------------------------------------------------
    # QUANTUM PARAMETERS
    # --------------------------------------------------------

    quantum_parameters = (
        onp.random.uniform(
            low=-0.1,
            high=0.1,
            size=QUANTUM_PARAMETER_COUNT
        )
    )

    # --------------------------------------------------------
    # CLASSICAL PARAMETERS
    # --------------------------------------------------------

    classical_parameters = (
        onp.random.normal(
            loc=0.0,
            scale=0.05,
            size=CLASSICAL_PARAMETER_COUNT
        )
    )

    # --------------------------------------------------------
    # BIAS
    # --------------------------------------------------------

    bias_parameter = (
        onp.array(
            [0.0]
        )
    )

    # --------------------------------------------------------
    # SINGLE PARAMETER VECTOR
    # --------------------------------------------------------

    initial_parameters = (
        onp.concatenate(
            (
                quantum_parameters,
                classical_parameters,
                bias_parameter
            )
        )
    )

    return np.array(
        initial_parameters,
        requires_grad=True
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    probabilities
):

    probabilities_np = (
        onp.asarray(
            probabilities,
            dtype=float
        )
    )

    predictions = (
        probabilities_np >= 0.5
    ).astype(
        int
    )

    accuracy = (
        accuracy_score(
            y_true,
            predictions
        )
    )

    precision = (
        precision_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    recall = (
        recall_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    f1 = (
        f1_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    roc_auc = (
        roc_auc_score(
            y_true,
            probabilities_np
        )
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions
        )
    )

    mcc = (
        matthews_corrcoef(
            y_true,
            predictions
        )
    )

    cm = (
        confusion_matrix(
            y_true,
            predictions
        )
    )

    metrics = {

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

        "balanced_accuracy":
            float(
                balanced_accuracy
            ),

        "mcc":
            float(mcc)
    }

    return (
        metrics,
        predictions,
        cm
    )


# ============================================================
# CLINICAL METRICS
# ============================================================

def calculate_clinical_metrics(
    cm
):

    # FIX: QUANTARA labels are 0 = malignant, 1 = benign. Clinical metrics
    # must treat MALIGNANT (row/col 0) as the positive/disease class.
    # sklearn's cm.ravel() gives tn,fp,fn,tp for label 1 (benign) = positive,
    # which silently reported benign recall as 'sensitivity'.
    tp, fn = cm[0, 0], cm[0, 1]
    fp, tn = cm[1, 0], cm[1, 1]

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    ppv = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    npv = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else 0.0
    )

    return {

        "sensitivity":
            float(sensitivity),

        "specificity":
            float(specificity),

        "ppv":
            float(ppv),

        "npv":
            float(npv)
    }


# ============================================================
# TRAIN QUANTARA V4
# ============================================================

def train_quantara_v4():

    create_directories()

    print("=" * 70)
    print(
        "QUANTARA V4 - TRAINABLE HYBRID QUANTUM MODEL"
    )
    print("=" * 70)

    # ========================================================
    # LOAD DATA
    # ========================================================

    (
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    ) = load_data()

    print(
        f"\nTraining Shape: "
        f"{X_train_pca.shape}"
    )

    print(
        f"Testing Shape : "
        f"{X_test_pca.shape}"
    )

    # ========================================================
    # QUANTUM NORMALIZATION
    # ========================================================

    (
        X_train_quantum,
        X_test_quantum,
        quantum_scaler
    ) = normalize_quantum_features(
        X_train_pca,
        X_test_pca
    )

    # ========================================================
    # PENNYLANE DATA ARRAYS
    # ========================================================

    X_train_quantum = np.array(
        X_train_quantum,
        requires_grad=False
    )

    X_test_quantum = np.array(
        X_test_quantum,
        requires_grad=False
    )

    X_train_classical = np.array(
        X_train_pca,
        requires_grad=False
    )

    X_test_classical = np.array(
        X_test_pca,
        requires_grad=False
    )

    y_train_array = np.array(
        y_train,
        requires_grad=False
    )

    # ========================================================
    # INITIALIZE PARAMETERS
    # ========================================================

    parameters = (
        initialize_parameters()
    )

    # Save initial parameters for learning verification

    initial_parameters = (
        onp.asarray(
            parameters,
            dtype=float
        ).copy()
    )

    print(
        "\nTrainable Parameters Initialized"
    )

    print(
        f"Quantum Parameters : "
        f"{QUANTUM_PARAMETER_COUNT}"
    )

    print(
        f"Classical Parameters: "
        f"{CLASSICAL_PARAMETER_COUNT}"
    )

    print(
        f"Bias Parameters     : "
        f"{BIAS_PARAMETER_COUNT}"
    )

    print(
        f"Total Parameters    : "
        f"{TOTAL_PARAMETER_COUNT}"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = qml.AdamOptimizer(
        stepsize=LEARNING_RATE
    )

    # ========================================================
    # TRAINING HISTORY
    # ========================================================

    training_history = []

    training_start_time = (
        time.time()
    )

    print(
        "\nStarting V4 end-to-end training..."
    )

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        shuffled_indices = (
            onp.random.permutation(
                len(
                    X_train_quantum
                )
            )
        )

        epoch_loss = 0.0
        batch_count = 0

        # ====================================================
        # MINI-BATCH LOOP
        # ====================================================

        for start_index in range(
            0,
            len(shuffled_indices),
            BATCH_SIZE
        ):

            batch_indices = (
                shuffled_indices[
                    start_index:
                    start_index + BATCH_SIZE
                ]
            )

            Xq_batch = (
                X_train_quantum[
                    batch_indices
                ]
            )

            Xc_batch = (
                X_train_classical[
                    batch_indices
                ]
            )

            y_batch = (
                y_train_array[
                    batch_indices
                ]
            )

            # =================================================
            # BATCH-SPECIFIC COST FUNCTION
            #
            # IMPORTANT:
            # Only "trainable_parameters" is passed to the
            # PennyLane optimizer.
            #
            # Training data remains fixed inside this closure.
            # =================================================

            def batch_cost(
                trainable_parameters
            ):

                return cost_function(
                    trainable_parameters,
                    Xq_batch,
                    Xc_batch,
                    y_batch
                )

            # =================================================
            # OPTIMIZER STEP
            # =================================================

            (
                parameters,
                batch_loss
            ) = optimizer.step_and_cost(
                batch_cost,
                parameters
            )

            epoch_loss += float(
                batch_loss
            )

            batch_count += 1

        # ====================================================
        # AVERAGE EPOCH LOSS
        # ====================================================

        epoch_loss = (
            epoch_loss
            / max(
                batch_count,
                1
            )
        )

        # ====================================================
        # TRAIN EVALUATION
        # ====================================================

        (
            train_probabilities,
            _,
            _
        ) = hybrid_forward(
            parameters,
            X_train_quantum,
            X_train_classical
        )

        (
            train_metrics,
            _,
            _
        ) = calculate_metrics(
            y_train,
            train_probabilities
        )

        # ====================================================
        # TEST EVALUATION
        # ====================================================

        (
            test_probabilities,
            _,
            _
        ) = hybrid_forward(
            parameters,
            X_test_quantum,
            X_test_classical
        )

        (
            test_metrics,
            _,
            _
        ) = calculate_metrics(
            y_test,
            test_probabilities
        )

        # ====================================================
        # STORE HISTORY
        # ====================================================

        history_row = {

            "epoch":
                epoch,

            "loss":
                float(
                    epoch_loss
                ),

            "train_accuracy":
                train_metrics[
                    "accuracy"
                ],

            "train_precision":
                train_metrics[
                    "precision"
                ],

            "train_recall":
                train_metrics[
                    "recall"
                ],

            "train_f1":
                train_metrics[
                    "f1_score"
                ],

            "train_roc_auc":
                train_metrics[
                    "roc_auc"
                ],

            "test_accuracy":
                test_metrics[
                    "accuracy"
                ],

            "test_precision":
                test_metrics[
                    "precision"
                ],

            "test_recall":
                test_metrics[
                    "recall"
                ],

            "test_f1":
                test_metrics[
                    "f1_score"
                ],

            "test_roc_auc":
                test_metrics[
                    "roc_auc"
                ]
        }

        training_history.append(
            history_row
        )

        # ====================================================
        # DISPLAY PROGRESS
        # ====================================================

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == EPOCHS
        ):

            print(
                "\n" +
                "-" * 60
            )

            print(
                f"Epoch "
                f"{epoch:03d}/"
                f"{EPOCHS}"
            )

            print(
                "-" * 60
            )

            print(
                f"Loss          : "
                f"{epoch_loss:.6f}"
            )

            print(
                f"Train Accuracy: "
                f"{train_metrics['accuracy']:.4f}"
            )

            print(
                f"Train ROC-AUC : "
                f"{train_metrics['roc_auc']:.4f}"
            )

            print(
                f"Test Accuracy : "
                f"{test_metrics['accuracy']:.4f}"
            )

            print(
                f"Test ROC-AUC  : "
                f"{test_metrics['roc_auc']:.4f}"
            )

    # ========================================================
    # TRAINING TIME
    # ========================================================

    training_time = (
        time.time()
        - training_start_time
    )

    # ========================================================
    # FINAL TEST PREDICTION
    # ========================================================

    (
        final_probabilities,
        final_fused_features,
        final_quantum_features
    ) = hybrid_forward(
        parameters,
        X_test_quantum,
        X_test_classical
    )

    (
        final_metrics,
        final_predictions,
        final_cm
    ) = calculate_metrics(
        y_test,
        final_probabilities
    )

    # ========================================================
    # CLINICAL METRICS
    # ========================================================

    clinical_metrics = (
        calculate_clinical_metrics(
            final_cm
        )
    )

    final_metrics.update(
        clinical_metrics
    )

    final_metrics[
        "training_time_seconds"
    ] = float(
        training_time
    )

    # ========================================================
    # PARAMETER LEARNING ANALYSIS
    # ========================================================

    final_parameters = (
        onp.asarray(
            parameters,
            dtype=float
        )
    )

    parameter_change = (
        final_parameters
        - initial_parameters
    )

    total_parameter_change_norm = (
        float(
            onp.linalg.norm(
                parameter_change
            )
        )
    )

    quantum_parameter_change_norm = (
        float(
            onp.linalg.norm(
                parameter_change[
                    :QUANTUM_PARAMETER_COUNT
                ]
            )
        )
    )

    classical_parameter_change_norm = (
        float(
            onp.linalg.norm(
                parameter_change[
                    QUANTUM_PARAMETER_COUNT:
                    QUANTUM_PARAMETER_COUNT
                    + CLASSICAL_PARAMETER_COUNT
                ]
            )
        )
    )

    # ========================================================
    # DISPLAY FINAL RESULTS
    # ========================================================

    print(
        "\n" +
        "=" * 70
    )

    print(
        "QUANTARA V4 FINAL TEST RESULTS"
    )

    print(
        "=" * 70
    )

    for metric_name, metric_value in (
        final_metrics.items()
    ):

        print(
            f"{metric_name.upper():<30}: "
            f"{metric_value:.6f}"
        )

    print(
        "\nParameter Learning Analysis"
    )

    print(
        "-" * 70
    )

    print(
        f"Total Parameter Change Norm   : "
        f"{total_parameter_change_norm:.8f}"
    )

    print(
        f"Quantum Parameter Change Norm : "
        f"{quantum_parameter_change_norm:.8f}"
    )

    print(
        f"Classical Parameter Change Norm: "
        f"{classical_parameter_change_norm:.8f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        final_cm
    )

    # ========================================================
    # UNPACK FINAL PARAMETERS
    # ========================================================

    (
        final_quantum_weights,
        final_classical_weights,
        final_bias
    ) = unpack_parameters(
        parameters
    )

    # ========================================================
    # SAVE QUANTUM SCALER
    # ========================================================

    joblib.dump(
        quantum_scaler,
        MODELS_DIR /
        "v4_quantum_angle_scaler.joblib"
    )

    # ========================================================
    # SAVE QUANTUM WEIGHTS
    # ========================================================

    onp.save(
        MODELS_DIR /
        "v4_quantum_weights.npy",
        onp.asarray(
            final_quantum_weights,
            dtype=float
        )
    )

    # ========================================================
    # SAVE CLASSICAL HEAD
    # ========================================================

    onp.save(
        MODELS_DIR /
        "v4_classical_head_weights.npy",
        onp.asarray(
            final_classical_weights,
            dtype=float
        )
    )

    # ========================================================
    # SAVE BIAS
    # ========================================================

    onp.save(
        MODELS_DIR /
        "v4_classical_head_bias.npy",
        onp.asarray(
            final_bias,
            dtype=float
        )
    )

    # ========================================================
    # SAVE COMPLETE PARAMETER VECTOR
    # ========================================================

    onp.save(
        MODELS_DIR /
        "v4_complete_parameters.npy",
        final_parameters
    )

    # ========================================================
    # SAVE INITIAL PARAMETERS
    # ========================================================

    onp.save(
        RESULTS_DIR /
        "v4_initial_parameters.npy",
        initial_parameters
    )

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_dataframe = (
        pd.DataFrame(
            training_history
        )
    )

    history_dataframe.to_csv(
        RESULTS_DIR /
        "v4_training_history.csv",
        index=False
    )

    # ========================================================
    # SAVE TEST PREDICTIONS
    # ========================================================

    predictions_dataframe = (
        pd.DataFrame({

            "actual":
                y_test,

            "predicted":
                final_predictions,

            "probability":
                onp.asarray(
                    final_probabilities,
                    dtype=float
                )
        })
    )

    predictions_dataframe.to_csv(
        RESULTS_DIR /
        "v4_test_predictions.csv",
        index=False
    )

    # ========================================================
    # SAVE QUANTUM FEATURES
    # ========================================================

    quantum_columns = [

        f"quantum_feature_{i + 1}"

        for i in range(
            N_QUBITS
        )
    ]

    quantum_features_dataframe = (
        pd.DataFrame(
            onp.asarray(
                final_quantum_features,
                dtype=float
            ),
            columns=quantum_columns
        )
    )

    quantum_features_dataframe.to_csv(
        RESULTS_DIR /
        "v4_test_quantum_features.csv",
        index=False
    )

    # ========================================================
    # SAVE FUSED FEATURES
    # ========================================================

    fused_columns = (

        [
            f"pca_feature_{i + 1}"

            for i in range(
                N_QUBITS
            )
        ]

        +

        [
            f"quantum_feature_{i + 1}"

            for i in range(
                N_QUBITS
            )
        ]
    )

    fused_features_dataframe = (
        pd.DataFrame(
            onp.asarray(
                final_fused_features,
                dtype=float
            ),
            columns=fused_columns
        )
    )

    fused_features_dataframe.to_csv(
        RESULTS_DIR /
        "v4_test_fused_features.csv",
        index=False
    )

    # ========================================================
    # SAVE CONFUSION MATRIX
    # ========================================================

    confusion_matrix_dataframe = (
        pd.DataFrame(
            final_cm,
            index=[
                "Actual Class 0",
                "Actual Class 1"
            ],
            columns=[
                "Predicted Class 0",
                "Predicted Class 1"
            ]
        )
    )

    confusion_matrix_dataframe.to_csv(
        RESULTS_DIR /
        "v4_confusion_matrix.csv"
    )

    # ========================================================
    # SAVE PARAMETER LEARNING ANALYSIS
    # ========================================================

    parameter_learning_results = {

        "total_parameter_change_norm":
            total_parameter_change_norm,

        "quantum_parameter_change_norm":
            quantum_parameter_change_norm,

        "classical_parameter_change_norm":
            classical_parameter_change_norm,

        "quantum_parameters_changed":
            bool(
                quantum_parameter_change_norm
                > 1e-8
            ),

        "classical_parameters_changed":
            bool(
                classical_parameter_change_norm
                > 1e-8
            )
    }

    with open(
        RESULTS_DIR /
        "v4_parameter_learning_analysis.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            parameter_learning_results,
            file,
            indent=4
        )

    # ========================================================
    # SAVE COMPLETE RESULTS JSON
    # ========================================================

    results = {

        "model":
            "QUANTARA V4 Trainable Hybrid",

        "architecture":
            "PCA -> Trainable Variational "
            "Quantum Circuit -> Quantum Features "
            "-> Classical + Quantum Feature Fusion "
            "-> Trainable Classical Linear Head",

        "configuration": {

            "n_qubits":
                N_QUBITS,

            "n_layers":
                N_LAYERS,

            "epochs":
                EPOCHS,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "l2_lambda":
                L2_LAMBDA,

            "quantum_parameters":
                QUANTUM_PARAMETER_COUNT,

            "classical_parameters":
                CLASSICAL_PARAMETER_COUNT,

            "bias_parameters":
                BIAS_PARAMETER_COUNT,

            "total_trainable_parameters":
                TOTAL_PARAMETER_COUNT
        },

        "metrics":
            final_metrics,

        "confusion_matrix":
            final_cm.tolist(),

        "parameter_learning":
            parameter_learning_results,

        "training_time_seconds":
            float(
                training_time
            )
    }

    with open(
        RESULTS_DIR /
        "v4_trainable_hybrid_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ========================================================
    # SAVE FINAL METRICS CSV
    # ========================================================

    summary_dataframe = (
        pd.DataFrame([

            {

                "Model":
                    "QUANTARA V4 Trainable Hybrid",

                **final_metrics,

                "Total Parameter Change Norm":
                    total_parameter_change_norm,

                "Quantum Parameter Change Norm":
                    quantum_parameter_change_norm,

                "Classical Parameter Change Norm":
                    classical_parameter_change_norm
            }

        ])
    )

    summary_dataframe.to_csv(
        RESULTS_DIR /
        "v4_final_metrics.csv",
        index=False
    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print(
        "\n" +
        "=" * 70
    )

    print(
        "QUANTARA V4 TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )

    print(
        "\nSaved Models:"
    )

    print(
        "• models/v4_quantum_angle_scaler.joblib"
    )

    print(
        "• models/v4_quantum_weights.npy"
    )

    print(
        "• models/v4_classical_head_weights.npy"
    )

    print(
        "• models/v4_classical_head_bias.npy"
    )

    print(
        "• models/v4_complete_parameters.npy"
    )

    print(
        "\nSaved Results:"
    )

    print(
        "• results/v4_training_history.csv"
    )

    print(
        "• results/v4_final_metrics.csv"
    )

    print(
        "• results/v4_test_predictions.csv"
    )

    print(
        "• results/v4_test_quantum_features.csv"
    )

    print(
        "• results/v4_test_fused_features.csv"
    )

    print(
        "• results/v4_confusion_matrix.csv"
    )

    print(
        "• results/v4_parameter_learning_analysis.json"
    )

    print(
        "• results/v4_trainable_hybrid_results.json"
    )

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train_quantara_v4()
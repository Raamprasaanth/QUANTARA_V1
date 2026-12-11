from pathlib import Path
import json

import numpy as onp
import pandas as pd
import pennylane as qml

# PennyLane Autograd-compatible NumPy
from pennylane import numpy as np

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

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

MODELS_DIR = (
    PROJECT_ROOT / "models"
)

RESULTS_DIR = (
    PROJECT_ROOT / "results"
)


# ============================================================
# QUANTUM CONFIGURATION
# ============================================================

N_QUBITS = 4
N_LAYERS = 2

LEARNING_RATE = 0.05
EPOCHS = 60
BATCH_SIZE = 32

RANDOM_STATE = 42

onp.random.seed(
    RANDOM_STATE
)


# ============================================================
# QUANTUM DEVICE
# ============================================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ============================================================
# LOAD QUANTUM-READY DATA
# ============================================================

def load_quantum_data():

    X_train = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_train_pca.csv"
    ).values

    X_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_test_pca.csv"
    ).values

    y_train = pd.read_csv(
        PROCESSED_DATA_DIR /
        "y_train.csv"
    ).squeeze("columns").values

    y_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "y_test.csv"
    ).squeeze("columns").values

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# QUANTUM CIRCUIT
# ============================================================

@qml.qnode(
    dev,
    interface="autograd"
)
def quantum_circuit(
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
    # QUANTUM MEASUREMENT
    # --------------------------------------------------------

    return qml.expval(
        qml.PauliZ(0)
    )


# ============================================================
# QUANTUM PROBABILITY
# ============================================================

def quantum_probability(
    features,
    weights
):

    expectation = quantum_circuit(
        features,
        weights
    )

    # Convert expectation value
    # [-1, 1] → probability [0, 1]

    probability = (
        expectation + 1.0
    ) / 2.0

    return probability


# ============================================================
# BINARY CROSS ENTROPY LOSS
# ============================================================

def binary_cross_entropy(
    y_true,
    y_pred
):

    epsilon = 1e-7

    y_pred = np.clip(
        y_pred,
        epsilon,
        1.0 - epsilon
    )

    loss = -(
        y_true * np.log(
            y_pred
        )
        +
        (
            1.0 - y_true
        )
        * np.log(
            1.0 - y_pred
        )
    )

    return np.mean(
        loss
    )


# ============================================================
# COST FUNCTION
# ============================================================

def cost_function(
    weights,
    X_batch,
    y_batch
):

    predictions = np.array(
        [
            quantum_probability(
                x,
                weights
            )
            for x in X_batch
        ]
    )

    return binary_cross_entropy(
        y_batch,
        predictions
    )


# ============================================================
# TRAIN VQC
# ============================================================

def train_vqc():

    print("=" * 65)
    print(
        "QUANTARA - VARIATIONAL QUANTUM CLASSIFIER TRAINING"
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
    ) = load_quantum_data()

    print(
        f"\nTraining Samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing Samples : "
        f"{len(X_test)}"
    )

    print(
        f"Qubits          : "
        f"{N_QUBITS}"
    )

    print(
        f"Quantum Layers  : "
        f"{N_LAYERS}"
    )

    print(
        f"Epochs          : "
        f"{EPOCHS}"
    )

    print(
        f"Batch Size      : "
        f"{BATCH_SIZE}"
    )


    # ========================================================
    # INITIALIZE QUANTUM PARAMETERS
    # ========================================================

    weights = np.array(
        onp.random.uniform(
            low=-0.1,
            high=0.1,
            size=(
                N_LAYERS,
                N_QUBITS,
                3
            )
        ),
        requires_grad=True
    )


    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = qml.AdamOptimizer(
        stepsize=LEARNING_RATE
    )


    print(
        "\nStarting Quantum Training..."
    )

    print(
        "-" * 65
    )


    # ========================================================
    # TRAINING HISTORY
    # ========================================================

    training_history = []


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        EPOCHS
    ):

        # Random mini-batch

        indices = onp.random.choice(
            len(X_train),
            size=min(
                BATCH_SIZE,
                len(X_train)
            ),
            replace=False
        )

        X_batch = X_train[
            indices
        ]

        y_batch = y_train[
            indices
        ]


        # ----------------------------------------------------
        # OPTIMIZATION STEP
        # ----------------------------------------------------

        weights, loss = (
            optimizer.step_and_cost(
                lambda w: cost_function(
                    w,
                    X_batch,
                    y_batch
                ),
                weights
            )
        )


        # ----------------------------------------------------
        # STORE LOSS
        # ----------------------------------------------------

        training_history.append(
            float(loss)
        )


        # ----------------------------------------------------
        # DISPLAY PROGRESS
        # ----------------------------------------------------

        if (
            epoch == 0
            or (epoch + 1) % 5 == 0
        ):

            print(
                f"Epoch "
                f"{epoch + 1:02d}/{EPOCHS} "
                f"| Loss: "
                f"{loss:.4f}"
            )


    # ========================================================
    # EVALUATION
    # ========================================================

    print(
        "\nEvaluating Quantum Model..."
    )


    probabilities = onp.array(
        [
            float(
                quantum_probability(
                    x,
                    weights
                )
            )
            for x in X_test
        ]
    )


    predictions = (
        probabilities >= 0.5
    ).astype(
        int
    )


    # ========================================================
    # PERFORMANCE METRICS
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
        "\nQUANTUM VQC RESULTS"
    )

    print(
        "-" * 65
    )


    print(
        f"ACCURACY     : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"PRECISION    : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"RECALL       : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1_SCORE     : "
        f"{metrics['f1_score']:.4f}"
    )

    print(
        f"ROC_AUC      : "
        f"{metrics['roc_auc']:.4f}"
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
    # CREATE DIRECTORIES
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # SAVE METRICS
    # ========================================================

    with open(
        RESULTS_DIR /
        "vqc_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    pd.DataFrame(
        {
            "epoch":

                range(
                    1,
                    EPOCHS + 1
                ),

            "loss":

                training_history
        }

    ).to_csv(

        RESULTS_DIR /
        "vqc_training_history.csv",

        index=False
    )


    # ========================================================
    # SAVE CONFUSION MATRIX
    # ========================================================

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
        "vqc_confusion_matrix.csv"
    )


    # ========================================================
    # SAVE QUANTUM WEIGHTS
    # ========================================================

    onp.save(

        MODELS_DIR /
        "vqc_weights.npy",

        onp.array(
            weights
        )
    )


    # ========================================================
    # COMPLETION
    # ========================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "VQC TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 65
    )


    return (
        weights,
        metrics
    )


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":

    train_vqc()
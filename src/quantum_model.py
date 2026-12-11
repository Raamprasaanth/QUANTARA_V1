from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


# ============================================================
# QUANTUM CONFIGURATION
# ============================================================

N_QUBITS = 4
N_LAYERS = 2

# PennyLane quantum simulator
dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ============================================================
# LOAD PCA-REDUCED DATA
# ============================================================

def load_quantum_data():

    X_train = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_train_pca.csv"
    )

    X_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_test_pca.csv"
    )

    y_train = pd.read_csv(
        PROCESSED_DATA_DIR /
        "y_train.csv"
    ).squeeze("columns")

    y_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "y_test.csv"
    ).squeeze("columns")

    return (
        X_train.values,
        X_test.values,
        y_train.values,
        y_test.values
    )


# ============================================================
# QUANTUM CIRCUIT
# ============================================================

@qml.qnode(dev)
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
    # QUANTUM MEASUREMENTS
    # --------------------------------------------------------

    return [
        qml.expval(
            qml.PauliZ(i)
        )
        for i in range(N_QUBITS)
    ]


# ============================================================
# INITIALIZE QUANTUM PARAMETERS
# ============================================================

def initialize_weights():

    np.random.seed(42)

    weights = np.random.uniform(
        low=-np.pi,
        high=np.pi,
        size=(
            N_LAYERS,
            N_QUBITS,
            3
        )
    )

    return weights


# ============================================================
# TEST QUANTUM CIRCUIT
# ============================================================

def test_quantum_model():

    print("=" * 65)
    print(
        "QUANTARA - QUANTUM VQC INITIALIZATION"
    )
    print("=" * 65)

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = load_quantum_data()

    print(
        "\nQuantum-ready data loaded successfully."
    )

    print(
        f"Training Shape: "
        f"{X_train.shape}"
    )

    print(
        f"Testing Shape: "
        f"{X_test.shape}"
    )

    print(
        f"\nNumber of Qubits: "
        f"{N_QUBITS}"
    )

    print(
        f"Quantum Layers: "
        f"{N_LAYERS}"
    )

    weights = initialize_weights()

    # Test one sample
    sample = X_train[0]

    output = quantum_circuit(
        sample,
        weights
    )

    print(
        "\nQuantum Circuit Test"
    )

    print("-" * 65)

    print(
        "Input Features:"
    )

    print(
        np.round(
            sample,
            4
        )
    )

    print(
        "\nQuantum Measurements:"
    )

    print(
        np.round(
            output,
            4
        )
    )

    print("\n" + "=" * 65)
    print(
        "QUANTUM CIRCUIT INITIALIZED SUCCESSFULLY"
    )
    print("=" * 65)


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":

    test_quantum_model()
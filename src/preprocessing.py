from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer_raw.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "breast_cancer_metadata.json"
)

PROCESSED_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

MODELS_DIR = (
    PROJECT_ROOT
    / "models"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_COMPONENTS = 4


# ============================================================
# CREATE DIRECTORIES
# ============================================================

def create_directories():

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    df = pd.read_csv(
        RAW_DATA_PATH
    )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return df, metadata


# ============================================================
# SPLIT DATA
# ============================================================

def split_data(
    df,
    target_column
):

    X = df.drop(
        columns=[target_column]
    )

    y = df[target_column]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# FEATURE SCALING
# ============================================================

def scale_features(
    X_train,
    X_test
):

    scaler = StandardScaler()

    # Fit ONLY on training data
    X_train_scaled = scaler.fit_transform(
        X_train
    )

    # Transform test data
    X_test_scaled = scaler.transform(
        X_test
    )

    return (
        X_train_scaled,
        X_test_scaled,
        scaler
    )


# ============================================================
# PCA DIMENSIONALITY REDUCTION
# ============================================================

def apply_pca(
    X_train_scaled,
    X_test_scaled
):

    pca = PCA(
        n_components=N_COMPONENTS,
        random_state=RANDOM_STATE
    )

    # Fit ONLY on training data
    X_train_pca = pca.fit_transform(
        X_train_scaled
    )

    # Transform test data
    X_test_pca = pca.transform(
        X_test_scaled
    )

    return (
        X_train_pca,
        X_test_pca,
        pca
    )


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(
    X_train_scaled,
    X_test_scaled,
    X_train_pca,
    X_test_pca,
    y_train,
    y_test
):

    # Save scaled data
    pd.DataFrame(
        X_train_scaled
    ).to_csv(
        PROCESSED_DATA_DIR /
        "X_train_scaled.csv",
        index=False
    )

    pd.DataFrame(
        X_test_scaled
    ).to_csv(
        PROCESSED_DATA_DIR /
        "X_test_scaled.csv",
        index=False
    )

    # Save PCA data
    pca_columns = [
        f"PC{i + 1}"
        for i in range(
            N_COMPONENTS
        )
    ]

    pd.DataFrame(
        X_train_pca,
        columns=pca_columns
    ).to_csv(
        PROCESSED_DATA_DIR /
        "X_train_pca.csv",
        index=False
    )

    pd.DataFrame(
        X_test_pca,
        columns=pca_columns
    ).to_csv(
        PROCESSED_DATA_DIR /
        "X_test_pca.csv",
        index=False
    )

    # Save targets
    y_train.to_frame(
        name="target"
    ).to_csv(
        PROCESSED_DATA_DIR /
        "y_train.csv",
        index=False
    )

    y_test.to_frame(
        name="target"
    ).to_csv(
        PROCESSED_DATA_DIR /
        "y_test.csv",
        index=False
    )


# ============================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================

def preprocess_data():

    create_directories()

    print("=" * 65)
    print("QUANTARA - BIOMEDICAL DATA PREPROCESSING")
    print("=" * 65)

    # Load data
    df, metadata = load_data()

    target_column = (
        metadata["target_column"]
    )

    print(
        f"\nOriginal Dataset Shape: "
        f"{df.shape}"
    )

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(
        df,
        target_column
    )

    print("\n1. TRAIN / TEST SPLIT")
    print("-" * 65)

    print(
        f"Training Samples: "
        f"{X_train.shape[0]}"
    )

    print(
        f"Testing Samples: "
        f"{X_test.shape[0]}"
    )

    print(
        f"Original Features: "
        f"{X_train.shape[1]}"
    )

    # --------------------------------------------------------
    # FEATURE SCALING
    # --------------------------------------------------------

    (
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = scale_features(
        X_train,
        X_test
    )

    print("\n2. FEATURE SCALING")
    print("-" * 65)

    print(
        "StandardScaler applied successfully."
    )

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------

    (
        X_train_pca,
        X_test_pca,
        pca
    ) = apply_pca(
        X_train_scaled,
        X_test_scaled
    )

    print("\n3. PCA DIMENSIONALITY REDUCTION")
    print("-" * 65)

    print(
        f"Original Features: "
        f"{X_train.shape[1]}"
    )

    print(
        f"Reduced Features: "
        f"{N_COMPONENTS}"
    )

    print(
        f"Explained Variance: "
        f"{pca.explained_variance_ratio_.sum():.4f}"
    )

    # --------------------------------------------------------
    # SAVE DATA
    # --------------------------------------------------------

    save_processed_data(
        X_train_scaled,
        X_test_scaled,
        X_train_pca,
        X_test_pca,
        y_train,
        y_test
    )

    # Save scaler and PCA model
    joblib.dump(
        scaler,
        MODELS_DIR / "standard_scaler.joblib"
    )

    joblib.dump(
        pca,
        MODELS_DIR / "pca_4_components.joblib"
    )

    print("\n4. DATA STORAGE")
    print("-" * 65)

    print(
        "Processed datasets saved successfully."
    )

    print(
        "Scaler saved to models/standard_scaler.joblib"
    )

    print(
        "PCA saved to models/pca_4_components.joblib"
    )

    print("\n" + "=" * 65)
    print(
        "PREPROCESSING COMPLETED SUCCESSFULLY"
    )
    print("=" * 65)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_pca": X_train_pca,
        "X_test_pca": X_test_pca,
        "scaler": scaler,
        "pca": pca
    }


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    preprocess_data()
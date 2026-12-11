from pathlib import Path
import json

import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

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
    PROJECT_ROOT /
    "data" /
    "processed"
)

MODELS_DIR = (
    PROJECT_ROOT /
    "models"
)

RESULTS_DIR = (
    PROJECT_ROOT /
    "results"
)


# ============================================================
# LOAD PROCESSED DATA
# ============================================================

def load_processed_data():

    X_train_scaled = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_train_scaled.csv"
    )

    X_test_scaled = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_test_scaled.csv"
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
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def get_models():

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=5000,
                random_state=42
            ),

        "SVM":
            SVC(
                probability=True,
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1
            )
    }

    return models


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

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
                    predictions
                )
            ),

        "recall":
            float(
                recall_score(
                    y_test,
                    predictions
                )
            ),

        "f1_score":
            float(
                f1_score(
                    y_test,
                    predictions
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

    cm = confusion_matrix(
        y_test,
        predictions
    )

    return metrics, cm


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results,
    confusion_matrices
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metrics CSV
    results_df = (
        pd.DataFrame(results)
        .T
        .reset_index()
        .rename(
            columns={
                "index":
                    "model"
            }
        )
    )

    results_df.to_csv(
        RESULTS_DIR /
        "classical_model_results.csv",
        index=False
    )

    # Save metrics JSON
    with open(
        RESULTS_DIR /
        "classical_model_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # Save confusion matrices
    for model_name, cm in (
        confusion_matrices.items()
    ):

        safe_name = (
            model_name
            .lower()
            .replace(
                " ",
                "_"
            )
        )

        pd.DataFrame(
            cm
        ).to_csv(
            RESULTS_DIR /
            f"{safe_name}_confusion_matrix.csv",
            index=False
        )


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def train_classical_models():

    print("=" * 65)
    print(
        "QUANTARA - CLASSICAL BASELINE MODELS"
    )
    print("=" * 65)

    # Load data
    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = load_processed_data()

    print(
        "\nProcessed data loaded successfully."
    )

    print(
        f"Training Shape: "
        f"{X_train.shape}"
    )

    print(
        f"Testing Shape: "
        f"{X_test.shape}"
    )

    # Get models
    models = get_models()

    results = {}
    confusion_matrices = {}

    # --------------------------------------------------------
    # TRAIN MODELS
    # --------------------------------------------------------

    for model_name, model in models.items():

        print(
            f"\nTraining: "
            f"{model_name}"
        )

        # Train
        model.fit(
            X_train,
            y_train
        )

        # Evaluate
        metrics, cm = evaluate_model(
            model,
            X_test,
            y_test
        )

        results[
            model_name
        ] = metrics

        confusion_matrices[
            model_name
        ] = cm

        # Save model
        safe_name = (
            model_name
            .lower()
            .replace(
                " ",
                "_"
            )
        )

        joblib.dump(
            model,
            MODELS_DIR /
            f"{safe_name}.joblib"
        )

        # Display metrics
        print(
            f"Accuracy : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall   : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1 Score : "
            f"{metrics['f1_score']:.4f}"
        )

        print(
            f"ROC-AUC  : "
            f"{metrics['roc_auc']:.4f}"
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    save_results(
        results,
        confusion_matrices
    )

    print("\n" + "=" * 65)
    print(
        "CLASSICAL BENCHMARKING COMPLETED"
    )
    print("=" * 65)

    return results


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":

    train_classical_models()
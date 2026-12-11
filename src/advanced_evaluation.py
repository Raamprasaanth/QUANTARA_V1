"""
QUANTARA - ADVANCED MODEL EVALUATION

This module performs advanced evaluation for the trained
classical biomedical machine learning models.

Evaluation includes:
1. Stratified Cross-Validation
2. ROC Curve Analysis
3. Precision-Recall Curve Analysis
4. Confusion Matrices
5. Metric Comparison
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


# ================================================================
# PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ================================================================
# LOAD DATA
# ================================================================

def load_evaluation_data():

    print("Loading biomedical dataset...")

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    y = pd.Series(
        dataset.target,
        name="target"
    )

    print("Dataset loaded successfully.")
    print(f"Samples : {X.shape[0]}")
    print(f"Features: {X.shape[1]}")

    return X, y


# ================================================================
# LOAD MODELS
# ================================================================

def load_models():

    print("\nLoading trained models...")

    model_paths = {
        "Logistic Regression":
            MODELS_DIR / "logistic_regression.joblib",

        "SVM":
            MODELS_DIR / "svm.joblib",

        "Random Forest":
            MODELS_DIR / "random_forest.joblib",
    }

    models = {}

    for name, path in model_paths.items():

        if not path.exists():

            print(
                f"WARNING: Model not found: {path}"
            )

            continue

        models[name] = joblib.load(path)

        print(f"Loaded: {name}")

    return models


# ================================================================
# LOAD TEST DATA
# ================================================================

def load_test_data():

    X_test_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "X_test_scaled.csv"
    )

    y_test_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "y_test.csv"
    )

    X_test = pd.read_csv(X_test_path)

    y_test = pd.read_csv(
        y_test_path
    ).squeeze()

    return X_test, y_test


# ================================================================
# CROSS VALIDATION
# ================================================================

def perform_cross_validation(
    model,
    X,
    y
):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    return scores


# ================================================================
# ROC CURVE
# ================================================================

def plot_roc_curves(
    models,
    X_test,
    y_test
):

    plt.figure(
        figsize=(9, 7)
    )

    for name, model in models.items():

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = (
                model.predict_proba(
                    X_test
                )[:, 1]
            )

        else:

            probabilities = (
                model.decision_function(
                    X_test
                )
            )

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        roc_score = roc_auc_score(
            y_test,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"{name} "
                f"(AUC = {roc_score:.4f})"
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
        "QUANTARA - ROC Curve Comparison"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR
        / "advanced_roc_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(
        "\nROC curve saved:"
    )

    print(output_path)


# ================================================================
# PRECISION RECALL CURVE
# ================================================================

def plot_precision_recall_curves(
    models,
    X_test,
    y_test
):

    plt.figure(
        figsize=(9, 7)
    )

    for name, model in models.items():

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = (
                model.predict_proba(
                    X_test
                )[:, 1]
            )

        else:

            probabilities = (
                model.decision_function(
                    X_test
                )
            )

        precision, recall, _ = (
            precision_recall_curve(
                y_test,
                probabilities
            )
        )

        ap_score = (
            average_precision_score(
                y_test,
                probabilities
            )
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=(
                f"{name} "
                f"(AP = {ap_score:.4f})"
            )
        )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "QUANTARA - Precision Recall Comparison"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR
        / "advanced_precision_recall.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(
        "\nPrecision-Recall curve saved:"
    )

    print(output_path)


# ================================================================
# CONFUSION MATRICES
# ================================================================

def evaluate_test_models(
    models,
    X_test,
    y_test
):

    evaluation_results = []

    for name, model in models.items():

        predictions = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        matrix = confusion_matrix(
            y_test,
            predictions
        )

        print(
            f"\n{name}"
        )

        print("-" * 60)

        print(
            f"Test Accuracy: "
            f"{accuracy:.4f}"
        )

        print(
            "Confusion Matrix:"
        )

        print(matrix)

        np.savetxt(
            RESULTS_DIR
            / (
                name.lower()
                .replace(" ", "_")
                + "_confusion_matrix.csv"
            ),
            matrix,
            delimiter=",",
            fmt="%d"
        )

        evaluation_results.append(
            {
                "Model": name,
                "Test Accuracy":
                    round(
                        float(accuracy),
                        6
                    )
            }
        )

    return evaluation_results


# ================================================================
# MAIN PIPELINE
# ================================================================

def run_advanced_evaluation():

    print("=" * 70)

    print(
        "QUANTARA - ADVANCED MODEL EVALUATION"
    )

    print("=" * 70)

    # ------------------------------------------------------------

    X, y = load_evaluation_data()

    # ------------------------------------------------------------

    models = load_models()

    # ------------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "STRATIFIED 5-FOLD CROSS VALIDATION"
    )

    print(
        "=" * 70
    )

    cross_validation_results = []

    for name, model in models.items():

        print(
            f"\nEvaluating: {name}"
        )

        scores = (
            perform_cross_validation(
                model,
                X,
                y
            )
        )

        print(
            "Fold Scores:"
        )

        print(
            np.round(
                scores,
                4
            )
        )

        print(
            f"Mean Accuracy: "
            f"{scores.mean():.4f}"
        )

        print(
            f"Std Deviation: "
            f"{scores.std():.4f}"
        )

        cross_validation_results.append(
            {
                "Model": name,
                "CV Mean Accuracy":
                    round(
                        float(
                            scores.mean()
                        ),
                        6
                    ),
                "CV Std":
                    round(
                        float(
                            scores.std()
                        ),
                        6
                    )
            }
        )

    # ------------------------------------------------------------

    X_test, y_test = (
        load_test_data()
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TEST SET EVALUATION"
    )

    print(
        "=" * 70
    )

    test_results = (
        evaluate_test_models(
            models,
            X_test,
            y_test
        )
    )

    # ------------------------------------------------------------

    plot_roc_curves(
        models,
        X_test,
        y_test
    )

    plot_precision_recall_curves(
        models,
        X_test,
        y_test
    )

    # ------------------------------------------------------------

    cv_df = pd.DataFrame(
        cross_validation_results
    )

    test_df = pd.DataFrame(
        test_results
    )

    final_results = (
        cv_df.merge(
            test_df,
            on="Model"
        )
    )

    csv_path = (
        RESULTS_DIR
        / "advanced_evaluation_results.csv"
    )

    json_path = (
        RESULTS_DIR
        / "advanced_evaluation_results.json"
    )

    final_results.to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results.to_dict(
                orient="records"
            ),
            file,
            indent=4
        )

    # ------------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "ADVANCED EVALUATION COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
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

    print(
        "• ROC Curve Comparison"
    )

    print(
        "• Precision-Recall Comparison"
    )

    print(
        "• Individual Confusion Matrices"
    )


# ================================================================
# EXECUTION
# ================================================================

if __name__ == "__main__":

    run_advanced_evaluation()
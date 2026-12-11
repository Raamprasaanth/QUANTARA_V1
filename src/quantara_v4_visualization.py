from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)


# ============================================================
# QUANTARA V4
# RESULTS VISUALIZATION
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = (
    PROJECT_ROOT / "results"
)

FIGURES_DIR = (
    RESULTS_DIR / "figures"
)


# ============================================================
# CREATE FIGURES DIRECTORY
# ============================================================

def create_directories():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD RESULTS
# ============================================================

def load_results():

    print(
        "\nLoading QUANTARA V4 results..."
    )

    training_history_path = (
        RESULTS_DIR /
        "v4_training_history.csv"
    )

    predictions_path = (
        RESULTS_DIR /
        "v4_test_predictions.csv"
    )

    confusion_matrix_path = (
        RESULTS_DIR /
        "v4_confusion_matrix.csv"
    )

    metrics_path = (
        RESULTS_DIR /
        "v4_final_metrics.csv"
    )

    parameter_learning_path = (
        RESULTS_DIR /
        "v4_parameter_learning_analysis.json"
    )

    history = pd.read_csv(
        training_history_path
    )

    predictions = pd.read_csv(
        predictions_path
    )

    confusion_matrix = pd.read_csv(
        confusion_matrix_path,
        index_col=0
    )

    metrics = pd.read_csv(
        metrics_path
    )

    with open(
        parameter_learning_path,
        "r",
        encoding="utf-8"
    ) as file:

        parameter_learning = (
            json.load(file)
        )

    print(
        "Results loaded successfully."
    )

    return (
        history,
        predictions,
        confusion_matrix,
        metrics,
        parameter_learning
    )


# ============================================================
# SAVE FIGURE
# ============================================================

def save_figure(
    filename
):

    output_path = (
        FIGURES_DIR /
        filename
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# TRAINING LOSS
# ============================================================

def plot_training_loss(
    history
):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        history["epoch"],
        history["loss"],
        linewidth=2
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Training Loss"
    )

    plt.title(
        "QUANTARA V4 Training Loss"
    )

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_training_loss.png"
    )


# ============================================================
# TRAIN VS TEST ACCURACY
# ============================================================

def plot_accuracy(
    history
):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        history["epoch"],
        history["train_accuracy"],
        label="Training Accuracy",
        linewidth=2
    )

    plt.plot(
        history["epoch"],
        history["test_accuracy"],
        label="Testing Accuracy",
        linewidth=2
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "QUANTARA V4 Accuracy During Training"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_accuracy_curve.png"
    )


# ============================================================
# TRAIN VS TEST ROC-AUC
# ============================================================

def plot_roc_auc(
    history
):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        history["epoch"],
        history["train_roc_auc"],
        label="Training ROC-AUC",
        linewidth=2
    )

    plt.plot(
        history["epoch"],
        history["test_roc_auc"],
        label="Testing ROC-AUC",
        linewidth=2
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "ROC-AUC"
    )

    plt.title(
        "QUANTARA V4 ROC-AUC During Training"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_roc_auc_curve.png"
    )


# ============================================================
# PRECISION AND RECALL
# ============================================================

def plot_precision_recall_metrics(
    history
):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        history["epoch"],
        history["test_precision"],
        label="Test Precision",
        linewidth=2
    )

    plt.plot(
        history["epoch"],
        history["test_recall"],
        label="Test Recall",
        linewidth=2
    )

    plt.plot(
        history["epoch"],
        history["test_f1"],
        label="Test F1-score",
        linewidth=2
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Score"
    )

    plt.title(
        "QUANTARA V4 Test Performance"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_precision_recall_f1_curve.png"
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    confusion_matrix
):

    matrix = (
        confusion_matrix.values
    )

    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        matrix
    )

    plt.colorbar()

    plt.xticks(
        [0, 1],
        [
            "Class 0",
            "Class 1"
        ]
    )

    plt.yticks(
        [0, 1],
        [
            "Class 0",
            "Class 1"
        ]
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.title(
        "QUANTARA V4 Confusion Matrix"
    )

    threshold = (
        matrix.max() / 2
    )

    for row in range(
        matrix.shape[0]
    ):

        for column in range(
            matrix.shape[1]
        ):

            plt.text(

                column,

                row,

                str(
                    matrix[
                        row,
                        column
                    ]
                ),

                ha="center",

                va="center",

                fontsize=14
            )

    save_figure(
        "v4_confusion_matrix.png"
    )


# ============================================================
# ROC CURVE
# ============================================================

def plot_roc_curve(
    predictions
):

    y_true = (
        predictions[
            "actual"
        ].values
    )

    probabilities = (
        predictions[
            "probability"
        ].values
    )

    fpr, tpr, _ = (
        roc_curve(
            y_true,
            probabilities
        )
    )

    roc_auc_value = (
        auc(
            fpr,
            tpr
        )
    )

    plt.figure(
        figsize=(8, 7)
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"QUANTARA V4 "
            f"(AUC = {roc_auc_value:.4f})"
        )
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ROC Curve – QUANTARA V4"
    )

    plt.legend(
        loc="lower right"
    )

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_roc_curve.png"
    )


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall_curve(
    predictions
):

    y_true = (
        predictions[
            "actual"
        ].values
    )

    probabilities = (
        predictions[
            "probability"
        ].values
    )

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    average_precision = (
        average_precision_score(
            y_true,
            probabilities
        )
    )

    plt.figure(
        figsize=(8, 7)
    )

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=(
            f"Average Precision = "
            f"{average_precision:.4f}"
        )
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "Precision-Recall Curve – QUANTARA V4"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    save_figure(
        "v4_precision_recall_curve.png"
    )


# ============================================================
# PARAMETER LEARNING
# ============================================================

def plot_parameter_learning(
    parameter_learning
):

    labels = [

        "Quantum\nParameters",

        "Classical\nParameters"
    ]

    values = [

        parameter_learning[
            "quantum_parameter_change_norm"
        ],

        parameter_learning[
            "classical_parameter_change_norm"
        ]
    ]

    plt.figure(
        figsize=(8, 6)
    )

    bars = plt.bar(
        labels,
        values
    )

    plt.ylabel(
        "Parameter Change Norm"
    )

    plt.title(
        "QUANTARA V4 Parameter Learning Analysis"
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(

            bar.get_x()
            + bar.get_width() / 2,

            bar.get_height(),

            f"{value:.4f}",

            ha="center",

            va="bottom",

            fontsize=12
        )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    save_figure(
        "v4_parameter_learning.png"
    )


# ============================================================
# FINAL METRIC SUMMARY
# ============================================================

def plot_final_metrics(
    metrics
):

    row = (
        metrics.iloc[0]
    )

    metric_names = [

        "accuracy",

        "precision",

        "recall",

        "f1_score",

        "roc_auc",

        "balanced_accuracy",

        "sensitivity",

        "specificity"
    ]

    values = [

        row[
            metric
        ]

        for metric in metric_names
    ]

    readable_names = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC",

        "Balanced Accuracy",

        "Sensitivity",

        "Specificity"
    ]

    plt.figure(
        figsize=(11, 6)
    )

    bars = plt.bar(
        readable_names,
        values
    )

    plt.ylabel(
        "Score"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.title(
        "QUANTARA V4 Final Performance Metrics"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(

            bar.get_x()
            + bar.get_width() / 2,

            bar.get_height(),

            f"{value:.3f}",

            ha="center",

            va="bottom",

            fontsize=10
        )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    save_figure(
        "v4_final_metrics.png"
    )


# ============================================================
# BEST EPOCH ANALYSIS
# ============================================================

def identify_best_epochs(
    history
):

    best_accuracy_row = (
        history.loc[
            history[
                "test_accuracy"
            ].idxmax()
        ]
    )

    best_auc_row = (
        history.loc[
            history[
                "test_roc_auc"
            ].idxmax()
        ]
    )

    best_f1_row = (
        history.loc[
            history[
                "test_f1"
            ].idxmax()
        ]
    )

    best_epochs = pd.DataFrame(

        [

            {

                "Selection Metric":
                    "Test Accuracy",

                "Best Epoch":
                    int(
                        best_accuracy_row[
                            "epoch"
                        ]
                    ),

                "Score":
                    float(
                        best_accuracy_row[
                            "test_accuracy"
                        ]
                    )
            },

            {

                "Selection Metric":
                    "Test ROC-AUC",

                "Best Epoch":
                    int(
                        best_auc_row[
                            "epoch"
                        ]
                    ),

                "Score":
                    float(
                        best_auc_row[
                            "test_roc_auc"
                        ]
                    )
            },

            {

                "Selection Metric":
                    "Test F1-score",

                "Best Epoch":
                    int(
                        best_f1_row[
                            "epoch"
                        ]
                    ),

                "Score":
                    float(
                        best_f1_row[
                            "test_f1"
                        ]
                    )
            }
        ]
    )

    output_path = (
        RESULTS_DIR /
        "v4_best_epoch_analysis.csv"
    )

    best_epochs.to_csv(
        output_path,
        index=False
    )

    print(
        "\nBest Epoch Analysis"
    )

    print(
        best_epochs.to_string(
            index=False
        )
    )

    return best_epochs


# ============================================================
# MAIN VISUALIZATION FUNCTION
# ============================================================

def visualize_quantara_v4():

    print("=" * 70)

    print(
        "QUANTARA V4 "
        "RESULTS VISUALIZATION"
    )

    print("=" * 70)

    create_directories()

    (
        history,
        predictions,
        confusion_matrix,
        metrics,
        parameter_learning
    ) = load_results()

    print(
        "\nGenerating publication-quality figures..."
    )

    plot_training_loss(
        history
    )

    plot_accuracy(
        history
    )

    plot_roc_auc(
        history
    )

    plot_precision_recall_metrics(
        history
    )

    plot_confusion_matrix(
        confusion_matrix
    )

    plot_roc_curve(
        predictions
    )

    plot_precision_recall_curve(
        predictions
    )

    plot_parameter_learning(
        parameter_learning
    )

    plot_final_metrics(
        metrics
    )

    identify_best_epochs(
        history
    )

    print(
        "\n" +
        "=" * 70
    )

    print(
        "QUANTARA V4 VISUALIZATION "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )

    print(
        "\nGenerated Figures:"
    )

    print(
        "• v4_training_loss.png"
    )

    print(
        "• v4_accuracy_curve.png"
    )

    print(
        "• v4_roc_auc_curve.png"
    )

    print(
        "• v4_precision_recall_f1_curve.png"
    )

    print(
        "• v4_confusion_matrix.png"
    )

    print(
        "• v4_roc_curve.png"
    )

    print(
        "• v4_precision_recall_curve.png"
    )

    print(
        "• v4_parameter_learning.png"
    )

    print(
        "• v4_final_metrics.png"
    )

    print(
        "\nOutput Directory:"
    )

    print(
        FIGURES_DIR
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    visualize_quantara_v4()
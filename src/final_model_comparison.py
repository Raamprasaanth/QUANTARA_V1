from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# QUANTARA
# FINAL MODEL COMPARISON ENGINE
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FILE PATHS
# ============================================================

CLASSICAL_RESULTS_PATH = (
    RESULTS_DIR /
    "classical_model_results.csv"
)

V3_RESULTS_PATH = (
    RESULTS_DIR /
    "hybrid_quantum_v3_evaluation.csv"
)

V4_RESULTS_PATH = (
    RESULTS_DIR /
    "v4_final_metrics.csv"
)

COMPUTATIONAL_RESULTS_PATH = (
    RESULTS_DIR /
    "computational_benchmark_results.csv"
)

FINAL_SUMMARY_PATH = (
    RESULTS_DIR /
    "final_results_summary.csv"
)


# ============================================================
# HELPER
# ============================================================

def get_value(
    row,
    possible_columns,
    default=np.nan
):

    for column in possible_columns:

        if column in row.index:

            value = row[column]

            if pd.notna(value):

                return value

    return default


# ============================================================
# LOAD CLASSICAL RESULTS
# ============================================================

def load_classical_results():

    dataframe = pd.read_csv(
        CLASSICAL_RESULTS_PATH
    )

    records = []

    for _, row in dataframe.iterrows():

        model_name = (
            "Classical " +
            str(
                row["model"]
            )
        )

        records.append(
            {
                "Model":
                    model_name,

                "Type":
                    "Classical",

                "Accuracy":
                    float(
                        row["accuracy"]
                    ),

                "Precision":
                    float(
                        row["precision"]
                    ),

                "Recall":
                    float(
                        row["recall"]
                    ),

                "F1-score":
                    float(
                        row["f1_score"]
                    ),

                "ROC-AUC":
                    float(
                        row["roc_auc"]
                    ),

                "Balanced Accuracy":
                    np.nan,

                "MCC":
                    np.nan,

                "Sensitivity":
                    float(
                        row["recall"]
                    ),

                "Specificity":
                    np.nan,

                "Training Time (seconds)":
                    np.nan,

                "Prediction Time (seconds)":
                    np.nan,

                "Samples per Second":
                    np.nan
            }
        )

    return records


# ============================================================
# LOAD V3 RESULTS
# ============================================================

def load_v3_results():

    dataframe = pd.read_csv(
        V3_RESULTS_PATH
    )

    records = []

    model_mapping = {

        "Hybrid Logistic Regression":
            "Hybrid Quantum V3 Logistic",

        "Hybrid Quantum SVM":
            "Hybrid Quantum V3 SVM"
    }

    for _, row in dataframe.iterrows():

        original_name = (
            str(
                row["Model"]
            )
        )

        model_name = (
            model_mapping.get(
                original_name,
                original_name
            )
        )

        records.append(
            {
                "Model":
                    model_name,

                "Type":
                    "Hybrid Quantum",

                "Accuracy":
                    float(
                        row["Accuracy"]
                    ),

                "Precision":
                    float(
                        row["Precision"]
                    ),

                "Recall":
                    float(
                        row["Recall"]
                    ),

                "F1-score":
                    float(
                        row["F1 Score"]
                    ),

                "ROC-AUC":
                    float(
                        row["ROC-AUC"]
                    ),

                "Balanced Accuracy":
                    np.nan,

                "MCC":
                    np.nan,

                "Sensitivity":
                    float(
                        row["Recall"]
                    ),

                "Specificity":
                    np.nan,

                "Training Time (seconds)":
                    np.nan,

                "Prediction Time (seconds)":
                    np.nan,

                "Samples per Second":
                    np.nan
            }
        )

    return records


# ============================================================
# LOAD V4 RESULTS
# ============================================================

def load_v4_results():

    dataframe = pd.read_csv(
        V4_RESULTS_PATH
    )

    row = dataframe.iloc[0]

    record = {

        "Model":
            "QUANTARA V4 Trainable Hybrid",

        "Type":
            "Trainable Hybrid Quantum",

        "Accuracy":
            float(
                row["accuracy"]
            ),

        "Precision":
            float(
                row["precision"]
            ),

        "Recall":
            float(
                row["recall"]
            ),

        "F1-score":
            float(
                row["f1_score"]
            ),

        "ROC-AUC":
            float(
                row["roc_auc"]
            ),

        "Balanced Accuracy":
            float(
                row["balanced_accuracy"]
            ),

        "MCC":
            float(
                row["mcc"]
            ),

        "Sensitivity":
            float(
                row["sensitivity"]
            ),

        "Specificity":
            float(
                row["specificity"]
            ),

        "Training Time (seconds)":
            float(
                row[
                    "training_time_seconds"
                ]
            ),

        "Prediction Time (seconds)":
            np.nan,

        "Samples per Second":
            np.nan
    }

    return record


# ============================================================
# MERGE COMPUTATIONAL BENCHMARKS
# ============================================================

def merge_computational_metrics(
    comparison_dataframe
):

    computational = pd.read_csv(
        COMPUTATIONAL_RESULTS_PATH
    )

    for index, row in (
        comparison_dataframe.iterrows()
    ):

        model_name = row["Model"]

        matching_rows = (
            computational[
                computational["Model"] ==
                model_name
            ]
        )

        if len(
            matching_rows
        ) > 0:

            computational_row = (
                matching_rows.iloc[0]
            )

            comparison_dataframe.loc[
                index,
                "Prediction Time (seconds)"
            ] = float(
                computational_row[
                    "Prediction Time (seconds)"
                ]
            )

            comparison_dataframe.loc[
                index,
                "Samples per Second"
            ] = float(
                computational_row[
                    "Samples per Second"
                ]
            )

    return comparison_dataframe


# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

def build_comparison_table():

    print(
        "\nLoading experimental results..."
    )

    records = []

    records.extend(
        load_classical_results()
    )

    records.extend(
        load_v3_results()
    )

    records.append(
        load_v4_results()
    )

    dataframe = pd.DataFrame(
        records
    )

    dataframe = (
        merge_computational_metrics(
            dataframe
        )
    )

    preferred_order = [

        "Classical Logistic Regression",

        "Classical SVM",

        "Classical Random Forest",

        "Hybrid Quantum V3 Logistic",

        "Hybrid Quantum V3 SVM",

        "QUANTARA V4 Trainable Hybrid"
    ]

    dataframe[
        "Model"
    ] = pd.Categorical(

        dataframe[
            "Model"
        ],

        categories=preferred_order,

        ordered=True
    )

    dataframe = (
        dataframe
        .sort_values(
            "Model"
        )
        .reset_index(
            drop=True
        )
    )

    return dataframe


# ============================================================
# SAVE FINAL TABLES
# ============================================================

def save_comparison_tables(
    dataframe
):

    csv_path = (
        RESULTS_DIR /
        "quantara_final_model_comparison.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False
    )

    rounded_dataframe = (
        dataframe.copy()
    )

    numeric_columns = (
        rounded_dataframe.select_dtypes(
            include=[
                np.number
            ]
        ).columns
    )

    rounded_dataframe[
        numeric_columns
    ] = rounded_dataframe[
        numeric_columns
    ].round(
        6
    )

    publication_path = (
        RESULTS_DIR /
        "quantara_publication_comparison_table.csv"
    )

    rounded_dataframe.to_csv(
        publication_path,
        index=False
    )

    print(
        "\nSaved:"
    )

    print(
        csv_path
    )

    print(
        publication_path
    )


# ============================================================
# GENERIC BAR PLOT
# ============================================================

def create_metric_plot(
    dataframe,
    metric,
    filename,
    title,
    ylabel="Score"
):

    plot_data = (
        dataframe[
            [
                "Model",
                metric
            ]
        ]
        .dropna()
        .sort_values(
            metric,
            ascending=False
        )
    )

    if len(
        plot_data
    ) == 0:

        return

    plt.figure(
        figsize=(12, 7)
    )

    bars = plt.bar(
        plot_data[
            "Model"
        ],
        plot_data[
            metric
        ]
    )

    plt.title(
        title,
        fontsize=15,
        fontweight="bold"
    )

    plt.ylabel(
        ylabel
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    for bar, value in zip(
        bars,
        plot_data[
            metric
        ]
    ):

        plt.text(

            bar.get_x() +
            bar.get_width() / 2,

            bar.get_height(),

            f"{value:.4f}",

            ha="center",

            va="bottom",

            fontsize=9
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


# ============================================================
# ACCURACY COMPARISON
# ============================================================

def plot_accuracy(
    dataframe
):

    create_metric_plot(

        dataframe,

        "Accuracy",

        "final_all_models_accuracy.png",

        "QUANTARA Final Model Accuracy Comparison"
    )


# ============================================================
# ROC-AUC COMPARISON
# ============================================================

def plot_roc_auc(
    dataframe
):

    create_metric_plot(

        dataframe,

        "ROC-AUC",

        "final_all_models_roc_auc.png",

        "QUANTARA Final Model ROC-AUC Comparison"
    )


# ============================================================
# F1 SCORE COMPARISON
# ============================================================

def plot_f1(
    dataframe
):

    create_metric_plot(

        dataframe,

        "F1-score",

        "final_all_models_f1_score.png",

        "QUANTARA Final Model F1-score Comparison"
    )


# ============================================================
# MCC COMPARISON
# ============================================================

def plot_mcc(
    dataframe
):

    create_metric_plot(

        dataframe,

        "MCC",

        "final_all_models_mcc.png",

        "QUANTARA Matthews Correlation Coefficient Comparison"
    )


# ============================================================
# CLASSICAL VS QUANTUM
# ============================================================

def plot_classical_vs_quantum(
    dataframe
):

    metrics = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC"
    ]

    plot_data = (
        dataframe[
            [
                "Model"
            ] +
            metrics
        ]
        .set_index(
            "Model"
        )
    )

    plt.figure(
        figsize=(13, 7)
    )

    x_positions = np.arange(
        len(
            plot_data
        )
    )

    width = (
        0.15
    )

    for index, metric in enumerate(
        metrics
    ):

        values = (
            plot_data[
                metric
            ].values
        )

        plt.bar(

            x_positions +
            (
                index -
                (
                    len(metrics) - 1
                ) / 2
            ) *
            width,

            values,

            width,

            label=metric
        )

    plt.xticks(

        x_positions,

        plot_data.index,

        rotation=25,

        ha="right"
    )

    plt.ylabel(
        "Performance Score"
    )

    plt.title(
        "QUANTARA Multi-Metric Model Comparison",
        fontsize=15,
        fontweight="bold"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "final_classical_vs_quantum.png"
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


# ============================================================
# ACCURACY VS COMPUTATIONAL TIME
# ============================================================

def plot_accuracy_vs_time(
    dataframe
):

    plot_data = (
        dataframe[
            [
                "Model",
                "Accuracy",
                "Prediction Time (seconds)"
            ]
        ]
        .dropna()
    )

    if len(
        plot_data
    ) == 0:

        print(
            "\nNo complete computational data available."
        )

        return

    plt.figure(
        figsize=(10, 7)
    )

    plt.scatter(

        plot_data[
            "Prediction Time (seconds)"
        ],

        plot_data[
            "Accuracy"
        ],

        s=120
    )

    for _, row in (
        plot_data.iterrows()
    ):

        plt.annotate(

            str(
                row[
                    "Model"
                ]
            ),

            (

                row[
                    "Prediction Time (seconds)"
                ],

                row[
                    "Accuracy"
                ]
            ),

            xytext=(
                5,
                5
            ),

            textcoords="offset points",

            fontsize=8
        )

    plt.xscale(
        "log"
    )

    plt.xlabel(
        "Prediction Time (seconds, log scale)"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "Accuracy vs Computational Prediction Time"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "final_accuracy_vs_computational_time.png"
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


# ============================================================
# MODEL RANKING
# ============================================================

def calculate_model_rankings(
    dataframe
):

    ranking_metrics = [

        "Accuracy",

        "F1-score",

        "ROC-AUC"
    ]

    ranking_dataframe = (
        dataframe[
            [
                "Model"
            ] +
            ranking_metrics
        ]
        .copy()
    )

    for metric in ranking_metrics:

        ranking_dataframe[
            f"{metric} Rank"
        ] = (

            ranking_dataframe[
                metric
            ]
            .rank(

                ascending=False,

                method="min"
            )
        )

    ranking_dataframe[
        "Average Performance Rank"
    ] = (

        ranking_dataframe[
            [

                "Accuracy Rank",

                "F1-score Rank",

                "ROC-AUC Rank"
            ]
        ]
        .mean(
            axis=1
        )
    )

    ranking_dataframe = (
        ranking_dataframe
        .sort_values(
            "Average Performance Rank"
        )
        .reset_index(
            drop=True
        )
    )

    output_path = (
        RESULTS_DIR /
        "quantara_model_rankings.csv"
    )

    ranking_dataframe.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved: {output_path}"
    )

    return ranking_dataframe


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    dataframe,
    ranking_dataframe
):

    print(
        "\n" +
        "=" * 75
    )

    print(
        "QUANTARA FINAL MODEL COMPARISON"
    )

    print(
        "=" * 75
    )

    display_columns = [

        "Model",

        "Type",

        "Accuracy",

        "F1-score",

        "ROC-AUC",

        "MCC",

        "Prediction Time (seconds)"
    ]

    print(
        dataframe[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n" +
        "=" * 75
    )

    print(
        "OVERALL PERFORMANCE RANKING"
    )

    print(
        "=" * 75
    )

    print(
        ranking_dataframe.to_string(
            index=False
        )
    )

    best_accuracy = (
        dataframe.loc[
            dataframe[
                "Accuracy"
            ].idxmax()
        ]
    )

    best_auc = (
        dataframe.loc[
            dataframe[
                "ROC-AUC"
            ].idxmax()
        ]
    )

    print(
        "\nBest Accuracy Model:"
    )

    print(
        f"{best_accuracy['Model']} "
        f"({best_accuracy['Accuracy']:.4f})"
    )

    print(
        "\nBest ROC-AUC Model:"
    )

    print(
        f"{best_auc['Model']} "
        f"({best_auc['ROC-AUC']:.4f})"
    )


# ============================================================
# MAIN
# ============================================================

def run_final_comparison():

    print(
        "=" * 75
    )

    print(
        "QUANTARA FINAL MODEL COMPARISON ENGINE"
    )

    print(
        "=" * 75
    )

    comparison_dataframe = (
        build_comparison_table()
    )

    save_comparison_tables(
        comparison_dataframe
    )

    print(
        "\nGenerating final comparison figures..."
    )

    plot_accuracy(
        comparison_dataframe
    )

    plot_roc_auc(
        comparison_dataframe
    )

    plot_f1(
        comparison_dataframe
    )

    plot_mcc(
        comparison_dataframe
    )

    plot_classical_vs_quantum(
        comparison_dataframe
    )

    plot_accuracy_vs_time(
        comparison_dataframe
    )

    ranking_dataframe = (
        calculate_model_rankings(
            comparison_dataframe
        )
    )

    print_summary(

        comparison_dataframe,

        ranking_dataframe
    )

    print(
        "\n" +
        "=" * 75
    )

    print(
        "QUANTARA FINAL COMPARISON "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 75
    )

    print(
        "\nFinal output files:"
    )

    print(
        "• quantara_final_model_comparison.csv"
    )

    print(
        "• quantara_publication_comparison_table.csv"
    )

    print(
        "• quantara_model_rankings.csv"
    )

    print(
        "\nFigures:"
    )

    print(
        "• final_all_models_accuracy.png"
    )

    print(
        "• final_all_models_roc_auc.png"
    )

    print(
        "• final_all_models_f1_score.png"
    )

    print(
        "• final_all_models_mcc.png"
    )

    print(
        "• final_classical_vs_quantum.png"
    )

    print(
        "• final_accuracy_vs_computational_time.png"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    run_final_comparison()
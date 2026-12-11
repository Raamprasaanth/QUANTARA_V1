"""
======================================================================
QUANTARA PUBLICATION RESULTS SUMMARY
======================================================================

This script consolidates the final experimental outputs of QUANTARA into
publication-ready tables, summary files, and figures.

Inputs
------
results/standardized_final_model_results.csv
results/cross_validation_summary.csv
results/cross_validation_confidence_intervals.csv
results/statistical_confidence_intervals.csv
results/statistical_mcnemar_results.csv

Optional
---------
results/computational_benchmark_results.csv
results/clinical_model_evaluation.csv

Outputs
-------
results/publication/
    publication_main_results_table.csv
    publication_cross_validation_table.csv
    publication_confidence_intervals_table.csv
    publication_statistical_validation_table.csv
    publication_computational_table.csv
    publication_complete_results_table.csv
    publication_results_summary.json

results/figures/
    publication_test_vs_cv_accuracy.png
    publication_model_performance.png
    publication_cv_stability.png
    publication_accuracy_confidence_intervals.png
    publication_statistical_comparison.png

======================================================================
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


warnings.filterwarnings("ignore")


# ======================================================================
# PROJECT PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"

PUBLICATION_DIR = RESULTS_DIR / "publication"


# ======================================================================
# DIRECTORY CREATION
# ======================================================================

def create_directories():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PUBLICATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ======================================================================
# FILE LOADING
# ======================================================================

def load_csv_if_exists(
    path,
    required=False
):

    if path.exists():

        print(
            f"Loading: {path.name}"
        )

        dataframe = pd.read_csv(
            path
        )

        print(
            f"Loaded Shape: {dataframe.shape}"
        )

        return dataframe

    if required:

        raise FileNotFoundError(
            f"\nRequired results file not found:\n{path}"
        )

    print(
        f"Optional file not found, skipping: {path.name}"
    )

    return None


# ======================================================================
# COLUMN RESOLUTION
# ======================================================================

def normalize_column_name(
    column
):

    return (
        str(column)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def find_column(
    dataframe,
    candidates,
    required=True
):

    normalized_columns = {

        normalize_column_name(
            column
        ): column

        for column in dataframe.columns
    }

    for candidate in candidates:

        normalized_candidate = (
            normalize_column_name(
                candidate
            )
        )

        if normalized_candidate in normalized_columns:

            return normalized_columns[
                normalized_candidate
            ]

    if required:

        raise ValueError(
            "\nCould not resolve required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns: "
            f"{list(dataframe.columns)}"
        )

    return None


# ======================================================================
# NUMERIC COLUMN CLEANING
# ======================================================================

def ensure_numeric(
    dataframe,
    columns
):

    dataframe = dataframe.copy()

    for column in columns:

        if (
            column is not None
            and column in dataframe.columns
        ):

            dataframe[column] = (
                pd.to_numeric(
                    dataframe[column],
                    errors="coerce"
                )
            )

    return dataframe


# ======================================================================
# LOAD ALL RESULTS
# ======================================================================

def load_all_results():

    print(
        "\nLoading QUANTARA experimental results..."
    )

    standardized_results = (
        load_csv_if_exists(
            RESULTS_DIR /
            "standardized_final_model_results.csv",
            required=True
        )
    )

    cross_validation_summary = (
        load_csv_if_exists(
            RESULTS_DIR /
            "cross_validation_summary.csv",
            required=True
        )
    )

    cross_validation_ci = (
        load_csv_if_exists(
            RESULTS_DIR /
            "cross_validation_confidence_intervals.csv",
            required=False
        )
    )

    statistical_ci = (
        load_csv_if_exists(
            RESULTS_DIR /
            "statistical_confidence_intervals.csv",
            required=False
        )
    )

    mcnemar_results = (
        load_csv_if_exists(
            RESULTS_DIR /
            "statistical_mcnemar_results.csv",
            required=False
        )
    )

    computational_results = (
        load_csv_if_exists(
            RESULTS_DIR /
            "computational_benchmark_results.csv",
            required=False
        )
    )

    clinical_results = (
        load_csv_if_exists(
            RESULTS_DIR /
            "clinical_model_evaluation.csv",
            required=False
        )
    )

    return {

        "standardized_results":
            standardized_results,

        "cross_validation_summary":
            cross_validation_summary,

        "cross_validation_ci":
            cross_validation_ci,

        "statistical_ci":
            statistical_ci,

        "mcnemar_results":
            mcnemar_results,

        "computational_results":
            computational_results,

        "clinical_results":
            clinical_results,
    }


# ======================================================================
# STANDARDIZE TEST RESULTS
# ======================================================================

def prepare_standardized_results(
    dataframe
):

    dataframe = dataframe.copy()

    model_column = find_column(
        dataframe,
        [
            "Model",
            "Model Name",
        ]
    )

    accuracy_column = find_column(
        dataframe,
        [
            "Accuracy",
        ],
        required=False
    )

    f1_column = find_column(
        dataframe,
        [
            "F1-score",
            "F1 Score",
            "F1",
        ],
        required=False
    )

    roc_auc_column = find_column(
        dataframe,
        [
            "ROC-AUC",
            "ROC AUC",
            "AUC",
        ],
        required=False
    )

    balanced_accuracy_column = find_column(
        dataframe,
        [
            "Balanced Accuracy",
        ],
        required=False
    )

    mcc_column = find_column(
        dataframe,
        [
            "MCC",
            "Matthews Correlation Coefficient",
        ],
        required=False
    )

    prediction_time_column = find_column(
        dataframe,
        [
            "Prediction Time (seconds)",
            "Prediction Time",
        ],
        required=False
    )

    samples_per_second_column = find_column(
        dataframe,
        [
            "Samples per Second",
            "Samples/Second",
        ],
        required=False
    )

    selected_columns = [
        model_column,
    ]

    optional_columns = [

        accuracy_column,
        f1_column,
        roc_auc_column,
        balanced_accuracy_column,
        mcc_column,
        prediction_time_column,
        samples_per_second_column,
    ]

    for column in optional_columns:

        if column is not None:

            selected_columns.append(
                column
            )

    dataframe = dataframe[
        selected_columns
    ].copy()

    rename_map = {

        model_column:
            "Model",
    }

    if accuracy_column:

        rename_map[
            accuracy_column
        ] = "Test Accuracy"

    if f1_column:

        rename_map[
            f1_column
        ] = "Test F1-score"

    if roc_auc_column:

        rename_map[
            roc_auc_column
        ] = "Test ROC-AUC"

    if balanced_accuracy_column:

        rename_map[
            balanced_accuracy_column
        ] = "Test Balanced Accuracy"

    if mcc_column:

        rename_map[
            mcc_column
        ] = "Test MCC"

    if prediction_time_column:

        rename_map[
            prediction_time_column
        ] = "Prediction Time (seconds)"

    if samples_per_second_column:

        rename_map[
            samples_per_second_column
        ] = "Samples per Second"

    dataframe = dataframe.rename(
        columns=rename_map
    )

    dataframe = ensure_numeric(
        dataframe,
        [

            "Test Accuracy",
            "Test F1-score",
            "Test ROC-AUC",
            "Test Balanced Accuracy",
            "Test MCC",
            "Prediction Time (seconds)",
            "Samples per Second",
        ]
    )

    return dataframe


# ======================================================================
# PREPARE CROSS-VALIDATION RESULTS
# ======================================================================

def prepare_cross_validation_results(
    dataframe
):

    dataframe = dataframe.copy()

    model_column = find_column(
        dataframe,
        [
            "Model",
        ]
    )

    accuracy_mean = find_column(
        dataframe,
        [
            "Accuracy Mean",
        ],
        required=False
    )

    accuracy_sd = find_column(
        dataframe,
        [
            "Accuracy SD",
            "Accuracy Std",
        ],
        required=False
    )

    f1_mean = find_column(
        dataframe,
        [
            "F1-score Mean",
            "F1 Score Mean",
        ],
        required=False
    )

    f1_sd = find_column(
        dataframe,
        [
            "F1-score SD",
            "F1 Score SD",
        ],
        required=False
    )

    roc_auc_mean = find_column(
        dataframe,
        [
            "ROC-AUC Mean",
            "ROC AUC Mean",
        ],
        required=False
    )

    roc_auc_sd = find_column(
        dataframe,
        [
            "ROC-AUC SD",
            "ROC AUC SD",
        ],
        required=False
    )

    selected_columns = [
        model_column
    ]

    for column in [

        accuracy_mean,
        accuracy_sd,
        f1_mean,
        f1_sd,
        roc_auc_mean,
        roc_auc_sd,

    ]:

        if column is not None:

            selected_columns.append(
                column
            )

    dataframe = dataframe[
        selected_columns
    ].copy()

    rename_map = {

        model_column:
            "Model",
    }

    if accuracy_mean:

        rename_map[
            accuracy_mean
        ] = "CV Accuracy Mean"

    if accuracy_sd:

        rename_map[
            accuracy_sd
        ] = "CV Accuracy SD"

    if f1_mean:

        rename_map[
            f1_mean
        ] = "CV F1-score Mean"

    if f1_sd:

        rename_map[
            f1_sd
        ] = "CV F1-score SD"

    if roc_auc_mean:

        rename_map[
            roc_auc_mean
        ] = "CV ROC-AUC Mean"

    if roc_auc_sd:

        rename_map[
            roc_auc_sd
        ] = "CV ROC-AUC SD"

    dataframe = dataframe.rename(
        columns=rename_map
    )

    dataframe = ensure_numeric(
        dataframe,
        [

            "CV Accuracy Mean",
            "CV Accuracy SD",
            "CV F1-score Mean",
            "CV F1-score SD",
            "CV ROC-AUC Mean",
            "CV ROC-AUC SD",
        ]
    )

    return dataframe


# ======================================================================
# PREPARE CONFIDENCE INTERVAL RESULTS
# ======================================================================

def prepare_confidence_intervals(
    dataframe
):

    if dataframe is None:

        return None

    dataframe = dataframe.copy()

    model_column = find_column(
        dataframe,
        [
            "Model",
        ],
        required=False
    )

    if model_column is None:

        return dataframe

    dataframe = dataframe.rename(
        columns={
            model_column:
                "Model"
        }
    )

    return dataframe


# ======================================================================
# PREPARE MCNEMAR RESULTS
# ======================================================================

def prepare_mcnemar_results(
    dataframe
):

    if dataframe is None:

        return None

    dataframe = dataframe.copy()

    return dataframe


# ======================================================================
# MERGE MAIN RESULTS
# ======================================================================

def merge_main_results(
    standardized_results,
    cross_validation_results
):

    print(
        "\nMerging standardized test and "
        "cross-validation results..."
    )

    merged_results = (
        standardized_results.merge(
            cross_validation_results,
            on="Model",
            how="outer"
        )
    )

    return merged_results


# ======================================================================
# ADD CONFIDENCE INTERVALS
# ======================================================================

def merge_confidence_intervals(
    dataframe,
    confidence_intervals
):

    if confidence_intervals is None:

        return dataframe

    confidence_intervals = (
        confidence_intervals.copy()
    )

    if "Model" not in confidence_intervals.columns:

        return dataframe

    duplicate_columns = [

        column

        for column in confidence_intervals.columns

        if (
            column in dataframe.columns
            and column != "Model"
        )
    ]

    if duplicate_columns:

        confidence_intervals = (
            confidence_intervals.drop(
                columns=duplicate_columns
            )
        )

    merged = (
        dataframe.merge(
            confidence_intervals,
            on="Model",
            how="left"
        )
    )

    return merged


# ======================================================================
# SAVE DATAFRAME
# ======================================================================

def save_dataframe(
    dataframe,
    filename
):

    output_path = (
        PUBLICATION_DIR /
        filename
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path}"
    )

    return output_path


# ======================================================================
# TEST VS CROSS-VALIDATION FIGURE
# ======================================================================

def plot_test_vs_cv_accuracy(
    dataframe
):

    required_columns = [

        "Model",
        "Test Accuracy",
        "CV Accuracy Mean",
    ]

    if not all(
        column in dataframe.columns
        for column in required_columns
    ):

        print(
            "Skipping test vs CV accuracy figure."
        )

        return

    plot_dataframe = (
        dataframe[
            required_columns
        ]
        .dropna()
        .copy()
    )

    if plot_dataframe.empty:

        return

    x_positions = np.arange(
        len(plot_dataframe)
    )

    width = 0.35

    plt.figure(
        figsize=(12, 7)
    )

    plt.bar(
        x_positions - width / 2,
        plot_dataframe[
            "Test Accuracy"
        ],
        width=width,
        label="Standardized Test Accuracy"
    )

    plt.bar(
        x_positions + width / 2,
        plot_dataframe[
            "CV Accuracy Mean"
        ],
        width=width,
        label="5-Fold CV Accuracy"
    )

    plt.xticks(
        x_positions,
        plot_dataframe[
            "Model"
        ],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "QUANTARA: Standardized Test vs Cross-Validation Accuracy"
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "publication_test_vs_cv_accuracy.png"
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


# ======================================================================
# MODEL PERFORMANCE FIGURE
# ======================================================================

def plot_model_performance(
    dataframe
):

    metric_columns = [

        "Test Accuracy",
        "Test F1-score",
        "Test ROC-AUC",
    ]

    available_metrics = [

        column

        for column in metric_columns

        if column in dataframe.columns
    ]

    if not available_metrics:

        return

    plot_dataframe = (
        dataframe[
            ["Model"] +
            available_metrics
        ]
        .set_index(
            "Model"
        )
    )

    plt.figure(
        figsize=(13, 7)
    )

    plot_dataframe.plot(
        kind="bar",
        ax=plt.gca()
    )

    plt.ylabel(
        "Score"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "QUANTARA Standardized Model Performance"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.ylim(
        0.85,
        1.01
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "publication_model_performance.png"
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


# ======================================================================
# CROSS-VALIDATION STABILITY
# ======================================================================

def plot_cv_stability(
    dataframe
):

    required_columns = [

        "Model",
        "CV Accuracy Mean",
        "CV Accuracy SD",
    ]

    if not all(
        column in dataframe.columns
        for column in required_columns
    ):

        return

    plot_dataframe = (
        dataframe[
            required_columns
        ]
        .dropna()
        .copy()
    )

    if plot_dataframe.empty:

        return

    x_positions = np.arange(
        len(plot_dataframe)
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.errorbar(
        x_positions,
        plot_dataframe[
            "CV Accuracy Mean"
        ],
        yerr=plot_dataframe[
            "CV Accuracy SD"
        ],
        fmt="o",
        capsize=5
    )

    plt.xticks(
        x_positions,
        plot_dataframe[
            "Model"
        ],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        "Cross-Validation Accuracy"
    )

    plt.title(
        "QUANTARA 5-Fold Cross-Validation Stability"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "publication_cv_stability.png"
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


# ======================================================================
# ACCURACY CONFIDENCE INTERVAL FIGURE
# ======================================================================

def plot_accuracy_confidence_intervals(
    confidence_intervals
):

    if confidence_intervals is None:

        return

    if "Model" not in confidence_intervals.columns:

        return

    lower_column = find_column(
        confidence_intervals,
        [

            "CI Lower",
            "Lower CI",
            "95% CI Lower",
            "Lower Bound",
        ],
        required=False
    )

    upper_column = find_column(
        confidence_intervals,
        [

            "CI Upper",
            "Upper CI",
            "95% CI Upper",
            "Upper Bound",
        ],
        required=False
    )

    accuracy_column = find_column(
        confidence_intervals,
        [

            "Accuracy",
            "Accuracy Estimate",
        ],
        required=False
    )

    if (
        lower_column is None
        or upper_column is None
        or accuracy_column is None
    ):

        return

    dataframe = (
        confidence_intervals.copy()
    )

    dataframe = ensure_numeric(
        dataframe,
        [

            lower_column,
            upper_column,
            accuracy_column,
        ]
    )

    dataframe = dataframe.dropna(
        subset=[

            lower_column,
            upper_column,
            accuracy_column,
        ]
    )

    if dataframe.empty:

        return

    x_positions = np.arange(
        len(dataframe)
    )

    lower_error = (
        dataframe[
            accuracy_column
        ]
        -
        dataframe[
            lower_column
        ]
    )

    upper_error = (
        dataframe[
            upper_column
        ]
        -
        dataframe[
            accuracy_column
        ]
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.errorbar(
        x_positions,
        dataframe[
            accuracy_column
        ],
        yerr=[
            lower_error,
            upper_error
        ],
        fmt="o",
        capsize=5
    )

    plt.xticks(
        x_positions,
        dataframe[
            "Model"
        ],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "Model Accuracy with 95% Confidence Intervals"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "publication_accuracy_confidence_intervals.png"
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


# ======================================================================
# MCNEMAR STATISTICAL COMPARISON FIGURE
# ======================================================================

def plot_statistical_comparison(
    mcnemar_results
):

    if mcnemar_results is None:

        return

    dataframe = (
        mcnemar_results.copy()
    )

    p_value_column = find_column(
        dataframe,
        [

            "Exact p-value",
            "Exact P-value",
            "P-value",
            "p_value",
        ],
        required=False
    )

    if p_value_column is None:

        print(
            "Skipping statistical comparison figure."
        )

        return

    model_a_column = find_column(
        dataframe,
        [

            "Model A",
            "Model_A",
        ],
        required=False
    )

    model_b_column = find_column(
        dataframe,
        [

            "Model B",
            "Model_B",
        ],
        required=False
    )

    if (
        model_a_column is None
        or model_b_column is None
    ):

        return

    dataframe[
        p_value_column
    ] = pd.to_numeric(
        dataframe[
            p_value_column
        ],
        errors="coerce"
    )

    dataframe = dataframe.dropna(
        subset=[
            p_value_column
        ]
    )

    if dataframe.empty:

        return

    dataframe[
        "Comparison"
    ] = (

        dataframe[
            model_a_column
        ]
        .astype(str)

        +

        " vs "

        +

        dataframe[
            model_b_column
        ]
        .astype(str)
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.bar(
        dataframe[
            "Comparison"
        ],
        dataframe[
            p_value_column
        ]
    )

    plt.axhline(
        y=0.05,
        linestyle="--",
        label="Alpha = 0.05"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.ylabel(
        "Exact McNemar p-value"
    )

    plt.title(
        "Pairwise McNemar Statistical Comparisons"
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        "publication_statistical_comparison.png"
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


# ======================================================================
# COMPUTATIONAL RESULTS
# ======================================================================

def prepare_computational_results(
    dataframe
):

    if dataframe is None:

        return None

    dataframe = dataframe.copy()

    return dataframe


# ======================================================================
# CREATE PUBLICATION SUMMARY JSON
# ======================================================================

def create_summary_json(
    merged_results,
    mcnemar_results
):

    summary = {

        "project":
            "QUANTARA",

        "evaluation_protocol": {

            "standardized_test_samples":
                114,

            "cross_validation":
                "5-fold stratified cross-validation",

            "statistical_test":
                "Exact McNemar test",

            "multiple_comparison_correction":
                "Holm-Bonferroni",

        },

        "models": [],

        "statistical_validation": {},

    }

    for _, row in merged_results.iterrows():

        model_summary = {

            "model":
                str(
                    row.get(
                        "Model",
                        ""
                    )
                )
        }

        for column in [

            "Test Accuracy",
            "Test F1-score",
            "Test ROC-AUC",
            "Test Balanced Accuracy",
            "Test MCC",

            "CV Accuracy Mean",
            "CV Accuracy SD",

            "CV F1-score Mean",
            "CV F1-score SD",

            "CV ROC-AUC Mean",
            "CV ROC-AUC SD",
        ]:

            if column in row.index:

                value = row[
                    column
                ]

                if pd.notna(value):

                    model_summary[
                        column
                    ] = float(
                        value
                    )

        summary[
            "models"
        ].append(
            model_summary
        )

    if mcnemar_results is not None:

        p_value_column = find_column(
            mcnemar_results,
            [

                "Exact p-value",
                "Exact P-value",
                "P-value",
            ],
            required=False
        )

        if p_value_column is not None:

            p_values = pd.to_numeric(
                mcnemar_results[
                    p_value_column
                ],
                errors="coerce"
            )

            summary[
                "statistical_validation"
            ][
                "pairwise_comparisons"
            ] = int(
                len(
                    mcnemar_results
                )
            )

            summary[
                "statistical_validation"
            ][
                "nominally_significant"
            ] = int(
                (
                    p_values < 0.05
                ).sum()
            )

    output_path = (
        PUBLICATION_DIR /
        "publication_results_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        f"Saved: {output_path}"
    )

    return summary


# ======================================================================
# DISPLAY FINAL SUMMARY
# ======================================================================

def display_summary(
    merged_results
):

    print(
        "\n"
        + "=" * 75
    )

    print(
        "QUANTARA PUBLICATION RESULTS SUMMARY"
    )

    print(
        "=" * 75
    )

    display_columns = [

        "Model",
        "Test Accuracy",
        "Test F1-score",
        "Test ROC-AUC",
        "CV Accuracy Mean",
        "CV Accuracy SD",
        "CV ROC-AUC Mean",
        "CV ROC-AUC SD",
    ]

    available_columns = [

        column

        for column in display_columns

        if column in merged_results.columns
    ]

    print()

    print(
        merged_results[
            available_columns
        ]
        .to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 75
    )


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run_publication_results_summary():

    print(
        "=" * 75
    )

    print(
        "QUANTARA PUBLICATION RESULTS CONSOLIDATION"
    )

    print(
        "=" * 75
    )

    create_directories()

    results = (
        load_all_results()
    )

    standardized_results = (
        prepare_standardized_results(
            results[
                "standardized_results"
            ]
        )
    )

    cross_validation_results = (
        prepare_cross_validation_results(
            results[
                "cross_validation_summary"
            ]
        )
    )

    confidence_intervals = (
        prepare_confidence_intervals(
            results[
                "statistical_ci"
            ]
        )
    )

    mcnemar_results = (
        prepare_mcnemar_results(
            results[
                "mcnemar_results"
            ]
        )
    )

    computational_results = (
        prepare_computational_results(
            results[
                "computational_results"
            ]
        )
    )

    # --------------------------------------------------------------
    # MERGE MAIN RESULTS
    # --------------------------------------------------------------

    merged_results = (
        merge_main_results(
            standardized_results,
            cross_validation_results
        )
    )

    merged_results = (
        merge_confidence_intervals(
            merged_results,
            confidence_intervals
        )
    )

    # --------------------------------------------------------------
    # SAVE TABLES
    # --------------------------------------------------------------

    save_dataframe(
        standardized_results,
        "publication_main_results_table.csv"
    )

    save_dataframe(
        cross_validation_results,
        "publication_cross_validation_table.csv"
    )

    save_dataframe(
        merged_results,
        "publication_complete_results_table.csv"
    )

    if confidence_intervals is not None:

        save_dataframe(
            confidence_intervals,
            "publication_confidence_intervals_table.csv"
        )

    if mcnemar_results is not None:

        save_dataframe(
            mcnemar_results,
            "publication_statistical_validation_table.csv"
        )

    if computational_results is not None:

        save_dataframe(
            computational_results,
            "publication_computational_table.csv"
        )

    # --------------------------------------------------------------
    # GENERATE FIGURES
    # --------------------------------------------------------------

    print(
        "\nGenerating publication-quality figures..."
    )

    plot_test_vs_cv_accuracy(
        merged_results
    )

    plot_model_performance(
        merged_results
    )

    plot_cv_stability(
        merged_results
    )

    plot_accuracy_confidence_intervals(
        confidence_intervals
    )

    plot_statistical_comparison(
        mcnemar_results
    )

    # --------------------------------------------------------------
    # SUMMARY JSON
    # --------------------------------------------------------------

    create_summary_json(
        merged_results,
        mcnemar_results
    )

    # --------------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------------

    display_summary(
        merged_results
    )

    print(
        "\nQUANTARA PUBLICATION RESULTS "
        "CONSOLIDATION COMPLETED SUCCESSFULLY"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    run_publication_results_summary()
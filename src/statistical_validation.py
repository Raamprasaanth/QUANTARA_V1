"""
======================================================================
QUANTARA STATISTICAL VALIDATION
======================================================================

Publication-oriented statistical validation for QUANTARA.

This script performs:

1. Validation of standardized prediction data
2. Exact pairwise McNemar tests
3. Model accuracy comparison
4. Discordant prediction analysis
5. Multiple-comparison corrected significance values
6. Confidence intervals for model accuracy
7. Publication-ready CSV and JSON result generation

Expected prediction file format:

Model | Sample Index | True Label | Probability | Prediction

The standardized prediction file is expected to contain predictions
for all models evaluated on the same held-out test set.

======================================================================
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import binomtest

warnings.filterwarnings("ignore")


# ======================================================================
# PROJECT PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# CONFIGURATION
# ======================================================================

ALPHA = 0.05


# ======================================================================
# MODEL COMPARISONS
# ======================================================================

MODEL_COMPARISONS = [

    (
        "Classical Logistic Regression",
        "Classical SVM"
    ),

    (
        "Classical Logistic Regression",
        "Classical Random Forest"
    ),

    (
        "Classical Logistic Regression",
        "Hybrid Quantum V3 Logistic"
    ),

    (
        "Classical Logistic Regression",
        "Hybrid Quantum V3 SVM"
    ),

    (
        "Classical Logistic Regression",
        "QUANTARA V4 Trainable Hybrid"
    ),

    (
        "Classical SVM",
        "Hybrid Quantum V3 Logistic"
    ),

    (
        "Classical SVM",
        "Hybrid Quantum V3 SVM"
    ),

    (
        "Classical SVM",
        "QUANTARA V4 Trainable Hybrid"
    ),

    (
        "Hybrid Quantum V3 Logistic",
        "QUANTARA V4 Trainable Hybrid"
    ),

    (
        "Hybrid Quantum V3 SVM",
        "QUANTARA V4 Trainable Hybrid"
    )
]


# ======================================================================
# PRINT HEADER
# ======================================================================

def print_header():

    print(
        "=" * 75
    )

    print(
        "QUANTARA STATISTICAL VALIDATION"
    )

    print(
        "=" * 75
    )


# ======================================================================
# LOAD STANDARDIZED PREDICTIONS
# ======================================================================

def load_standardized_predictions():
    """
    Load standardized model predictions.

    Expected long-format columns:

    Model
    Sample Index
    True Label
    Probability
    Prediction
    """

    prediction_path = (
        RESULTS_DIR /
        "standardized_test_predictions.csv"
    )

    if not prediction_path.exists():

        raise FileNotFoundError(
            "\nStandardized prediction file not found:\n"
            f"{prediction_path}"
        )

    print(
        "\nLoading standardized test predictions..."
    )

    predictions_df = pd.read_csv(
        prediction_path
    )

    print(
        "Predictions loaded successfully."
    )

    print(
        f"Dataset Shape: {predictions_df.shape}"
    )

    print(
        "\nAvailable Columns:"
    )

    for column in predictions_df.columns:

        print(
            f"• {column}"
        )

    return predictions_df


# ======================================================================
# FIND COLUMN CASE-INSENSITIVELY
# ======================================================================

def find_column(
    dataframe,
    candidates
):
    """
    Find a dataframe column using case-insensitive matching.
    """

    normalized_columns = {

        str(column)
        .strip()
        .lower():

        column

        for column in dataframe.columns
    }

    for candidate in candidates:

        normalized_candidate = (
            candidate
            .strip()
            .lower()
        )

        if normalized_candidate in normalized_columns:

            return (
                normalized_columns[
                    normalized_candidate
                ]
            )

    raise ValueError(
        "\nCould not find required column.\n"
        f"Expected one of: {candidates}\n"
        f"Available columns: "
        f"{list(dataframe.columns)}"
    )


# ======================================================================
# RESOLVE REQUIRED COLUMNS
# ======================================================================

def resolve_columns(
    predictions_df
):
    """
    Resolve standardized prediction columns safely.
    """

    model_column = find_column(

        predictions_df,

        [
            "Model"
        ]
    )

    sample_column = find_column(

        predictions_df,

        [
            "Sample Index",
            "Sample_Index",
            "Sample",
            "Index"
        ]
    )

    true_label_column = find_column(

        predictions_df,

        [
            "True Label",
            "True_Label",
            "TrueLabel",
            "Ground Truth",
            "Label",
            "y_true"
        ]
    )

    prediction_column = find_column(

        predictions_df,

        [
            "Prediction",
            "Predicted Label",
            "Predicted_Label",
            "y_pred"
        ]
    )

    probability_column = None

    try:

        probability_column = find_column(

            predictions_df,

            [
                "Probability",
                "Predicted Probability",
                "Score",
                "Probability Positive"
            ]
        )

    except ValueError:

        probability_column = None

    return {

        "model":
            model_column,

        "sample":
            sample_column,

        "true_label":
            true_label_column,

        "prediction":
            prediction_column,

        "probability":
            probability_column
    }


# ======================================================================
# VALIDATE DATASET
# ======================================================================

def validate_prediction_dataset(
    predictions_df,
    columns
):
    """
    Validate long-format standardized predictions.
    """

    print(
        "\nValidating standardized prediction structure..."
    )

    model_column = columns[
        "model"
    ]

    sample_column = columns[
        "sample"
    ]

    true_label_column = columns[
        "true_label"
    ]

    prediction_column = columns[
        "prediction"
    ]

    if predictions_df.empty:

        raise ValueError(
            "\nPrediction dataset is empty."
        )

    if predictions_df[
        model_column
    ].isna().any():

        raise ValueError(
            "\nMissing model names detected."
        )

    if predictions_df[
        sample_column
    ].isna().any():

        raise ValueError(
            "\nMissing sample indices detected."
        )

    if predictions_df[
        true_label_column
    ].isna().any():

        raise ValueError(
            "\nMissing ground truth labels detected."
        )

    if predictions_df[
        prediction_column
    ].isna().any():

        raise ValueError(
            "\nMissing predictions detected."
        )

    models = sorted(

        predictions_df[
            model_column
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    print(
        "\nDetected Models:"
    )

    for model in models:

        model_df = predictions_df[
            predictions_df[
                model_column
            ]
            .astype(str)
            == str(model)
        ]

        sample_count = len(
            model_df
        )

        unique_samples = model_df[
            sample_column
        ].nunique()

        print(
            f"• {model}: "
            f"{sample_count} rows, "
            f"{unique_samples} unique samples"
        )

        if sample_count != unique_samples:

            raise ValueError(
                "\nDuplicate sample indices detected "
                f"for model:\n{model}"
            )

    print(
        "\nPrediction structure validation completed."
    )

    return models


# ======================================================================
# PREPARE MODEL PREDICTIONS
# ======================================================================

def get_model_predictions(
    predictions_df,
    model_name,
    columns
):
    """
    Extract one model's predictions from long-format data.
    """

    model_column = columns[
        "model"
    ]

    sample_column = columns[
        "sample"
    ]

    true_label_column = columns[
        "true_label"
    ]

    prediction_column = columns[
        "prediction"
    ]

    model_df = predictions_df[
        predictions_df[
            model_column
        ]
        .astype(str)
        == str(model_name)
    ].copy()

    if model_df.empty:

        available_models = sorted(

            predictions_df[
                model_column
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "\nNo predictions found for model:\n"
            f"{model_name}\n\n"
            "Available models:\n"
            + "\n".join(
                [
                    f"• {model}"
                    for model
                    in available_models
                ]
            )
        )

    model_df = model_df[
        [
            sample_column,
            true_label_column,
            prediction_column
        ]
    ].copy()

    model_df.columns = [

        "Sample Index",

        "True Label",

        "Prediction"
    ]

    model_df = (
        model_df
        .sort_values(
            "Sample Index"
        )
        .reset_index(
            drop=True
        )
    )

    return model_df


# ======================================================================
# EXACT MCNEMAR TEST
# ======================================================================

def exact_mcnemar_test(
    n01,
    n10
):
    """
    Perform exact two-sided McNemar test.

    Parameters
    ----------
    n01:
        Model A incorrect, Model B correct.

    n10:
        Model A correct, Model B incorrect.
    """

    discordant_pairs = (

        int(n01)

        +

        int(n10)
    )

    if discordant_pairs == 0:

        return {

            "Statistic":
                0.0,

            "p-value":
                1.0,

            "Discordant Pairs":
                0
        }

    exact_result = binomtest(

        k=min(
            int(n01),
            int(n10)
        ),

        n=discordant_pairs,

        p=0.5,

        alternative="two-sided"
    )

    corrected_statistic = (

        (
            abs(
                int(n01)
                -
                int(n10)
            )
            -
            1
        )
        ** 2
        /
        discordant_pairs
    )

    return {

        "Statistic":
            float(
                corrected_statistic
            ),

        "p-value":
            float(
                exact_result.pvalue
            ),

        "Discordant Pairs":
            int(
                discordant_pairs
            )
    }


# ======================================================================
# COMPARE TWO MODELS
# ======================================================================

def compare_models(
    predictions_df,
    model_a,
    model_b,
    columns
):
    """
    Compare two models using paired predictions.

    This function supports the QUANTARA long-format prediction file:

        Model
        Sample Index
        True Label
        Probability
        Prediction

    The two models are aligned using Sample Index before
    McNemar testing.
    """

    print(
        "\n" +
        "-" * 75
    )

    print(
        "Comparing:"
    )

    print(
        f"Model A: {model_a}"
    )

    print(
        f"Model B: {model_b}"
    )

    # --------------------------------------------------------------
    # GET MODEL PREDICTIONS
    # --------------------------------------------------------------

    model_a_df = get_model_predictions(

        predictions_df,

        model_a,

        columns
    )

    model_b_df = get_model_predictions(

        predictions_df,

        model_b,

        columns
    )

    # --------------------------------------------------------------
    # RENAME COLUMNS BEFORE MERGING
    # --------------------------------------------------------------

    model_a_df = model_a_df.rename(

        columns={

            "True Label":
                "True Label A",

            "Prediction":
                "Prediction A"
        }
    )

    model_b_df = model_b_df.rename(

        columns={

            "True Label":
                "True Label B",

            "Prediction":
                "Prediction B"
        }
    )

    # --------------------------------------------------------------
    # ALIGN SAME TEST SAMPLES
    # --------------------------------------------------------------

    merged_df = model_a_df.merge(

        model_b_df,

        on="Sample Index",

        how="inner"
    )

    if merged_df.empty:

        raise ValueError(
            "\nNo matching sample indices found between:\n"
            f"{model_a}\n"
            "and\n"
            f"{model_b}"
        )

    # --------------------------------------------------------------
    # VERIFY SAMPLE COUNTS
    # --------------------------------------------------------------

    if len(
        merged_df
    ) != len(
        model_a_df
    ):

        raise ValueError(
            "\nModel sample alignment problem detected "
            f"for {model_a}."
        )

    if len(
        merged_df
    ) != len(
        model_b_df
    ):

        raise ValueError(
            "\nModel sample alignment problem detected "
            f"for {model_b}."
        )

    # --------------------------------------------------------------
    # EXTRACT GROUND TRUTH
    # --------------------------------------------------------------

    y_true_a = np.asarray(

        merged_df[
            "True Label A"
        ],

        dtype=int

    ).reshape(-1)

    y_true_b = np.asarray(

        merged_df[
            "True Label B"
        ],

        dtype=int

    ).reshape(-1)

    # --------------------------------------------------------------
    # VERIFY SAME GROUND TRUTH
    # --------------------------------------------------------------

    if not np.array_equal(

        y_true_a,

        y_true_b
    ):

        raise ValueError(
            "\nGround truth mismatch detected between "
            f"{model_a} and {model_b}."
        )

    # --------------------------------------------------------------
    # EXTRACT PREDICTIONS
    # --------------------------------------------------------------

    prediction_a = np.asarray(

        merged_df[
            "Prediction A"
        ],

        dtype=int

    ).reshape(-1)

    prediction_b = np.asarray(

        merged_df[
            "Prediction B"
        ],

        dtype=int

    ).reshape(-1)

    y_true = y_true_a

    # --------------------------------------------------------------
    # DETERMINE CORRECT PREDICTIONS
    # --------------------------------------------------------------

    correct_a = (

        prediction_a
        ==
        y_true
    )

    correct_b = (

        prediction_b
        ==
        y_true
    )

    # --------------------------------------------------------------
    # CONTINGENCY COUNTS
    # --------------------------------------------------------------

    n11 = int(

        np.sum(

            correct_a

            &

            correct_b
        )
    )

    n10 = int(

        np.sum(

            correct_a

            &

            (~correct_b)
        )
    )

    n01 = int(

        np.sum(

            (~correct_a)

            &

            correct_b
        )
    )

    n00 = int(

        np.sum(

            (~correct_a)

            &

            (~correct_b)
        )
    )

    contingency_table = np.array(

        [

            [
                n11,
                n10
            ],

            [
                n01,
                n00
            ]

        ]
    )

    # --------------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------------

    accuracy_a = float(

        np.mean(
            correct_a
        )
    )

    accuracy_b = float(

        np.mean(
            correct_b
        )
    )

    accuracy_difference = (

        accuracy_a
        -
        accuracy_b
    )

    # --------------------------------------------------------------
    # EXACT MCNEMAR TEST
    # --------------------------------------------------------------

    test_result = exact_mcnemar_test(

        n01,

        n10
    )

    statistic = test_result[
        "Statistic"
    ]

    p_value = test_result[
        "p-value"
    ]

    discordant_pairs = test_result[
        "Discordant Pairs"
    ]

    # --------------------------------------------------------------
    # SIGNIFICANCE
    # --------------------------------------------------------------

    statistically_significant = bool(

        p_value
        <
        ALPHA
    )

    # --------------------------------------------------------------
    # BETTER ACCURACY MODEL
    # --------------------------------------------------------------

    if accuracy_a > accuracy_b:

        better_model = model_a

    elif accuracy_b > accuracy_a:

        better_model = model_b

    else:

        better_model = "Tie"

    # --------------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------------

    print(
        f"\nMatched Samples: "
        f"{len(merged_df)}"
    )

    print(
        f"\n{model_a} Accuracy: "
        f"{accuracy_a:.6f}"
    )

    print(
        f"{model_b} Accuracy: "
        f"{accuracy_b:.6f}"
    )

    print(
        f"\nAccuracy Difference "
        f"(A - B): "
        f"{accuracy_difference:.6f}"
    )

    print(
        "\nMcNemar Contingency Table:"
    )

    print(
        contingency_table
    )

    print(
        "\nDiscordant Predictions:"
    )

    print(
        f"n10 "
        f"(A correct, B incorrect): "
        f"{n10}"
    )

    print(
        f"n01 "
        f"(A incorrect, B correct): "
        f"{n01}"
    )

    print(
        f"Total Discordant Pairs: "
        f"{discordant_pairs}"
    )

    print(
        f"\nMcNemar Statistic: "
        f"{statistic:.6f}"
    )

    print(
        f"Exact p-value: "
        f"{p_value:.10f}"
    )

    print(
        f"Statistically Significant "
        f"(alpha={ALPHA}): "
        f"{statistically_significant}"
    )

    # --------------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------------

    return {

        "Model A":
            model_a,

        "Model B":
            model_b,

        "Samples":
            int(
                len(
                    merged_df
                )
            ),

        "Model A Accuracy":
            accuracy_a,

        "Model B Accuracy":
            accuracy_b,

        "Accuracy Difference":
            float(
                accuracy_difference
            ),

        "n11 Both Correct":
            n11,

        "n10 A Correct B Incorrect":
            n10,

        "n01 A Incorrect B Correct":
            n01,

        "n00 Both Incorrect":
            n00,

        "Discordant Pairs":
            discordant_pairs,

        "McNemar Statistic":
            float(
                statistic
            ),

        "Exact p-value":
            float(
                p_value
            ),

        "Statistically Significant":
            statistically_significant,

        "Better Accuracy Model":
            better_model
    }


# ======================================================================
# HOLM-BONFERRONI CORRECTION
# ======================================================================

def holm_bonferroni_correction(
    p_values
):
    """
    Apply Holm-Bonferroni correction to multiple p-values.

    Returns adjusted p-values in the original order.
    """

    p_values = np.asarray(

        p_values,

        dtype=float
    )

    number_of_tests = len(
        p_values
    )

    if number_of_tests == 0:

        return np.asarray(
            []
        )

    sorted_indices = np.argsort(
        p_values
    )

    sorted_p_values = p_values[
        sorted_indices
    ]

    adjusted_sorted = np.zeros(

        number_of_tests,

        dtype=float
    )

    previous_adjusted = 0.0

    for index in range(
        number_of_tests
    ):

        multiplier = (

            number_of_tests
            -
            index
        )

        adjusted_value = (

            sorted_p_values[
                index
            ]

            *

            multiplier
        )

        adjusted_value = max(

            adjusted_value,

            previous_adjusted
        )

        adjusted_value = min(

            adjusted_value,

            1.0
        )

        adjusted_sorted[
            index
        ] = adjusted_value

        previous_adjusted = adjusted_value

    adjusted_p_values = np.zeros(

        number_of_tests,

        dtype=float
    )

    adjusted_p_values[
        sorted_indices
    ] = adjusted_sorted

    return adjusted_p_values


# ======================================================================
# ADD MULTIPLE COMPARISON CORRECTION
# ======================================================================

def apply_multiple_comparison_correction(
    comparison_results
):
    """
    Apply Holm-Bonferroni correction to all pairwise tests.
    """

    if len(
        comparison_results
    ) == 0:

        return comparison_results

    p_values = [

        result[
            "Exact p-value"
        ]

        for result
        in comparison_results
    ]

    adjusted_p_values = holm_bonferroni_correction(

        p_values
    )

    for result, adjusted_p_value in zip(

        comparison_results,

        adjusted_p_values
    ):

        result[
            "Holm Adjusted p-value"
        ] = float(
            adjusted_p_value
        )

        result[
            "Significant After Holm Correction"
        ] = bool(

            adjusted_p_value
            <
            ALPHA
        )

    return comparison_results


# ======================================================================
# WILSON CONFIDENCE INTERVAL
# ======================================================================

def wilson_confidence_interval(
    successes,
    total,
    z=1.96
):
    """
    Calculate approximate 95% Wilson confidence interval.
    """

    successes = int(
        successes
    )

    total = int(
        total
    )

    if total == 0:

        return (

            np.nan,

            np.nan
        )

    proportion = (

        successes
        /
        total
    )

    denominator = (

        1.0

        +

        (
            z ** 2
            /
            total
        )
    )

    centre_adjusted = (

        proportion

        +

        (
            z ** 2
            /
            (
                2
                *
                total
            )
        )
    )

    adjusted_standard_error = (

        z

        *

        np.sqrt(

            (
                proportion
                *
                (
                    1.0
                    -
                    proportion
                )
                /
                total
            )

            +

            (
                z ** 2
                /
                (
                    4
                    *
                    total
                    *
                    total
                )
            )
        )
    )

    lower_bound = (

        centre_adjusted

        -

        adjusted_standard_error
    )

    lower_bound = (

        lower_bound
        /
        denominator
    )

    upper_bound = (

        centre_adjusted

        +

        adjusted_standard_error
    )

    upper_bound = (

        upper_bound
        /
        denominator
    )

    return (

        float(
            max(
                0.0,
                lower_bound
            )
        ),

        float(
            min(
                1.0,
                upper_bound
            )
        )
    )


# ======================================================================
# MODEL CONFIDENCE INTERVALS
# ======================================================================

def calculate_model_confidence_intervals(
    predictions_df,
    models,
    columns
):
    """
    Calculate accuracy and Wilson 95% confidence intervals
    for every evaluated model.
    """

    print(
        "\n" +
        "=" * 75
    )

    print(
        "MODEL ACCURACY CONFIDENCE INTERVALS"
    )

    print(
        "=" * 75
    )

    confidence_results = []

    for model_name in models:

        model_df = get_model_predictions(

            predictions_df,

            model_name,

            columns
        )

        y_true = np.asarray(

            model_df[
                "True Label"
            ],

            dtype=int

        ).reshape(-1)

        y_pred = np.asarray(

            model_df[
                "Prediction"
            ],

            dtype=int

        ).reshape(-1)

        correct_predictions = int(

            np.sum(

                y_true
                ==
                y_pred
            )
        )

        total_samples = int(
            len(
                y_true
            )
        )

        accuracy = (

            correct_predictions
            /
            total_samples
        )

        lower_ci, upper_ci = (

            wilson_confidence_interval(

                correct_predictions,

                total_samples
            )
        )

        result = {

            "Model":
                model_name,

            "Correct Predictions":
                correct_predictions,

            "Total Samples":
                total_samples,

            "Accuracy":
                float(
                    accuracy
                ),

            "Accuracy CI Lower 95%":
                lower_ci,

            "Accuracy CI Upper 95%":
                upper_ci
        }

        confidence_results.append(
            result
        )

        print(
            f"\n{model_name}"
        )

        print(
            f"Accuracy: "
            f"{accuracy:.6f}"
        )

        print(
            "95% CI: "
            f"[{lower_ci:.6f}, "
            f"{upper_ci:.6f}]"
        )

    return confidence_results


# ======================================================================
# SAVE RESULTS
# ======================================================================

def save_results(
    comparison_results,
    confidence_results
):
    """
    Save statistical validation results.
    """

    comparison_df = pd.DataFrame(

        comparison_results
    )

    confidence_df = pd.DataFrame(

        confidence_results
    )

    comparison_csv_path = (

        RESULTS_DIR /
        "statistical_mcnemar_results.csv"
    )

    confidence_csv_path = (

        RESULTS_DIR /
        "statistical_confidence_intervals.csv"
    )

    comparison_json_path = (

        RESULTS_DIR /
        "statistical_mcnemar_results.json"
    )

    confidence_json_path = (

        RESULTS_DIR /
        "statistical_confidence_intervals.json"
    )

    # --------------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------------

    comparison_df.to_csv(

        comparison_csv_path,

        index=False
    )

    confidence_df.to_csv(

        confidence_csv_path,

        index=False
    )

    # --------------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------------

    with open(

        comparison_json_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            comparison_results,

            file,

            indent=4,

            default=str
        )

    with open(

        confidence_json_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            confidence_results,

            file,

            indent=4,

            default=str
        )

    # --------------------------------------------------------------
    # PRINT PATHS
    # --------------------------------------------------------------

    print(
        "\nSaved Statistical Results:"
    )

    print(
        f"• {comparison_csv_path}"
    )

    print(
        f"• {comparison_json_path}"
    )

    print(
        f"• {confidence_csv_path}"
    )

    print(
        f"• {confidence_json_path}"
    )


# ======================================================================
# GENERATE SUMMARY
# ======================================================================

def print_final_summary(
    comparison_results,
    confidence_results
):
    """
    Print publication-oriented statistical summary.
    """

    print(
        "\n" +
        "=" * 75
    )

    print(
        "QUANTARA STATISTICAL VALIDATION SUMMARY"
    )

    print(
        "=" * 75
    )

    comparison_df = pd.DataFrame(

        comparison_results
    )

    confidence_df = pd.DataFrame(

        confidence_results
    )

    print(
        "\nPairwise Comparisons:"
    )

    print(
        f"{len(comparison_df)}"
    )

    print(
        "\nNominally Significant Comparisons "
        f"(alpha={ALPHA}):"
    )

    nominal_significant = int(

        comparison_df[
            "Statistically Significant"
        ].sum()
    )

    print(
        nominal_significant
    )

    print(
        "\nSignificant After Holm Correction:"
    )

    holm_significant = int(

        comparison_df[
            "Significant After Holm Correction"
        ].sum()
    )

    print(
        holm_significant
    )

    print(
        "\nModel Accuracy Confidence Intervals:"
    )

    for _, row in confidence_df.iterrows():

        print(
            f"\n• {row['Model']}"
        )

        print(
            f"  Accuracy: "
            f"{row['Accuracy']:.6f}"
        )

        print(
            "  95% CI: "
            f"[{row['Accuracy CI Lower 95%']:.6f}, "
            f"{row['Accuracy CI Upper 95%']:.6f}]"
        )

    print(
        "\n" +
        "=" * 75
    )

    print(
        "STATISTICAL VALIDATION COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 75
    )


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run_statistical_validation():
    """
    Execute complete QUANTARA statistical validation pipeline.
    """

    print_header()

    # --------------------------------------------------------------
    # LOAD PREDICTIONS
    # --------------------------------------------------------------

    predictions_df = (

        load_standardized_predictions()
    )

    # --------------------------------------------------------------
    # RESOLVE COLUMNS
    # --------------------------------------------------------------

    columns = resolve_columns(

        predictions_df
    )

    print(
        "\nResolved Prediction Columns:"
    )

    print(
        f"Model       : {columns['model']}"
    )

    print(
        f"Sample Index: {columns['sample']}"
    )

    print(
        f"True Label  : {columns['true_label']}"
    )

    print(
        f"Prediction  : {columns['prediction']}"
    )

    if columns[
        "probability"
    ] is not None:

        print(
            f"Probability : "
            f"{columns['probability']}"
        )

    # --------------------------------------------------------------
    # VALIDATE DATA
    # --------------------------------------------------------------

    available_models = (

        validate_prediction_dataset(

            predictions_df,

            columns
        )
    )

    # --------------------------------------------------------------
    # GROUND TRUTH COLUMN INFORMATION
    # --------------------------------------------------------------

    print(
        "\nGround Truth Column:"
    )

    print(
        f"• {columns['true_label']}"
    )

    # --------------------------------------------------------------
    # FILTER VALID COMPARISONS
    # --------------------------------------------------------------

    valid_comparisons = []

    for model_a, model_b in MODEL_COMPARISONS:

        if (

            model_a
            in
            available_models

            and

            model_b
            in
            available_models
        ):

            valid_comparisons.append(

                (
                    model_a,
                    model_b
                )
            )

        else:

            print(
                "\nSkipping unavailable comparison:"
            )

            print(
                f"• {model_a}"
            )

            print(
                "vs"
            )

            print(
                f"• {model_b}"
            )

    if len(
        valid_comparisons
    ) == 0:

        raise ValueError(
            "\nNo valid model comparisons were found."
        )

    # --------------------------------------------------------------
    # RUN PAIRWISE MCNEMAR TESTS
    # --------------------------------------------------------------

    print(
        "\nRunning pairwise exact McNemar tests..."
    )

    comparison_results = []

    for model_a, model_b in valid_comparisons:

        result = compare_models(

            predictions_df,

            model_a,

            model_b,

            columns
        )

        comparison_results.append(
            result
        )

    # --------------------------------------------------------------
    # MULTIPLE COMPARISON CORRECTION
    # --------------------------------------------------------------

    print(
        "\nApplying Holm-Bonferroni correction..."
    )

    comparison_results = (

        apply_multiple_comparison_correction(

            comparison_results
        )
    )

    # --------------------------------------------------------------
    # CONFIDENCE INTERVALS
    # --------------------------------------------------------------

    confidence_results = (

        calculate_model_confidence_intervals(

            predictions_df,

            available_models,

            columns
        )
    )

    # --------------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------------

    save_results(

        comparison_results,

        confidence_results
    )

    # --------------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------------

    print_final_summary(

        comparison_results,

        confidence_results
    )


# ======================================================================
# SCRIPT ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    run_statistical_validation()